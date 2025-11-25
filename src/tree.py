from node import Node
from contraction import Contraction
from distr_strategy import DistributionStrategy
import torch

class Tree:

    def __init__(self, strings_inputs, string_output, data_type=torch.float32, contraction_sequence = None, distributed = False, input_tensor_list = None, dimension_sizes = None, num_devices = 1):
        if input_tensor_list is None and dimension_sizes is None:
            raise RuntimeError("Either input_tensor_list or dimension_sizes must be provided.")


        if contraction_sequence is None:
            # use opt einsum to determine contraction sequence
            contraction_sequence = determine_contraction_sequence_opt_einsum(
                strings_inputs=strings_inputs,
                string_output=string_output,
                dimension_sizes=dimension_sizes,
                input_tensor_list=input_tensor_list,
            )

        
        self.dimension_sizes = {}

        self.tensor_nodes = []
        self.contractions = []

        self.flops_total = 0


        self.input_tensor_list = input_tensor_list
        self.strings_inputs = strings_inputs
        self.string_output = string_output
        self.num_input_tensors = len(strings_inputs)
        self.contraction_sequence = contraction_sequence
        self.num_contractions = len(contraction_sequence)
        self.data_type = data_type
        self.distributed = distributed
        self.num_devices = num_devices
        
        if dimension_sizes is None:
            self.fill_dimension_sizes()
        else:
            self.dimension_sizes = dimension_sizes

        self.fill_intermediate_tensor_dimensions()
        self.create_nodes()
        self.create_contractions()
        self.reorder_dimensions()

        # distr strategy
        if self.distributed:
            if self.num_input_tensors > 2:
                raise NotImplementedError("Distributed contraction trees with more than two input tensors are not implemented yet.")
            self.fill_distribution_strategy()
            self.update_dimension_sizes_for_distribution()

        self.init_strides()
        self.generate_node_shapes()
        self.generate_offset_vectors()
        self.provide_triton_interfaces()
        self.permute_nodes()



    def fill_dimension_sizes_test(self):
        for i, input_string in enumerate(self.strings_inputs):
            # get dimension sizes of tensor
            for index, ch in enumerate(input_string):
                self.dimension_sizes[ch] = 8

    def fill_dimension_sizes(self):
        for i, input_string in enumerate(self.strings_inputs):
            # get dimension sizes of tensor
            tensor_sizes = self.input_tensor_list[i].size()
            for index, ch in enumerate(input_string):
                self.dimension_sizes[ch] = tensor_sizes[index]


    def fill_distribution_strategy(self):
        for contraction in self.contractions:
            
            size_M = 1
            for ch in contraction.m_dims:
                size_M *= self.dimension_sizes[ch]

            size_N = 1
            for ch in contraction.n_dims:
                size_N *= self.dimension_sizes[ch]

            size_K = 1
            for ch in contraction.k_dims:
                size_K *= self.dimension_sizes[ch]

            contraction.distribution_strategy = DistributionStrategy(self.num_devices, contraction.b_dims, contraction.m_dims, 
                                                              contraction.n_dims, contraction.k_dims, 
                                                              size_M, size_N, size_K, 
                                                              contraction.tensor_left.tensor_string[-1], contraction.tensor_right.tensor_string[-1], 
                                                              self.dimension_sizes)

    def update_dimension_sizes_for_distribution(self):
        for contraction in self.contractions:
            # update dimension sizes according to split factors
            split_factor_M = contraction.distribution_strategy.split_factor_M
            split_factor_N = contraction.distribution_strategy.split_factor_N
            split_factor_K = contraction.distribution_strategy.split_factor_K

            split_dimension_M = contraction.distribution_strategy.split_dimension_M
            split_dimension_N = contraction.distribution_strategy.split_dimension_N
            split_dimension_K = contraction.distribution_strategy.split_dimension_K

            contraction.dimension_sizes[split_dimension_M] = self.dimension_sizes[split_dimension_M] // split_factor_M
            contraction.dimension_sizes[split_dimension_N] = self.dimension_sizes[split_dimension_N] // split_factor_N
            contraction.dimension_sizes[split_dimension_K] = self.dimension_sizes[split_dimension_K] // split_factor_K

            contraction.tensor_left.dimension_sizes[split_dimension_M] = contraction.dimension_sizes[split_dimension_M]
            contraction.tensor_out.dimension_sizes[split_dimension_M] = contraction.dimension_sizes[split_dimension_M]
            contraction.tensor_right.dimension_sizes[split_dimension_N] = contraction.dimension_sizes[split_dimension_N]
            contraction.tensor_out.dimension_sizes[split_dimension_N] = contraction.dimension_sizes[split_dimension_N]
            
            # for k dimension, it appears in both left and right tensor
            contraction.tensor_left.dimension_sizes[split_dimension_K] = contraction.dimension_sizes[split_dimension_K]
            contraction.tensor_right.dimension_sizes[split_dimension_K] = contraction.dimension_sizes[split_dimension_K]

            if contraction.kernel_ch_k == split_dimension_K:
                contraction.kernel_size_k = contraction.dimension_sizes[split_dimension_K]

            if contraction.kernel_ch_m == split_dimension_M:
                contraction.kernel_size_m = contraction.dimension_sizes[split_dimension_M]

            if contraction.kernel_ch_n == split_dimension_N:
                contraction.kernel_size_n = contraction.dimension_sizes[split_dimension_N]
        

    def fill_intermediate_tensor_dimensions(self):

        dict_of_appearing_dimensions = {}

        for tensor in self.strings_inputs:
            for ch in tensor:
                if ch not in dict_of_appearing_dimensions:
                    dict_of_appearing_dimensions[ch] = 1
            
                else:
                    dict_of_appearing_dimensions[ch] += 1


        for ch in self.string_output:
            if ch not in dict_of_appearing_dimensions:
                dict_of_appearing_dimensions[ch] = 1
            else:
                dict_of_appearing_dimensions[ch] += 1   


        contraction_sequence_without_final_out = self.contraction_sequence[ : len(self.contraction_sequence) - 1]


        for contraction in contraction_sequence_without_final_out:
            left = contraction[0]
            right = contraction[1]

            out_string = ""

            for ch in self.strings_inputs[left]:
                dict_of_appearing_dimensions[ch] -= 1

                compare = 0
                if ch in self.strings_inputs[right]:
                    compare = 1

                if dict_of_appearing_dimensions[ch] > compare:
                    out_string += ch
                    dict_of_appearing_dimensions[ch] += 1

            for ch in self.strings_inputs[right]:
                dict_of_appearing_dimensions[ch] -= 1

                if dict_of_appearing_dimensions[ch] > 0 and ch not in out_string:
                    out_string += ch
                    dict_of_appearing_dimensions[ch] += 1
            
            self.strings_inputs.append(out_string)


    def create_nodes(self):
        for i in range(self.num_input_tensors):
            if self.input_tensor_list is not None:
                self.tensor_nodes.append(Node(self.strings_inputs[i], self.dimension_sizes, self.input_tensor_list[i], self.data_type))
            else:
                self.tensor_nodes.append(Node(self.strings_inputs[i], self.dimension_sizes, None, self.data_type))
        for i in range(self.num_input_tensors, len(self.strings_inputs)):
            self.tensor_nodes.append(Node(self.strings_inputs[i], self.dimension_sizes, None, self.data_type))
        self.tensor_nodes.append(Node(self.string_output, self.dimension_sizes, None, self.data_type))
            

    def create_contractions(self):
        output_id = self.num_input_tensors

        for contraction_seq in self.contraction_sequence:
            self.contractions.append( Contraction(self.tensor_nodes[contraction_seq[0]], self.tensor_nodes[contraction_seq[1]], self.tensor_nodes[output_id], self.dimension_sizes) )
            self.flops_total += self.contractions[-1].flops

            output_id += 1

    
    
    def reorder_dimensions(self):

        # go from last to first contraction and reorder tensor dimensions
        for i in range( len(self.contractions) - 1, -1, -1 ):
            new_left_string = ""
            new_right_string = ""

            cont = self.contractions[i]


            # handle last dimension and possibly switch input tensors
            last_dim_out = cont.tensor_out.tensor_string[-1]

            # last dim is m or n dimension
            if last_dim_out in cont.m_dims or last_dim_out in cont.n_dims:
                cont.kernel_type = 0

                if last_dim_out in cont.n_dims:
                    cont.switch_tensors()
                    # now it's in m_dims
                
                cont.kernel_ch_m = last_dim_out
                cont.kernel_size_m = self.dimension_sizes[last_dim_out]

                # search for first appearing n dimension in left direction that is >= 32
                for i in range( len(cont.tensor_out.tensor_string) - 2, -1, -1 ):
                    ch = cont.tensor_out.tensor_string[i]

                    if ch in cont.n_dims and self.dimension_sizes[ch] >= 32:
                        cont.kernel_ch_n = ch
                        cont.kernel_size_n = self.dimension_sizes[ch]
                        break
                
                # if no n dimension found, take the largest one
                if cont.kernel_ch_n == "":
                    max_n_size = 0
                    for ch in cont.n_dims:
                        if self.dimension_sizes[ch] > max_n_size:
                            max_n_size = self.dimension_sizes[ch]
                            cont.kernel_ch_n = ch
                    cont.kernel_size_n = self.dimension_sizes[cont.kernel_ch_n]
                
                # append the other dimensions to the left of both of the strings
                append_m = cont.m_in_order()
                append_n = cont.n_in_order()
                append_k = cont.k_in_order()
                append_b = cont.b_in_order()

                new_left_string = append_b + append_m + append_k + cont.kernel_ch_k + cont.kernel_ch_m
                new_right_string = append_b + append_n + append_k + cont.kernel_ch_n + cont.kernel_ch_k

                        
                    


            # last dim is b dimension
            else:
                cont.kernel_type = 1

                new_left_string = last_dim_out
                new_right_string = last_dim_out
                cont.kernel_ch_b.append(last_dim_out)


                # go forward (<--) and find all adjacent batch dims

                it_ch = 0
                for it_ch_out in range(len(cont.tensor_out.tensor_string) - 2, -1, -1):
                    ch = cont.tensor_out.tensor_string[it_ch_out]

                    if ch not in cont.b_dims:
                        it_ch = it_ch_out
                        break
                    
                    new_left_string = ch + new_left_string
                    new_right_string = ch + new_right_string
                    cont.kernel_ch_b.append(ch)
                    cont.kernel_size_b *= self.dimension_sizes[ch]
                
                # now find the next (<--) m and n dim (m is to the right of n, so maybe switch tensors)
                m_found = False
                n_found = False
                n_before_m = False

                for it_ch_out in range(it_ch, -1, -1):
                    # break condition, switch tensors if n is to the right of m
                    if m_found and n_found:
                        if n_before_m:
                            cont.switch_tensors()
                        break

                    ch = cont.tensor_out.tensor_string[it_ch_out]

                    if ch in cont.m_dims:
                        m_found = True
                        cont.kernel_ch_m = ch
                        cont.kernel_size_m = self.dimension_sizes[ch]
                    
                    if ch in cont.n_dims:
                        n_found = True
                        cont.kernel_ch_n = ch
                        cont.kernel_size_n = self.dimension_sizes[ch]

                        if not m_found:
                            n_before_m = True
                        

                # kernels are complete, now append all other dimensions to the front of left and right
                append_m = cont.m_in_order()
                append_n = cont.n_in_order()
                append_k = cont.k_in_order()
                append_b = cont.b_in_order()

                new_left_string = append_b + append_m + append_k + cont.kernel_ch_k + cont.kernel_ch_m + new_left_string
                new_right_string = append_b + append_n + append_k + cont.kernel_ch_n + cont.kernel_ch_k + new_right_string

            

            # set tensor strings to new values
            cont.tensor_left.tensor_string = new_left_string
            cont.tensor_right.tensor_string = new_right_string


    def init_strides(self):
        for node in self.tensor_nodes:
            node.init_strides()
        for cont in self.contractions:
            cont.init_kernel_strides()


    def generate_node_shapes(self):
        for node in self.tensor_nodes:
            node.generate_shape()

    def generate_offset_vectors(self):
        for contraction in self.contractions:
            contraction.generate_offset_vectors()


    def provide_triton_interfaces(self):
        for cont in self.contractions:
            cont.provide_triton_interfaces()
        for i in range(self.num_input_tensors):
            self.tensor_nodes[i].permute = True
            self.tensor_nodes[i].generate_permute_map()


    def permute_nodes(self):
        for node in self.tensor_nodes:
            if node.permute:
                node.tensor = torch.Tensor.contiguous( torch.permute(node.tensor, node.permute_map) )
            
            
    def contract_tree(self):
        for contraction in self.contractions:
            contraction.contract()
        return self.tensor_nodes[-1].tensor

    def return_result_tensor(self):
        return self.tensor_nodes[-1].tensor

    def contract_tree_matmul_torch_dummy(self):
        for contraction in self.contractions:
            contraction.contract_as_matmul_torch_dummy()
        return self.tensor_nodes[-1].tensor


    def print_to_debug(self):
        print(self.contraction_sequence)

        for i in range (len(self.contractions)):
            print('contraction', i, ":")
            self.contractions[i].print_contraction()
            print()





def determine_contraction_sequence_opt_einsum(
    strings_inputs,
    string_output,
    dimension_sizes=None,
    input_tensor_list=None,
    optimize="greedy",
):
    import opt_einsum as oe

    if dimension_sizes is None and input_tensor_list is None:
        raise RuntimeError(
            "Need either dimension_sizes or input_tensor_list to infer shapes "
            "for opt_einsum."
        )

    # Build shapes for each input tensor
    if dimension_sizes is not None:
        shapes = [
            tuple(dimension_sizes[ch] for ch in s)
            for s in strings_inputs
        ]
    else:
        # infer from actual tensors
        shapes = [tuple(int(d) for d in t.size()) for t in input_tensor_list]

    # Einsum equation, e.g. "ab,bc,cd->ad"
    equation = ",".join(strings_inputs) + "->" + string_output


    path, _ = oe.contract_path(
        equation,
        *shapes,
        optimize=optimize,
        shapes=True,
    )

    # Convert opt_einsum's dynamic path into our static index-based
    # contraction_sequence.
    live_ids = list(range(len(strings_inputs)))  # current tensors
    next_static_id = len(strings_inputs)         # next id for intermediates
    contraction_sequence = []

    for step in path:
        # Each step is typically a tuple of indices, e.g. (0, 1, 3).
        if isinstance(step, int) or len(step) < 2:
            # Nothing to contract; skip
            continue

        # opt_einsum indices are positions in live_ids
        dyn_positions = sorted(step)
        static_ops = [live_ids[pos] for pos in dyn_positions]

        # Left-associative pairwise contractions
        cur_static = static_ops[0]
        for other_static in static_ops[1:]:
            contraction_sequence.append((cur_static, other_static))
            cur_static = next_static_id
            next_static_id += 1

        # Update live_ids: replace all operands in this step
        for pos in reversed(dyn_positions):
            del live_ids[pos]
        live_ids.insert(dyn_positions[0], cur_static)

    return contraction_sequence



        
