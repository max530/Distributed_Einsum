import torch
from backend import tensor_contract

class Contraction:


    def __init__(self, tensor_one, tensor_two, tensor_out, dimension_sizes):

        self.b_dims = []
        self.m_dims = []
        self.n_dims = []
        self.k_dims = []

        self.dimension_sizes = []

        # number of multiplications for contraction
        self.flops = 1

        self.kernel_ch_m = ''
        self.kernel_ch_n = ''
        self.kernel_ch_k = ''
        self.kernel_ch_b = []

        self.kernel_type = 0
        self.kernel_size_m = 1
        self.kernel_size_n = 1
        self.kernel_size_k = 1
        self.kernel_size_b = 1
        self.stride_kernel_m = 1
        self.stride_kernel_n = 1
        self.stride_kernel_k_left = 1
        self.stride_kernel_k_right = 1
        self.kernel_stride_out_m = 1
        self.kernel_stride_out_n = 1

        self.B_loop_size = 1
        self.M_loop_size = 1
        self.N_loop_size = 1
        self.K_loop_size = 1

        self.dim_sizes_for_triton = []
        self.K_dim_sizes_for_triton = []

        self.strides_for_triton = []
        self.strides_complete_out = []
        self.strides_complete_left = []
        self.strides_complete_right = []
        self.K_strides_left = []
        self.K_strides_right = []

        self.distribution_strategy = None


        last_dim_out = tensor_out.tensor_string[tensor_out.num_dimensions - 1]
        
        self.tensor_left = tensor_one
        self.tensor_right = tensor_two

        self.tensor_out = tensor_out
        self.dimension_sizes = dimension_sizes

        self.find_bmnk_dims()

        if len(self.k_dims) > 0:
            # find largest k dimension
            max_k_size = 0
            for dim in self.k_dims:
                if self.dimension_sizes[dim] > max_k_size:
                    max_k_size = self.dimension_sizes[dim]
                    self.kernel_ch_k = dim
            self.kernel_size_k = self.dimension_sizes[self.kernel_ch_k]
  

        self.calculate_flops()
        





    def find_bmnk_dims(self):
        left_string = self.tensor_left.tensor_string
        right_string = self.tensor_right.tensor_string
        out_string = self.tensor_out.tensor_string

        for ch in left_string:
            if ch in right_string and ch in out_string:
                self.b_dims.append(ch)
            elif ch in right_string:
                self.k_dims.append(ch)
            else:
                self.m_dims.append(ch)
        
        for ch in right_string:
            if ch not in left_string:
                self.n_dims.append(ch)

    
    def calculate_flops(self):
        self.flops = 1

        for dim in self.m_dims:
            self.flops *= self.dimension_sizes[dim]
        for dim in self.n_dims:
            self.flops *= self.dimension_sizes[dim]
        for dim in self.k_dims:
            self.flops *= self.dimension_sizes[dim]
        for dim in self.b_dims:
            self.flops *= self.dimension_sizes[dim]

        self.flops *= 2

    
    def switch_tensors(self):
        self.tensor_left, self.tensor_right = self.tensor_right, self.tensor_left
        self.m_dims, self.n_dims = self.n_dims, self.m_dims
        self.kernel_ch_m, self.kernel_ch_n = self.kernel_ch_n, self.kernel_ch_m

    
    def m_in_order(self):
        ret = ""
        for ch in self.tensor_out.tensor_string:
            if ch in self.m_dims and ch != self.kernel_ch_m:
                ret += ch
        return ret

    def n_in_order(self):
        ret = ""
        for ch in self.tensor_out.tensor_string:
            if ch in self.n_dims and ch != self.kernel_ch_n:
                ret += ch
        return ret

    def k_in_order(self):
        ret = ""
        for ch in self.k_dims:
            if ch != self.kernel_ch_k:
                ret += ch
        return ret

    def b_in_order(self):
        ret = ""
        for ch in self.tensor_out.tensor_string:
            if ch in self.b_dims and ch not in self.kernel_ch_b:
                ret += ch
        return ret
    
    def init_kernel_strides(self):
        self.stride_kernel_m = self.tensor_left.strides.get(self.kernel_ch_m, 1)
        self.stride_kernel_n = self.tensor_right.strides.get(self.kernel_ch_n, 1)
        self.stride_kernel_k_left = self.tensor_left.strides.get(self.kernel_ch_k, 1)
        self.stride_kernel_k_right = self.tensor_right.strides.get(self.kernel_ch_k, 1)

    def generate_offset_vectors(self):
        self.tensor_left.generate_offset_vector(self.m_dims, self.M_loop_size * self.kernel_size_m)
        self.tensor_right.generate_offset_vector(self.n_dims, self.N_loop_size * self.kernel_size_n)

    def provide_triton_interfaces(self):
        
        m_loops = self.m_in_order()
        n_loops = self.n_in_order()
        k_loops = self.k_in_order()
        b_loops = self.b_in_order()
        
        help_string = b_loops + n_loops + m_loops 
        current_stride = 1

        for i in range(len(help_string) - 1, -1, -1):
            ch = help_string[i]

            self.dim_sizes_for_triton.insert(0, self.dimension_sizes[ch])
            self.strides_for_triton.insert(0, current_stride)
            current_stride *= self.dimension_sizes[ch]

        for ch in help_string:
            if ch not in self.tensor_left.tensor_string:
                self.strides_complete_left.append(0)
            else:
                self.strides_complete_left.append(self.tensor_left.strides[ch])
            if ch not in self.tensor_right.tensor_string:
                self.strides_complete_right.append(0)
            else:
                self.strides_complete_right.append(self.tensor_right.strides[ch])
            if ch not in self.tensor_out.tensor_string:
                self.strides_complete_out.append(0)
            else:
                self.strides_complete_out.append(self.tensor_out.strides[ch])

        self.kernel_stride_out_n = self.tensor_out.strides.get(self.kernel_ch_n, 1)
        self.kernel_stride_out_m = 1


        for m in m_loops:
            self.M_loop_size *= self.dimension_sizes[m]
        for n in n_loops:
            self.N_loop_size *= self.dimension_sizes[n]
        for k in k_loops:
            self.K_loop_size *= self.dimension_sizes[k]
            self.K_dim_sizes_for_triton.append(self.dimension_sizes[k])
            self.K_strides_left.append(self.tensor_left.strides[k])
            self.K_strides_right.append(self.tensor_right.strides[k])
        for b in b_loops:
            self.B_loop_size *= self.dimension_sizes[b]
            

        

    def contract(self, 
                add_tensor=None, 
                activation_left=None,
                activation_right=None,
                activation_output=None,
                activation_left_const=0.0,
                activation_right_const=0.0,
                activation_output_const=0.0):

        if self.tensor_out.tensor is None:
            self.tensor_out.tensor = torch.zeros(self.tensor_out.shape, device='cuda', dtype=self.tensor_out.data_type)

        if(self.kernel_type == 0):

            tensor_contract(self.tensor_left.tensor, self.tensor_right.tensor, self.tensor_out.tensor,
                            self.kernel_size_m, self.kernel_size_n, self.kernel_size_k,
                            self.stride_kernel_m, self.stride_kernel_k_left, self.stride_kernel_n, self.stride_kernel_k_right,
                            self.kernel_stride_out_m, self.kernel_stride_out_n,
                            self.dim_sizes_for_triton,
                            self.strides_complete_left, self.strides_complete_right, self.strides_complete_out,
                            self.B_loop_size, self.M_loop_size, self.N_loop_size, self.K_loop_size,
                            self.K_dim_sizes_for_triton, self.K_strides_left, self.K_strides_right,
                            self.tensor_left.permute, self.tensor_right.permute, 
                            self.tensor_left.permute_map, self.tensor_right.permute_map,
                            add_tensor=add_tensor,
                            activation_left=activation_left,
                            activation_right=activation_right,
                            activation_output=activation_output,
                            activation_left_const=activation_left_const,
                            activation_right_const=activation_right_const,
                            activation_output_const=activation_output_const)

        else:
            raise RuntimeError("Kernel Type not supported.")

    

    def contract_as_matmul_torch_dummy(self):
        self.tensor_left.tensor = torch.reshape(self.tensor_left.tensor, (self.B_loop_size, self.M_loop_size * self.kernel_size_m, self.K_loop_size * self.kernel_size_k))
        self.tensor_right.tensor = torch.reshape(self.tensor_right.tensor, (self.B_loop_size, self.K_loop_size * self.kernel_size_k, self.N_loop_size * self.kernel_size_n))
        self.tensor_out.tensor = torch.bmm(self.tensor_left.tensor, self.tensor_right.tensor)


    def print_contraction(self):
        print(self.tensor_left.tensor_string, ',', self.tensor_right.tensor_string, '->', self.tensor_out.tensor_string)
        print('kernel b:', self.kernel_ch_b, 'kernel m:', self.kernel_ch_m, 'kernel n:', self.kernel_ch_n, 'kernel k:', self.kernel_ch_k)
        print('b dims:', self.b_dims, 'm dims:', self.m_dims, 'n dims:', self.n_dims, 'k dims:', self.k_dims)

        self.tensor_left.print_node()
        self.tensor_right.print_node()
        self.tensor_out.print_node()
