import torch
from tree import Tree
import time
import torch.utils.benchmark as benchmark
import triton

class Benchmark:
    def __init__(self, einsum_string, einsum_strings_inputs, einsum_string_output, dimension_sizes, tensor_values_type, data_type, contraction_sequence):
        self.tensor_list = []
        self.dimension_sizes_list = []
        self.einsum_string = einsum_string
        self.data_type = data_type

        self.retrieve_list_of_dim_sizes(einsum_strings_inputs, dimension_sizes)
        self.construct_tensors(tensor_values_type)

        self.contraction_tree = Tree(input_tensor_list=self.tensor_list, strings_inputs=einsum_strings_inputs, string_output=einsum_string_output, contraction_sequence=contraction_sequence, data_type=data_type)



    def retrieve_list_of_dim_sizes(self, einsum_strings, dimension_sizes):
        for eins_string in einsum_strings:
            dim_sizes_append = []
            for ch in eins_string:
                dim_sizes_append.append(dimension_sizes[ch])

            self.dimension_sizes_list.append(dim_sizes_append)


    def construct_tensors(self, tensor_values_type):

        for i in range(len(self.dimension_sizes_list)):
            if tensor_values_type == 'random_int_in_range':
                self.tensor_list.append( torch.randint(1, 5, self.dimension_sizes_list[i], device='cuda').to(self.data_type) )

            if tensor_values_type == 'ones':
                self.tensor_list.append( torch.ones(self.dimension_sizes_list[i], dtype=self.data_type, device='cuda') )

            if tensor_values_type == 'zeros':
                self.tensor_list.append( torch.zeros(self.dimension_sizes_list[i], dtype=self.data_type, device='cuda') )

            if tensor_values_type == 'random_float':
                self.tensor_list.append( torch.rand(size=self.dimension_sizes_list[i], dtype=self.data_type, device='cuda') )


    def contract_and_bench(self):

        print('torch einsum...')
        time_torch_med = triton.testing.do_bench(lambda: torch.Tensor.contiguous( torch.einsum(self.einsum_string, self.tensor_list) ), 
            return_mode = 'mean', warmup=50, rep=1000, quantiles=None)
        

        print('contracting tree...')
        #tensor_out_triton = self.contraction_tree.contract_tree()
        time_triton_med = triton.testing.do_bench(lambda: self.contraction_tree.contract_tree(),
            return_mode='mean', warmup=50, rep=1000, quantiles=None)


        # tensor for allclose
        tensor_out_torch = torch.Tensor.contiguous( torch.einsum(self.einsum_string, self.tensor_list) ) 

        correct = torch.allclose(self.contraction_tree.return_result_tensor(), tensor_out_torch, rtol=1e-02, atol=1e-02)
        print("maximum relative error:", self.element_wise_relative_error(self.contraction_tree.return_result_tensor(), tensor_out_torch))


        print('contracting tree as torch matmul...')
        time_torch_matmul_med = triton.testing.do_bench(lambda: self.contraction_tree.contract_tree_matmul_torch_dummy(),
            return_mode='mean', warmup=50, rep=1000, quantiles=None)

        

        GFLOPS_torch = (self.contraction_tree.flops_total * 1e-9) / (time_torch_med * 1e-3)
        GFLOPS_triton = (self.contraction_tree.flops_total * 1e-9) / (time_triton_med * 1e-3)
        GFLOPS_torch_matmul = (self.contraction_tree.flops_total * 1e-9) / (time_torch_matmul_med * 1e-3)

        print()
        print('torch time:', time_torch_med)
        print('triton time:', time_triton_med)
        print('torch matmul time:', time_torch_matmul_med)

        print()

        print("GFLOPS total:", self.contraction_tree.flops_total / (10 ** 9), "M=N=K equivalent:", (self.contraction_tree.flops_total / 2) ** (1/3))
        
        print()

        print('torch GFLOPS:', GFLOPS_torch)
        print('triton GFLOPS:', GFLOPS_triton)
        print('torch matmul GFLOPS:', GFLOPS_torch_matmul)
        print()

        torch.cuda.empty_cache()

        return correct



    def element_wise_relative_error(self, tensor1, tensor2, epsilon=1e-8):
        # Ensure both tensors are of the same shape
        assert tensor1.shape == tensor2.shape, "Tensors must have the same shape for comparison"
        
        # Compute the element-wise absolute difference
        abs_diff = torch.abs(tensor1 - tensor2)
        
        # Compute the denominator using max(abs(tensor1), abs(tensor2), epsilon)
        denominator = torch.maximum(torch.abs(tensor1), torch.abs(tensor2))
        denominator = torch.maximum(denominator, torch.tensor(epsilon, device=tensor1.device))
        
        # Compute the relative error
        relative_error = abs_diff / denominator
        
        return torch.max(relative_error)
