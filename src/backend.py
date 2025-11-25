import torch
import triton
import triton.language as tl


def is_cuda():
    return triton.runtime.driver.active.get_current_target().backend == "cuda"


@triton.jit
def elementwise_ops(x, activation: tl.constexpr, const: tl.constexpr):
    if activation == "square":
        return x * x
    if activation == "relu":
        return tl.maximum(x, 0)
    if activation == "leaky_relu":
        return tl.where(x >= 0, x, 0.01 * x)
    if activation == "sigmoid":
        return 1 / (1 + tl.exp(-x))
    if activation == "add":
        return x + const
    if activation == "sub":
        return x - const
    return x


@triton.autotune(
    configs=[

        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32},
              num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64},
                    num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64},
                    num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 64},
                    num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 64},
                    num_stages=4, num_warps=4),
            ],

        key=['kernel_m', 'kernel_k', 'kernel_n', 'size_K', 'num_dimensions', 'stride_kernel_n_out'],
        )


@triton.jit
def contraction_kernel(left_ptr, right_ptr, out_ptr,
                    add_ptr,
                    size_K: tl.constexpr,
                    num_K_dimensions: tl.constexpr, num_K_dimensions_pow2: tl.constexpr, # number of K dimensions (without primitive k)
                    dim_sizes_K_ptr, # sizes of K dimensions (without primitive k)
                    K_strides_left_ptr, K_strides_right_ptr, # strides regarding K dimensions
                    num_dimensions: tl.constexpr, num_dimensions_pow2: tl.constexpr, # number of B, M, N dimensions
                    current_it_strides_ptr, # for calculating current dimensions from pid
                    strides_left_tensor, strides_right_tensor, strides_out_tensor, # strides regarding B, M, N dimensions
                    kernel_m: tl.constexpr, kernel_n: tl.constexpr, kernel_k: tl.constexpr, # primitive dimension sizes
                    stride_m_left: tl.constexpr, stride_k_left: tl.constexpr, stride_n_right: tl.constexpr, stride_k_right: tl.constexpr, # kernel strides
                    stride_kernel_m_out: tl.constexpr, stride_kernel_n_out: tl.constexpr, # kernel strides
                    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
                    HAS_ADD_TENSOR: tl.constexpr,
                    ACTIVATION_LEFT: tl.constexpr = None,
                    ACTIVATION_RIGHT: tl.constexpr = None,
                    ACTIVATION_OUTPUT: tl.constexpr = None,
                    ACTIVATION_LEFT_CONST: tl.constexpr = 0.0,
                    ACTIVATION_RIGHT_CONST: tl.constexpr = 0.0,
                    ACTIVATION_OUTPUT_CONST: tl.constexpr = 0.0,
                    data_type_acc: tl.constexpr = tl.float32
                    ):
    

    pid = tl.program_id(axis=0)
    block_m_arange = tl.arange(0, BLOCK_SIZE_M)
    block_n_arange = tl.arange(0, BLOCK_SIZE_N)
    block_k_arange = tl.arange(0, BLOCK_SIZE_K)

    iterations_kernel_m = tl.cdiv(kernel_m, BLOCK_SIZE_M)
    iterations_kernel_n = tl.cdiv(kernel_n, BLOCK_SIZE_N)
    iterations_kernel_k = tl.cdiv(kernel_k, BLOCK_SIZE_K)

    arange_num_dims_total_pow2 = tl.arange(0, num_dimensions_pow2)

    current_dims = tl.zeros((num_dimensions_pow2,), dtype=tl.int64)
    current_val = tl.cast(pid, tl.int64)

    for i in range(num_dimensions):
        scalar_stride = tl.load(current_it_strides_ptr + i) * iterations_kernel_m * iterations_kernel_n
        current_dim_val = current_val // scalar_stride
        current_val -= current_dim_val * scalar_stride

        current_dims = tl.where(arange_num_dims_total_pow2 == i, current_dim_val, current_dims)

    
    # offset from kernel blocking
    current_kernel_it_n = current_val // iterations_kernel_m
    current_val -= current_kernel_it_n * iterations_kernel_m
    current_kernel_it_m = current_val

    mask_firsts = arange_num_dims_total_pow2 < num_dimensions

    # derive starting memory location of left, right and out tensor
    l_strides_left = tl.load(strides_left_tensor + arange_num_dims_total_pow2, mask=mask_firsts)
    l_strides_right = tl.load(strides_right_tensor + arange_num_dims_total_pow2, mask=mask_firsts)
    l_strides_out = tl.load(strides_out_tensor + arange_num_dims_total_pow2, mask=mask_firsts)

    offset_left_start = tl.sum(current_dims * l_strides_left) + current_kernel_it_m * BLOCK_SIZE_M
    offset_right_start = tl.sum(current_dims * l_strides_right) + current_kernel_it_n * BLOCK_SIZE_N * kernel_k
    offset_output = tl.sum(current_dims * l_strides_out) + current_kernel_it_m * BLOCK_SIZE_M + current_kernel_it_n * stride_kernel_n_out * BLOCK_SIZE_N


    # starting position m_kernel
    starting_m_kernel = current_kernel_it_m * BLOCK_SIZE_M
    # starting position n_kernel
    starting_n_kernel = current_kernel_it_n * BLOCK_SIZE_N
    # starting position k_kernel is 0

    m_load_mask_vec = starting_m_kernel + block_m_arange
    n_load_mask_vec = starting_n_kernel + block_n_arange


    l_k_loop_stride_left_inner = stride_k_left * BLOCK_SIZE_K
    l_k_loop_stride_right_inner = stride_k_right * BLOCK_SIZE_K


    # additional arange to BLOCK_SIZE_N for masking

    left_m_offsets = block_m_arange * stride_m_left
    left_k_offsets = block_k_arange * stride_k_left

    right_n_offsets = block_n_arange * stride_n_right
    right_k_offsets = block_k_arange * stride_k_right

    out_m_offsets = block_m_arange * stride_kernel_m_out
    out_n_offsets = block_n_arange * stride_kernel_n_out

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=data_type_acc)

    left_ptrs = (left_m_offsets [:, None] + left_k_offsets[None, :]) + (left_ptr + offset_left_start)
    right_ptrs = (right_k_offsets [:, None] + right_n_offsets[None, :]) + (right_ptr + offset_right_start)
    
    out_ptrs = (out_m_offsets[:, None] + out_n_offsets[None, :]) + out_ptr + offset_output


    # variables for iterating through K dimensions
    current_K_dims = tl.zeros((num_K_dimensions_pow2,), dtype=tl.int64)
    arange_num_dims_K_pow2 = tl.arange(0, num_K_dimensions_pow2)

    l_K_strides_left = tl.load(K_strides_left_ptr + arange_num_dims_K_pow2, mask=arange_num_dims_K_pow2 < num_K_dimensions)
    l_K_strides_right = tl.load(K_strides_right_ptr + arange_num_dims_K_pow2, mask=arange_num_dims_K_pow2 < num_K_dimensions)
    l_K_dim_sizes = tl.load(dim_sizes_K_ptr + arange_num_dims_K_pow2, mask=arange_num_dims_K_pow2 < num_K_dimensions)
    
    left_K_offset_old = tl.full((), 0, dtype=tl.int64)
    right_K_offset_old = tl.full((), 0, dtype=tl.int64)


    # loop around the K-dimensions and accumulate in the out tensor
    for k_it_outer in range( tl.cdiv(size_K, kernel_k) ):
        # potentially mask the last iteration
        kernel_k_inner_remaining = kernel_k


        for k_it_inner in range(iterations_kernel_k):
        
            #load both matrices
            left = tl.load(left_ptrs, mask=(m_load_mask_vec[:, None] < kernel_m) & (block_k_arange[None, :] < kernel_k_inner_remaining), other=0.0)
            right = tl.load(right_ptrs, mask=(n_load_mask_vec[None, :] < kernel_n) & (block_k_arange[:, None] < kernel_k_inner_remaining), other=0.0)
            
            if ACTIVATION_LEFT is not None:
                left = elementwise_ops(left, ACTIVATION_LEFT, ACTIVATION_LEFT_CONST)
            if ACTIVATION_RIGHT is not None:
                right = elementwise_ops(right, ACTIVATION_RIGHT, ACTIVATION_RIGHT_CONST)
            
            accumulator = tl.dot(input=left, other=right, acc=accumulator, input_precision='ieee')

            left_ptrs += l_k_loop_stride_left_inner
            right_ptrs += l_k_loop_stride_right_inner
            kernel_k_inner_remaining -= BLOCK_SIZE_K
        

        # increment K dimensions
        for dim in range(num_K_dimensions - 1, -1, -1):
            # increment
            mask_current = arange_num_dims_K_pow2 == dim
            incremented = current_K_dims + mask_current.to(tl.int64)

            overflow_mask = (incremented >= l_K_dim_sizes)
            # reset dim if overflow
            current_K_dims = tl.where(overflow_mask, 0, current_K_dims)

            # save incremented value
            current_K_dims = tl.where((~overflow_mask) & mask_current, incremented, current_K_dims)



        # update pointers
        left_K_offset = tl.sum(current_K_dims * l_K_strides_left)
        right_K_offset = tl.sum(current_K_dims * l_K_strides_right)

        left_ptrs = left_ptrs - iterations_kernel_k * l_k_loop_stride_left_inner + left_K_offset - left_K_offset_old
        right_ptrs = right_ptrs - iterations_kernel_k * l_k_loop_stride_right_inner + right_K_offset - right_K_offset_old

        left_K_offset_old = left_K_offset
        right_K_offset_old = right_K_offset

    if HAS_ADD_TENSOR:
        add_ptrs = (out_m_offsets[:, None] + out_n_offsets[None, :]) + add_ptr + offset_output
        add_val = tl.load(add_ptrs, mask=(m_load_mask_vec[:, None] < kernel_m) & (n_load_mask_vec[None, :] < kernel_n), other=0.0)
        accumulator += add_val
    
    if ACTIVATION_OUTPUT is not None:
        accumulator = elementwise_ops(accumulator, ACTIVATION_OUTPUT, ACTIVATION_OUTPUT_CONST)
    
    # store to out tensor
    tl.store(out_ptrs, accumulator, mask=(m_load_mask_vec[:, None] < kernel_m) & (n_load_mask_vec[None, :] < kernel_n))

def is_power_of_2(x):
    return (x & (x-1) == 0) and x != 0

def next_power_of_2(x):  
    return 1 if x == 0 else 2**(x - 1).bit_length()

def previous_power_of_2(x):
    if is_power_of_2(x):
        return x
    return next_power_of_2(x) // 2




def tensor_contract(left, right, out, # tensors
                    kernel_m, kernel_n, kernel_k, # primitive sizes
                    stride_m_left, stride_k_left, stride_n_right, stride_k_right, # strides for primitive dimensions
                    stride_kernel_m_out, stride_kernel_n_out, # strides for output primitive dimensions
                    dimension_sizes, # sizes for non-primitive dimensions,
                    strides_left, strides_right, strides_out, # strides for non-primitive dimensions
                    size_B, size_M, size_N, size_K, # sizes of non-primitive dimensions
                    K_dim_sizes, K_strides_left, K_strides_right, # for kernel loops, K_dim_sizes excludes primitive k
                    permute_left, permute_right, # boolean flags whether left/right tensors should be permuted
                    permute_map_left, permute_map_right, # permutation maps for left/right tensors
                    add_tensor=None,
                    activation_left=None,
                    activation_right=None,
                    activation_output=None,
                    activation_left_const=0.0,
                    activation_right_const=0.0,
                    activation_output_const=0.0
                    ):
    


    # variables for K dimensions
    num_K_dimensions = len(K_dim_sizes)
    num_K_dimensions_pow2 = next_power_of_2(num_K_dimensions)


    num_dimensions = len(dimension_sizes)
    num_dimensions_pow2 = next_power_of_2(num_dimensions)

    
    # strides for calculating current dimensions inside the kernel
    current_it_strides = []
    current_stride = 1
    for i in range(num_dimensions - 1, -1, -1):
        current_it_strides.insert(0, current_stride)

        current_stride *= dimension_sizes[i]

    
    # convert lists to tensors so they can be passed to the kernel
    strides_left_tensor = torch.tensor(strides_left, dtype=int, device='cuda')
    strides_right_tensor = torch.tensor(strides_right, dtype=int, device='cuda')
    strides_out_tensor = torch.tensor(strides_out, dtype=int, device='cuda')
    current_it_strides_tensor = torch.tensor(current_it_strides, dtype=int, device='cuda')
    K_dim_sizes_tensor = torch.tensor(K_dim_sizes, dtype=int, device='cuda')
    K_strides_left_tensor = torch.tensor(K_strides_left, dtype=int, device='cuda')
    K_strides_right_tensor = torch.tensor(K_strides_right, dtype=int, device='cuda')


    # accumulator data type
    if left.dtype == torch.float64:
        data_type_acc = tl.float64
    else:
        data_type_acc = tl.float32
    

    grid = lambda META: ( size_B * size_M * size_N * triton.cdiv(kernel_m, META['BLOCK_SIZE_M']) * triton.cdiv(kernel_n, META['BLOCK_SIZE_N']), )

    HAS_ADD_TENSOR = add_tensor is not None
    if not HAS_ADD_TENSOR:
        add_tensor = out # pass dummy pointer


    contraction_kernel[grid](
        left, right, out,
        add_tensor,
        size_K * kernel_k, 
        num_K_dimensions, num_K_dimensions_pow2,
        K_dim_sizes_tensor,
        K_strides_left_tensor, K_strides_right_tensor,
        num_dimensions, num_dimensions_pow2,
        current_it_strides_tensor,
        strides_left_tensor, strides_right_tensor, strides_out_tensor,
        kernel_m, kernel_n, kernel_k,
        stride_m_left, stride_k_left, stride_n_right, stride_k_right,
        stride_kernel_m_out, stride_kernel_n_out,
        HAS_ADD_TENSOR=HAS_ADD_TENSOR,
        ACTIVATION_LEFT=activation_left,
        ACTIVATION_RIGHT=activation_right,
        ACTIVATION_OUTPUT=activation_output,
        ACTIVATION_LEFT_CONST=activation_left_const,
        ACTIVATION_RIGHT_CONST=activation_right_const,
        ACTIVATION_OUTPUT_CONST=activation_output_const,
        data_type_acc=data_type_acc
    )







