# run tests for the summa_distributed function in distributed.py
import torch
import torch.distributed as dist
import time
import os
import argparse
import math


rank = int(os.environ.get("RANK", "0"))
home = os.path.expanduser("~")
cache_dir = os.path.join(home, f".triton_rank_{rank}")
os.makedirs(cache_dir, exist_ok=True)
os.environ["TRITON_CACHE_DIR"] = cache_dir

from tree import Tree
from distributed import summa_distributed



def parse_args():
    parser = argparse.ArgumentParser(
        description="Distributed SUMMA test with configurable matrix sizes."
    )
    parser.add_argument(
        "--dim_m",
        type=int,
        default=1024,
        help="Size of dimension m (rows of output).",
    )
    parser.add_argument(
        "--dim_n",
        type=int,
        default=1024,
        help="Size of dimension n (cols of output).",
    )
    parser.add_argument(
        "--dim_k",
        type=int,
        default=1024,
        help="Contraction dimension k.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="nccl",
        choices=["nccl", "gloo"],
        help="Distributed backend to use.",
    )
    parser.add_argument(
        "--contraction_type",
        type=str,
        default="matmul",
        choices=["matmul", "tensor"],
        help="Type of contraction to perform.",
    )
    return parser.parse_args()


def setup_distributed(backend: str = "nccl"):
    world_size = int(os.environ["WORLD_SIZE"])
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    dist.init_process_group(
        backend=backend,
        init_method="env://",
        rank=rank,
        world_size=world_size,
        device_id=device,          # <-- torch.device, not int
    )

    dist.barrier()
    return rank, world_size, local_rank, device


def split_dimension_sizes(m_size, n_size, k_size):
    # splits matrix dimensions into multiple tensor dimensions for tensor contraction test
    # more or less even splits, but powers of two

    # m dimensions: a, m
    # n dimensions: c, n
    # k dimensions: b, k

    dim_sizes = {}

    # split m into two dimensions by taking log2
    m_split = int(math.log2(m_size)) // 2
    dim_sizes['a'] = 2 ** m_split
    dim_sizes['m'] = m_size // dim_sizes['a']

    # split n into two dimensions by taking log2
    n_split = int(math.log2(n_size)) // 2
    dim_sizes['c'] = 2 ** n_split
    dim_sizes['n'] = n_size // dim_sizes['c']

    # split k into two dimensions by taking log2
    k_split = int(math.log2(k_size)) // 2
    dim_sizes['b'] = 2 ** k_split
    dim_sizes['k'] = k_size // dim_sizes['b']

    return dim_sizes


if __name__ == "__main__":
    args = parse_args()

    # Initialize distributed
    rank, world_size, local_rank, device = setup_distributed()

    strings_inputs = []
    string_output = ""
    contraction_sequence = []
    dimension_sizes = {}
    
    if args.contraction_type == "matmul":
        # einsum_string: km,nk->nm
        strings_inputs = ["km", "nk"]
        string_output = "nm"
        contraction_sequence = [[0,1]]
        
        dimension_sizes = {
            "k": args.dim_k,
            "m": args.dim_m,
            "n": args.dim_n,
        }
    
    elif args.contraction_type == "tensor":
        # einsum_string: abkm,cbnk->acnm
        strings_inputs = ["abkm", "cbnk"]
        string_output = "acnm"
        contraction_sequence = [[0,1]]

        dimension_sizes = split_dimension_sizes(args.dim_m, args.dim_n, args.dim_k)
    # create tree
    tree = Tree(strings_inputs, string_output, contraction_sequence, data_type=torch.float32, distributed=True, dimension_sizes=dimension_sizes, num_devices=world_size)

    # now receive shapes of distributed tensors

    shape_left = tree.contractions[0].tensor_left.shape
    shape_right = tree.contractions[0].tensor_right.shape
    
    panels_left = []
    panels_right = []

    # fill panels
    seed = 42
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    for i in range(tree.contractions[0].distribution_strategy.num_panels_per_device_left):
        panel_left = torch.randn(shape_left, device=device, dtype=tree.contractions[0].tensor_left.data_type)
        panels_left.append(panel_left)

    for i in range(tree.contractions[0].distribution_strategy.num_panels_per_device_right):
        panel_right = torch.randn(shape_right, device=device, dtype=tree.contractions[0].tensor_right.data_type)
        panels_right.append(panel_right)

    grid_shape_row = tree.contractions[0].distribution_strategy.grid_shape_m
    grid_shape_col = tree.contractions[0].distribution_strategy.grid_shape_n
    k_it_total = tree.contractions[0].distribution_strategy.split_factor_K
    num_panels_per_device = tree.contractions[0].distribution_strategy.num_panels_per_device
    contraction = tree.contractions[0]


    if rank == 0:
        print(f"k-size: {args.dim_k}, m-size: {args.dim_m}, n-size: {args.dim_n}")
        print(f"Running distributed SUMMA with {world_size} ranks ({grid_shape_row} x {grid_shape_col} grid) for {k_it_total} K-iterations.")
        print(f"Each rank has {num_panels_per_device} panels per input tensor.")
        print(f"Contraction shape: {contraction.tensor_left.shape} x {contraction.tensor_right.shape} -> {contraction.tensor_out.shape}")


    
    dist.barrier()
    # run distributed SUMMA

    # run 10 times and take minimum time
    min_time = float('inf')
    for i in range(10):
        elapsed_time = summa_distributed(panels_left, panels_right, tree, device)
        dist.barrier()

        if elapsed_time < min_time:
            min_time = elapsed_time

    if rank == 0:
        print(f"Distributed SUMMA minimum time over 10 runs: {min_time:.4f} seconds.")

    
    #if rank == 0:
     #   print("Output tensor:")
     #   print(tree.contractions[0].tensor_out.tensor)
    
    

    # destroy process groups
    dist.destroy_process_group()

