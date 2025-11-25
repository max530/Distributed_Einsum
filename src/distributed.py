import torch
import torch.distributed as dist
import time
import os

from tree import Tree


def create_process_grid_groups(pr, pc, row, col):
    """
    Create row and column process-groups for a pr x pc grid.

    Returns (row_group, col_group) for the *current* rank.
    """

    row_group = None
    col_group = None

    # Everyone calls new_group for all rows/cols in same order but only keeps the ones it belongs to
    for r in range(pr):
        ranks = [r * pc + j for j in range(pc)]
        g = dist.new_group(ranks=ranks)
        if r == row:
            row_group = g

    for c in range(pc):
        ranks = [i * pc + c for i in range(pr)]
        g = dist.new_group(ranks=ranks)
        if c == col:
            col_group = g

    return row_group, col_group


def summa_distributed(tensor_left_panels, tensor_right_panels, tree, device):

    # Initialize distributed with NCCL
    #dist.init_process_group(backend=backend)
    world_size = dist.get_world_size()
    rank = dist.get_rank()


    contraction = tree.contractions[0]  # single contraction only

    # get distribution strategy from contraction
    distribution_strategy = contraction.distribution_strategy
    grid_shape_row = distribution_strategy.grid_shape_m
    grid_shape_col = distribution_strategy.grid_shape_n

    rank_row = rank // grid_shape_col
    rank_col = rank % grid_shape_col

    # assume input tensors are scattered according to distribution strategy
    # local tensors are already on each rank: tensor_left_panels, tensor_right_panels


    # create process groups for rows and columns, later used for the broadcasts
    row_group, col_group = create_process_grid_groups(grid_shape_row, grid_shape_col, rank_row, rank_col)

    # create panel buffers
    scratch_left = torch.empty(contraction.tensor_left.shape, device=device, dtype=contraction.tensor_left.data_type)
    scratch_right = torch.empty(contraction.tensor_right.shape, device=device, dtype=contraction.tensor_right.data_type)
    panel_left_buffer = scratch_left
    panel_right_buffer = scratch_right

    output_buffer = torch.zeros(contraction.tensor_out.shape, device=device, dtype=contraction.tensor_out.data_type)

    # inject output buffer
    contraction.tensor_out.tensor = output_buffer


    # run SUMMA with triton backend
    k_it_total = distribution_strategy.split_factor_K
    
    panel_left_index = 0
    panel_right_index = 0


    dist.barrier()
    torch.cuda.synchronize(device)
    start_time = time.time()

    for k_it in range(k_it_total):
        # determine if panel is owned by this rank
        panel_left_owned = ((k_it % grid_shape_col) == rank_col)
        panel_right_owned = ((k_it % grid_shape_row) == rank_row)

        # increase panel counters
        if panel_left_owned:
            panel_left_buffer = tensor_left_panels[panel_left_index]
            panel_left_index += 1
        else:
            panel_left_buffer = scratch_left

        if panel_right_owned:
            panel_right_buffer = tensor_right_panels[panel_right_index]
            panel_right_index += 1
        else:
            panel_right_buffer = scratch_right


        # broadcast left panel along row after determining root rank
        row_root_rank = rank_row * grid_shape_col + (k_it % grid_shape_col)
        dist.broadcast(panel_left_buffer, src=row_root_rank, group=row_group)

        # broadcast right panel along column after determining root rank
        col_root_rank = (k_it % grid_shape_row) * grid_shape_col + rank_col
        dist.broadcast(panel_right_buffer, src=col_root_rank, group=col_group)

        # inject buffers
        contraction.tensor_left.tensor = panel_left_buffer
        contraction.tensor_right.tensor = panel_right_buffer


        # first panel without addition, else the autotuner of triton may cause issues
        if k_it == 0:
            contraction.contract()  
        else:
            contraction.contract(add_tensor=contraction.tensor_out.tensor) 

    contraction.tensor_out.tensor = output_buffer


    torch.cuda.synchronize(device)
    dist.barrier()
    end_time = time.time()
    elapsed_time = end_time - start_time
    return elapsed_time

    # destroy process groups
    #dist.destroy_process_group()





