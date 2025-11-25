#!/bin/bash
#SBATCH -p gpu
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH -t 04:00:00
#SBATCH -J scaling_test
#SBATCH -o scaling_test_%j.out
#SBATCH -e scaling_test_%j.err

# TODO:
##### Set env here #####

# TODO:
##### cd to source code directory #####

MASTER_ADDR=$(scontrol show hostnames "$SLURM_NODELIST" | head -n1)
MASTER_PORT=$((10000 + RANDOM % 50000))

export OMP_NUM_THREADS=4   # or 2 if your nodes are small

echo "Nodes:"
scontrol show hostnames "$SLURM_NODELIST"

echo "====== RUNNING MATRIX MULTIPLICATION STRONG SCALING TESTS ======"
echo "================================================================"

### Run on 1 node, 1 GPU ###
echo "=== RUNNING 1 GPU ==="
srun -N1 -n1 --gres=gpu:1 \
    torchrun --nnodes=1 --nproc_per_node=1 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 32768 --dim_n 32768 --dim_k 32768

### Run on 1 node, 2 GPUs ###
echo "=== RUNNING 2 GPUs ==="
srun -N1 -n1 --gres=gpu:2 \
    torchrun --nnodes=1 --nproc_per_node=2 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 32768 --dim_n 32768 --dim_k 32768

### Run on 1 node, 4 GPUs ###
echo "=== RUNNING 4 GPUs ==="
srun -N1 -n1 --gres=gpu:4 \
    torchrun --nnodes=1 --nproc_per_node=4 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 32768 --dim_n 32768 --dim_k 32768


### Run on 2 nodes, 8 GPUs ###
echo "=== RUNNING 8 GPUs ==="
srun -N2 -n2 --ntasks-per-node=1 --gres=gpu:4 \
    torchrun --nnodes=2 --nproc_per_node=4 \
    --node_rank=$SLURM_PROCID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    test_distributed.py --dim_m 32768 --dim_n 32768 --dim_k 32768



echo "====== RUNNING MATRIX MULTIPLICATION WEAK SCALING TESTS M dimension ======"
echo "=============================================================="

### Run on 1 node, 1 GPU ###
echo "=== RUNNING 1 GPU ==="
srun -N1 -n1 --gres=gpu:1 \
    torchrun --nnodes=1 --nproc_per_node=1 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 16384 --dim_k 16384

### Run on 1 node, 2 GPUs ###
echo "=== RUNNING 2 GPUs ==="
srun -N1 -n1 --gres=gpu:2 \
    torchrun --nnodes=1 --nproc_per_node=2 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 32768 --dim_n 16384 --dim_k 16384

### Run on 1 node, 4 GPUs ###
echo "=== RUNNING 4 GPUs ==="
srun -N1 -n1 --gres=gpu:4 \
    torchrun --nnodes=1 --nproc_per_node=4 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 65536 --dim_n 16384 --dim_k 16384

### Run on 2 nodes, 8 GPUs ###
echo "=== RUNNING 8 GPUs ==="
srun -N2 -n2 --ntasks-per-node=1 --gres=gpu:4 \
    torchrun --nnodes=2 --nproc_per_node=4 \
    --node_rank=$SLURM_PROCID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    test_distributed.py --dim_m 131072 --dim_n 16384 --dim_k 16384



echo "====== RUNNING MATRIX MULTIPLICATION WEAK SCALING TESTS N dimension ======"
echo "=============================================================="

# skip 1 GPU case, already done above

### Run on 1 node, 2 GPUs ###
echo "=== RUNNING 2 GPUs ==="
srun -N1 -n1 --gres=gpu:2 \
    torchrun --nnodes=1 --nproc_per_node=2 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 32768 --dim_k 16384

### Run on 1 node, 4 GPUs ###
echo "=== RUNNING 4 GPUs ==="
srun -N1 -n1 --gres=gpu:4 \
    torchrun --nnodes=1 --nproc_per_node=4 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 65536 --dim_k 16384

### Run on 2 nodes, 8 GPUs ###
echo "=== RUNNING 8 GPUs ==="
srun -N2 -n2 --ntasks-per-node=1 --gres=gpu:4 \
    torchrun --nnodes=2 --nproc_per_node=4 \
    --node_rank=$SLURM_PROCID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 131072 --dim_k 16384



echo "====== RUNNING MATRIX MULTIPLICATION WEAK SCALING TESTS K dimension ======"
echo "=============================================================="

# skip 1 GPU case, already done above

### Run on 1 node, 2 GPUs ###
echo "=== RUNNING 2 GPUs ==="
srun -N1 -n1 --gres=gpu:2 \
    torchrun --nnodes=1 --nproc_per_node=2 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 16384 --dim_k 32768

### Run on 1 node, 4 GPUs ###
echo "=== RUNNING 4 GPUs ==="
srun -N1 -n1 --gres=gpu:4 \
    torchrun --nnodes=1 --nproc_per_node=4 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 16384 --dim_k 65536

### Run on 2 nodes, 8 GPUs ###
echo "=== RUNNING 8 GPUs ==="
srun -N2 -n2 --ntasks-per-node=1 --gres=gpu:4 \
    torchrun --nnodes=2 --nproc_per_node=4 \
    --node_rank=$SLURM_PROCID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 16384 --dim_k 131072


############################# same tests but with --contraction_type tensor ###############################

echo "====== RUNNING TENSOR STRONG SCALING TESTS ======"
echo "================================================================"

### Run on 1 node, 1 GPU ###
echo "=== RUNNING 1 GPU ==="
srun -N1 -n1 --gres=gpu:1 \
    torchrun --nnodes=1 --nproc_per_node=1 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 32768 --dim_n 32768 --dim_k 32768 --contraction_type tensor

### Run on 1 node, 2 GPUs ###
echo "=== RUNNING 2 GPUs ==="
srun -N1 -n1 --gres=gpu:2 \
    torchrun --nnodes=1 --nproc_per_node=2 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 32768 --dim_n 32768 --dim_k 32768 --contraction_type tensor


### Run on 1 node, 4 GPUs ###
echo "=== RUNNING 4 GPUs ==="
srun -N1 -n1 --gres=gpu:4 \
    torchrun --nnodes=1 --nproc_per_node=4 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 32768 --dim_n 32768 --dim_k 32768 --contraction_type tensor

### Run on 2 nodes, 8 GPUs ###
echo "=== RUNNING 8 GPUs ==="
srun -N2 -n2 --ntasks-per-node=1 --gres=gpu:4 \
    torchrun --nnodes=2 --nproc_per_node=4 \
    --node_rank=$SLURM_PROCID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    test_distributed.py --dim_m 32768 --dim_n 32768 --dim_k 32768 --contraction_type tensor


echo "====== RUNNING TENSOR WEAK SCALING TESTS M dimension ======"
echo "=============================================================="

### Run on 1 node, 1 GPU ###
echo "=== RUNNING 1 GPU ==="
srun -N1 -n1 --gres=gpu:1 \
    torchrun --nnodes=1 --nproc_per_node=1 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 16384 --dim_k 16384 --contraction_type tensor

### Run on 1 node, 2 GPUs ###
echo "=== RUNNING 2 GPUs ==="
srun -N1 -n1 --gres=gpu:2 \
    torchrun --nnodes=1 --nproc_per_node=2 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 32768 --dim_n 16384 --dim_k 16384 --contraction_type tensor

### Run on 1 node, 4 GPUs ###
echo "=== RUNNING 4 GPUs ==="
srun -N1 -n1 --gres=gpu:4 \
    torchrun --nnodes=1 --nproc_per_node=4 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 65536 --dim_n 16384 --dim_k 16384 --contraction_type tensor

### Run on 2 nodes, 8 GPUs ###
echo "=== RUNNING 8 GPUs ==="
srun -N2 -n2 --ntasks-per-node=1 --gres=gpu:4 \
    torchrun --nnodes=2 --nproc_per_node=4 \
    --node_rank=$SLURM_PROCID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    test_distributed.py --dim_m 131072 --dim_n 16384 --dim_k 16384 --contraction_type tensor



echo "====== RUNNING TENSOR WEAK SCALING TESTS N dimension ======"
echo "=============================================================="

# skip 1 GPU case, already done above

### Run on 1 node, 2 GPUs ###
echo "=== RUNNING 2 GPUs ==="
srun -N1 -n1 --gres=gpu:2 \
    torchrun --nnodes=1 --nproc_per_node=2 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 32768 --dim_k 16384 --contraction_type tensor

### Run on 1 node, 4 GPUs ###
echo "=== RUNNING 4 GPUs ==="
srun -N1 -n1 --gres=gpu:4 \
    torchrun --nnodes=1 --nproc_per_node=4 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 65536 --dim_k 16384 --contraction_type tensor

### Run on 2 nodes, 8 GPUs ###
echo "=== RUNNING 8 GPUs ==="
srun -N2 -n2 --ntasks-per-node=1 --gres=gpu:4 \
    torchrun --nnodes=2 --nproc_per_node=4 \
    --node_rank=$SLURM_PROCID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 131072 --dim_k 16384 --contraction_type tensor


echo "====== RUNNING TENSOR WEAK SCALING TESTS K dimension ======"
echo "=============================================================="

# skip 1 GPU case, already done above

### Run on 1 node, 2 GPUs ###
echo "=== RUNNING 2 GPUs ==="
srun -N1 -n1 --gres=gpu:2 \
    torchrun --nnodes=1 --nproc_per_node=2 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 16384 --dim_k 32768 --contraction_type tensor

### Run on 1 node, 4 GPUs ###
echo "=== RUNNING 4 GPUs ==="
srun -N1 -n1 --gres=gpu:4 \
    torchrun --nnodes=1 --nproc_per_node=4 \
    --master_addr=localhost --master_port=$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 16384 --dim_k 65536 --contraction_type tensor

### Run on 2 nodes, 8 GPUs ###
echo "=== RUNNING 8 GPUs ==="
srun -N2 -n2 --ntasks-per-node=1 --gres=gpu:4 \
    torchrun --nnodes=2 --nproc_per_node=4 \
    --node_rank=$SLURM_PROCID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    test_distributed.py --dim_m 16384 --dim_n 16384 --dim_k 131072 --contraction_type tensor



