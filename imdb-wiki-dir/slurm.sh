#!/bin/bash
#SBATCH --job-name=ConR_IMDB
#SBATCH --partition=gpu-h100
#SBATCH --time=999:00:00
# ---- 4 GPUs in total: 4 nodes x 1 GPU (one training process per GPU) ----
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --output=./log/output/%x_%j.log
#SBATCH --error=./log/error/%x_%j.log
#
# Notes
# * Use ONE GPU type for all 4 nodes (here: gpu-h100). Do not mix in gpu-mig: MIG slices
#   are much slower and the job runs at the speed of the slowest GPU.
# * If a node has more than one GPU, you can also use e.g.
#       --nodes=1 --ntasks-per-node=4 --gpus-per-node=4
#   (ntasks-per-node must always equal gpus-per-node).
# * Single GPU still works:  sbatch --nodes=1 slurm.sh
# * --batch_size is the GLOBAL batch size: 64 over 4 GPUs = 16 per GPU,
#   the same setting as the original 4-GPU DataParallel code.

mkdir -p ./log/output ./log/error

# Rendezvous address for torch.distributed: the first node of the job
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export OMP_NUM_THREADS=1

# Uncomment if NCCL picks the wrong network interface / hangs at start-up
# (check the interface name with `ip addr` on a compute node, e.g. ib0 or eth0):
# export NCCL_SOCKET_IFNAME=ib0
# export NCCL_DEBUG=INFO

echo "Nodes: $SLURM_JOB_NODELIST | tasks: $SLURM_NTASKS | master: $MASTER_ADDR:$MASTER_PORT"

# srun starts one process per task; train.py reads SLURM_PROCID / SLURM_NTASKS / SLURM_LOCALID
srun --kill-on-bad-exit=1 python train.py --batch_size 64 --lr 2.5e-4 --epoch 90 --conr -w 1.0 --beta 4.0 -t 0.2 -e 0.01 \
    --workers 8 \
    --data_dir "/isilon/datalake/dma_research/scratch/damalab/Tools/ranksim-imbalanced-regression/imdb-wiki-dir/data"
