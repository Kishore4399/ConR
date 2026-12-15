#!/bin/bash
#SBATCH --job-name=ConR_AgeDB
#SBATCH --partition=gpu-h100,gpu-mig,gpu,defq
#SBATCH --time=999:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --output=./log/output/%x_%A_%a.log
#SBATCH --error=./log/error/%x_%A_%a.log

python train.py --batch_size 64 --lr 2.5e-4 --epoch 90 --conr -w 1.0 --beta 4.0 -t 0.2 -e 0.01 --reweight 'sqrt_inv' \
    --data_dir "/isilon/datalake/dma_research/scratch/damalab/Data/Shihua/82bd6-main"

python train.py --batch_size 64 --lr 2.5e-4 --epoch 90 --conr -w 1.0 --beta 4.0 -t 0.2 -e 0.01 --reweight 'sqrt_inv' \
    --data_dir "/isilon/datalake/dma_research/scratch/damalab/Data/Shihua/82bd6-main"

python train.py --batch_size 64 --lr 2.5e-4 --epoch 90 --conr -w 1.0 --beta 4.0 -t 0.2 -e 0.01 --reweight 'sqrt_inv' \
    --data_dir "/isilon/datalake/dma_research/scratch/damalab/Data/Shihua/82bd6-main"