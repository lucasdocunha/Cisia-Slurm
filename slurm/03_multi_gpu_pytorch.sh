#!/bin/bash
# ==============================================================================
# 03_multi_gpu_pytorch.sh — Como rodar em 2+ GPUs com PyTorch (torchrun / DDP)
#
# Como rodar:
#   mkdir -p saidas
#   sbatch slurm/03_multi_gpu_pytorch.sh
# ==============================================================================

#SBATCH --job-name=exemplo_2gpu_pt
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12              # ~6 CPUs por GPU (2 GPUs = 12 CPUs)
#SBATCH --mem=48G
#SBATCH --gres=gpu:2                    # Pede 2 GPUs no mesmo servidor
#SBATCH --time=06:00:00
#SBATCH --output=saidas/%x_%j.out
#SBATCH --error=saidas/%x_%j.err

set -e
mkdir -p saidas

# source .venv/bin/activate

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4

# Porta única baseada no Job ID (evita conflito se outro job DDP rodar no mesmo nó)
PORTA=$(( 29500 + (${SLURM_JOB_ID:-0} % 1000) ))

# `torchrun` inicia 1 processo por GPU (muito mais rápido que nn.DataParallel!)
torchrun \
    --standalone \
    --nproc_per_node=2 \
    --master_port="$PORTA" \
    pytorch/03_multi_gpu_ddp.py
