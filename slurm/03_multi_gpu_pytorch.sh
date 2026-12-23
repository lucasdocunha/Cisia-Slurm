#!/bin/bash -l
# ==============================================================================
# 03_multi_gpu_pytorch.sh — Como rodar em 2+ GPUs com PyTorch (torchrun / DDP)
#
# Como rodar:
#   mkdir -p logs saidas
#   sbatch slurm/03_multi_gpu_pytorch.sh
# ==============================================================================

#SBATCH --job-name=exemplo_2gpu_pt
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12              # ~6 CPUs por GPU (2 GPUs = 12 CPUs)
#SBATCH --mem=48G
#SBATCH --gres=gpu:2                    # Pede 2 GPUs no mesmo servidor
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
mkdir -p logs saidas

source /opt/conda/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-meu_env}"   # troque "meu_env" pelo seu env (ou: CONDA_ENV=nome sbatch ...)
export PYTHONNOUSERSITE=1               # Ignora pacotes velhos em ~/.local, que "vazam" para dentro do env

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
