#!/bin/bash
# ==============================================================================
# 04_multi_gpu_tensorflow.sh — Como rodar em 2+ GPUs com TensorFlow / Keras
#
# Como rodar:
#   mkdir -p saidas
#   sbatch slurm/04_multi_gpu_tensorflow.sh
# ==============================================================================

#SBATCH --job-name=exemplo_2gpu_tf
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:2                    # Pede 2 GPUs
#SBATCH --time=06:00:00
#SBATCH --output=saidas/%x_%j.out
#SBATCH --error=saidas/%x_%j.err

set -e
mkdir -p saidas

# source .venv/bin/activate

export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL=2           # Evita spam informativo do TensorFlow no .err

# No TensorFlow, 1 único `python` usa todas as GPUs via MirroredStrategy()
python -u tensorflow/03_multi_gpu.py
