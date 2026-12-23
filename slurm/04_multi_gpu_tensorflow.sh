#!/bin/bash -l
# ==============================================================================
# 04_multi_gpu_tensorflow.sh — Como rodar em 2+ GPUs com TensorFlow / Keras
#
# Como rodar:
#   mkdir -p logs saidas
#   sbatch slurm/04_multi_gpu_tensorflow.sh
# ==============================================================================

#SBATCH --job-name=exemplo_2gpu_tf
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --gres=gpu:2                    # Pede 2 GPUs
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
mkdir -p logs saidas

source /opt/conda/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-meu_env}"   # troque "meu_env" pelo seu env (ou: CONDA_ENV=nome sbatch ...)
export PYTHONNOUSERSITE=1               # Ignora pacotes velhos em ~/.local, que "vazam" para dentro do env

export PYTHONUNBUFFERED=1
export TF_CPP_MIN_LOG_LEVEL=2           # Evita spam informativo do TensorFlow no .err

# No TensorFlow, 1 único `python` usa todas as GPUs via MirroredStrategy()
python -u tensorflow/03_multi_gpu.py
