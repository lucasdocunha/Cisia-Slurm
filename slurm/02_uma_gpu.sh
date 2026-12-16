#!/bin/bash
# ==============================================================================
# 02_uma_gpu.sh — Como rodar um job em 1 GPU
#
# Como rodar:
#   mkdir -p saidas
#   sbatch slurm/02_uma_gpu.sh
# ==============================================================================

#SBATCH --job-name=exemplo_1gpu         # Nome do job
#SBATCH --partition=dev                 # Fila (confira com `sinfo`)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6               # CPUs para o DataLoader carregar imagens
#SBATCH --mem=24G                       # Memória RAM
#SBATCH --gres=gpu:1                    # Pede 1 GPU (o SLURM escolhe qual GPU está livre)
#SBATCH --time=04:00:00                 # Tempo máximo
#SBATCH --output=saidas/%x_%j.out       # Saída normal (.out)
#SBATCH --error=saidas/%x_%j.err        # Erros e avisos (.err)

set -e
mkdir -p saidas

# Ative seu ambiente virtual (descomente a linha do seu ambiente)
# source .venv/bin/activate

export PYTHONUNBUFFERED=1               # Logs sem atraso de buffer
export OMP_NUM_THREADS=4

# Mostra qual GPU o SLURM entregou para este job
echo "Nó: $(hostname) | GPU alocada: ${CUDA_VISIBLE_DEVICES:-N/A}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

# Rode seu script (NUNCA mude CUDA_VISIBLE_DEVICES na mão: o SLURM já faz isso!)
python -u pytorch/02_checkpoint_e_resume.py
