#!/bin/bash -l
# ==============================================================================
# 02_uma_gpu.sh — Como rodar um job em 1 GPU
#
# Como rodar:
#   mkdir -p logs saidas
#   sbatch slurm/02_uma_gpu.sh
# ==============================================================================

#SBATCH --job-name=exemplo_1gpu         # Nome do job
#SBATCH --partition=gpu                 # Fila (confira com `sinfo`)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6               # CPUs para o DataLoader carregar imagens
#SBATCH --mem=24G                       # Memória RAM
#SBATCH --gres=gpu:1                    # Pede 1 GPU (o SLURM escolhe qual GPU está livre)
#SBATCH --time=04:00:00                 # Tempo máximo
#SBATCH --output=logs/%x_%j.out       # Saída normal (.out)
#SBATCH --error=logs/%x_%j.err        # Erros e avisos (.err)

set -e
mkdir -p logs saidas

# Ative o env conda (o "source" é obrigatório em job: sem ele o comando conda não existe)
source /opt/conda/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-meu_env}"   # troque "meu_env" pelo seu env (ou: CONDA_ENV=nome sbatch ...)
export PYTHONNOUSERSITE=1               # Ignora pacotes velhos em ~/.local, que "vazam" para dentro do env

export PYTHONUNBUFFERED=1               # Logs sem atraso de buffer
export OMP_NUM_THREADS=4

# Mostra qual GPU o SLURM entregou para este job
echo "Nó: $(hostname) | GPU alocada: ${CUDA_VISIBLE_DEVICES:-N/A}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

# Rode seu script (NUNCA mude CUDA_VISIBLE_DEVICES na mão: o SLURM já faz isso!)
# Pasta de checkpoint por nome de job: dois jobs diferentes nunca gravam no mesmo last.pt
python -u pytorch/02_checkpoint_e_resume.py --ckpt-dir "checkpoints/${SLURM_JOB_NAME:-exemplo_1gpu}"
