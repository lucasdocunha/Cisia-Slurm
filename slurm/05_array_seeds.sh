#!/bin/bash -l
# ==============================================================================
# 05_array_seeds.sh — Como rodar várias seeds de uma vez com Job Array
#
# Como rodar:
#   mkdir -p logs saidas
#   sbatch slurm/05_array_seeds.sh
#
# Como funciona `--array=0-4%2`:
#   - `0-4` cria 5 jobs (SLURM_ARRAY_TASK_ID = 0, 1, 2, 3, 4)
#   - `%2`  roda no máximo 2 ao mesmo tempo (perfeito para 2 GPUs!)
#   - `%A`  = ID geral do array | `%a` = número da tarefa (0..4)
# ==============================================================================

#SBATCH --job-name=treino_5seeds
#SBATCH --partition=gpu
#SBATCH --array=0-4%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out    # 1 arquivo .out separado para cada seed
#SBATCH --error=logs/%x_%A_%a.err     # 1 arquivo .err separado para cada seed

set -e
mkdir -p logs saidas

source /opt/conda/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-meu_env}"   # troque "meu_env" pelo seu env (ou: CONDA_ENV=nome sbatch ...)
export PYTHONNOUSERSITE=1               # Ignora pacotes velhos em ~/.local, que "vazam" para dentro do env
export PYTHONUNBUFFERED=1

# Lista das 5 seeds (o índice vem de SLURM_ARRAY_TASK_ID)
SEEDS=(42 123 2024 7 2025)
SEED="${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}"

echo "Rodando tarefa ${SLURM_ARRAY_TASK_ID:-0} -> SEED = $SEED"

# Cada seed salva em sua própria pasta para não sobrescrever a outra
python -u pytorch/02_checkpoint_e_resume.py --seed "$SEED" --ckpt-dir "checkpoints/${SLURM_JOB_NAME:-treino_5seeds}/seed_${SEED}"
