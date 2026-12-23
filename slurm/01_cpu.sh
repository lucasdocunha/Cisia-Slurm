#!/bin/bash -l
# ==============================================================================
# 01_cpu.sh — Como rodar um job APENAS NA CPU (sem pedir GPU)
#
# Como rodar:
#   mkdir -p logs saidas
#   sbatch slurm/01_cpu.sh
# ==============================================================================

#SBATCH --job-name=exemplo_cpu          # Nome do job no squeue (%x)
#SBATCH --partition=cpu                 # Partição só de CPU (veja as filas com `sinfo`)
#SBATCH --nodes=1                       # 1 servidor
#SBATCH --ntasks=1                      # 1 processo principal
#SBATCH --cpus-per-task=8               # Quantos núcleos de CPU pedir
#SBATCH --mem=16G                       # Quantidade de memória RAM
#SBATCH --time=01:00:00                 # Tempo máximo (HH:MM:SS)
#SBATCH --output=logs/%x_%j.out       # Log normal (stdout) -> %x=nome, %j=ID
#SBATCH --error=logs/%x_%j.err        # Log de erros (stderr)

set -e                                  # Para o script se algum comando falhar
mkdir -p logs saidas

# Ative o env conda (o "source" é obrigatório em job: sem ele o comando conda não existe)
source /opt/conda/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-meu_env}"   # troque "meu_env" pelo seu env (ou: CONDA_ENV=nome sbatch ...)
export PYTHONNOUSERSITE=1               # Ignora pacotes velhos em ~/.local, que "vazam" para dentro do env

# IMPORTANTE: limita NumPy/OpenMP/scikit-learn ao número exato de CPUs pedidas
CPUS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$CPUS"
export MKL_NUM_THREADS="$CPUS"
export OPENBLAS_NUM_THREADS="$CPUS"
export PYTHONUNBUFFERED=1               # Faz prints aparecerem em tempo real no .out

echo "Rodando em $(hostname) com $CPUS CPUs..."
python -u scikit/01_cpu_multicore.py
