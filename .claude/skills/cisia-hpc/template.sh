#!/bin/bash -l
#SBATCH --job-name=<nome-do-job>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=<HH:MM:SS>
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --mail-user=<usuario>@ppgia.pucpr.br
#SBATCH --mail-type=END,FAIL
# Submeter da raiz do projeto: mkdir -p logs saidas && sbatch <este>.sh
# Pelo Job Composer: "cd <projeto>" aqui embaixo e caminho absoluto no --output/--error.

source /opt/conda/etc/profile.d/conda.sh
conda activate <env>
export PYTHONNOUSERSITE=1       # pacotes de ~/.local não vazam para o env
export PYTHONUNBUFFERED=1       # .out atualiza durante o job
set -euo pipefail

mkdir -p saidas checkpoints

# Cache efêmero no disco local do nó, apagado ao sair.
# Checkpoint de retomada NÃO vai aqui: use checkpoints/$SLURM_JOB_NAME.
CACHE_DIR="${TMPDIR:-/scratch/$USER}/job_${SLURM_JOB_ID}"
mkdir -p "$CACHE_DIR"
trap 'rm -rf "$CACHE_DIR"' EXIT
export HF_HOME="$CACHE_DIR/hf" TORCH_HOME="$CACHE_DIR/torch" PIP_CACHE_DIR="$CACHE_DIR/pip"

INICIO=$(date +%s)
echo "=== job ${SLURM_JOB_ID} (${SLURM_JOB_NAME}) | nó $(hostname) | partição ${SLURM_JOB_PARTITION}"
echo "=== GPU: ${CUDA_VISIBLE_DEVICES:-nenhuma} | CPUs: ${SLURM_CPUS_PER_TASK:-1}"
echo "=== env: ${CONDA_DEFAULT_ENV} | commit: $(git rev-parse --short HEAD 2>/dev/null || echo sem-git)"
echo "=== args: $* | início: $(date -Is)"

# Falha já se a GPU não estiver visível, em vez de treinar na CPU (remova em job de CPU).
python -c 'import torch; assert torch.cuda.is_available(), "CUDA indisponível"; print("=== torch", torch.__version__, "|", torch.cuda.get_device_name(0))'

set +e
python -u <entrypoint.py> "$@"
STATUS=$?
set -e

echo "=== fim: $(date -Is) | duração: $(( $(date +%s) - INICIO ))s | código de saída: ${STATUS}"
exit "$STATUS"
