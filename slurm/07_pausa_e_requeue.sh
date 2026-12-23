#!/bin/bash -l
# ==============================================================================
# 07_pausa_e_requeue.sh — Como NÃO perder o treino se o SLURM pausar/cortar o job
#
# Como rodar:
#   mkdir -p logs saidas
#   sbatch slurm/07_pausa_e_requeue.sh
#   # As 20 épocas do exemplo acabam em segundos. Para VER o sinal chegando:
#   EPOCHS=9999999 sbatch --time=00:03:00 slurm/07_pausa_e_requeue.sh
#
# O segredo está em 3 linhas:
#   1. `#SBATCH --signal=B:USR1@120` -> avisa 120s antes do --time acabar
#   2. `#SBATCH --requeue`           -> permite recolocar na fila se for pausado
#   3. `trap` + `wait`               -> repassa o sinal ao Python para salvar checkpoint!
# ==============================================================================

#SBATCH --job-name=exemplo_resume
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --signal=B:USR1@120             # Envia SIGUSR1 ao bash 2 min antes do fim
#SBATCH --requeue                       # Re-enfileira automaticamente se preemptado
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -e
mkdir -p logs saidas

source /opt/conda/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-meu_env}"   # troque "meu_env" pelo seu env (ou: CONDA_ENV=nome sbatch ...)
export PYTHONNOUSERSITE=1               # Ignora pacotes velhos em ~/.local, que "vazam" para dentro do env
export PYTHONUNBUFFERED=1

# Quando o SLURM enviar SIGUSR1 (ou SIGTERM), avisamos o Python e esperamos ele salvar
PID=""
ao_receber_sinal() {
    echo "[SLURM] Aviso de parada recebido! Pedindo ao Python para salvar checkpoint..." >&2
    if [ -n "$PID" ]; then
        kill -USR1 "$PID" 2>/dev/null || true
        wait "$PID" || true
    fi
    exit 0
}
trap ao_receber_sinal USR1 TERM

# O `&` + `wait` é OBRIGATÓRIO para o bash conseguir ouvir o sinal enquanto o Python roda!
python -u pytorch/02_checkpoint_e_resume.py --epochs "${EPOCHS:-20}" \
    --ckpt-dir "checkpoints/${SLURM_JOB_NAME:-exemplo_resume}" &
PID=$!
wait "$PID"
