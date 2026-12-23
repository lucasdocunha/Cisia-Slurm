#!/bin/bash -l
# Usado pelo testar_tudo.sh: mata um treino Keras com `kill -9` e confere se a
# 2ª execução continua de onde parou (BackupAndRestore). Só CPU.
#SBATCH --job-name=teste_tf_kill
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

source /opt/conda/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-meu_env}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1

DIR="checkpoints/${SLURM_JOB_NAME:-teste_tf_kill}"
rm -rf "$DIR"; mkdir -p "$DIR"

# Roda até o log mostrar a época pedida em $2 e então mata sem aviso
rodar_e_matar() {
    python -u tensorflow/02_checkpoint_e_resume.py --epochs 100000 --ckpt-dir "$DIR" > "$1" 2>&1 &
    local pid=$!
    for _ in $(seq 240); do
        [ "$(grep -c '^Epoch' "$1")" -ge "$2" ] && break
        kill -0 "$pid" 2>/dev/null || break
        sleep 1
    done
    kill -9 "$pid" 2>/dev/null
    wait "$pid" 2>/dev/null
}

rodar_e_matar "$DIR/exec1.log" 10
rodar_e_matar "$DIR/exec2.log" 1

EPOCA=$(grep -m1 -oP '^Epoch \K[0-9]+' "$DIR/exec2.log")
if [ "${EPOCA:-0}" -gt 1 ]; then
    echo "Retomou da época $EPOCA"
else
    echo "Não retomou (1ª época da 2ª execução: ${EPOCA:-nenhuma})" >&2
    tail -n 20 "$DIR/exec2.log" >&2
    exit 1
fi
