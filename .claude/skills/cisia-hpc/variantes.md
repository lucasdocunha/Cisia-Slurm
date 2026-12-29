# Variantes do template

Aplique sobre [template.sh](template.sh), trocando só o que aparece aqui. Os padrões vêm da suíte testada no cluster em 2026-12-23, menos onde está dito.

## CPU

```bash
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
# sem --gres; remova também o teste de CUDA

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
```

## Shared (MPS) (sem teste no cluster)

```bash
#SBATCH --partition=shared
#SBATCH --gres=mps:25
#SBATCH --time=02:00:00
```

## Array

```bash
#SBATCH --array=0-4%2
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

SEEDS=(42 123 2024 7 2025)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
python -u treino.py --seed "$SEED" --ckpt-dir "checkpoints/${SLURM_JOB_NAME}/seed_${SEED}"
```

## Multi-GPU

```bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12

export OMP_NUM_THREADS=4
torchrun --standalone --nproc_per_node=2 treino_ddp.py    # PyTorch: 1 processo por GPU
python -u treino_tf.py                                    # TensorFlow: MirroredStrategy() no código
```

## Sinal: salvar antes do fim do `--time`

Troque o bloco `python ... STATUS=$?` do template por este. O Python precisa de um handler de `SIGUSR1` que marque uma flag, salve o checkpoint no próximo ponto seguro e saia.

```bash
#SBATCH --signal=B:USR1@120     # segundos de aviso: mais que o intervalo entre salvamentos
#SBATCH --requeue               # volta à fila se for preemptado

PID=""
parar() {
    echo "=== aviso de parada: pedindo checkpoint" >&2
    if [ -n "$PID" ]; then kill -USR1 "$PID" 2>/dev/null; wait "$PID"; fi
    echo "=== treino incompleto: reenvie o mesmo .sh para continuar" >&2
    exit 75                     # ≠ 0: um filho afterok não começa com treino pela metade
}
trap parar USR1 TERM

set +e
python -u <entrypoint.py> --ckpt-dir "checkpoints/${SLURM_JOB_NAME}" "$@" &
PID=$!
wait "$PID"                     # o & + wait deixa o bash ouvir o sinal
STATUS=$?
set -e
```

O job aparece como `FAILED` com código 75 quando para assim; é esperado. (Na suíte, `slurm/07` sai com 0; o 75 é escolha desta variante.)

## Cadeia de jobs

Script comum, rodado com `bash` no Shell Access:

```bash
J1=$(sbatch --parsable prepara.sh)
J2=$(sbatch --parsable --dependency=afterok:$J1 --kill-on-invalid-dep=yes treina.sh)
sbatch --dependency=afterok:$J2 --kill-on-invalid-dep=yes avalia.sh
```

`afterany` roda mesmo se o pai falhar (relatório, limpeza). `afterok:<id do array>` espera todos os índices.

## `--wrap` (teste de uma linha)

```bash
sbatch --partition=cpu --time=00:05:00 -o logs/%x_%j.out --wrap ". /opt/conda/etc/profile.d/conda.sh && conda activate <env> && python -u x.py"
```
