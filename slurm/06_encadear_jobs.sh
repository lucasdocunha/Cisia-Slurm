#!/bin/bash 
# ==============================================================================
# 06_encadear_jobs.sh — Como rodar um job SOMENTE depois que outro terminar
#
# Como rodar (no terminal normal, usando `bash`, NÃO `sbatch`):
#   bash slurm/06_encadear_jobs.sh
#
# Tipos de dependência mais usados:
#   afterok:ID   -> só roda se o job ID terminar SEM erro (exit 0)
#   afterany:ID  -> roda quando o job ID terminar (mesmo se der erro)
#
# No CISIA, se o pai falhar, o filho `afterok` fica preso na fila para sempre
# (DependencyNeverSatisfied). `--kill-on-invalid-dep=yes` faz o SLURM cancelá-lo.
# ==============================================================================

set -e
mkdir -p logs saidas

# 1) Submete o primeiro job e guarda o ID retornado (`--parsable`)
JOB1=$(sbatch --parsable slurm/01_cpu.sh)
echo "Job 1 (CPU) enviado -> ID: $JOB1"

# 2) Job 2 só começa se o Job 1 terminar com sucesso (afterok)
JOB2=$(sbatch --parsable --dependency="afterok:${JOB1}" --kill-on-invalid-dep=yes slurm/02_uma_gpu.sh)
echo "Job 2 (1 GPU) enviado -> ID: $JOB2 (aguarda sucesso de $JOB1)"

# 3) Job 3 começa depois que o Job 2 acabar, com sucesso ou não (afterany)
JOB3=$(sbatch --parsable --dependency="afterany:${JOB2}" slurm/03_multi_gpu_pytorch.sh)
echo "Job 3 (2 GPUs) enviado -> ID: $JOB3 (aguarda fim de $JOB2)"

echo "Acompanhe com: squeue -u \$USER"
