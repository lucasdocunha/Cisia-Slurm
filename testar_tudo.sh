#!/bin/bash
# ==============================================================================
# testar_tudo.sh — Submete TODOS os exemplos do repositório no CISIA e, no fim,
# gera um relatório dizendo o que passou e o que falhou.
#
# Como rodar (no Shell Access, na raiz do repositório, com `bash`, NÃO `sbatch`):
#   bash testar_tudo.sh <nome_do_env_conda>
#   bash testar_tudo.sh meu_env --sem-multi   # pula os testes de 2 GPUs
#
# O env precisa ter: torch (cu128), scikit-learn, joblib, numpy e tensorflow.
# Os testes são curtos e usam a partição shared (mps:14) sempre que dá, para
# não segurar H100 inteira à toa. Só os scripts multi-GPU pedem 2 GPUs na `gpu`.
#
# Resultado: logs/teste_RELATORIO_<id>.out (sai sozinho quando tudo terminar).
# Acompanhe com: squeue -u $USER
# ==============================================================================
set -euo pipefail

ENV_NOME="${1:-}"
SEM_MULTI=0; [ "${2:-}" = "--sem-multi" ] && SEM_MULTI=1
if [ -z "$ENV_NOME" ]; then
    echo "Uso: bash testar_tudo.sh <nome_do_env_conda> [--sem-multi]"; exit 1
fi
cd "$(dirname "$0")"
mkdir -p logs saidas

# ---------- 0) Confere o env antes de gastar fila ----------
source /opt/conda/etc/profile.d/conda.sh
conda activate "$ENV_NOME" || { echo "ERRO: env '$ENV_NOME' não existe (conda env list)"; exit 1; }
export PYTHONNOUSERSITE=1                 # ignora ~/.local (os jobs herdam esta variável)
# Importa de verdade (não só find_spec) e a partir de "/": na raiz do repositório,
# a pasta tensorflow/ seria confundida com o pacote.
echo "Conferindo o env (importar tudo pode levar ~1 min no NFS)..."
(cd / && TF_CPP_MIN_LOG_LEVEL=3 python - 2>/tmp/env_$$ <<'PY') || { tail -n 5 /tmp/env_$$; rm -f /tmp/env_$$; echo "ERRO: env com problema (veja acima)"; exit 1; }
import importlib, sys
ruins = []
for m in ("numpy", "joblib", "sklearn", "torch", "tensorflow"):
    try:
        importlib.import_module(m)
    except Exception as e:
        ruins.append(f"  {m}: {type(e).__name__}: {e}")
if ruins:
    print("Não importam:", *ruins, sep="\n"); sys.exit(1)
import torch
print(f"env ok | torch {torch.__version__} | build CUDA {torch.version.cuda}")
PY
rm -f /tmp/env_$$
conda deactivate

export CONDA_ENV="$ENV_NOME"              # os scripts slurm/*.sh leem essa variável
rm -rf checkpoints/teste_*                # testes de retomada começam do zero
IDS=()                                    # "nome:id" de cada job, para o relatório
SB() { sbatch --parsable "$@"; }

# Cabeçalho comum dos testes extras: ativa o env. É "." e não "source" porque o
# --wrap roda em /bin/sh (dash), onde `source` não existe.
PRE=". /opt/conda/etc/profile.d/conda.sh && conda activate $ENV_NOME && export PYTHONUNBUFFERED=1 &&"
SHARED=(--partition=shared --gres=mps:14 --cpus-per-task=4 --mem=16G --time=00:30:00)
# Se o seu usuário ainda não tem acesso ao MPS ("usuario sem no atribuido"),
# os testes de GPU curtos caem na partição gpu com 1 GPU inteira.
if ! sbatch --parsable "${SHARED[@]}" --hold -J teste_sonda_mps -o /dev/null --wrap "true" > /tmp/sonda_$$ 2>/dev/null; then
    echo "AVISO: sem acesso à partição shared (MPS). Usando --partition=gpu --gres=gpu:1 nos testes curtos."
    echo "   Para liberar o MPS, fale com o suporte: suporte@ppgia.pucpr.br"
    SHARED=(--partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:30:00)
else
    scancel "$(cat /tmp/sonda_$$)"
fi
rm -f /tmp/sonda_$$

# ---------- 1) Os scripts do repositório, do jeito que estão ----------
IDS+=("slurm/01_cpu:$(SB slurm/01_cpu.sh)")
IDS+=("slurm/02_uma_gpu:$(SB --job-name=teste_02 --export=ALL slurm/02_uma_gpu.sh)")
IDS+=("slurm/05_array:$(SB --job-name=teste_05 --array=0-1 slurm/05_array_seeds.sh)")   # só 2 seeds no teste
if [ "$SEM_MULTI" = 0 ]; then
    IDS+=("slurm/03_multi_gpu_pytorch:$(SB --time=00:30:00 slurm/03_multi_gpu_pytorch.sh)")
    IDS+=("slurm/04_multi_gpu_tensorflow:$(SB --time=00:30:00 slurm/04_multi_gpu_tensorflow.sh)")
fi

# 07: treino "infinito" + --time de 3 min => o aviso (2 min antes do fim) tem que chegar
IDS+=("slurm/07_pausa_e_requeue:$(EPOCHS=9999999 SB --job-name=teste_07 --time=00:03:00 --no-requeue slurm/07_pausa_e_requeue.sh)")

# 06: dependências (o próprio script submete 3 jobs encadeados)
if [ "$SEM_MULTI" = 0 ]; then
    SAIDA06=$(bash slurm/06_encadear_jobs.sh)
    echo "$SAIDA06"
    for id in $(echo "$SAIDA06" | grep -o 'ID: [0-9]*' | awk '{print $2}'); do IDS+=("slurm/06_cadeia:$id"); done
fi

# ---------- 2) Os .py que não têm .sh próprio ----------
IDS+=("pytorch/01_basico_gpu:$(SB "${SHARED[@]}" -J teste_pt01 -o logs/%x_%j.out -e logs/%x_%j.err --wrap "$PRE python -u pytorch/01_basico_gpu.py")")
IDS+=("tensorflow/01_basico_gpu:$(SB "${SHARED[@]}" -J teste_tf01 -o logs/%x_%j.out -e logs/%x_%j.err --wrap "$PRE python -u tensorflow/01_basico_gpu.py")")
IDS+=("logs/exemplo_logs_out_err:$(SB --partition=cpu --cpus-per-task=1 --mem=2G --time=00:05:00 -J teste_logs -o logs/%x_%j.out -e logs/%x_%j.err --wrap "$PRE python -u logs/exemplo_logs_out_err.py")")

# Retomada: roda 2x em cadeia; a 2ª execução deve encontrar o checkpoint da 1ª.
# --kill-on-invalid-dep=yes: se a 1ª falhar, a 2ª é cancelada (senão o relatório nunca sairia)
P1=$(SB "${SHARED[@]}" -J teste_pt_resume -o logs/%x_%j.out -e logs/%x_%j.err --wrap "$PRE python -u pytorch/02_checkpoint_e_resume.py --epochs 3 --ckpt-dir checkpoints/teste_pt")
P2=$(SB "${SHARED[@]}" -J teste_pt_resume2 -o logs/%x_%j.out -e logs/%x_%j.err --dependency=afterok:$P1 --kill-on-invalid-dep=yes --wrap "$PRE python -u pytorch/02_checkpoint_e_resume.py --epochs 5 --ckpt-dir checkpoints/teste_pt")
IDS+=("pytorch/02_resume_1a:$P1" "pytorch/02_resume_2a:$P2")

S1=$(SB --partition=cpu --cpus-per-task=4 --mem=8G --time=00:30:00 -J teste_sk_resume -o logs/%x_%j.out -e logs/%x_%j.err --wrap "$PRE python -u scikit/02_checkpoint_e_resume.py --ckpt-dir checkpoints/teste_sk")
S2=$(SB --partition=cpu --cpus-per-task=4 --mem=8G --time=00:30:00 -J teste_sk_resume2 -o logs/%x_%j.out -e logs/%x_%j.err --dependency=afterok:$S1 --kill-on-invalid-dep=yes --wrap "$PRE python -u scikit/02_checkpoint_e_resume.py --ckpt-dir checkpoints/teste_sk")
IDS+=("scikit/02_resume_1a:$S1" "scikit/02_resume_2a:$S2")

T1=$(SB "${SHARED[@]}" -J teste_tf_resume -o logs/%x_%j.out -e logs/%x_%j.err --wrap "$PRE python -u tensorflow/02_checkpoint_e_resume.py --ckpt-dir checkpoints/teste_tf")
IDS+=("tensorflow/02_checkpoint:$T1")
# Mata o treino com kill -9 e confere se a 2ª execução continua (só CPU, não gasta H100)
T2=$(SB -J teste_tf_kill slurm/teste_retomada_tf.sh)
IDS+=("tensorflow/02_retomada:$T2")

# ---------- 3) Relatório: roda quando TODOS acabarem (com sucesso ou não) ----------
TODOS=$(printf '%s\n' "${IDS[@]}" | cut -d: -f2 | paste -sd:)
LISTA=$(printf '%s ' "${IDS[@]}")
RID=$(SB --partition=cpu --cpus-per-task=1 --mem=1G --time=00:10:00 -J teste_RELATORIO \
    -o logs/%x_%j.out -e logs/%x_%j.err --dependency=afterany:$TODOS --kill-on-invalid-dep=no \
    --wrap "bash $(pwd)/slurm/relatorio_testes.sh $LISTA")

echo
echo "${#IDS[@]} testes submetidos. Relatório: logs/teste_RELATORIO_${RID}.out"
echo "   Acompanhe: squeue -u \$USER"
