# Checagem: execução (tempo, checkpoint, divisão de jobs, multi-GPU)

Exemplos completos no repositório: `slurm/03`–`07`, `pytorch/02_checkpoint_e_resume.py`, `scikit/02_...`, `tensorflow/02_...`.

## Tempo e checkpoint

- A partição `gpu` não tem limite de tempo, mas job longo sem checkpoint perde tudo em falha/manutenção/`scancel`. Job > ~6h → deve salvar checkpoint e retomar sozinho ao reiniciar.
- Checkpoint atômico: grava em `arquivo.tmp` e `os.replace(tmp, final)`. Keras: `BackupAndRestore` não é atômico → exigir `double_checkpoint=True`. Checkpoints intermediários no disco local do job ou em `saidas/` com poucos arquivos (ver [modelos.md](modelos.md)).
- Para salvar antes do fim do `--time`: `#SBATCH --signal=B:USR1@120` + `trap` no bash repassando o sinal ao Python + `--requeue` (exemplo `slurm/07_pausa_e_requeue.sh`).

## Dividir trabalho

- Vários experimentos independentes (seeds, folds, grid, partes do dataset) num loop dentro de um único job → sugerir `--array=0-N%K`, com `%K` limitando paralelos (2 nós × 4 GPUs = 8 GPUs no cluster todo: `%K` pequeno).
- Logs de array: `logs/%x_%A_%a.out`; cada índice grava em saída própria (`saidas/..._${SLURM_ARRAY_TASK_ID}`), nunca no mesmo arquivo.
- Etapas em sequência (preparar → treinar → avaliar) → jobs separados com `--dependency=afterok:$ID` (`sbatch --parsable`). Lembrar: filho de pai que falhou fica preso em `DependencyNeverSatisfied` (o cluster não cancela sozinho) — submeter com `--kill-on-invalid-dep=yes`; ver o log do pai antes de reenviar.
- Download/preparo feito por todos os índices do array → mover para um job anterior (dependência) ou para o Shell Access.

## Multi-GPU

- `gpu:2`/`gpu:4` exige paralelismo real (ver [recursos.md](recursos.md)). PyTorch: `torchrun --standalone --nproc_per_node=$N` com `N` = GPUs pedidas; TF: `MirroredStrategy`; HF: `accelerate`/`device_map="auto"`.
- Em DDP só o rank 0 imprime, salva checkpoint e grava em `saidas/`.
- `--cpus-per-task` ≈ 6–8 por GPU.

## Bloqueia (❌)

- `torchrun --nproc_per_node` diferente do número de GPUs pedidas.
- Todos os ranks gravando no mesmo arquivo.
- Índices do array sobrescrevendo a mesma saída.

## Aviso (⚠️)

- Job longo sem checkpoint/retomada.
- Checkpoint gravado com `torch.save(path)` direto (sem `.tmp` → `os.replace`).
- Loop de experimentos independentes que caberia num array.
- Array sem `%K` (pode ocupar todas as GPUs do cluster).
