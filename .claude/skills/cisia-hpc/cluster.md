# Fatos do cluster CISIA (CLUSTER.IA)

Levantados em 2026-09-25 e no dashboard em 2026-12-16; itens marcados **[23/12]** foram verificados rodando jobs em 2026-12-23. Partições e limites: [particoes.md](particoes.md).

## Nós e acesso

- 2 nós, `babbagevm` e `boolevm`: 4× H100 80GB (SXM5), driver 580, x86_64, Ubuntu 24.04.
- Acesso pelo Open OnDemand (rede da PUCPR ou VPN): Clusters → HPC CLUSTER.IA Shell Access.
- **O Shell Access cai no `boolevm`, que também roda jobs.** No shell, só preparação (conda/pip, `apptainer pull`, git, `sbatch`, ler logs). Cálculo, mesmo teste rápido, vai por `sbatch`/`srun`.

## Software

- Conda 26 em `/opt/conda`. Em job, `conda` só existe depois de `source /opt/conda/etc/profile.d/conda.sh`.
- PyTorch: wheels `cu128` (`--index-url https://download.pytorch.org/whl/cu128`).
- Pacotes de `~/.local/lib/python3.X` vazam para envs com a mesma versão do Python → `PYTHONNOUSERSITE=1` **[23/12]**.
- Env com torch + tensorflow passa de 8,5 GB e demora a instalar no NFS; o primeiro import leva ~1 min **[23/12]**.
- `module` só existe em shell de login (`#!/bin/bash -l`) **e só no `boolevm`** → `--nodelist=boolevm` **[23/12]**. Único módulo de aplicação: `ollama/0.20.7`.
- Containers: Apptainer 1.5 (`apptainer exec --nv x.sif ...`). NGC: `sudo ngc-pull nvcr.io/nvaie/<img>` grava em `/datasets/containers_ngc/`. Sem docker, e sem sudo fora o `ngc-pull`.
- Internet: Shell Access e jobs têm saída **[23/12]**.

## SLURM

- O `sbatch` não cria a pasta do `--output`: sem `logs/`, o job falha sem deixar log. `mkdir` dentro do `.sh` chega tarde.
- `sbatch --wrap` roda em `/bin/sh` (dash): use `. arquivo`, porque `source` não existe **[23/12]**.
- Filho `afterok` de pai que falhou fica preso para sempre em `DependencyNeverSatisfied` → `--kill-on-invalid-dep=yes` **[23/12]**.
- `seff` não está instalado: `sacct -j <id> --format=JobID,Elapsed,TotalCPU,AllocCPUS,MaxRSS,ReqMem`. A memória é amostrada a cada 30s; em job mais curto o `MaxRSS` não vale **[23/12]**.
- Pelo Job Composer o script roda na pasta do próprio job (`~/ondemand/data/sys/myjobs/...`): caminhos absolutos, ou `cd` para o projeto, inclusive no `--output`.
- **Sem teste**: requeue por preempção, Job Composer, containers.

## Armazenamento

| Caminho | Tipo | Uso |
|---|---|---|
| `$HOME` = `/users/home/$USER` | NFS | código, envs conda (`~/.conda/envs`), checkpoints, saídas |
| `/projects/models/$USER` | NFS | modelos finais |
| `/datasets` | NFS compartilhado | datasets; `ai_models/` (pesos do cluster, só leitura); `containers_ngc/` |
| `/scratch`, `/tmp` | disco local do nó, dividido com todos | cache efêmero do job |
| `/home/$USER` | disco local de **um** nó | não usar: o outro nó não enxerga |

- Escrita binária pesada no NFS já deu `EIO` no `close()` (blob de modelo do Ollama). Checkpoints pequenos de PyTorch, scikit-learn e Keras gravaram bem **[23/12]**.
- Máximo de 500–1.000 arquivos por pasta (regra do cluster).

## Suporte

suporte@ppgia.pucpr.br: acesso ao MPS, módulo novo, falha de nó.
