# Guia Simples de SLURM (CISIA & Clusters GPU)

> **Oi! Seja bem-vindo(a)!**
>
> Este é um pequeno guia de como codificar e usar o **SLURM** nos servidores da **PUCPR**. Ele segue o padrão do **CISIA** (cluster do PPGIA), mas também serve para outros ambientes e servidores que usam SLURM (como o **SICRET-2**). Só confira os nomes das filas e os limites de cada lugar com `sinfo` antes de enviar seus jobs.
>
> Não precisa ler tudo de uma vez: copie o exemplo mais parecido com o seu caso, ajuste e mande para a fila. Bons experimentos!

Exemplos **curtos, independentes e comentados** (um arquivo para cada coisa) mostrando como rodar jobs no **SLURM** usando **CPU**, **1 GPU**, **Multi-GPU**, **logs separados (`.out` e `.err`)** e **checkpoints com retomada automática** em **PyTorch**, **scikit-learn** e **TensorFlow**.

---

## Comandos básicos do SLURM

```bash
sinfo                          # Ver filas (partições), CPUs e GPUs livres
sbatch slurm/02_uma_gpu.sh     # Enviar um job para a fila
squeue -u $USER                # Ver seus jobs rodando (R) ou aguardando (PD)
scancel 12345                  # Cancelar o job 12345
scancel -u $USER               # Cancelar TODOS os seus jobs
scontrol show job 12345        # Ver detalhes completos de um job
tail -f logs/meu_job_123.out   # Acompanhar log normal em tempo real
cat logs/meu_job_123.err       # Ver se houve algum aviso ou erro
```

> **Dica de ouro:** sempre crie a pasta de logs antes do `sbatch` (`mkdir -p logs saidas`): o `sbatch` não cria a pasta do `--output`, senão o SLURM falha ao tentar abrir o arquivo `.out`/`.err`.

---

## Testar tudo de uma vez no CISIA

No Shell Access, na raiz do repositório:
```bash
bash testar_tudo.sh meu_env              # submete todos os exemplos
bash testar_tudo.sh meu_env --sem-multi  # mesmo, sem os testes de 2 GPUs
```
O script confere se o env tem `torch`, `scikit-learn`, `joblib`, `numpy` e `tensorflow`, e submete cada exemplo. Sempre que possível usa a `shared` (`mps:14`) e a `cpu`; sem acesso ao MPS, cai para 1 GPU da `gpu`. Ele também testa a retomada por checkpoint (roda 2× em cadeia e, no Keras, mata o treino com `kill -9`), o array, as dependências e o sinal antes do timeout. No fim, um job de relatório grava `logs/teste_RELATORIO_<id>.out` com `[ok]`/`[falhou]` por teste.

---

## Mapa dos arquivos (1 arquivo = 1 conceito)

### 1. Scripts SLURM (`slurm/`)
| Arquivo | Para que serve | Como rodar |
| :--- | :--- | :--- |
| `slurm/01_cpu.sh` | Rodar só em CPU (sem segurar GPU) | `sbatch slurm/01_cpu.sh` |
| `slurm/02_uma_gpu.sh` | Rodar em 1 GPU | `sbatch slurm/02_uma_gpu.sh` |
| `slurm/03_multi_gpu_pytorch.sh` | Rodar em 2+ GPUs com PyTorch (`torchrun`) | `sbatch slurm/03_multi_gpu_pytorch.sh` |
| `slurm/04_multi_gpu_tensorflow.sh` | Rodar em 2+ GPUs com TensorFlow | `sbatch slurm/04_multi_gpu_tensorflow.sh` |
| `slurm/05_array_seeds.sh` | Rodar 5 seeds de uma vez (`--array`) | `sbatch slurm/05_array_seeds.sh` |
| `slurm/06_encadear_jobs.sh` | Rodar um job só depois que outro acabar | `bash slurm/06_encadear_jobs.sh` |
| `slurm/07_pausa_e_requeue.sh` | Receber aviso antes do timeout e salvar checkpoint | `sbatch slurm/07_pausa_e_requeue.sh` |

### 2. Logs separados `.out` e `.err` (`logs/`)
| Arquivo | O que ensina | Como testar |
| :--- | :--- | :--- |
| `logs/exemplo_logs_out_err.py` | Mandar `INFO` para `.out` e `WARNING/ERROR` para `.err` | `python -u logs/exemplo_logs_out_err.py 1> teste.out 2> teste.err` |

> **Por que isso importa?** Por padrão, o `logging` do Python manda **tudo** para `.err`. Separando `INFO → stdout (.out)` e `WARNING/ERROR → stderr (.err)`, se o `.err` estiver vazio você sabe na hora que o job rodou sem erros!

### 3. Exemplos PyTorch (`pytorch/`)
| Arquivo | O que ensina | Como testar |
| :--- | :--- | :--- |
| `pytorch/01_basico_gpu.py` | Treino mínimo em 1 GPU (ou CPU) | `python -u pytorch/01_basico_gpu.py` |
| `pytorch/02_checkpoint_e_resume.py` | Salvar checkpoint sem corromper (`.tmp` → rename) e retomar se o job parar | `python -u pytorch/02_checkpoint_e_resume.py` *(rode 2× para ver retomando!)* |
| `pytorch/03_multi_gpu_ddp.py` | Multi-GPU com `DistributedDataParallel` (`torchrun`) | `torchrun --standalone --nproc_per_node=2 pytorch/03_multi_gpu_ddp.py` |

### 4. Exemplos scikit-learn (`scikit/`)
| Arquivo | O que ensina | Como testar |
| :--- | :--- | :--- |
| `scikit/01_cpu_multicore.py` | Usar exatamente `$SLURM_CPUS_PER_TASK` (nunca `n_jobs=-1`!) | `python -u scikit/01_cpu_multicore.py` |
| `scikit/02_checkpoint_e_resume.py` | Salvar progresso com `joblib` e retomar de onde parou | `python -u scikit/02_checkpoint_e_resume.py` |

### 5. Exemplos TensorFlow / Keras (`tensorflow/`)

> **Aviso:** recomendo **não usar TensorFlow** em projetos novos. Ele está em desuso de modo geral e o Google parou de dar suporte oficial. Prefira **PyTorch**. Os exemplos abaixo ficam só para quem já tem código legado em TF.

| Arquivo | O que ensina | Como testar |
| :--- | :--- | :--- |
| `tensorflow/01_basico_gpu.py` | Treino mínimo em 1 GPU com `set_memory_growth` | `python -u tensorflow/01_basico_gpu.py` |
| `tensorflow/02_checkpoint_e_resume.py` | `BackupAndRestore` (retoma sozinho após pausa; `double_checkpoint=True` protege de backup corrompido) + `ModelCheckpoint` | `python -u tensorflow/02_checkpoint_e_resume.py` |
| `tensorflow/03_multi_gpu.py` | Multi-GPU automático com `MirroredStrategy` | `python -u tensorflow/03_multi_gpu.py` |

---

## Partições do CISIA: `gpu`, `shared` e `cpu`

O CISIA (**CLUSTER.IA**) tem **8× NVIDIA H100 SXM5 80GB**, licenciadas com NVIDIA AI Enterprise, distribuídas em **2 nós** (`babbagevm` e `boolevm`, 4 GPUs cada). Cada job pode pedir até 124 CPUs por job e até 884G de RAM por job. **As 3 partições usam os mesmos 2 nós**: o que muda são as regras de cada fila.

```
$ sinfo -o "%P %a %l %D %c %m %G"
PARTITION AVAIL TIMELIMIT NODES CPUS MEMORY  GRES
gpu*      up    infinite  2     124  905000+ gpu:h100:4,mps:h100:100
shared    up    4:00:00   2     124  905000+ gpu:h100:4,mps:h100:100
cpu       up    infinite  2     124  905000+ gpu:h100:4,mps:h100:100
```

| | `gpu` (padrão, `*`) | `shared` | `cpu` |
| :--- | :--- | :--- | :--- |
| **Para quê** | Treinos e jobs de verdade com GPU inteira | Testes, inferência leve, notebooks: um **pedaço** da GPU | Só CPU: pré-processamento, scikit-learn, pandas, ETL |
| **GPU** | `--gres=gpu:1`, `gpu:2` ou `gpu:4` (ou `gpu:h100:N`) | `--gres=mps:25` (porcentagem dos SMs: 14, 25, 50…; somando 100 no nó) | **Não peça** `--gres` |
| **Tempo máximo** | Sem limite | **4h** | Sem limite |
| **Limites** | `--mem` ≤ 884G, `--cpus-per-task` ≤ 124 | **2 jobs rodando por usuário** | **No máximo 32 CPUs somadas por nó** (todos os jobs da partição `cpu`) |
| **Cuidado** | 2 ou 4 GPUs só com multi-GPU de verdade | **A VRAM não é dividida**: se um job estourar a memória, cai. Não misture `gpu:` e `mps:` | Sem `--gres`/`--gpus*` (nem `--gres=gpu:0`) e **sem `--exclusive`**. Programa com CUDA vai na `gpu` ou na `shared` |

Exemplo na `cpu`:
```bash
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
# (sem --gres)
```

Exemplo na `shared`:
```bash
#SBATCH --partition=shared
#SBATCH --gres=mps:25          # 25% da GPU (NÃO use gpu:h100:1 aqui)
#SBATCH --time=02:00:00        # no máximo 04:00:00
```

**Quanto pedir na `shared`** (`mps` é a % dos núcleos/SMs da GPU, total 100, dividido entre todos):

| `--gres=` | Fração | Uso recomendado |
| :--- | :--- | :--- |
| `mps:14` | ~1/7 | Inferência leve, notebooks, validação de código, testes rápidos |
| `mps:25` | ~1/4 | Fine-tuning de modelos pequenos, uso moderado de CUDA |
| `mps:50` | 1/2 | Treino de modelos médios, uso intensivo mas não exclusivo |

Antes de usar a `shared`, saiba que:
- **O acesso ao MPS é liberado por usuário.** Se o `sbatch` responder `MPS: usuario sem no atribuido`, peça a liberação em suporte@ppgia.pucpr.br.
- **A VRAM não é dividida.** O `mps` controla só os SMs, e todos os jobs disputam os 80GB. Se faltar, o job cai com OOM. Teste com batches pequenos.
- Outros usuários estão **na mesma GPU**: um bug que ocupa 100% dos SMs ou toda a VRAM atrapalha os colegas.
- No máximo **2 jobs rodando** por usuário (os demais ficam em `QOSMaxJobsPerUserLimit`) e **4h** por job.

Para ver quanto da `shared` está livre agora:
```bash
squeue -p shared -o "%.8i %.10u %.8T %.6D %b"   # jobs na shared e quanto MPS cada um usa
scontrol show node boolevm | grep -i mps        # MPS total/alocado do nó
```

**Hora de migrar para a `gpu`:** quando precisar de GPU exclusiva, dos 80GB inteiros de VRAM, de várias GPUs (`gpu:h100:2`+) ou de mais de 4h.

### Uso consciente (regra do cluster)
O cluster é compartilhado, e **dimensionar os recursos é responsabilidade de quem submete**. Pedir `gpu:4` para um código que não foi feito para multi-GPU não deixa nada mais rápido: só deixa H100 ociosas e trava a fila dos colegas.
1. **Comece pequeno:** sem GPU → `cpu`. Com GPU → recurso modesto, testando na `shared`.
2. **Escale com provas:** várias GPUs ou dezenas de CPUs só se o framework distribui a carga (PyTorch DDP, RAPIDS Dask…).
3. **Monitore:** confira nos logs, no `sacct` e no `nvidia-smi` que o que você pediu está sendo usado.

> Se você não passar `--partition`, o job cai na `gpu` (a padrão). Os nomes válidos são `gpu`, `shared` e `cpu`; `-p gpu:1` é inválido.
>
> Para ver os detalhes atuais de uma fila (limites, QOS, quem pode usar): `scontrol show partition <nome>`.
>
> **Não há nó de login separado.** O Shell Access do dashboard cai no `boolevm`, que também roda jobs. No shell, faça **só preparação** (conda/pip, git, `apptainer pull`, `sbatch`, `squeue`, ler logs). Qualquer cálculo, até teste rápido, vai por `sbatch`/`srun`.

---

## Anatomia de um `sbatch` (com as opções importantes)

```bash
#!/bin/bash -l
# O "-l" no shebang abre shell de login. Sem ele, o comando `module` não existe (e só o boolevm tem módulos).

# ---------- Identificação e logs ----------
#SBATCH --job-name=meu_treino          # aparece no squeue e vira o %x
#SBATCH --output=logs/%x_%j.out        # %x=nome %j=ID (array: %A=ID do array, %a=índice)
#SBATCH --error=logs/%x_%j.err         # a pasta logs/ TEM que existir antes
#SBATCH --mail-user=<seu_email>@ppgia.pucpr.br
#SBATCH --mail-type=END,FAIL           # BEGIN, END, FAIL, ALL, TIME_LIMIT_80...

# ---------- Recursos ----------
#SBATCH --partition=gpu                # gpu | shared | cpu
#SBATCH --gres=gpu:1                   # shared: --gres=mps:25
#SBATCH --cpus-per-task=8              # ~6–8 por GPU
#SBATCH --mem=64G                      # RAM do job (não é VRAM)
#SBATCH --time=48:00:00                # D-HH:MM:SS

# ---------- Opcionais úteis ----------
##SBATCH --array=0-9%2                 # 10 tarefas, no máx. 2 ao mesmo tempo
##SBATCH --dependency=afterok:12345    # só começa depois do job 12345 dar certo
##SBATCH --begin=now+1hour             # adia o início
##SBATCH --signal=B:USR1@120           # avisa o bash 2 min antes do fim do --time
##SBATCH --requeue                     # pode voltar para a fila
##SBATCH --nodelist=babbagevm          # forçar um nó (evite: só se precisar)
##SBATCH --exclusive                   # nó inteiro (só com motivo forte; proibido na partição cpu)
# Dica: "##SBATCH" fica desativado (comentado); tire um "#" para ligar.

source /opt/conda/etc/profile.d/conda.sh
conda activate meu_env
set -euo pipefail
export PYTHONUNBUFFERED=1

CACHE_DIR="${TMPDIR:-/scratch/$USER}/job_${SLURM_JOB_ID}"
mkdir -p "$CACHE_DIR" saidas
export HF_HOME="$CACHE_DIR/hf" TORCH_HOME="$CACHE_DIR/torch"
trap 'rm -rf "$CACHE_DIR"' EXIT

echo "job $SLURM_JOB_ID | nó $(hostname) | GPU: ${CUDA_VISIBLE_DEVICES:-nenhuma} | início $(date -Is)"
python -u treino.py "$@"
```
Submeter da raiz do projeto: `mkdir -p logs saidas && sbatch meu_job.sh`. Argumentos depois do script chegam em `"$@"`: `sbatch meu_job.sh --lr 1e-3`. Qualquer `#SBATCH` também pode ir na linha de comando, e ela vence o arquivo: `sbatch --time=02:00:00 meu_job.sh`.

**Template completo** (cabeçalho e rodapé de log, cache, código de saída): `.claude/skills/cisia-hpc/template.sh`.

---

## Guia por tema

Cada tema abaixo traz o trecho mínimo de `#SBATCH` e aponta para o exemplo completo do repositório.

### 1. CPU (sem GPU)
Para pré-processamento, scikit-learn, pandas etc. Use a partição `cpu` e não peça GPU.
```bash
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8       # núcleos
#SBATCH --mem=16G               # RAM
```
No código, use `int(os.environ["SLURM_CPUS_PER_TASK"])` em `n_jobs`, `num_workers`, `torch.set_num_threads` etc.
Exemplo: `slurm/01_cpu.sh` + `scikit/01_cpu_multicore.py`

### 2. Uma GPU
```bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6       # ~4–8 CPUs por GPU para o DataLoader
#SBATCH --mem=24G
```
O SLURM define o `CUDA_VISIBLE_DEVICES` sozinho; no código basta usar `cuda:0`.
Exemplo: `slurm/02_uma_gpu.sh` + `pytorch/01_basico_gpu.py` / `tensorflow/01_basico_gpu.py`

### 3. Multi-GPU (mesmo servidor)
```bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
srun torchrun --standalone --nproc_per_node=2 pytorch/03_multi_gpu_ddp.py   # PyTorch
python -u tensorflow/03_multi_gpu.py                                        # TF (MirroredStrategy)
```
Só vale a pena se 1 GPU já está no limite. Antes, teste com 1 GPU. Só o `rank 0` salva e imprime.
Exemplo: `slurm/03_multi_gpu_pytorch.sh`, `slurm/04_multi_gpu_tensorflow.sh`

### 4. Dividir o trabalho em vários jobs
Em vez de um job gigante de 3 dias, quebre em pedaços menores: eles entram na fila mais rápido e, se um falhar, você perde só aquele pedaço.
- **Vários experimentos independentes** (seeds, hiperparâmetros, folds, partes do dataset) → **job array** (item 5).
- **Etapas em sequência** (pré-processar → treinar → avaliar) → **dependência** (item 6).
- **Um treino longo** → rode em blocos de algumas horas com **checkpoint** e retome no próximo job (item 7).

Exemplo de dividir um dataset em 4 partes com array:
```python
import os
parte = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
total = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
meus_arquivos = arquivos[parte::total]   # cada job processa 1/4 dos arquivos
```

### 5. Job array
Um único `sbatch` cria N jobs iguais, mudando só o índice `$SLURM_ARRAY_TASK_ID`.
```bash
#SBATCH --array=0-4%2                    # índices 0..4, no máximo 2 ao mesmo tempo
#SBATCH --output=logs/%x_%A_%a.out       # %A = ID do array, %a = índice
SEEDS=(42 7 123 2024 99)
python -u treino.py --seed ${SEEDS[$SLURM_ARRAY_TASK_ID]}
```
Use o `%N` para não ocupar todas as GPUs do grupo. Cancelar só um item: `scancel 12345_3`.
Exemplo: `slurm/05_array_seeds.sh`

### 6. Dependência entre jobs
```bash
JOB1=$(sbatch --parsable prepara.sh)
JOB2=$(sbatch --parsable --dependency=afterok:$JOB1 treina.sh)   # só se o JOB1 deu certo
sbatch --dependency=afterany:$JOB2 avalia.sh                    # quando o JOB2 terminar, com erro ou não
```
Outras: `afternotok` (só se falhou, ex.: job de limpeza/aviso), `after` (assim que o outro **começar**), `singleton` (um job com o mesmo nome por vez). Com arrays: `afterok:$ARRAY_ID` espera todos os índices.
Se o pai falhar, os filhos com `afterok` ficam **presos na fila** em `DependencyNeverSatisfied`: o CISIA não os cancela sozinho. Use `scancel <id>`, ou já envie o filho com `--kill-on-invalid-dep=yes` para o SLURM cancelá-lo. Veja o log da etapa que falhou antes de reenviar. Na coluna `REASON`, `Dependency` é o esperado (está aguardando o pai).

**Pelo Job Composer:** New Job → From Template → **"Pipeline com Dependências"**. Edite `SCRIPTS_DIR`, `LOGS_DIR`, `EMAIL` e os recursos de cada etapa, e dê Submit: as 3 etapas entram encadeadas.

Exemplo: `slurm/06_encadear_jobs.sh`

### 7. Tempo de execução (`--time`)
```bash
#SBATCH --time=04:00:00          # HH:MM:SS  (ou D-HH:MM:SS, ex.: 1-12:00:00)
```
- Ao estourar o tempo, o job é **morto** (`TIMEOUT`). Peça um pouco mais do que o esperado, mas não exagere: jobs curtos começam antes.
- No CISIA a partição `gpu` **não tem limite** e a `shared` tem **4h**. Em outros clusters, veja `sinfo` (coluna `TIMELIMIT`).
- Para ser avisado antes do fim e salvar checkpoint: `#SBATCH --signal=B:USR1@120` + `trap` no script. O aviso precisa ser maior que o intervalo entre salvamentos. O `--requeue` só recoloca na fila em preempção ou falha de nó: depois de um `TIMEOUT`, reenvie o job.
- Para **começar mais tarde**: `#SBATCH --begin=22:00` ou `--begin=now+2hours`.
Exemplo: `slurm/07_pausa_e_requeue.sh` + `*/02_checkpoint_e_resume.py`

### 8. Ler/baixar da internet
No CISIA o Shell Access instala via `pip`/`conda` normalmente, e os jobs também têm saída (testado em 2026-12-23). Mesmo assim:
- **Antes de baixar, veja se o cluster já tem:** pesos compartilhados em `/datasets/ai_models/` e containers NGC em `/datasets/containers_ngc/`.
- **Dataset fica em `/datasets`**, não é baixado a cada execução.
- **O cache do download vai para o disco local do nó**, nunca para o `$HOME`. O padrão `~/.cache/huggingface` fica no NFS, e escrita binária pesada no NFS dá `EIO`:
```bash
CACHE_DIR="${TMPDIR:-/scratch/$USER}/job_${SLURM_JOB_ID}"
mkdir -p "$CACHE_DIR"
export HF_HOME="$CACHE_DIR/hf" TORCH_HOME="$CACHE_DIR/torch" PIP_CACHE_DIR="$CACHE_DIR/pip"
trap 'rm -rf "$CACHE_DIR"' EXIT          # o /scratch é dividido com todo mundo: limpe ao sair
```
- Em array, baixe **uma vez** num job anterior (dependência), não em cada índice.

### 9. Conda env
O conda fica em `/opt/conda`. Crie o env **uma vez**, pelo Shell Access:
```bash
source /opt/conda/etc/profile.d/conda.sh
conda create -n meu_env python=3.11 -y
conda activate meu_env
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # build CUDA das H100
pip install scikit-learn tensorflow pandas
```
No `sbatch`:
```bash
#!/bin/bash -l
...
source /opt/conda/etc/profile.d/conda.sh     # sem isso, "conda: command not found"
conda activate meu_env                       # ative pelo NOME
```
- O env tem que ficar em `$HOME/.conda/envs` (`/users/home/$USER`), que os dois nós enxergam. **Não use `/home/$USER`**: é disco local de um nó só.
- **Pacotes em `~/.local` vazam para dentro do env** (sobras de `pip install --user` com a mesma versão do Python) e causam erros estranhos de import. Ponha `export PYTHONNOUSERSITE=1` depois do `conda activate`, como fazem os scripts de `slurm/`.
- Não rode `pip install`/`conda install` dentro do job. O ambiente é preparado antes.
- Não tem `sudo` nem `docker`. Para containers use o **Apptainer** (`apptainer pull x.sif docker://...` e `apptainer exec --nv x.sif python ...`).
- Para conferir pacotes: `conda list -n meu_env | grep -iE 'torch|transformers'`. Para reproduzir o env: `conda env export > environment.yml`.

### 10. Afins: variáveis úteis dentro do job
| Variável | O que é |
| :--- | :--- |
| `SLURM_JOB_ID` | ID do job (bom para nomear pastas de resultado) |
| `SLURM_JOB_NAME` / `SLURM_JOB_PARTITION` | Nome e partição do job |
| `SLURM_CPUS_PER_TASK` | Núcleos que você pediu |
| `SLURM_ARRAY_TASK_ID` / `SLURM_ARRAY_JOB_ID` | Índice e ID do array |
| `CUDA_VISIBLE_DEVICES` | GPUs entregues ao job, com índice local (0, 1...). Não altere! |
| `SLURM_SUBMIT_DIR` | Pasta de onde você deu `sbatch` |
| `TMPDIR` | Disco local do nó (cache efêmero) |

---

## 5 regras de ouro no SLURM (resumo rápido)

1. **Sempre use `python -u`** (unbuffered) para os prints aparecerem na hora no `.out`.
2. **Nunca fixe `CUDA_VISIBLE_DEVICES`** no script: o SLURM já isola a GPU do seu job automaticamente.
3. **Nunca use `n_jobs=-1`** no scikit-learn: leia `SLURM_CPUS_PER_TASK` para não derrubar o nó.
4. **Salve checkpoints de forma atômica:** grave primeiro em `arquivo.tmp` e depois faça `os.replace("arquivo.tmp", "arquivo.pt")` — assim o checkpoint nunca corrompe se o job for cortado no meio.
5. **Em Multi-GPU (DDP), só o `rank 0` salva arquivos e imprime logs**, para não haver dois processos escrevendo no mesmo arquivo ao mesmo tempo.

---

## Acessando o cluster do CISIA

Painel web (**Open OnDemand**): **https://clusteria.ppgia.pucpr.br/pun/sys/dashboard** (rede da PUCPR ou VPN).

| Menu do painel | Para que serve |
| :--- | :--- |
| **Clusters → HPC CLUSTER.IA Shell Access** | Terminal no `boolevm`, só para preparação |
| **Files** | Navegar, enviar e baixar arquivos em **Home Directory** (pessoal), **Projects** (projetos compartilhados), **Datasets** e **Storage - SeuUsuario** (armazenamento dedicado). Pastas com milhares de arquivos **congelam** essa aba: abra-as só pelo terminal |
| **Jobs → Active Jobs** | Ver e cancelar seus jobs |
| **Jobs → Job Composer** | Criar jobs a partir de modelos, incluindo o "Pipeline com Dependências" |

> Leia a página de boas-vindas do dashboard: avisos de manutenção e regras novas aparecem lá.
>
> **Suporte:** suporte@ppgia.pucpr.br (para dúvidas ou para pedir um software/módulo que não dá para instalar via conda).

**Módulos de sistema:** `module avail` lista os softwares otimizados pela TI, `module load nome/versao` carrega um (no script, só com `#!/bin/bash -l`) e `module purge` descarrega tudo. **Atenção:** em 2026-12-23 só o `boolevm` tinha o Lmod: no `babbagevm`, `module` dá `command not found` mesmo com o `-l`. Se o job precisa de módulo, use `#SBATCH --nodelist=boolevm`.

**Containers:** `apptainer pull x.sif docker://imagem` no terminal e `apptainer exec --nv x.sif python script.py` no job. Para containers NVIDIA NGC, sem chave de API: `sudo ngc-pull nvcr.io/nvaie/pytorch:24.03-py3`, que grava em `/datasets/containers_ngc/`.

> O exemplo oficial do dashboard grava `--output=%x_%j.out` na raiz. Este guia recomenda `logs/%x_%j.out` para não acumular centenas de arquivos no projeto.

---

## Job Composer × `sbatch` no terminal: qual usar?

Os dois fazem a mesma coisa no fim: mandam um script para a fila do SLURM. A diferença está em **como você organiza** os jobs.

| | **Job Composer** (dashboard → Jobs → Job Composer) | **`sbatch` no terminal** |
| :--- | :--- | :--- |
| Onde fica o script | Cada job ganha **uma pasta própria** (em `~/ondemand/data/sys/myjobs/...`), com o script e os logs daquele job | Onde você salvou: geralmente `slurm/` dentro do repositório |
| Histórico | Lista visual de todos os jobs, com status, pasta e script usados em cada um | Você precisa organizar na mão (nomes, pastas, `sacct`) |
| Criar variações | "New Job → From Template / From Selected Job": copia um job anterior e você só edita o que muda | Copiar o `.sh` e renomear, ou passar argumentos |
| Templates prontos | Sim, inclusive o "Pipeline com Dependências" | Não, só os exemplos deste repositório |
| Melhor para | **Muitos jobs diferentes**, experimentos variados, quem está começando | Fluxos repetitivos e automatizados (arrays, scripts que submetem outros jobs, `06_encadear_jobs.sh`) |

### Quando preferir o Job Composer
**Use sempre o Job Composer** se você vai rodar **muitos jobs diferentes no mesmo repositório** e ainda **não tem uma organização fácil** (pastas, nomes de job, `logs/` e `saidas/` bem separados). Cada job fica isolado na sua pasta, com o script **exato** que rodou e o log ao lado. Assim você não se perde nem confunde qual `.sh` gerou qual resultado, mesmo depois de editar o script dez vezes.

Como usar:
1. **Jobs → Job Composer → New Job → From Default Template** (ou a partir de um job anterior).
2. Em **Open Editor**, cole/ajuste o script. Pode partir da "Anatomia de um `sbatch`" acima, e o `cd` para o seu repositório vai no começo: `cd $HOME/meu_projeto`.
3. Em **Job Options**, dê um **nome que diga o que o job testa** (ex.: `resnet50_lr1e-3_seed42`).
4. **Submit**. O status e a pasta do job aparecem na lista. Para uma variação, selecione o job e use **New Job → From Selected Job**.

> Como o script roda a partir da pasta do Job Composer, use **caminhos absolutos** (ou faça `cd` para o projeto) para o código, `logs/` e `saidas/`.

### Quando o `sbatch` no terminal é melhor
- Quando os jobs já estão **organizados no repositório** (`slurm/` versionado no git, nomes de job claros, saídas separadas por `SLURM_JOB_ID`).
- Para **automação**: job arrays, cadeias de dependência criadas por script e submissões em lote.
- Quando você quer o `.sh` **versionado no git** junto com o código.

> Regra prática: **organização fraca ou muitos experimentos diferentes → Job Composer. Fluxo estável, versionado e automatizado → `sbatch`.**

---

## Onde guardar cada coisa (armazenamento)

| O quê | Onde | Tipo |
| :--- | :--- | :--- |
| Código e envs conda | `$HOME` = `/users/home/$USER` | NFS (os dois nós enxergam) |
| Datasets (entrada) | `/datasets/<nome_descritivo>/` (no job: **só leitura**) | NFS compartilhado |
| Pesos já disponíveis | `/datasets/ai_models/`, `/datasets/containers_ngc/` | Só leitura |
| Modelos finais | `/projects/models/$USER/<projeto>/<nome>_<data>_<jobid>/` + `MODELO.md` | NFS |
| Saídas do job (CSVs, predições) | `<projeto>/saidas/` | NFS |
| Logs | `<projeto>/logs/%x_%j.out/.err` | NFS |
| Checkpoints para retomar | `<projeto>/checkpoints/<nome-do-job>/` | NFS |
| Cache (HF, torch, pip) | `${TMPDIR:-/scratch/$USER}/job_$SLURM_JOB_ID`, apagado no fim | Disco local do nó |
| `/home/$USER` | **Não use.** É disco local de um nó só | — |

- No máximo **500–1.000 arquivos por pasta**. Organize em `lote_001/`, `lote_002/`...
- Um dataset novo em `/datasets` leva um `README.md` (origem, licença, dono, data, formato).
- Muitos arquivos pequenos? Empacote (parquet, tar/webdataset) ou copie para o `$TMPDIR` no início do job.

---

## Boas práticas: datasets, modelos e salvamentos

### Datasets
- Ficam **sempre** em `/datasets/<nome_descritivo>/`, que é compartilhado com todo o cluster. Use nomes que digam o que é: `chest_xray_2024`, não `dados` ou `teste`.
- Layout padrão:
  ```
  /datasets/<nome>/
  ├── README.md     # origem, licença, dono ($USER), data, formato, nº de itens
  ├── lote_001/     # ≤ 1.000 arquivos por pasta
  └── lote_002/
  ```
- **O job só lê de `/datasets`.** Criar ou atualizar um dataset é um passo separado e consciente. O que for intermediário ou derivado vai para `saidas/`, e só o dataset **final** entra em `/datasets`.
- Não leia dados de caminhos de outra máquina (`C:\`, `/mnt/c`, a sua workstation) nem baixe da internet a cada execução.
- Milhares de arquivos pequenos lidos um a um pesam no NFS: empacote em parquet ou tar/webdataset, ou copie para o `$TMPDIR` no começo do job.

### Modelos
- **Carregar, nesta ordem:**
  1. O que o cluster já tem: `/datasets/ai_models/` (ex.: `/datasets/ai_models/ollama`) e `/datasets/containers_ngc/*.sif`.
  2. Seus modelos já treinados: `/projects/models/$USER/...`.
  3. Só se não existir: baixar para o **cache local do job** (`$TMPDIR`/`/scratch`), nunca para o `$HOME`.
- **Salvar o modelo final** com versão no nome e uma ficha:
  ```
  /projects/models/$USER/<projeto>/<nome>_<AAAA-MM-DD>_<jobid>/
  ├── MODELO.md     # modelo base, dataset (caminho), commit, job id, hiperparâmetros, métricas
  └── model.safetensors / adapter / save_pretrained(...)
  ```
- Não salve o modelo final em `/home/$USER`, em `/tmp` ou `/scratch` (são apagados no fim do job) nem dentro de `/datasets`.
- Escolha as GPUs pelo tamanho do modelo: o que cabe em uma H100 (80GB) roda com `gpu:1`.

### Salvamentos e checkpoints
- **Checkpoint atômico:** grave em `ckpt.tmp` e depois `os.replace("ckpt.tmp", "ckpt.pt")`. Se o job cair no meio, o arquivo anterior continua inteiro.
- **Checkpoint para retomar fica em `checkpoints/<nome-do-job>/`, no projeto.** Não use o cache do job (`job_$SLURM_JOB_ID`): ele é apagado no fim, e o reenvio tem outro ID e pode cair em outro nó. Salve a cada N épocas e mantenha poucos: gravar a cada step no NFS deixa o job lento, e arquivos muito grandes podem dar `EIO`.
- **Retome sozinho:** no início do script, se existir checkpoint, carregue e continue (veja `*/02_checkpoint_e_resume.py`).
- **Saídas** (CSV, predições, figuras) vão em `saidas/`, com nome que inclua o job (`saidas/preds_${SLURM_JOB_ID}.csv`). Em array, use um arquivo por índice.
- **Caminhos por argumento ou variável de ambiente**, não fixos no código. Assim o mesmo script roda no CISIA, no SICRET-2 e no seu PC.
- Em multi-GPU, **só o rank 0** salva.
- **Log no stdout**, não em arquivo próprio: o SLURM grava em `logs/`. O `.out` deve ter cabeçalho (job, nó, GPU, env, commit, argumentos), progresso com ETA, rodapé (o que foi salvo e onde, duração, código de saída) e as métricas finais.

---

## Testes rápidos e sessão interativa

```bash
# Terminal dentro de um job com 25% de uma GPU por 30 min (partição shared)
srun --partition=shared --gres=mps:25 --cpus-per-task=4 --mem=16G --time=00:30:00 --pty bash -l

# Ou uma GPU inteira:
srun --partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=32G --time=01:00:00 --pty bash -l

nvidia-smi
python -u pytorch/01_basico_gpu.py
exit   # libera o recurso assim que terminar!
```

## Comandos extras importantes

```bash
squeue -u $USER -o "%.10i %.20j %.8T %.10M %.10l %.6D %R"   # fila com motivo de espera
squeue -u $USER --start                 # previsão de início dos jobs pendentes
sinfo -o "%P %a %l %D %G %C"            # partições, limite, GPUs, CPUs (alocadas/livres/...)
scontrol show job 12345                 # tudo sobre um job
scontrol hold 12345 / scontrol release 12345   # segurar ou soltar um job pendente
scontrol update JobId=12345 TimeLimit=12:00:00  # reduzir o tempo de um job pendente
scancel --name=meu_treino               # cancelar pelo nome
scancel 12345_3                         # cancelar um índice do array
sacct -u $USER --starttime today --format=JobID,JobName,Partition,State,Elapsed,MaxRSS,ExitCode
sacct -j 12345 --format=JobID,Elapsed,TotalCPU,AllocCPUS,MaxRSS,ReqMem   # CPU/RAM usadas × pedidas (o CISIA não tem `seff`; MaxRSS é medido a cada 30s: ignore em job curto)
sstat -j 12345 --format=JobID,MaxRSS,AveCPU    # uso de um job ainda rodando
srun --jobid=12345 --overlap nvidia-smi        # ver a GPU de um job seu que está rodando
```

---

## Dúvidas comuns

| Problema | O que fazer |
| :--- | :--- |
| Job some sem `.out` | A pasta `logs/` não existe: `mkdir -p logs` |
| `conda: command not found` | Falta `source /opt/conda/etc/profile.d/conda.sh` |
| `module: command not found` | Use `#!/bin/bash -l` no shebang e `--nodelist=boolevm` (o `babbagevm` não tem módulos) |
| `source: not found` | O `sbatch --wrap` roda em `/bin/sh`: use `. arquivo` no lugar de `source arquivo` |
| `ModuleNotFoundError` citando `~/.local/lib/...` | Pacotes velhos fora do env: `export PYTHONNOUSERSITE=1` |
| `MPS: usuario sem no atribuido` | Seu usuário não tem acesso à `shared`: peça ao suporte |
| `invalid partition` | Use `gpu`, `shared` ou `cpu` |
| Job fica em `PD` muito tempo | Veja o motivo com `squeue -u $USER` (coluna `REASON`). O cluster tem só 8 GPUs: peça menos ou use a `shared` |
| `QOSMaxJobsPerUserLimit` | Você já tem 2 jobs rodando na `shared` |
| `DependencyNeverSatisfied` | O job anterior falhou e o dependente fica preso: `scancel` nele, veja o log da etapa que falhou e reenvie (ou use `--kill-on-invalid-dep=yes`) |
| `Input/output error` (EIO) ao salvar | Escrita pesada no NFS. Mande o cache para o `$TMPDIR` ou `/scratch` |
| `.out` vazio por muito tempo | Use `python -u` / `PYTHONUNBUFFERED=1` |
| Job morreu por `TIMEOUT` | Use checkpoints e o `07_pausa_e_requeue.sh` |
| `CUDA out of memory` na `shared` | A VRAM não é dividida no MPS. Use a `gpu` ou reduza o batch |
| `OUT_OF_MEMORY` (RAM) | Aumente `--mem` ou reduza o `num_workers` |
| `Address already in use` (Ollama/vLLM) | Use porta dinâmica (veja a skill, `servicos.md`) |

---

## Skill do Claude Code: `cisia-hpc`

Em `.claude/skills/cisia-hpc/` tem uma skill que ajuda a acertar o job **antes de submeter**. Ela:
- **checa** o projeto (ambiente, recursos, armazenamento, execução, logs, modelos e serviços) e devolve um relatório com OK, BLOQUEIA, AVISO ou CONFIRMAR (o que só dá para ver no cluster) em cada item;
- **escreve o `.sh`** a partir do template, com variantes para CPU, `shared`, array, multi-GPU, sinal e cadeia de jobs;
- **escolhe a partição** (`gpu`, `shared` ou `cpu`) e quanto pedir;
- **diagnostica** um erro, log ou job preso na fila.

Copie a pasta para o seu projeto (`.claude/skills/`) ou para `~/.claude/skills/` e peça ao Claude: *"isso roda no CISIA?"*, *"cria o sbatch pra esse treino"*, *"qual partição eu uso?"* ou *"por que esse job falhou?"*.
