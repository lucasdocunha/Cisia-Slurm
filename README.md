# Guia Simples de SLURM (CISIA & Clusters GPU)

> 👋 **Oi! Seja bem-vindo(a)!**
>
> Este é um pequeno guia de como codificar e usar o **SLURM** nos servidores da **PUCPR**. Ele segue o padrão do **CISIA** (cluster do PPGIA), mas também serve para outros ambientes e servidores que usam SLURM (como o **SICRET-2**). Só confira os nomes das filas e os limites de cada lugar com `sinfo` antes de enviar seus jobs.
>
> Não precisa ler tudo de uma vez: copie o exemplo mais parecido com o seu caso, ajuste e mande para a fila. Bons experimentos! 🚀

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
tail -f saidas/meu_job_123.out # Acompanhar log normal em tempo real
cat saidas/meu_job_123.err     # Ver se houve algum aviso ou erro
```

> **Dica de ouro:** sempre crie a pasta de logs antes do `sbatch` (`mkdir -p saidas`), senão o SLURM falha ao tentar abrir o arquivo `.out`/`.err`.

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
| Arquivo | O que ensina | Como testar |
| :--- | :--- | :--- |
| `tensorflow/01_basico_gpu.py` | Treino mínimo em 1 GPU com `set_memory_growth` | `python -u tensorflow/01_basico_gpu.py` |
| `tensorflow/02_checkpoint_e_resume.py` | `BackupAndRestore` (retoma sozinho após pausa!) + `ModelCheckpoint` | `python -u tensorflow/02_checkpoint_e_resume.py` |
| `tensorflow/03_multi_gpu.py` | Multi-GPU automático com `MirroredStrategy` | `python -u tensorflow/03_multi_gpu.py` |

---

## Guia por tema

Cada tema abaixo traz o trecho mínimo de `#SBATCH` e aponta para o exemplo completo do repositório.

### 1. CPU (sem GPU)
Para pré-processamento, scikit-learn, pandas etc. Não peça GPU se não vai usar.
```bash
#SBATCH --cpus-per-task=8       # núcleos
#SBATCH --mem=16G               # RAM
```
No código, use `int(os.environ["SLURM_CPUS_PER_TASK"])` em `n_jobs`, `num_workers`, `torch.set_num_threads` etc.
➡️ `slurm/01_cpu.sh` + `scikit/01_cpu_multicore.py`

### 2. Uma GPU
```bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6       # ~4–8 CPUs por GPU para o DataLoader
#SBATCH --mem=24G
```
O SLURM define o `CUDA_VISIBLE_DEVICES` sozinho; no código basta usar `cuda:0`.
➡️ `slurm/02_uma_gpu.sh` + `pytorch/01_basico_gpu.py` / `tensorflow/01_basico_gpu.py`

### 3. Multi-GPU (mesmo servidor)
```bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
srun torchrun --standalone --nproc_per_node=2 pytorch/03_multi_gpu_ddp.py   # PyTorch
python -u tensorflow/03_multi_gpu.py                                        # TF (MirroredStrategy)
```
Só vale a pena se 1 GPU já está no limite. Antes, teste com 1 GPU. Só o `rank 0` salva e imprime.
➡️ `slurm/03_multi_gpu_pytorch.sh`, `slurm/04_multi_gpu_tensorflow.sh`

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
#SBATCH --output=saidas/%x_%A_%a.out     # %A = ID do array, %a = índice
SEEDS=(42 7 123 2024 99)
python -u treino.py --seed ${SEEDS[$SLURM_ARRAY_TASK_ID]}
```
Use o `%N` para não ocupar todas as GPUs do grupo. Cancelar só um item: `scancel 12345_3`.
➡️ `slurm/05_array_seeds.sh`

### 6. Dependência entre jobs
```bash
JOB1=$(sbatch --parsable prepara.sh)
JOB2=$(sbatch --parsable --dependency=afterok:$JOB1 treina.sh)   # só se o JOB1 deu certo
sbatch --dependency=afterany:$JOB2 avalia.sh                    # quando o JOB2 terminar, com erro ou não
```
Outras: `afternotok` (só se falhou), `singleton` (um job com o mesmo nome por vez). Com arrays: `afterok:$ARRAY_ID` espera todos os índices.
➡️ `slurm/06_encadear_jobs.sh`

### 7. Tempo de execução (`--time`)
```bash
#SBATCH --time=04:00:00          # HH:MM:SS  (ou D-HH:MM:SS, ex.: 1-12:00:00)
```
- Ao estourar o tempo, o job é **morto** (`TIMEOUT`). Peça um pouco mais do que o esperado, mas não exagere: jobs curtos começam antes.
- O limite máximo de cada fila aparece em `sinfo` (coluna `TIMELIMIT`).
- Para ser avisado antes do fim e salvar checkpoint: `#SBATCH --signal=B:USR1@120` + `--requeue`.
- Para **começar mais tarde**: `#SBATCH --begin=22:00` ou `--begin=now+2hours`.
➡️ `slurm/07_pausa_e_requeue.sh` + `*/02_checkpoint_e_resume.py`

### 8. Ler/baixar da internet
Os nós de computação podem **não ter acesso à internet** (ou ter acesso limitado). Regra segura: **baixe antes, no nó de login, e rode depois na fila.**
```bash
# No nó de login:
mkdir -p ~/dados && wget -P ~/dados https://exemplo.com/dataset.zip
pip install pacote                         # instalar pacotes também é no login
huggingface-cli download bert-base-uncased --local-dir ~/modelos/bert   # modelos do HF
```
No job, aponte para o local e evite downloads:
```bash
export HF_HOME=$HOME/.cache/huggingface    # usa o cache já baixado
export HF_HUB_OFFLINE=1                    # não tenta acessar a internet
export TORCH_HOME=$HOME/.cache/torch       # pesos do torchvision
```
Se a fila tiver internet, mesmo assim baixe **uma vez** (não em cada job do array) e reaproveite.

### 9. Conda env
```bash
# Uma vez, no nó de login:
module load anaconda 2>/dev/null || true   # se o cluster usar módulos (veja `module avail`)
conda create -n meu_env python=3.11 -y
conda activate meu_env
pip install torch scikit-learn tensorflow
```
No script `sbatch` (o shell do job não carrega o `.bashrc`, então inicialize o conda):
```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate meu_env
python -u treino.py
```
Dicas: `conda env export > environment.yml` para reproduzir o ambiente; ambientes ocupam muito espaço, então limpe com `conda clean -a`. Se não usar conda, o `.venv` acima funciona igual (`source .venv/bin/activate`).

### 10. Afins: variáveis úteis dentro do job
| Variável | O que é |
| :--- | :--- |
| `SLURM_JOB_ID` | ID do job (bom para nomear pastas de resultado) |
| `SLURM_CPUS_PER_TASK` | Núcleos que você pediu |
| `SLURM_ARRAY_TASK_ID` | Índice do array |
| `CUDA_VISIBLE_DEVICES` | GPUs entregues ao job (não altere!) |
| `SLURM_SUBMIT_DIR` | Pasta de onde você deu `sbatch` |
| `SLURM_TMPDIR` / `/tmp` | Disco local do nó (se existir), mais rápido para datasets com muitos arquivos pequenos |

---

## 5 regras de ouro no SLURM (resumo rápido)

1. **Sempre use `python -u`** (unbuffered) para os prints aparecerem na hora no `.out`.
2. **Nunca fixe `CUDA_VISIBLE_DEVICES`** no script: o SLURM já isola a GPU do seu job automaticamente.
3. **Nunca use `n_jobs=-1`** no scikit-learn: leia `SLURM_CPUS_PER_TASK` para não derrubar o nó.
4. **Salve checkpoints de forma atômica:** grave primeiro em `arquivo.tmp` e depois faça `os.replace("arquivo.tmp", "arquivo.pt")` — assim o checkpoint nunca corrompe se o job for cortado no meio.
5. **Em Multi-GPU (DDP), só o `rank 0` salva arquivos e imprime logs**, para não haver dois processos escrevendo no mesmo arquivo ao mesmo tempo.

---

## Acessando o cluster do CISIA

O CISIA tem um painel web (**Open OnDemand**) em:
**https://clusteria.ppgia.pucpr.br/pun/sys/dashboard**

Entre com seu usuário do cluster (é preciso estar na rede da PUCPR ou na VPN). Pelo painel você consegue:

| Menu do painel | Para que serve |
| :--- | :--- |
| **Files → Home Directory** | Enviar/baixar arquivos (código, datasets pequenos) e editar scripts direto no navegador |
| **Clusters → Shell Access** | Abrir um terminal no nó de login, sem precisar de cliente SSH |
| **Jobs → Active Jobs** | Ver seus jobs na fila/rodando (o mesmo que `squeue -u $USER`) e cancelá-los |
| **Jobs → Job Composer** | Criar e enviar um script `sbatch` a partir de um modelo |
| **Interactive Apps** (se disponível) | Abrir sessões interativas (ex.: Jupyter) que já rodam como um job do SLURM |

> As instruções e avisos oficiais (filas disponíveis, limites de tempo/GPU, manutenções) ficam na página inicial do dashboard: **leia sempre antes de enviar jobs grandes**.

Pelo terminal você também pode usar SSH normalmente (`ssh seu_usuario@<endereço-do-login>`).

### Regras de convivência no nó de login
- O nó de login serve para **editar arquivos, criar ambientes e enviar jobs**. **Não rode treinos nele!** Todo processamento pesado vai pela fila (`sbatch`/`srun`).
- Peça só os recursos que você vai usar (GPU, CPU, memória e tempo). Recurso pedido e parado é recurso que outro colega não pode usar.

---

## Preparando o ambiente Python (uma vez só)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch scikit-learn tensorflow   # instale só o que for usar
```

Depois, nos scripts `slurm/*.sh`, descomente a linha `source .venv/bin/activate`.

---

## Testes rápidos e sessão interativa

```bash
# Abre um terminal DENTRO de um nó com 1 GPU por 30 min (ótimo para depurar)
srun --partition=dev --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=00:30:00 --pty bash

# Já dentro do nó:
nvidia-smi
python -u pytorch/01_basico_gpu.py
exit   # libera a GPU assim que terminar!
```

## Conferindo o que já rodou

```bash
sacct -u $USER --starttime today --format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode
seff 12345   # eficiência de CPU/memória de um job finalizado (se disponível)
```

> Use o `seff`/`sacct` para calibrar o `--mem` e o `--time` dos próximos jobs.

---

## Dúvidas comuns

| Problema | O que fazer |
| :--- | :--- |
| Job fica em `PD` muito tempo | Veja o motivo em `squeue -u $USER` (coluna `NODELIST(REASON)`); talvez peça menos GPU/tempo |
| `invalid partition` | Rode `sinfo` e troque `--partition=dev` pela fila certa do seu cluster |
| `.out` vazio por muito tempo | Use `python -u` / `PYTHONUNBUFFERED=1` |
| Job morreu por `TIMEOUT` | Use checkpoints (`*_checkpoint_e_resume.py`) e o exemplo `07_pausa_e_requeue.sh` |
| `CUDA out of memory` | Diminua o batch size ou peça uma GPU maior (se existir fila para isso) |
| `OUT_OF_MEMORY` (RAM) | Aumente `--mem` ou reduza `num_workers` do DataLoader |
