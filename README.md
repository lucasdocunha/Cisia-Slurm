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
