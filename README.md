# Guia Simples de SLURM (CISIA & Clusters GPU)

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
