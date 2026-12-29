# Checagens (valem para todo job)

O porquê de cada regra está em [cluster.md](cluster.md) e [particoes.md](particoes.md).

## 1. Ambiente

- BLOQUEIA: `conda activate` sem `source /opt/conda/etc/profile.d/conda.sh` antes.
- BLOQUEIA: Env por caminho em `/home/$USER/...`. Env fica em `~/.conda/envs` e é ativado por nome.
- BLOQUEIA: `module load` sem shebang `-l` ou sem `--nodelist=boolevm`.
- BLOQUEIA: `sudo`, `docker` ou `apt` no job.
- BLOQUEIA: Caminho de outra máquina no código ou config (`C:\`, `/mnt/c`, `/home/<outro>`).
- AVISO: `pip install`/`conda install` dentro do job: o env é preparado antes, no Shell Access.
- AVISO: Falta `export PYTHONNOUSERSITE=1` depois do `conda activate`.
- AVISO: Pasta do projeto com nome de pacote (`tensorflow/`, `datasets/`): encobre o pacote em `python -m`, `python -c` e em scripts da raiz.
- CONFIRMAR: O env tem o que o código importa. Peça o **import de verdade**, a partir de `/` (`conda list` não acusa pacote quebrado nem vazamento de `~/.local`):
  ```bash
  conda activate <env> && (cd / && PYTHONNOUSERSITE=1 python -c "import torch, <pacotes>; print(torch.__version__, torch.version.cuda)")
  ```
  `torch.version.cuda` = `None` é build de CPU.

## 2. Recursos

- BLOQUEIA: Pedido fora das regras ou dos limites da partição (tabela de particoes.md).
- BLOQUEIA: O código usa GPU e o `.sh` não pede `--gres`.
- BLOQUEIA: `CUDA_VISIBLE_DEVICES` fixado no código ou no `.sh`: o SLURM já define; no código, use `cuda:0`.
- AVISO: `--gres=gpu` em job que não usa GPU → partição `cpu`.
- AVISO: `gpu:2`/`gpu:4` sem paralelismo real no código.
- AVISO: **Queda silenciosa para CPU** (`"cuda" if torch.cuda.is_available() else "cpu"`) em job de GPU: roda horas na CPU segurando a H100. O template traz um teste que falha logo.
- AVISO: `n_jobs=-1`, `os.cpu_count()` ou threads sem limite: enxergam o nó inteiro. Use `int(os.environ["SLURM_CPUS_PER_TASK"])`, e na `cpu` exporte `OMP_NUM_THREADS`, `MKL_NUM_THREADS` e `OPENBLAS_NUM_THREADS` com o mesmo valor.
- AVISO: `--cpus-per-task` ou `--mem` desproporcional ao que o código paraleliza ou carrega.
- AVISO: Job longo sem um teste curto antes (`shared`, ou `gpu:1` com `--time=00:30:00`).
- AVISO: `--mail-user` ausente ou com o placeholder. Formato: `<usuario>@ppgia.pucpr.br`.

## 3. Armazenamento e dados

| O quê | Onde |
|---|---|
| dataset | `/datasets/<nome_descritivo>/`, só leitura no job |
| cache de runtime (HF, torch, pip) | `$CACHE_DIR` do template: disco local, apagado ao sair |
| **checkpoint de retomada** | `<projeto>/checkpoints/<nome-do-job>/` |
| saídas (CSV, predições, figuras) | `<projeto>/saidas/`, com o job id no nome |
| modelo final | `/projects/models/$USER/...` ([modelos.md](modelos.md)) |

- BLOQUEIA: Cache de runtime no NFS, inclusive por omissão (`HF_HOME` e `TORCH_HOME` sem definir caem em `~/.cache`).
- BLOQUEIA: Leitura ou escrita em `/home/$USER`.
- BLOQUEIA: Job que escreve em `/datasets`. Publicar dataset é um passo à parte, com `README.md` (origem, licença, dono, data, formato).
- BLOQUEIA: Resultado, modelo ou checkpoint de retomada que só existe em `/scratch`, `/tmp` ou `$CACHE_DIR`.
- AVISO: `/scratch` sem limpeza no `trap EXIT`.
- AVISO: Mais de 1.000 arquivos numa pasta → `lote_001/`, `lote_002/`...
- AVISO: Milhares de arquivos pequenos lidos um a um do NFS → parquet ou tar/webdataset, ou cópia para `$CACHE_DIR` no início.
- AVISO: Dataset baixado da internet a cada execução.

## 4. Execução

**Checkpoint e retomada**
- AVISO: Job de mais de ~6h sem checkpoint, ou que salva mas não retoma sozinho ao rodar de novo.
- BLOQUEIA: Checkpoint de retomada em pasta com `$SLURM_JOB_ID`: o reenvio tem outro id e recomeça do zero.
- BLOQUEIA: Jobs ou índices de array que podem rodar juntos gravando no mesmo checkpoint ou saída. Pasta por job: `checkpoints/${SLURM_JOB_NAME}/`; em array, mais uma subpasta por índice ou seed.
- AVISO: Mesmo nome de job para experimento novo: retoma o checkpoint antigo e pode terminar na hora, sem treinar. Nome novo ou pasta limpa.
- AVISO: `torch.save` direto no destino. Atômico: grave em `x.tmp` e `os.replace("x.tmp", "x.pt")`.
- AVISO: Keras `BackupAndRestore` sem `double_checkpoint=True`: um `kill -9` durante a escrita corrompeu o backup no teste; com a opção, voltou uma época e seguiu.
- AVISO: Estado incompleto: guarde época, modelo, otimizador, melhor métrica e, se houver, scheduler e scaler.
- AVISO: Checkpoint de vários GB a cada step no NFS: grave a cada N épocas e mantenha poucos.

**Fim do `--time`** ([variantes.md](variantes.md), "Sinal")
- BLOQUEIA: `--signal` sem `trap` no bash, sem `&` + `wait`, ou sem handler de `SIGUSR1` no Python: o sinal se perde ou mata o Python sem salvar.
- AVISO: Aviso menor que o intervalo entre salvamentos. Com `@120` e épocas de 10 min, o job morre antes de salvar.
- AVISO: `--requeue` como garantia de continuação: ele cobre preempção e falha de nó. No `TIMEOUT` é preciso reenviar.

**Dividir o trabalho**
- AVISO: Loop de experimentos independentes (seeds, folds, grid) num job só → array.
- AVISO: Array sem `%K`: pode tomar as 8 GPUs do cluster.
- AVISO: Etapas em sequência num job só, segurando GPU no preparo → jobs encadeados.
- AVISO: Filho `afterok` sem `--kill-on-invalid-dep=yes`.
- AVISO: Download ou preparo repetido em cada índice do array → job anterior.

**Multi-GPU**
- BLOQUEIA: `--nproc_per_node` diferente do número de GPUs pedidas.
- BLOQUEIA: Todos os ranks salvando no mesmo arquivo. Só o rank 0 salva e imprime.
- AVISO: DDP com porta fixa sem `--standalone`: colide com outro job no mesmo nó.

## 5. Logs

Tudo em stdout/stderr; o SLURM grava em `logs/`.

- BLOQUEIA: Nada garante que `logs/` exista antes do `sbatch` (a linha "Submeter" do relatório resolve).
- AVISO: Saída com buffer: falta `python -u` ou `PYTHONUNBUFFERED=1`.
- AVISO: `.out` sem alguma destas partes: cabeçalho (o template cobre; o código imprime sua configuração efetiva e o dispositivo usado), progresso com ETA, métricas finais, caminhos do que foi salvo.
- AVISO: `tqdm` sem `mininterval=60`: enche o log.
- AVISO: `except: pass` ou exceção engolida: o job sai com 0 mesmo tendo falhado.
- AVISO: Array com `%j` no lugar de `logs/%x_%A_%a.out`.
- AVISO: `logging` do Python com tudo no `.err` (é o padrão dele): mande INFO para stdout, e `.err` vazio passa a significar que não houve erro.
