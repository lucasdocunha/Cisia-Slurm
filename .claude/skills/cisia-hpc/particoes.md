# Partições: `gpu`, `shared` e `cpu`

As três usam **os mesmos 2 nós** (124 CPUs, ~905G de RAM e 4× H100 80GB cada). O que muda são as regras da fila.

## Qual usar

1. O código não usa CUDA → **`cpu`**.
2. Usa GPU, cabe em 4h e em parte da VRAM (teste, notebook, inferência leve, fine-tuning pequeno), e o usuário tem acesso ao MPS → **`shared`**.
3. O resto → **`gpu`** com `gpu:1`. É também o plano B de quem não tem MPS: `gpu:1` com `--time` curto (ex.: 30 min).
4. `gpu:2`/`gpu:4` só com multi-GPU implementado no código **e** 1 GPU já no limite. São 8 GPUs para todo mundo.

| | `gpu` (padrão) | `shared` | `cpu` |
|---|---|---|---|
| GPU | `--gres=gpu:1`, `gpu:2` ou `gpu:4` (ou `gpu:h100:N`), exclusiva do job | `--gres=mps:N`, N = % dos SMs (100 por nó, dividido entre todos) | nenhuma: sem `--gres`/`--gpus*`, nem `gpu:0` |
| Tempo máx. | sem limite | **4h** | sem limite |
| Limites | `--mem` ≤ 884G, `--cpus-per-task` ≤ 124 | 2 jobs rodando por usuário | **32 CPUs por nó, somando todos os jobs da partição**; `--exclusive` proibido |
| Cuidado | GPU ociosa trava a fila dos colegas | **VRAM não é dividida**: todos disputam os 80GB, e quem estoura cai | programa com CUDA não vai aqui |

## Ponto de partida

| Caso | `#SBATCH` |
|---|---|
| Treino/inferência em 1 GPU | `--partition=gpu --gres=gpu:1 --cpus-per-task=8 --mem=64G` |
| Multi-GPU | `--partition=gpu --nodes=1 --gres=gpu:2 --cpus-per-task=12 --mem=96G` (6–8 CPUs por GPU) |
| scikit-learn, pandas, ETL | `--partition=cpu --cpus-per-task=8 --mem=16G` |
| Validar código, notebook, inferência leve | `--partition=shared --gres=mps:14 --cpus-per-task=4 --mem=16G --time=00:30:00` |
| Fine-tuning pequeno | `--partition=shared --gres=mps:25 --time=02:00:00` |
| Treino médio, não exclusivo | `--partition=shared --gres=mps:50 --time=04:00:00` |

`--time`: a estimativa com folga. Job curto entra antes na fila; job sem estimativa começa por um teste curto que meça o tempo por época. `--mem` é RAM, não VRAM.

## `shared`: acesso ao MPS

O acesso é **liberado por usuário**. Sem ele, o `sbatch` responde `MPS: usuario sem no atribuido`; o pedido vai para suporte@ppgia.pucpr.br. Quando propuser a `shared` e o acesso for desconhecido, marque CONFIRMAR com esta sonda, que não ocupa GPU:

```bash
ID=$(sbatch --parsable --partition=shared --gres=mps:14 --time=00:01:00 --hold -o /dev/null --wrap true) && scancel "$ID" && echo "MPS ok"
```

Ocupação agora: `squeue -p shared -o "%.8i %.10u %.8T %.6D %b"`.

## Regras de submissão

- Nomes válidos: `gpu`, `shared`, `cpu`. `-p gpu:1` é inválido: a quantidade vai no `--gres`.
- `gpu:` na `shared`, ou `gpu:` e `mps:` no mesmo job, é proibido. O `sbatch --test-only` **aceitou** isso em 2026-12-23: confira lendo o `.sh`.

## O que já foi testado (suíte do repositório, 2026-12-23: 18 ok, 0 falhas)

- `gpu`: 1 e 2 GPUs em PyTorch (DDP) e TensorFlow (MirroredStrategy), array, dependência, sinal antes do timeout.
- `cpu`: scikit-learn, retomada por checkpoint, Keras em CPU.
- **Sem teste real**: `shared` (o usuário da suíte não tinha MPS; as regras acima vêm do dashboard) e `gpu:4`. Avise quando a recomendação depender disso.
