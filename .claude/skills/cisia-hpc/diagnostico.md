# Diagnóstico

1. Obtenha a evidência. Se não veio na mensagem, peça:
   ```bash
   sacct -j <id> --format=JobID,JobName,Partition,State,ExitCode,Elapsed,MaxRSS,ReqMem,NodeList
   squeue -u $USER -o "%.10i %.20j %.8T %.10M %R"      # pendente: motivo da espera
   tail -n 50 logs/<nome>_<id>.err logs/<nome>_<id>.out
   ```
2. Ache a **primeira** falha: em cadeia ou array, a do job pai ou do índice que quebrou antes.
3. Case com a tabela. Se nada casar, investigue o código e diga que a causa é hipótese até haver evidência.
4. Responda com causa, correção exata e o comando para reenviar.

## Na submissão ou na fila

| Sintoma | Causa → correção |
|---|---|
| `MPS: usuario sem no atribuido` | usuário sem acesso à `shared` → pedir em suporte@ppgia.pucpr.br; enquanto isso, `--partition=gpu --gres=gpu:1` com `--time` curto |
| `invalid partition` | só existem `gpu`, `shared` e `cpu` (`gpu:1` vai no `--gres`) |
| `PD` com `Resources` ou `Priority` | fila normal → pedir menos GPU ou tempo; previsão: `squeue -u $USER --start` |
| `PD` com `QOSMaxJobsPerUserLimit` | já há 2 jobs seus rodando na `shared` → esperar |
| `PD` com `Dependency` | esperando o pai: normal |
| `PD` com `DependencyNeverSatisfied` | o pai falhou → `scancel` no filho, corrigir o pai, reenviar com `--kill-on-invalid-dep=yes` |

## Ao rodar

| Sintoma | Causa → correção |
|---|---|
| Falha na hora, sem `.out` | `logs/` não existia → `mkdir -p logs` antes do `sbatch` |
| `conda: command not found` | falta `source /opt/conda/etc/profile.d/conda.sh` |
| `source: not found` | `--wrap` roda em `/bin/sh` → `. arquivo` |
| `module: command not found` | shebang sem `-l`, ou caiu no `babbagevm` → `--nodelist=boolevm` |
| Erro de import citando `~/.local/lib/...` | pacote vazando para o env → `export PYTHONNOUSERSITE=1` |
| `ModuleNotFoundError` ou `has no attribute` num pacote instalado | pasta do projeto com o nome do pacote → rodar de outro diretório ou renomear |
| `EIO` / `Input/output error` | escrita pesada no NFS → disco local |
| `Address already in use` | porta fixa → [servicos.md](servicos.md); em DDP, `torchrun --standalone` |
| `CUDA out of memory` na `shared` | outro job ocupa a VRAM → batch menor ou `gpu` |
| `OUT_OF_MEMORY` (estado do job) | faltou RAM, não VRAM → mais `--mem` ou menos `num_workers` |
| `TIMEOUT` | `--time` curto → reenviar, retomando do checkpoint ([variantes.md](variantes.md), "Sinal") |

## Rodou, mas o resultado está errado

| Sintoma | Causa → correção |
|---|---|
| `.out` vazio durante o job | saída com buffer → `python -u` |
| `COMPLETED`, mas lento e sem GPU | caiu para CPU: build sem CUDA ou `--gres` ausente. Ver `srun --jobid=<id> --overlap nvidia-smi` com o job rodando |
| Reenviou e começou do zero | checkpoint em pasta com job id ou no disco local → `checkpoints/<nome-do-job>/` |
| Terminou em segundos, sem treinar | achou o checkpoint de um treino já concluído → outro nome de job ou limpar a pasta |
| Sinal chegou, mas não salvou | época mais longa que o aviso do `--signal` → aumentar o aviso ou salvar por step |
| Keras: `OSError ... bad object header` ao retomar | backup corrompido → apagar a pasta `backup/` e usar `double_checkpoint=True` |
| `MaxRSS` irreal | job com menos de 30s → ignorar |
