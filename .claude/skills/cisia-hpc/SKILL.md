---
name: cisia-hpc
description: Prepara jobs SLURM para o cluster CISIA (PUCPR, 2 nós × 4 H100) ou outro da PUCPR (SICRET-2). Use para checar se um projeto ou sbatch roda no cluster, escrever ou ajustar o .sh de um job, escolher entre as partições gpu, shared (MPS) e cpu, ou diagnosticar erro, log ou estado de um job.
---

# CISIA: preparar jobs

Objetivo: o job rodar certo **na primeira submissão**. O trabalho é estático: leia o código e o `.sh`; quem submete é o usuário.

O código Python do projeto fica como está: cada mudança nele sai como sugestão `arquivo:linha`. O `.sh` você sugere no relatório e grava em disco quando o usuário pedir.

## Modos

| Pedido | O que fazer |
|---|---|
| **Checar**: "isso roda no CISIA?", "revisa meu sbatch" | Fluxo abaixo |
| **Escrever**: "cria o .sh", "monta o job" | Fluxo abaixo; monte o `.sh` com [template.sh](template.sh) + [variantes.md](variantes.md), grave e mostre o relatório do resultado |
| **Diagnosticar**: erro colado, log, job preso ou morto | [diagnostico.md](diagnostico.md) |
| **Escolher recurso**: "qual partição?", "quanto peço?" | [particoes.md](particoes.md) |

Cluster que não é o CISIA: leia também [outros_clusters.md](outros_clusters.md), em qualquer modo.

## Fluxo

1. **Leia de uma vez** [particoes.md](particoes.md), [cluster.md](cluster.md) e [checagens.md](checagens.md). Saída de `sinfo`/`df`/`module avail` trazida pelo usuário vence esses arquivos se for mais nova.
2. **Inventário do projeto.** Pronto quando você tiver listado: entrypoint e argumentos, `.sh` (se houver), todo import de terceiros, toda leitura e escrita (inclusive caches implícitos, como `~/.cache/huggingface`) e todo ponto que usa GPU ou paraleliza CPU.
3. **Aplique todos os itens** de checagens.md ao inventário. Além deles:
   - carrega ou salva pesos de modelo → [modelos.md](modelos.md)
   - sobe servidor dentro do job (Ollama, vLLM, API) → [servicos.md](servicos.md)

   Pronto quando cada checagem tiver um status com evidência.
4. **Relatório.**

## Status

- **BLOQUEIA**: o job falha, perde resultado ou quebra regra do cluster.
- **AVISO**: roda, mas foge do padrão ou desperdiça recurso.
- **CONFIRMAR**: depende do estado do cluster, que você não vê (env existe? tem acesso ao MPS?). Vem com o comando que confirma.
- **OK**: só com evidência lida no projeto.

O relatório é texto puro: use essas palavras como status, sem emojis.

Veredito: algum BLOQUEIA → `NÃO RODA`; senão, algum AVISO ou CONFIRMAR → `PRONTO COM AVISOS`; senão → `PRONTO`.

## Relatório

```
## Prontidão CISIA: <projeto> (<entrypoint>)

Veredito: PRONTO | PRONTO COM AVISOS | NÃO RODA
Partição: <gpu | shared | cpu>, porque <motivo em uma linha>

| Checagem | Status | Achado | Onde | O que mudar |
|---|---|---|---|---|
| Ambiente | BLOQUEIA | ... | arquivo:linha | ... |
(uma linha por achado; checagem sem achado = uma linha OK)

### .sh sugerido                       (se faltou ou está fora do padrão)
<script completo>

### Confirmar antes, no Shell Access   (um comando por CONFIRMAR)

### Submeter
mkdir -p logs saidas && sbatch --test-only <x>.sh && sbatch <x>.sh

### Conferir que funcionou
squeue -u $USER ; tail -f logs/<nome>_<id>.out
sacct -j <id> --format=JobID,State,Elapsed,MaxRSS,ExitCode
<o que procurar no .out DESTE job: a linha que prova GPU em uso, a métrica final, o arquivo salvo>
```

`COMPLETED` só diz que o código saiu com 0: um script que caiu para CPU ou que engoliu uma exceção também termina assim. Por isso "Conferir que funcionou" cita linhas concretas do log.
