---
name: cisia-hpc
description: Checagem de prontidão (e escrita de .sh) para projetos que vão rodar no cluster CISIA (SLURM, 2 nós × 4 H100, OOD/Job Composer) ou em outro cluster SLURM da PUCPR (ex.: SICRET-2). Confere código e script .sh contra as regras do cluster — ambiente conda, recursos #SBATCH, caminhos, armazenamento NFS × disco local, datasets, modelos, logs, execução (tempo, checkpoint, job array, dependências, multi-GPU) e serviços dentro do job (ex.: Ollama) — e devolve um relatório ✅/❌/⚠️ com o que mudar. Use ao escrever, revisar ou preparar código/sbatch para o CISIA, ou quando o usuário mencionar CISIA, SICRET, SLURM, sbatch, srun, squeue, cluster, Job Composer, job array, partição gpu/shared/cpu.
---

# CISIA — checagem de prontidão

Objetivo: antes de o usuário submeter, dizer **se o job vai rodar no CISIA e seguir o padrão**, lendo o código e o `.sh`. Checagem **estática**: não executa nada, não gera job de teste, não monta container.

**Não edite o código do projeto.** A skill valida e direciona: cada problema sai no relatório com *onde* (`arquivo:linha`) e *o que mudar*. O `.sh` é a exceção parcial: se não existir ou estiver fora do padrão, **sugira** o `.sh` completo no relatório, a partir de [template.sh](template.sh) — escreva o arquivo só se o usuário pedir.

## Modos

- **Checar** (padrão): "isso roda no CISIA?", "revisa meu sbatch" → fluxo abaixo + relatório.
- **Escrever**: "cria o .sh", "monta o job pra isso" → faça a checagem igual, depois escreva o `.sh` a partir de [template.sh](template.sh), já ajustado (recursos, env, entrypoint, array/dependência se couber), e mostre o relatório do resultado. Continue sem editar o código Python; mudanças nele vão como sugestão `arquivo:linha`.
- **Outro cluster** (SICRET-2 etc.): leia também [outros_clusters.md](outros_clusters.md).

## Fluxo

1. Leia [cluster.md](cluster.md) (fatos do cluster — são a referência de tudo abaixo). Se o usuário trouxer saída de `sinfo`/`df`/`module avail` mais nova que a data do arquivo, ela vence.
2. Localize o entrypoint, o `.sh` de submissão (se houver) e tudo que o código lê/grava.
3. Percorra cada checagem, lendo o arquivo dela:

| Checagem | Arquivo | Pergunta |
|---|---|---|
| Ambiente | [ambiente.md](ambiente.md) | O env conda/módulos/containers que o job usa existe nos dois nós e tem o que o código importa? |
| Recursos | [recursos.md](recursos.md) | O `#SBATCH` é válido, cabe no teto e é proporcional ao que o código usa? |
| Armazenamento | [armazenamento.md](armazenamento.md) | Cada leitura/escrita vai pro lugar certo (NFS × disco local), sem estourar arquivos por pasta? |
| Datasets | [datasets.md](datasets.md) | Lê de `/datasets` sem escrever lá; dataset novo segue o layout? |
| Modelos | [modelos.md](modelos.md) | Carrega do que o cluster já tem, salva no lugar e formato padrão? |
| Execução | [execucao.md](execucao.md) | Job longo tem checkpoint? Divisão em array/dependência faz sentido? Multi-GPU consistente? |
| Logs | [logs.md](logs.md) | O `.out` terá cabeçalho, progresso, rodapé e métricas? |
| Serviços | [servicos.md](servicos.md) | Só se o job sobe servidor (Ollama, vLLM, API): porta/PID isolados por job? |

4. Emita o relatório.

## Relatório

```
## Prontidão CISIA — <projeto> (<entrypoint>)

Veredito: PRONTO | PRONTO COM AVISOS | NÃO RODA

| # | Checagem | Status | Achado | Onde | O que mudar |
|---|---|---|---|---|---|
| 1 | Ambiente | ✅/❌/⚠️ | ... | arquivo:linha | ... |
...

### .sh sugerido          (só se faltou ou está fora do padrão)
<script completo>

### Comandos pra rodar no Shell Access antes de submeter   (só se algo não dá pra ver daqui)
<ex.: conda list -n <env> | grep -E 'torch|transformers'; mkdir -p logs saidas>

### Como submeter e acompanhar
<sbatch / squeue -u $USER / tail -f logs/<nome>_<id>.out / sacct -j <id> --format=JobID,State,Elapsed,MaxRSS,ExitCode>
```

- ❌ **bloqueia**: o job falha ou quebra regra do cluster (caminho inexistente, env local a um nó, `gpu:` na `shared`, cache no NFS, `logs/` inexistente, store de modelo próprio no NFS).
- ⚠️ **aviso**: roda, mas foge do padrão (log sem progresso, recurso superdimensionado, saída fora de `saidas/`).
- O que depende de estado do cluster que você não vê (env existe? pasta existe?) vira item de "Comandos pra rodar", nunca ✅ presumido.

## Erros comuns (atalho de diagnóstico)

Quando o usuário colar um erro ou estado do job:

| Sintoma | Causa provável |
|---|---|
| Job some sem `.out` | `logs/` não existe |
| `conda: command not found` | falta `source /opt/conda/etc/profile.d/conda.sh` |
| `module: command not found` | shebang sem `-l`, ou o job caiu no `babbagevm` (sem Lmod) → `--nodelist=boolevm` |
| `EIO` / `Input/output error` no `close()` | escrita binária pesada no NFS → disco local |
| `invalid partition` | partição diferente de `gpu`/`shared`/`cpu` |
| `QOSMaxJobsPerUserLimit` | > 2 jobs na `shared` |
| `DependencyNeverSatisfied` | job pai falhou; o filho fica preso na fila → `scancel` (ou `--kill-on-invalid-dep=yes` ao submeter) — ver log do pai |
| `CUDA out of memory` na `shared` | VRAM não é particionada pelo MPS |
| `Address already in use` | porta fixa de serviço (ver [servicos.md](servicos.md)) |
| `.out` vazio durante o job | saída bufferizada (`python -u`) |
