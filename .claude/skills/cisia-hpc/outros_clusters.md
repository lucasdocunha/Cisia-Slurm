# Outros clusters SLURM (ex.: SICRET-2)

As checagens são as mesmas; **o que muda são os fatos** de [cluster.md](cluster.md) e [particoes.md](particoes.md). Fora do CISIA:

- Não assuma partições, tetos, caminhos (`/datasets`, `/projects`, `/opt/conda`, `/scratch`) nem o módulo `ollama`. Ponha em "Comandos pra rodar" o que levanta esses fatos:
  `sinfo -o '%P %l %G %c %m'`, `scontrol show partition`, `df -h $HOME /scratch /tmp`, `module avail`, `which conda; conda info --base`.
- Mantenha as regras gerais: cache de runtime em disco local, logs em `logs/` já criada, env acessível em todos os nós, porta dinâmica para serviços, sem `sudo`/docker, `python -u`.
- No relatório, marque como CONFIRMAR tudo que veio do padrão CISIA e não foi confirmado.
