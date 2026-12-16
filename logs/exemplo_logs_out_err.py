"""Exemplo mínimo: como separar logs em .out (normal) e .err (avisos/erros).

Por que isso é importante no SLURM?
  Por padrão, `logging.basicConfig()` manda TUDO para `stderr` (arquivo .err).
  Com os 2 handlers abaixo:
    - logger.info(...)    -> vai para stdout (arquivo .out)
    - logger.warning(...) -> vai para stderr (arquivo .err)
    - logger.error(...)   -> vai para stderr (arquivo .err)
  Assim, se o `.err` estiver vazio (0 bytes), você sabe na hora que não houve erros!

Como rodar e testar localmente:
  python -u logs/exemplo_logs_out_err.py 1> teste.out 2> teste.err
  cat teste.out    # só aparece INFO
  cat teste.err    # só aparece WARNING e ERROR
"""

import logging
import sys


def criar_logger(nome: str = "meu_experimento") -> logging.Logger:
    logger = logging.getLogger(nome)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formato = logging.Formatter("[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    # 1) Handler do .out (stdout): aceita APENAS INFO (e DEBUG)
    out_handler = logging.StreamHandler(sys.stdout)
    out_handler.setLevel(logging.INFO)
    out_handler.addFilter(lambda record: record.levelno <= logging.INFO)
    out_handler.setFormatter(formato)

    # 2) Handler do .err (stderr): aceita APENAS WARNING, ERROR e CRITICAL
    err_handler = logging.StreamHandler(sys.stderr)
    err_handler.setLevel(logging.WARNING)
    err_handler.setFormatter(formato)

    logger.addHandler(out_handler)
    logger.addHandler(err_handler)
    return logger


if __name__ == "__main__":
    log = criar_logger()
    log.info("Iniciando treino — esta linha vai para o arquivo .out")
    log.info("Época 1/10 | loss = 0.42 | acc = 88.5%% — vai para o .out")
    log.warning("Aviso: sinal SIGUSR1 recebido! — vai para o arquivo .err")
    log.error("Erro simulado de exemplo — vai para o arquivo .err")
