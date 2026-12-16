"""PyTorch 02 — Como salvar checkpoint SEM corromper e retomar se o SLURM parar o job.

O que este exemplo mostra:
  1. Salva `last.pt` de forma ATÔMICA (escreve em `.tmp` e faz `os.replace`).
     Se o SLURM cortar o job no meio da escrita, o checkpoint antigo continua íntegro!
  2. Guarda tudo que precisa para retomar: época, pesos do modelo e estado do otimizador.
  3. Se o script rodar de novo (ex.: após pausa/requeue), ele detecta `last.pt` e continua
     exatamente da época seguinte.
  4. Escuta SIGUSR1/SIGTERM do SLURM (`--signal=B:USR1@120`) para salvar e sair limpo.

Como rodar (rode 2 vezes para ver ele retomando sozinho!):
  python -u pytorch/02_checkpoint_e_resume.py --epochs 4 --ckpt-dir checkpoints/pt_demo
  python -u pytorch/02_checkpoint_e_resume.py --epochs 8 --ckpt-dir checkpoints/pt_demo
"""

import argparse
import os
import signal
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Flag global ligada automaticamente se o SLURM enviar sinal de parada (SIGUSR1 / SIGTERM)
PARAR_AGORA = False


def ao_receber_sinal(signum, _frame):
    global PARAR_AGORA
    PARAR_AGORA = True
    print(f"[AVISO] Sinal {signum} recebido! Vou salvar o checkpoint e encerrar.", file=sys.stderr)


def salvar_atomico(estado: dict, destino: Path) -> None:
    """Grava primeiro em arquivo temporário e renomeia atomicamente (nunca corrompe)."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix(".pt.tmp")
    torch.save(estado, tmp)
    os.replace(tmp, destino)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints/pt_resume")
    args = parser.parse_args()

    signal.signal(signal.SIGUSR1, ao_receber_sinal)
    signal.signal(signal.SIGTERM, ao_receber_sinal)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_last = Path(args.ckpt_dir) / "last.pt"
    ckpt_best = Path(args.ckpt_dir) / "best.pt"

    X = torch.randn(1024, 16)
    y = (X[:, 0] + X[:, 1] > 0).long()
    loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)

    model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # --- RETOMADA AUTOMÁTICA (se já existir last.pt de uma execução anterior) ---
    start_epoch = 1
    best_loss = float("inf")
    if ckpt_last.exists():
        ckpt = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_loss = ckpt["best_loss"]
        print(f"Checkpoint encontrado! Retomando da época {start_epoch}/{args.epochs} (best_loss={best_loss:.4f})")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        loss_total = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            loss_total += loss.item()

        avg_loss = loss_total / len(loader)
        print(f"Época {epoch}/{args.epochs} | Loss: {avg_loss:.4f}")

        # 1) Atualiza o melhor modelo (só pesos)
        if avg_loss < best_loss:
            best_loss = avg_loss
            salvar_atomico({"model": model.state_dict(), "loss": best_loss}, ckpt_best)

        # 2) Sempre salva o último estado completo para poder retomar depois
        salvar_atomico(
            {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "best_loss": best_loss},
            ckpt_last,
        )

        # 3) Se o SLURM pediu para parar, encerra limpo após salvar
        if PARAR_AGORA:
            print("Encerramento seguro concluído após salvar checkpoint.", file=sys.stderr)
            sys.exit(0)

    print(f"Treino finalizado! Melhor modelo em: {ckpt_best}")


if __name__ == "__main__":
    main()
