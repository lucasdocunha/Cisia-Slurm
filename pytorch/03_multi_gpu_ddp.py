"""PyTorch 03 — Exemplo mínimo de Multi-GPU (DDP com `torchrun`).

Por que usar `torchrun` + `DistributedDataParallel` (DDP)?
  É o jeito oficial, rápido e estável de usar 2 ou mais GPUs no PyTorch
  (evite `nn.DataParallel`, que é antigo e lento).

3 regras importantes do DDP:
  1. Use `DistributedSampler` e chame `sampler.set_epoch(epoch)` a cada época.
  2. O `batch_size` aqui é POR GPU (ex.: 64 em 2 GPUs = 128 no total).
  3. SOMENTE o `rank == 0` deve salvar checkpoints e imprimir logs!

Como rodar em 2 GPUs (ou via `sbatch slurm/03_multi_gpu_pytorch.sh`):
  torchrun --standalone --nproc_per_node=2 pytorch/03_multi_gpu_ddp.py
"""

import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset


def main():
    # 1) O `torchrun` preenche RANK, LOCAL_RANK e WORLD_SIZE automaticamente
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    use_cuda = torch.cuda.is_available()
    dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")
    if use_cuda:
        torch.cuda.set_device(local_rank)

    # 2) Dataset dividido entre as GPUs usando DistributedSampler
    X = torch.randn(2048, 16)
    y = (X[:, 0] + X[:, 1] > 0).long()
    dataset = TensorDataset(X, y)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(dataset, batch_size=64, sampler=sampler)

    # 3) Envolve o modelo com DDP
    base_model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
    model = DDP(base_model, device_ids=[local_rank] if use_cuda else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, 6):
        sampler.set_epoch(epoch)  # Obrigatório para embaralhar diferente a cada época
        loss_total = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            loss_total += loss.item()

        # Somente o processo principal (rank 0) imprime e salva checkpoint
        if rank == 0:
            print(f"[DDP {world_size} GPUs] Época {epoch}/5 | Loss: {loss_total / len(loader):.4f}")

    # Salvar pesos (NOTE: usa `model.module.state_dict()` para remover o prefixo do DDP!)
    if rank == 0:
        out = Path("checkpoints/ddp_model.pt")
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.module.state_dict(), out)
        print(f"Modelo DDP salvo em: {out}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
