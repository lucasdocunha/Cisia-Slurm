"""PyTorch 01 — Treino mais simples possível em 1 GPU (com fallback para CPU).

Como rodar:
  python -u pytorch/01_basico_gpu.py
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 1) Escolhe automaticamente a GPU que o SLURM alocou (ou CPU se não houver GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando dispositivo: {device}")

# 2) Dados sintéticos de exemplo (troque pelo seu Dataset real)
X = torch.randn(1024, 16)
y = (X[:, 0] + X[:, 1] > 0).long()
loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)

# 3) Modelo simples + otimizador + função de perda
model = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 2)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# 4) Loop de treino (usando bfloat16 quando disponível para evitar NaN de FP16)
use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
for epoch in range(1, 6):
    model.train()
    loss_total = 0.0
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()
        loss_total += loss.item()
    print(f"Época {epoch}/5 | Loss média: {loss_total / len(loader):.4f}")
