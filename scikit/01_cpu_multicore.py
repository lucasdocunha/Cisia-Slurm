"""scikit-learn 01 — Como usar corretamente as CPUs alocadas pelo SLURM.

REGRA DE OURO:
  NUNCA use `n_jobs=-1` no SLURM! Isso tenta usar TODAS as CPUs do servidor inteiro,
  mesmo as que pertencem a outros usuários. Sempre leia `SLURM_CPUS_PER_TASK`.

Como rodar:
  python -u scikit/01_cpu_multicore.py
  # ou no SLURM:
  sbatch slurm/01_cpu.sh
"""

import os
import time

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# Lê quantas CPUs o SLURM deu para o job (padrão 4 se rodar fora do SLURM)
n_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
print(f"Usando exatamente {n_cpus} CPUs (SLURM_CPUS_PER_TASK).")

# Dados sintéticos de exemplo
X, y = make_classification(n_samples=5000, n_features=20, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

# Passa `n_jobs=n_cpus` para paralelizar apenas dentro dos núcleos alocados
t0 = time.time()
clf = RandomForestClassifier(n_estimators=200, n_jobs=n_cpus, random_state=42)
clf.fit(X_tr, y_tr)

auc = roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])
print(f"Concluído em {time.time() - t0:.2f}s | AUC no teste: {auc * 100:.2f}%")
