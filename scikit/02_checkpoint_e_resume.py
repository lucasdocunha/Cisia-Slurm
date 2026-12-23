"""scikit-learn 02 — Como salvar checkpoint (joblib) e retomar se o job parar no SLURM.

Mostra como salvar o progresso de uma validação cruzada (fold por fold) de forma atômica:
  - Se o SLURM parar no fold 3/5, ao rodar novamente os folds 1 e 2 são pulados!

Como rodar (rode 2 vezes seguidas para ver os folds já prontos sendo pulados!):
  python -u scikit/02_checkpoint_e_resume.py
"""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

n_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt-dir", type=str, default="checkpoints/sklearn_folds")
ckpt_dir = Path(parser.parse_args().ckpt_dir)
ckpt_dir.mkdir(parents=True, exist_ok=True)


def salvar_joblib_atomico(objeto, destino: Path) -> None:
    tmp = destino.with_suffix(".joblib.tmp")
    joblib.dump(objeto, tmp)
    os.replace(tmp, destino)


X, y = make_classification(n_samples=4000, n_features=20, random_state=42)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

aucs = []
for fold, (tr, va) in enumerate(skf.split(X, y), start=1):
    modelo_path = ckpt_dir / f"fold_{fold}.joblib"
    metrica_path = ckpt_dir / f"fold_{fold}.json"

    # Se este fold já foi salvo antes de uma queda/pausa, só carrega a métrica e pula!
    if modelo_path.exists() and metrica_path.exists():
        auc = json.loads(metrica_path.read_text())["auc"]
        aucs.append(auc)
        print(f"Fold {fold}/5 já estava salvo (pulado) | AUC = {auc * 100:.2f}%")
        continue

    clf = RandomForestClassifier(n_estimators=150, n_jobs=n_cpus, random_state=42 + fold)
    clf.fit(X[tr], y[tr])
    auc = float(roc_auc_score(y[va], clf.predict_proba(X[va])[:, 1]))
    aucs.append(auc)

    # Salva modelo e métrica do fold imediatamente (atômico)
    salvar_joblib_atomico(clf, modelo_path)
    metrica_path.write_text(json.dumps({"fold": fold, "auc": auc}))
    print(f"Fold {fold}/5 treinado e salvo | AUC = {auc * 100:.2f}%")

print(f"Média final (5 folds): {np.mean(aucs) * 100:.2f} ± {np.std(aucs, ddof=1) * 100:.2f}%")
