"""
AVISO: recomendo não usar TensorFlow em projetos novos: está em desuso de modo geral
e o Google parou de dar suporte oficial. Prefira PyTorch.

TensorFlow / Keras 02 — Checkpoint + Retomada Automática no SLURM (BackupAndRestore).

Como funciona no Keras:
  - `BackupAndRestore(backup_dir=...)`: salva automaticamente pesos + otimizador + época.
    Se o SLURM pausar ou matar o job na época 4/10, basta rodar o script novamente que
    ele retoma sozinho da época 5! Ao finalizar as 10 épocas, ele limpa o backup.
  - `ModelCheckpoint(...)`: guarda sempre o MELHOR modelo (`best.keras`).
  - `CSVLogger(..., append=True)`: guarda o histórico sem apagar épocas anteriores.

Como rodar:
  python -u tensorflow/02_checkpoint_e_resume.py
"""

import os
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

ckpt_dir = Path("checkpoints/tf_resume")
ckpt_dir.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)
X = rng.normal(size=(2048, 16)).astype(np.float32)
y = (X[:, 0] + X[:, 1] > 0).astype(np.float32)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(16,)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

callbacks = [
    # 1) Retomada automática se o job cair ou for pausado pelo SLURM
    tf.keras.callbacks.BackupAndRestore(backup_dir=str(ckpt_dir / "backup")),
    # 2) Salva o melhor modelo de validação
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(ckpt_dir / "best.keras"),
        monitor="val_accuracy",
        save_best_only=True,
    ),
    # 3) Salva métricas em CSV preservando histórico entre retomadas
    tf.keras.callbacks.CSVLogger(str(ckpt_dir / "historico.csv"), append=True),
]

model.fit(X, y, batch_size=64, epochs=10, validation_split=0.2, callbacks=callbacks, verbose=2)
print(f"Concluído! Melhor modelo salvo em: {ckpt_dir / 'best.keras'}")
