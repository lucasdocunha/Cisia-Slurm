"""
AVISO: recomendo não usar TensorFlow em projetos novos: está em desuso de modo geral
e o Google parou de dar suporte oficial. Prefira PyTorch.

TensorFlow / Keras 03 — Exemplo mínimo de Multi-GPU com `MirroredStrategy`.

2 detalhes importantes no TensorFlow Multi-GPU:
  1. Crie e compile o modelo SEMPRE dentro de `with strategy.scope():`.
  2. O `batch_size` é GLOBAL (ex.: 128 em 2 GPUs = 64 amostras por GPU).

Como rodar (ou via `sbatch slurm/04_multi_gpu_tensorflow.sh`):
  python -u tensorflow/03_multi_gpu.py
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf

for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

# Usa automaticamente todas as GPUs alocadas pelo SLURM
strategy = tf.distribute.MirroredStrategy()
print(f"Número de GPUs usadas pelo MirroredStrategy: {strategy.num_replicas_in_sync}")

rng = np.random.default_rng(42)
X = rng.normal(size=(2048, 16)).astype(np.float32)
y = (X[:, 0] + X[:, 1] > 0).astype(np.float32)

# Criação e compilação dentro do escopo da estratégia Multi-GPU
with strategy.scope():
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(16,)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# batch_size=128 será dividido igualmente entre as GPUs (ex.: 64 por GPU em 2 GPUs)
model.fit(X, y, batch_size=128, epochs=5, validation_split=0.2, verbose=2)
