"""
AVISO: recomendo não usar TensorFlow em projetos novos: está em desuso de modo geral
e o Google parou de dar suporte oficial. Prefira PyTorch.

TensorFlow / Keras 01 — Treino mais simples possível em 1 GPU (com memory_growth).

Como rodar:
  python -u tensorflow/01_basico_gpu.py
"""

import os

# Silencia logs C++ informativos do TensorFlow (evita encher o arquivo .err no SLURM)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf

# Faz o TensorFlow alocar memória da GPU sob demanda (boa prática em servidores compartilhados)
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)

print("GPUs disponíveis:", tf.config.list_physical_devices("GPU"))

# Dados sintéticos de exemplo
rng = np.random.default_rng(42)
X = rng.normal(size=(1024, 16)).astype(np.float32)
y = (X[:, 0] + X[:, 1] > 0).astype(np.float32)

# Modelo simples
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(16,)),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# verbose=2 imprime 1 linha limpa por época (evita barras de progresso quebradas no .out!)
model.fit(X, y, batch_size=64, epochs=5, validation_split=0.2, verbose=2)
