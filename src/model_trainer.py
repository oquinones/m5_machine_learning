"""Entrenamiento de cada modelo."""

import keras
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.config import RANDOM_STATE


def entrenar_modelo(nombre, modelo, X_train, y_train) -> None:
    """Entrena un modelo; la red neuronal, con validación y Early Stopping."""
    print(f"Entrenando {nombre}...")

    if nombre == "Red neuronal":
        entrenar_red_neuronal(modelo, X_train, y_train)
    else:
        modelo.fit(X_train, y_train)


def entrenar_red_neuronal(modelo_nn, X_train, y_train):
    # Separamos un 20 % del train para validación, manteniendo la proporción de clases
    X_tr_nn, X_val_nn, y_tr_nn, y_val_nn = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
    )

    # Pesos para compensar el desbalanceo: la clase 1 (cancelada) pesa más
    pesos = compute_class_weight(
        class_weight="balanced", classes=np.array([0, 1]), y=y_tr_nn
    )
    dict_class_weight = {0: pesos[0], 1: pesos[1]}

    # Callback de Early Stopping: para si la loss de validación no mejora en 10 épocas
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",  # Vigila la pérdida de validación
        patience=10,  # Nº de épocas sin mejora antes de detener el entrenamiento
        restore_best_weights=True,  # Recupera los pesos de la mejor época
    )

    # Entrenamos con un máximo de 200 épocas; el early stopping decide cuándo parar
    modelo_nn.fit(
        X_tr_nn.to_numpy(dtype="float32"),
        y_tr_nn,
        epochs=200,
        batch_size=256,
        validation_data=(X_val_nn.to_numpy(dtype="float32"), y_val_nn),
        class_weight=dict_class_weight,
        callbacks=[early_stopping],
        verbose=0,
    )
