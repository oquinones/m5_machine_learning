"""Entrenamiento de cada modelo."""


def entrenar_modelo(nombre, modelo, X_train, y_train) -> None:
    """Entrena un modelo y muestra el tiempo que tarda."""
    print(f"Entrenando {nombre}...")
    modelo.fit(X_train, y_train)
