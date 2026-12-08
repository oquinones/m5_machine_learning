"""
Predicción de reservas nuevas con el mejor modelo guardado.

Uso: uv run m5-predict reservas.csv predicciones.csv
"""

import sys

import joblib
import keras
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.config import RUTA_MODELOS
from src.data_loader import cargar_datos, obtener_datos_preparados, preparar_variables
from src.evaluator import predecir
from src.preprocessing import dividir_datos, escalar


def predecir_dataframe(reservas):
    """Añade a las reservas la probabilidad y la predicción de cancelación."""
    modelo = joblib.load(RUTA_MODELOS / "best_model.pkl")

    # Recalculamos lo mismo que al entrenar: países frecuentes y columnas de X_train
    df_hotel, paises = obtener_datos_preparados()
    X_train, _, _, _ = dividir_datos(df_hotel)

    # Las reservas nuevas pasan por las mismas transformaciones y se quedan con las
    # mismas columnas que X_train, en el mismo orden
    X = preparar_variables(reservas, paises, drop_first=False)
    X = X.reindex(columns=X_train.columns, fill_value=0)

    # El escalado depende del modelo, como al entrenar
    esRedNeuronal = False
    if isinstance(modelo, LogisticRegression):
        _, X = escalar(X_train, X, RobustScaler())
    elif isinstance(modelo, keras.Model):
        esRedNeuronal = True
        _, X = escalar(X_train, X, StandardScaler())

    y_pred, y_proba = predecir(esRedNeuronal, modelo, X)
    reservas["probabilidad_cancelacion"] = y_proba.astype(float).round(4)
    reservas["prediccion_cancela"] = y_pred
    return reservas


def predecir_reservas(ruta_entrada, ruta_salida) -> None:
    """Predice la probabilidad de cancelación de reservas nuevas
    y guarda el resultado en un CSV"""
    reservas = predecir_dataframe(cargar_datos(ruta_entrada))
    reservas.to_csv(ruta_salida, index=False)
    print(f"{len(reservas)} predicciones guardadas en {ruta_salida}")


def main() -> None:
    predecir_reservas(sys.argv[1], sys.argv[2])
