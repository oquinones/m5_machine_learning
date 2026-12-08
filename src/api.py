"""API para predecir cancelaciones con el mejor modelo guardado.

Uso: uv run uvicorn src.api:app  (documentación interactiva en http://127.0.0.1:8000/docs)
"""

import pandas as pd
from fastapi import FastAPI

from src.predictor import predecir_dataframe

app = FastAPI()


@app.post("/predict")
def predict(reservas: list[dict]):
    # Cada reserva lleva las mismas columnas que el CSV de m5-predict
    resultado = predecir_dataframe(pd.DataFrame(reservas))
    columnas = ["probabilidad_cancelacion", "prediccion_cancela"]
    return resultado[columnas].to_dict(orient="records")
