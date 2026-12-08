"""Constantes del proyecto (las mismas que en el notebook)."""

from pathlib import Path

RUTA_PROYECTO = Path(__file__).resolve().parents[1]
RUTA_DATASET = RUTA_PROYECTO / "data" / "raw" / "dataset_practica_final.csv"
RUTA_MODELOS = RUTA_PROYECTO / "models"
RUTA_RESULTADOS = RUTA_PROYECTO / "outputs"

RANDOM_STATE = 42
TARGET = "is_canceled"
LOG_LEVEL = "INFO"
