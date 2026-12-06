"""Configuración central del proyecto.

Reúne en un único sitio las rutas, la semilla, las columnas del dataset, los
hiperparámetros de cada modelo y la métrica principal. El resto de módulos
importa de aquí, de modo que cualquier ajuste se hace en un solo lugar.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Carga el archivo .env (si existe); copiar .env.example a .env para personalizar
load_dotenv(PROJECT_ROOT / ".env")


def _env_path(name: str, default: str) -> Path:
    """Lee una ruta de una variable de entorno.

    Las rutas relativas se resuelven respecto a la raíz del proyecto, de modo
    que funcionan igual desde cualquier directorio de trabajo.
    """
    path = Path(os.getenv(name, default))
    return path if path.is_absolute() else PROJECT_ROOT / path


# ---------------------------------------------------------------------------
# Rutas (configurables vía variables de entorno)
# ---------------------------------------------------------------------------
DATA_DIR = _env_path("DATA_DIR", "data")
RAW_DATA_PATH = _env_path("RAW_DATA_PATH", "data/raw/dataset_practica_final.csv")
PROCESSED_DATA_DIR = _env_path("PROCESSED_DATA_DIR", "data/processed")
MODELS_DIR = _env_path("MODELS_DIR", "models")
OUTPUTS_DIR = _env_path("OUTPUTS_DIR", "outputs")
BEST_MODEL_PATH = _env_path("BEST_MODEL_PATH", "models/best_model.pkl")
BEST_MODEL_METADATA_PATH = _env_path(
    "BEST_MODEL_METADATA_PATH", "models/best_model.json"
)
LOGS_DIR = _env_path("LOGS_DIR", "logs")
LOG_FILE = LOGS_DIR / "m5_machine_learning.log"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOG_MAX_BYTES = 5_000_000  # tamaño máximo del archivo antes de rotar (~5 MB)
LOG_BACKUP_COUNT = 3  # número de archivos antiguos que se conservan

# ---------------------------------------------------------------------------
# Reproducibilidad y partición de los datos
# ---------------------------------------------------------------------------
RANDOM_STATE = 42  # semilla para la reproducibilidad de los experimentos
TEST_SIZE = 0.15  # fracción del total reservada para la evaluación final
VAL_SIZE = 0.15  # fracción del total usada para comparar y seleccionar modelos

# ---------------------------------------------------------------------------
# Columnas del dataset
# ---------------------------------------------------------------------------
TARGET = "is_canceled"
CLASS_LABELS = ["No cancela", "Cancela"]

# Columnas con fuga de información: describen el resultado de la reserva
# (Check-Out / Canceled / No-Show y la fecha de ese estado), que no se conoce
# en el momento de predecir.
LEAKAGE_COLUMNS = ["reservation_status", "reservation_status_date"]

# Número de países que se mantienen como categoría propia; el resto -> "Other"
TOP_N_COUNTRIES = 15
OTHER_COUNTRY = "Other"
UNKNOWN_COUNTRY = "Unknown"

MONTHS = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

# Columnas tras la ingeniería de variables (HotelFeatureEngineer)
NUMERIC_FEATURES = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_month",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "has_agent",
    "has_company",
]

CATEGORICAL_FEATURES = [
    "hotel",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "assigned_room_type",
    "deposit_type",
    "customer_type",
]

# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------
# ROC-AUC como métrica principal: no depende del umbral de decisión y es
# robusta con clases desbalanceadas (~27 % de cancelaciones).
PRIMARY_METRIC = "roc_auc"
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
DECISION_THRESHOLD = 0.5
TOP_N_FEATURES_PLOT = 20

# ---------------------------------------------------------------------------
# Hiperparámetros de los modelos
# ---------------------------------------------------------------------------
MODEL_PARAMS = {
    "logistic_regression": {
        "max_iter": 1000,
        "class_weight": "balanced",
    },
    "decision_tree": {
        "max_depth": 10,
        "min_samples_leaf": 20,
        "class_weight": "balanced",
    },
    "random_forest": {
        "n_estimators": 200,
        "min_samples_leaf": 5,
        "class_weight": "balanced",
        "n_jobs": -1,
    },
    "xgboost": {
        # n_estimators y learning_rate tomados del early stopping del notebook
        # de exploración (paró en torno a 450 árboles con learning_rate=0.1)
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "auc",
        "n_jobs": -1,
    },
    "neural_network": {
        "hidden_units": (64, 32),
        "dropout": 0.2,
        "learning_rate": 1e-3,
        "epochs": 50,
        "batch_size": 256,
        "validation_split": 0.1,
        "patience": 5,
    },
}

MODEL_NAMES = list(MODEL_PARAMS)
