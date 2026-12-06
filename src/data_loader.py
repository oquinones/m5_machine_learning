"""Carga, limpieza y partición del dataset de reservas de hotel.

Aquí solo se hacen las operaciones que necesitan ver el dataset completo
(eliminar duplicados, filtrar filas erróneas, quitar columnas con fuga y
dividir en train / validación / test). Las transformaciones fila a fila
(nulos, codificación de variables...) viven en `preprocessing.py`, dentro del
Pipeline, para que se apliquen igual en entrenamiento y en inferencia.
"""

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    LEAKAGE_COLUMNS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET,
    TEST_SIZE,
    VAL_SIZE,
)

logger = logging.getLogger(__name__)


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Lee el CSV original de reservas.

    Args:
        path: Ruta al fichero CSV.

    Returns:
        DataFrame con los datos sin modificar.

    Raises:
        FileNotFoundError: Si el fichero no existe.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No se encuentra el dataset en {path}")

    df = pd.read_csv(path)
    logger.info("Dataset cargado: %d filas x %d columnas", *df.shape)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Limpia el dataset a nivel global.

    - Elimina las columnas con fuga de información (`LEAKAGE_COLUMNS`).
    - Elimina filas duplicadas (conservando la última aparición).
    - Elimina filas con precio medio por noche (`adr`) negativo.

    Las columnas con fuga se quitan antes de buscar duplicados: hay reservas
    idénticas que solo difieren en `reservation_status(_date)`, y si se
    deduplicara antes seguirían duplicadas en el resultado (y podrían caer a la
    vez en train y en test).

    Args:
        df: DataFrame original.

    Returns:
        Nuevo DataFrame limpio (el original no se modifica).
    """
    n_initial = len(df)

    df_clean = df.drop(columns=LEAKAGE_COLUMNS, errors="ignore")

    df_clean = df_clean.drop_duplicates(keep="last")
    n_duplicates = n_initial - len(df_clean)

    df_clean = df_clean[df_clean["adr"] >= 0]
    n_negative_adr = n_initial - n_duplicates - len(df_clean)

    logger.info(
        "Limpieza: %d duplicados y %d filas con adr negativo eliminados -> %d filas",
        n_duplicates,
        n_negative_adr,
        len(df_clean),
    )
    return df_clean.reset_index(drop=True)


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Divide los datos en train, validación y test de forma estratificada.

    - train: para entrenar los modelos.
    - validación: para compararlos y elegir el mejor.
    - test: solo para la evaluación final del modelo elegido.

    Args:
        df: DataFrame limpio que incluye la columna objetivo.
        test_size: Fracción del total destinada a test.
        val_size: Fracción del total destinada a validación.
        random_state: Semilla para que la partición sea reproducible.

    Returns:
        Tupla (X_train, X_val, X_test, y_train, y_val, y_test).
    """
    X = df.drop(columns=TARGET)
    y = df[TARGET]

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    # val_size se expresa sobre el total: se reescala al conjunto restante
    val_fraction = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_fraction,
        random_state=random_state,
        stratify=y_train_val,
    )

    for name, y_part in [("train", y_train), ("val", y_val), ("test", y_test)]:
        logger.info(
            "Partición %-5s: %6d filas | %.2f%% cancelaciones",
            name,
            len(y_part),
            100 * y_part.mean(),
        )
    return X_train, X_val, X_test, y_train, y_val, y_test
