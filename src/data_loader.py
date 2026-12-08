"""Carga, limpieza y preparación de los datos (copiado del notebook)."""

from typing import Any

import pandas as pd
from pandas import DataFrame

from src.config import RUTA_DATASET


def cargar_datos(ruta=RUTA_DATASET) -> DataFrame:
    """Lee el CSV de reservas."""
    return pd.read_csv(ruta)


def limpiar_datos(df):
    """Elimina duplicados y errores de registro."""
    # El dataset no tiene identificador de reserva: eliminamos las filas duplicadas
    df = df.drop_duplicates(keep="last").copy()

    # adr (precio medio por noche): un valor negativo y un máximo de 5.400 € cuando el
    # siguiente es 510 € son errores
    df = df[(df["adr"] >= 0) & (df["adr"] <= 1000)]

    # Reservas sin ningún huésped (0 adultos, 0 niños y 0 bebés)
    sin_huespedes = (df["adults"] + df["children"].fillna(0) + df["babies"]) == 0
    return df[~sin_huespedes].copy()


def paises_frecuentes(df):
    """Países con más del 1 % de las reservas; el resto se agrupará en 'Other'."""
    porcentajes = df["country"].fillna("Unknown").value_counts(normalize=True)
    return porcentajes[porcentajes > 0.01].index.tolist()


def preparar_variables(df, paises, drop_first=True) -> DataFrame:
    """Transforma las variables igual que en el notebook.

    Se usa tanto para entrenar como para predecir reservas nuevas. Al predecir se
    usa drop_first=False, porque con pocas reservas no se sabe qué categoría quitar;
    luego se dejan solo las columnas del entrenamiento.
    """
    df = df.copy()

    # Tratamiento de nulos
    df["country"] = df["country"].fillna("Unknown")
    df["agent"] = df["agent"].fillna(0)
    df["company"] = df["company"].fillna(0)
    df["children"] = df["children"].fillna(0)

    # Hotel como variable binaria: 0 = Resort Hotel, 1 = City Hotel
    df["hotel"] = df["hotel"].map({"Resort Hotel": 0, "City Hotel": 1})

    # Países poco frecuentes -> 'Other'
    df["country"] = df["country"].where(df["country"].isin(paises), "Other")

    # 'Undefined' significa lo mismo que 'SC' (sin régimen de comidas)
    df["meal"] = df["meal"].replace("Undefined", "SC")

    # agent y company son identificadores: los sustituimos por indicadores 0/1
    df["has_agent"] = (df["agent"] != 0).astype(int)
    df["has_company"] = (df["company"] != 0).astype(int)

    # Columnas que no usan los modelos:
    # - reservation_status(_date): son el resultado de la reserva (fuga de información)
    # - arrival_date_week_number: redundante con el año, el mes y el día de llegada
    # - assigned_room_type, required_car_parking_spaces: se rellenan al llegar al
    #   hotel y una reserva cancelada nunca llega (ver estudio del negocio)
    df = df.drop(
        columns=[
            "agent",
            "company",
            "reservation_status",
            "reservation_status_date",
            "arrival_date_week_number",
            "assigned_room_type",
            "required_car_parking_spaces",
        ],
        errors="ignore",
    )

    # One-hot encoding de las variables categóricas. Con drop_first=True se elimina la
    # primera categoría de cada variable, porque se deduce de las demás (todas a 0)
    columnas_one_hot = [
        "country",
        "arrival_date_month",
        "meal",
        "market_segment",
        "distribution_channel",
        "reserved_room_type",
        "deposit_type",
        "customer_type",
    ]
    return pd.get_dummies(
        df, columns=columnas_one_hot, drop_first=drop_first, dtype=int
    )


def obtener_datos_preparados() -> tuple[DataFrame, list[Any]]:
    """Dataset limpio y preparado, y la lista de países frecuentes.

    Lo usan el entrenamiento y la predicción, para preparar los datos igual.
    """
    df_hotel = limpiar_datos(cargar_datos())
    paises = paises_frecuentes(df_hotel)
    df_hotel = preparar_variables(df_hotel, paises)
    # Al quitar columnas aparecen reservas idénticas: las eliminamos también
    df_hotel = df_hotel.drop_duplicates(keep="last")
    return df_hotel, paises
