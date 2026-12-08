"""División en train/test y escalado."""

from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, TARGET

# Variables numéricas que se escalan para la regresión logística y la red neuronal
cols_a_escalar = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "adr",
    "total_of_special_requests",
]


def dividir_datos(df):
    """Train/test 80/20 estratificado: para mantener la proporción de cancelaciones."""
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)


def escalar(X_train, X_test, scaler):
    """Ajustamos el escalador solo con train y lo aplicamos a train y test."""
    X_train_sc, X_test_sc = X_train.copy(), X_test.copy()
    X_train_sc[cols_a_escalar] = scaler.fit_transform(X_train[cols_a_escalar])
    X_test_sc[cols_a_escalar] = scaler.transform(X_test[cols_a_escalar])
    return X_train_sc, X_test_sc
