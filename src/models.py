"""Modelos con los mejores hiperparámetros encontrados en el notebook."""

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.config import RANDOM_STATE


def crear_random_forest() -> RandomForestClassifier:
    # Mejores hiperparámetros del RandomizedSearchCV (30 combinaciones)
    return RandomForestClassifier(
        n_estimators=200,
        criterion="entropy",
        max_depth=None,
        min_samples_split=10,
        min_samples_leaf=1,
        max_samples=0.8,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def crear_xgboost(scale_pos_weight) -> XGBClassifier:
    # Mejores hiperparámetros del GridSearchCV. scale_pos_weight compensa el
    # desbalanceo: nº de no cancelaciones / nº de cancelaciones del train
    return XGBClassifier(
        n_estimators=300,
        max_depth=12,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
