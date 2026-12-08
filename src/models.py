"""Modelos con los mejores hiperparámetros encontrados."""

import keras
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import RANDOM_STATE


def crear_regresion_logistica():
    # Mejores hiperparámetros del GridSearchCV: C=10 y regularización L1
    # (l1_ratio=1 equivale a penalty="l1", obsoleto desde scikit-learn 1.8)
    return LogisticRegression(
        C=10,
        l1_ratio=1,
        solver="liblinear",
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


def crear_arbol_decision():
    # Mejores hiperparámetros del GridSearchCV
    return DecisionTreeClassifier(
        criterion="entropy",
        max_depth=15,
        min_samples_split=100,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


def crear_random_forest():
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


def crear_xgboost(scale_pos_weight):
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


def crear_red_neuronal(n_variables):
    # Red elegida en el notebook: 256-128-64 con un 30 % de Dropout
    keras.utils.set_random_seed(RANDOM_STATE)
    modelo_nn = keras.Sequential(
        [
            keras.Input(shape=(n_variables,)),
            keras.layers.Dense(256, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(128, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    modelo_nn.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )
    return modelo_nn
