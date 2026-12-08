"""Flujo completo: datos -> entrenamiento -> comparación -> mejor modelo guardado."""

import joblib
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.config import RUTA_MODELOS, RUTA_RESULTADOS
from src.data_loader import obtener_datos_preparados
from src.evaluator import (
    calcular_metricas,
    dibujar_curva_roc,
    dibujar_curvas_roc,
    dibujar_importancia_variables,
    dibujar_matriz_confusion,
    importancia_variables,
    predecir,
)
from src.model_trainer import entrenar_modelo
from src.models import (
    crear_arbol_decision,
    crear_random_forest,
    crear_red_neuronal,
    crear_regresion_logistica,
    crear_xgboost,
)
from src.preprocessing import dividir_datos, escalar


def entrenar_y_comparar():
    (RUTA_MODELOS / "tests").mkdir(parents=True, exist_ok=True)
    RUTA_RESULTADOS.mkdir(exist_ok=True)

    # 1. Datos
    df_hotel, _ = obtener_datos_preparados()
    print(f"Reservas: {len(df_hotel)} | Variables: {df_hotel.shape[1] - 1}")

    X_train, X_test, y_train, y_test = dividir_datos(df_hotel)

    # La regresión logística usa RobustScaler y la red neuronal StandardScaler,
    # como en el notebook. Los árboles no necesitan escalado.
    X_train_rl, X_test_rl = escalar(X_train, X_test, RobustScaler())
    X_train_nn, X_test_nn = escalar(X_train, X_test, StandardScaler())

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    # nombre: (modelo, X_train, X_test)
    modelos = {
        "Regresión logística": (crear_regresion_logistica(), X_train_rl, X_test_rl),
        "Árbol de decisión": (crear_arbol_decision(), X_train, X_test),
        "Random Forest": (crear_random_forest(), X_train, X_test),
        "XGBoost": (crear_xgboost(scale_pos_weight), X_train, X_test),
        "Red neuronal": (crear_red_neuronal(X_train.shape[1]), X_train_nn, X_test_nn),
    }

    # Fichero en el que se guarda cada modelo entrenado (models/tests/)
    ficheros = {
        "Regresión logística": "logistic_regression.pkl",
        "Árbol de decisión": "tree.pkl",
        "Random Forest": "random_forest.pkl",
        "XGBoost": "xgboost.pkl",
        "Red neuronal": "neural_network.pkl",
    }

    # 2. Entrenamiento y evaluación de cada modelo
    resultados, probabilidades = {}, {}
    for nombre, (modelo, X_tr, X_te) in modelos.items():
        entrenar_modelo(nombre, modelo, X_tr, y_train)
        y_pred, y_proba = predecir(nombre == "Red neuronal", modelo, X_te)
        joblib.dump(modelo, RUTA_MODELOS / "tests" / ficheros[nombre])

        resultados[nombre] = calcular_metricas(nombre, y_test, y_pred, y_proba)
        probabilidades[nombre] = y_proba
        dibujar_matriz_confusion(y_test, y_pred, nombre)
        dibujar_curva_roc(y_test, y_proba, nombre)
        importancias = importancia_variables(nombre, modelo, X_tr, y_train)
        dibujar_importancia_variables(importancias, nombre)

    # 3. Comparación: la métrica principal es el ROC-AUC
    df_comparativa = pd.DataFrame(resultados).T.sort_values("ROC-AUC", ascending=False)
    print("\nComparativa de modelos (test):")
    print(df_comparativa.round(3))
    df_comparativa.round(3).to_csv(RUTA_RESULTADOS / "comparativa_modelos.csv")
    dibujar_curvas_roc(y_test, probabilidades)

    # 4. El mejor modelo se guarda aparte: es el que usa m5-predict
    mejor = df_comparativa.index[0]
    joblib.dump(modelos[mejor][0], RUTA_MODELOS / "best_model.pkl")
    print(f"\nMejor modelo: {mejor} (guardado en models/best_model.pkl)")
