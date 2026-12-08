"""Evaluación de los modelos: métricas, matriz de confusión, curvas ROC e
importancia de las variables."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, RUTA_RESULTADOS

# Los gráficos solo se guardan en ficheros: no hace falta abrir ventanas
plt.switch_backend("Agg")

TOP_N_VARIABLES = 20


def predecir(esRedNeuronal, modelo, X_test):
    """Devuelve la predicción (0/1) y la probabilidad de cancelación (clase 1)."""
    if esRedNeuronal:
        # predict de Keras devuelve directamente la probabilidad (salida de la sigmoide)
        y_proba = modelo.predict(X_test.to_numpy(dtype="float32"), verbose=0).ravel()
        # Convertimos la probabilidad en clase con un umbral de 0,5
        y_pred = (y_proba > 0.5).astype(int)
    else:
        y_pred = modelo.predict(X_test)
        y_proba = modelo.predict_proba(X_test)[:, 1]
    return y_pred, y_proba


def calcular_metricas(nombre, y_test, y_pred, y_proba):
    # Obtención de las métricas de evaluación
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # Cálculo del AUC (Area Under the Curve)
    auc = roc_auc_score(y_test, y_proba)

    print(f"\n{nombre}")
    print(f"Accuracy:  {acc:.2f}")
    print(f"Precisión: {prec:.2f}")
    print(f"Recall:    {rec:.2f}")
    print(f"F1-Score:  {f1:.2f}")
    print(f"AUC:       {auc:.2f}")

    return {
        "Accuracy": acc,
        "Precisión": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": auc,
    }


def dibujar_matriz_confusion(y_test, y_pred, nombre):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["No cancelado", "Cancelado"],
        normalize="true",
        values_format=".0%",
        ax=ax,
    )
    ax.set_title(f"Matriz de confusión - {nombre} (test)")
    fig.savefig(RUTA_RESULTADOS / f"matriz_confusion_{nombre}.png", bbox_inches="tight")
    plt.close(fig)


def dibujar_curva_roc(y_test, y_proba, nombre):
    # Curva ROC
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)

    # Punto de la curva que corresponde al umbral de 0,5
    idx_umbral = np.argmin(np.abs(thresholds - 0.5))

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.scatter(
        fpr[idx_umbral], tpr[idx_umbral], c="red", s=80, zorder=5, label="Umbral 0.5"
    )
    ax.set_xlabel("Tasa de Falsos Positivos (FPR)")
    ax.set_ylabel("Tasa de Verdaderos Positivos (TPR)")
    ax.set_title(f"Curva ROC - {nombre} (test)")
    ax.legend()
    fig.savefig(RUTA_RESULTADOS / f"curva_roc_{nombre}.png", bbox_inches="tight")
    plt.close(fig)


def dibujar_curvas_roc(y_test, probabilidades):
    # Curvas ROC de todos los modelos; el punto marca el umbral de 0,5
    fig, ax = plt.subplots(figsize=(7, 6))
    for nombre, y_proba in probabilidades.items():
        fpr, tpr, thresholds = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        (linea,) = ax.plot(fpr, tpr, label=f"{nombre} (AUC = {auc:.3f})")
        idx_umbral = np.argmin(np.abs(thresholds - 0.5))
        ax.scatter(
            fpr[idx_umbral],
            tpr[idx_umbral],
            color=linea.get_color(),
            edgecolors="black",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Aleatorio (AUC = 0.5)")
    ax.set_xlabel("Tasa de Falsos Positivos (FPR)")
    ax.set_ylabel("Tasa de Verdaderos Positivos (TPR)")
    ax.set_title("Curvas ROC comparadas (test)")
    ax.legend(loc="lower right")
    fig.savefig(RUTA_RESULTADOS / "curvas_roc.png", bbox_inches="tight")
    plt.close(fig)


def importancia_variables(nombre, modelo, X_train, y_train):
    """Top 20 de variables según su importancia en el modelo."""
    if nombre == "Regresión logística":
        # La regresión logística no tiene feature_importances_: usamos los
        # coeficientes, ordenados por valor absoluto pero conservando el signo
        coeficientes = pd.Series(modelo.coef_[0], index=X_train.columns)
        orden = coeficientes.abs().sort_values(ascending=False).index
        return coeficientes.reindex(orden).head(TOP_N_VARIABLES)

    if nombre == "Red neuronal":
        return importancia_por_permutacion(modelo, X_train, y_train)

    return (
        pd.Series(modelo.feature_importances_, index=X_train.columns)
        .sort_values(ascending=False)
        .head(TOP_N_VARIABLES)
    )


def importancia_por_permutacion(modelo_nn, X_train, y_train):
    # La red neuronal no tiene feature_importances_: desordenamos cada variable y
    # medimos cuánto cae el AUC. Usamos la misma validación que en el entrenamiento
    _, X_val_nn, _, y_val_nn = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
    )
    X_val_nn = X_val_nn.to_numpy(dtype="float32")
    rng = np.random.default_rng(RANDOM_STATE)

    auc_base = roc_auc_score(
        y_val_nn, modelo_nn.predict(X_val_nn, batch_size=4096, verbose=0).ravel()
    )

    caidas_auc = {}
    for j, variable in enumerate(X_train.columns):
        caidas = []
        for _ in range(3):
            X_permutado = X_val_nn.copy()
            X_permutado[:, j] = rng.permutation(X_permutado[:, j])
            y_proba = modelo_nn.predict(X_permutado, batch_size=4096, verbose=0).ravel()
            caidas.append(auc_base - roc_auc_score(y_val_nn, y_proba))
        caidas_auc[variable] = np.mean(caidas)

    return pd.Series(caidas_auc).sort_values(ascending=False).head(TOP_N_VARIABLES)


def dibujar_importancia_variables(importancias, nombre):
    # Invertimos el orden para que la más importante salga arriba
    importancias = importancias[::-1]
    valores = importancias.to_numpy()

    fig, ax = plt.subplots(figsize=(10, 7))
    if nombre == "Regresión logística":
        # Rojo: aumenta la probabilidad de cancelar; azul: la reduce
        colores = ["tab:red" if c > 0 else "tab:blue" for c in valores]
        ax.axvline(0, color="grey", linewidth=1)
        ax.set_xlabel("Coeficiente (rojo: aumenta la probabilidad de cancelar)")
    elif nombre == "Red neuronal":
        colores = "steelblue"
        ax.set_xlabel("Caída del AUC en validación al desordenar la variable")
    else:
        colores = "steelblue"
        ax.set_xlabel("Importancia")
    ax.barh(importancias.index, valores, color=colores)
    ax.set_title(f"Top {TOP_N_VARIABLES} variables más importantes - {nombre}")
    fig.savefig(RUTA_RESULTADOS / f"importancia_{nombre}.png", bbox_inches="tight")
    plt.close(fig)
