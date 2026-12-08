# Evaluacion Final - Modulo 5 - Machine Learning

- **Autores:** 
    - Mary del Pilar León Cubas
    - Orlando Quiñones
    - José Angel Martínez

El informe final, con el reparto de roles, el análisis exploratorio, el diseño del sistema y la reflexión sobre limitaciones y mejoras, está en [`docs/Informe-Final.pdf`](docs/Informe-Final.pdf) ([versión Markdown](docs/Informe-Final.md)).


## Descripción del problema y datos

Queremos predecir si una reserva de hotel se va a cancelar (`is_canceled`: 1 = sí, 0 = no) para que el hotel pueda anticiparse y mitigar el riesgo (mediante políticas de *overbooking*, depósitos, recordatorios o acciones de marketing dirigidas, por ejemplo). Es un problema de **clasificación binaria**: entrenamos cinco modelos (regresión logística, árbol de decisión, Random Forest, XGBoost y una red neuronal con Keras), los comparamos y nos quedamos con el mejor.

El dataset (`data/raw/dataset_practica_final.csv`) tiene 119.390 reservas de dos hoteles (un hotel de ciudad y un resort) con llegadas entre 2015 y 2017. Eliminamos los duplicados, los valores erróneos y las columnas que no se conocen al hacer la reserva: el estado final de la reserva y dos variables que se rellenan cuando el cliente llega al hotel (`assigned_room_type` y `required_car_parking_spaces`), porque delatan si la reserva se canceló. El análisis completo está en el notebook [`notebooks/finals/evaluacion_modelos.ipynb`](notebooks/finals/evaluacion_modelos.ipynb) y en [`docs/Analisis-Dataset.md`](docs/Analisis-Dataset.md).


## Estructura del proyecto

```text
m5_machine_learning/
├── data/                  # Datos (ignorado por git)
│   ├── raw/               # Datos originales (dataset_practica_final.csv)
│   └── processed/         # Datos tras el preprocesamiento
├── docs/                  # Enunciado, análisis del dataset y métricas de clasificación
├── models/                # Modelos entrenados (*.pkl ignorados; se regeneran con `uv run m5-train`)
├── notebooks/
│   ├── exploration/       # Notebooks de exploración (EDA)
│   └── finals/            # Notebooks finales
├── scripts/               # Guion de prueba de la API (probar_api.py)
├── src/                   # Paquete principal
│   ├── config.py          # Configuración y constantes
│   ├── data_loader.py     # Carga de datos
│   ├── preprocessing.py   # Limpieza y transformación
│   ├── models.py          # Definición de modelos
│   ├── model_trainer.py   # Entrenamiento de cada modelo
│   ├── trainer.py         # Orquestación del entrenamiento
│   ├── evaluator.py       # Evaluación y métricas
│   ├── predictor.py       # Predicciones con modelos entrenados
│   └── api.py             # API de predicción con FastAPI
├── pyproject.toml         # Dependencias y configuración del paquete
├── ruff.toml              # Configuración del linter - PEP8
└── README.md
```

## Instalación

Requisitos: Python 3.11 y [uv](https://docs.astral.sh/uv/). Hay que copiar el dataset en `data/raw/dataset_practica_final.csv`.

```bash
uv sync                                             # crea el entorno e instala las dependencias
uv run m5-train                                     # entrena y compara los modelos (~1 min)
uv run m5-predict reservas.csv predicciones.csv     # predice reservas nuevas con el mejor modelo
```

Sin uv: `pip install -r requirements.txt` y `pip install -e .`.

`m5-train` guarda cada modelo entrenado en `models/tests/`, el mejor en `models/best_model.pkl` y la tabla comparativa y los gráficos de cada modelo (curva ROC, matriz de confusión y variables más importantes) en `outputs/`. Los `.pkl` no se suben al repositorio (el de Random Forest ocupa unos 190 MB); se regeneran con `uv run m5-train`.

`m5-predict` recibe un CSV con las mismas columnas que el dataset original y añade la probabilidad de cancelación y la predicción. Los `.pkl` solo guardan el modelo entrenado: la preparación de los datos se vuelve a calcular a partir del dataset de `data/raw/`, así que también tiene que estar disponible para predecir.


## Endpoint

Hemos creado una API con FastAPI que hace lo mismo que `m5-predict`, así como un guion para probarla. La API responde en el endpoint <http://127.0.0.1:8000/predict> y su documentación interactiva se sirve en <http://127.0.0.1:8000/docs>.

```bash
uv run uvicorn src.api:app # Arranca el servidor
```

Para ejecutar el guion de prueba, con la API arrancada y en otra terminal:

```bash
uv run python scripts/probar_api.py
```

También se puede arrancar la API con Docker, sin instalar nada más:

```bash
docker run -p 8000:8000 joseangelmt/m5-hotel-api
```


## Resultados

**Métrica principal: ROC-AUC.** Solo el 27,7 % de las reservas se cancelan, así que la accuracy engaña (decir siempre "no cancela" ya acierta un 72 %). El AUC no depende del umbral de decisión y mide si el modelo ordena bien las reservas por riesgo de cancelación.

Resultados en test de `uv run m5-train`:

| Modelo | Accuracy | Precisión | Recall | F1 | **ROC-AUC** |
|---|---|---|---|---|---|
| **XGBoost** | 0,815 | 0,639 | 0,763 | 0,696 | **0,891** |
| Random Forest | 0,809 | 0,626 | 0,772 | 0,691 | 0,887 |
| Red neuronal (Keras) | 0,791 | 0,592 | 0,787 | 0,676 | 0,881 |
| Árbol de decisión | 0,764 | 0,551 | 0,792 | 0,650 | 0,858 |
| Regresión logística | 0,732 | 0,511 | 0,733 | 0,602 | 0,810 |

![Curvas ROC](outputs/curvas_roc.png)


## Conclusiones

- **El mejor modelo es XGBoost** (AUC 0,891), seguido muy de cerca por Random Forest y la red neuronal. Con datos tabulares los modelos de árboles suelen funcionar mejor que las redes neuronales.
- Con el umbral de 0,5 XGBoost detecta ≈ 76 % de las cancelaciones con una precisión del ≈ 64 %. El hotel puede mover el umbral según le cueste más una falsa alarma o una cancelación no detectada.
- Las limitaciones (variables que cambian después de reservar, partición aleatoria en lugar de temporal, duplicados sin identificador...) y las posibles mejoras están en el [informe final](docs/Informe-Final.pdf).
