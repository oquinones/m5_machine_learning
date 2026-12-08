# Evaluacion Final - Modulo 5 - Machine Learning

- **Autores:** 
    - Mary del Pilar León Cubas
    - Orlando Quiñones
    - José Angel Martínez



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
├── src/                   # Paquete principal
│   ├── config.py          # Configuración y constantes
│   ├── data_loader.py     # Carga de datos
│   ├── preprocessing.py   # Limpieza y transformación
│   ├── models.py          # Definición de modelos
│   ├── model_trainer.py   # Entrenamiento de cada modelo
│   ├── trainer.py         # Orquestación del entrenamiento
│   ├── evaluator.py       # Evaluación y métricas
│   └── predictor.py       # Predicciones con modelos entrenados
├── pyproject.toml         # Dependencias y configuración del paquete
├── ruff.toml              # Configuración del linter - PEP8
└── README.md
```



## Instalación
