# Evaluacion Final - Modulo 5 - Machine Learning

- **Autores:** 
    - José Angel Martínez
    - Mary León Cubas
    - Orlando Quiñones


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
