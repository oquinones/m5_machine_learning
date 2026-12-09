# Informe final: predicción de cancelaciones de reservas de hotel

**Máster en Inteligencia Artificial, Cloud Computing y DevOps — Módulo 5: Machine Learning y Deep Learning**

- **Autores:** Mary del Pilar León Cubas, Orlando Quiñones y José Ángel Martínez
- **Repositorio:** <https://github.com/oquinones/m5_machine_learning>


## 1. Roles del equipo

| Integrante | Responsabilidades |
|---|---|
| **Mary del Pilar León Cubas** | Revisión del notebook: comentarios, organización y nombres de las variables del análisis exploratorio. Análisis exploratorio y preprocesado de los datos. Desarrollo de la regresión logística y del árbol de decisión. Documentación de estas tareas. |
| **Orlando Quiñones** | Organización del repositorio y gestión de dependencias. Desarrollo de Random Forest y XGBoost. Entrenamiento de los modelos y predicción con el modelo entrenado. Documentación de estas tareas. |
| **José Ángel Martínez** | Estudio del negocio para identificar variables que no están disponibles al reservar. Desarrollo de la red neuronal con Keras. Evaluación y comparación de modelos y selección del mejor. API de predicción con FastAPI e imagen Docker. Documentación de estas tareas. |

Las aportaciones de cada integrante se pueden consultar en el historial de commits del repositorio.


## 2. Justificación del problema

Las cancelaciones dificultan la planificación de un hotel. Cuando una reserva se cancela a última hora, puede resultar difícil volver a vender la habitación y el hotel pierde ingresos. Estimar el riesgo de cancelación desde el momento en que se recibe la reserva permite anticiparse y valorar medidas como aceptar reservas por encima de la capacidad disponible (*overbooking*), solicitar un depósito o enviar un recordatorio.

Planteamos, por tanto, un problema de **clasificación binaria**, es decir, una predicción con dos resultados posibles: que la reserva se cancele (`is_canceled = 1`) o que no se cancele (`is_canceled = 0`). Para ello utilizamos `dataset_practica_final.csv`, que contiene reservas reales de dos hoteles (un hotel de ciudad y un resort) y el resultado final de cada una. Entre sus variables figuran la antelación, las fechas de estancia, el número de noches y huéspedes, el país, el canal de venta, el tipo de depósito y el precio. Como el objetivo es predecir al recibir la reserva, es necesario revisar qué información está disponible en ese momento; esta revisión se explica en el apartado 3.

### Métrica principal: ROC-AUC

Elegimos ROC-AUC como métrica principal por dos motivos a la vez:

1. **El desbalanceo** (27,7 % de cancelaciones) descarta la accuracy, porque decir siempre «no se cancela» ya acierta el 72 %.
2. **El umbral todavía no está decidido.** El hotel lo fijará según el uso: *overbooking*, recordatorios... Por eso necesitábamos una métrica que comparase los modelos sin depender del umbral.

Si cambian esas condiciones, cambia la métrica adecuada. La regla general es elegir la métrica que mejor refleja qué es un buen resultado para el problema concreto:

| Situación | Métrica más adecuada | Ejemplo |
|---|---|---|
| Clases **equilibradas** y los dos errores cuestan lo mismo | **Accuracy** | Clasificar fotos de perros y gatos al 50 % |
| **Desbalanceo moderado** y el umbral se decide después | **ROC-AUC** | **Nuestro caso** |
| Lo grave es **no detectar** un positivo | **Recall** (con un mínimo de precisión) | Cribado de una enfermedad: mejor una falsa alarma que un enfermo sin detectar |
| Lo grave es **la falsa alarma** | **Precisión** (con un mínimo de recall) | Filtro de spam: es peor mandar a spam un correo importante |
| Las dos cosas importan y el umbral ya está fijado | **F1** | Un sistema que decide automáticamente con un umbral fijo |


## 3. Análisis exploratorio de datos

El análisis completo se encuentra en el notebook `notebooks/finals/evaluacion_modelos.ipynb` y en `docs/Analisis-Dataset.md`. A continuación se recogen sus principales hallazgos.

### Calidad de los datos

- El conjunto original contiene 119.390 reservas y 32 columnas, con llegadas entre 2015 y 2017.
- Se identificaron 31.994 filas duplicadas (≈ 27 %). Al no disponer de un identificador de reserva, eliminamos esas filas para evitar que registros idénticos aparecieran tanto en entrenamiento como en test. Esta decisión tiene una limitación, que se explica en el apartado 6.
- Hay valores nulos en `company` (94 %), `agent` (14 %), `country` (488) y `children` (4). Como `agent` y `company` son identificadores, los sustituimos por los indicadores `has_agent` y `has_company`, que expresan si la reserva está asociada a un agente o a una empresa.
- Se eliminaron un valor negativo de `adr` (precio medio por noche), otro de 5.400 € —cuando el siguiente valor más alto es de 510 €— y 166 reservas sin ningún huésped.
- Se identificaron 178 países. Los que representan menos del 1 % de las reservas se agruparon en la categoría «Other» para reducir el número de categorías.

### Variable objetivo

Tras la limpieza quedan 87.228 reservas, de las cuales el 27,5 % está cancelado. La tasa de cancelación es del 30,1 % en el hotel de ciudad y del 23,5 % en el resort.

Las dos clases no tienen el mismo tamaño, aunque el desbalanceo es moderado. Para mantener una proporción similar de cancelaciones en entrenamiento y test, utilizamos una partición **estratificada**. Además, todos los modelos compensan el desequilibrio entre clases mediante pesos, de modo que las cancelaciones tengan más importancia durante el aprendizaje.

### Variables relacionadas con la cancelación

Las siguientes tasas describen las relaciones observadas en los datos:

| Variable | Tasa de cancelación |
|---|---|
| Antelación (`lead_time`) | 8 % si se reserva con menos de una semana; 35 % entre 3 y 6 meses; 40 % con más de 6 meses |
| Depósito no reembolsable | 94,7 %, frente al 26,7 % sin depósito |
| Cancelaciones previas del cliente | 68 % si tiene alguna, frente al 27 % |
| Peticiones especiales | 33 % sin peticiones, 16 % con tres o más |
| Cliente repetido | 8 %, frente al 28 % de los nuevos |
| Segmento de mercado | 35 % en agencias online, 15 % en directas o agencias offline, 12 % en empresas |
| Año de llegada | 20 % en 2015, 27 % en 2016, 32 % en 2017 |

### Variables descartadas

Eliminamos las variables que revelan el resultado de la reserva, las redundantes y las que el estudio del negocio identifica como información posterior al momento de la predicción:

- **`reservation_status` y `reservation_status_date`.** Contienen el resultado de la reserva. Utilizarlas supondría una **fuga de información**: el modelo aprendería con datos que permiten conocer lo que ocurrió después, pero que no están disponibles cuando debe hacer la predicción.
- **`arrival_date_week_number`.** Es redundante con el año, el mes y el día de llegada, que permiten determinar la semana. Su correlación con el mes es de 0,995.
- **`required_car_parking_spaces` y `assigned_room_type`.** Según el estudio del negocio, se rellenan cuando el cliente llega al hotel. Por tanto, no son adecuadas para un modelo que debe predecir al recibir la reserva.

Estas dos últimas variables muestran una relación especialmente fuerte con la cancelación: ninguna de las ≈ 7.300 reservas con plaza de parking está cancelada. Además, solo se cancela el 4,7 % de las reservas cuya habitación asignada difiere de la reservada, frente al 31,3 % del resto. Son, respectivamente, la 4.ª y la 2.ª variables más correlacionadas con la cancelación.

Si las incluyéramos, el modelo podría apoyarse en información posterior a la reserva y obtener una evaluación demasiado favorable. Con ellas, XGBoost alcanzaba un AUC de ≈ 0,91, pero ese valor no representaría el rendimiento esperado al predecir en el momento de reservar. Por este motivo, las eliminamos.

También descartamos **`reserved_room_type`**, el tipo de habitación reservada. Sí se conoce al hacer la reserva, pero con la codificación one-hot crearía muchas columnas más, y quitarla apenas cambia los resultados.


## 4. Diseño del sistema

El sistema se organiza como un paquete de Python (`src/`) que reproduce el flujo del notebook. Se ejecuta mediante dos comandos: uno para entrenar y comparar los modelos y otro para predecir el riesgo de cancelación de nuevas reservas. El mejor modelo también se puede consultar a través de una API.

```text
uv run m5-train      datos → limpieza → preparación → train/test → 5 modelos → comparación → mejor modelo
uv run m5-predict    reservas nuevas → misma preparación → mejor modelo → probabilidad de cancelación
uv run uvicorn src.api:app    reservas en JSON → misma preparación → mejor modelo → probabilidad de cancelación
```

| Módulo | Función |
|---|---|
| `config.py` | Define las rutas y constantes, como la semilla aleatoria y la variable objetivo. |
| `data_loader.py` | Carga y limpia los datos y prepara las variables: tratamiento de nulos, agrupación de países, codificación one-hot y eliminación de columnas descartadas. |
| `preprocessing.py` | Divide los datos en entrenamiento y test mediante una partición estratificada 80/20 y escala las variables numéricas. |
| `models.py` | Define los cinco modelos con los mejores hiperparámetros encontrados en el notebook. |
| `model_trainer.py` | Entrena los modelos. En la red neuronal incorpora validación, Early Stopping y pesos de clase. |
| `evaluator.py` | Genera predicciones y calcula métricas, matrices de confusión, curvas ROC e importancia de variables. |
| `trainer.py` | Coordina el proceso y guarda los modelos en `models/tests/`, el mejor en `models/best_model.pkl` y los gráficos en `outputs/`. |
| `predictor.py` | Utiliza el mejor modelo para predecir nuevas reservas. |
| `api.py` | Expone el mejor modelo como API REST con FastAPI (`POST /predict`). Se puede arrancar en local o con la imagen Docker del repositorio. |

### Modelos y ajuste de hiperparámetros

Entrenamos los cinco modelos que pide el enunciado. Los **hiperparámetros** son las opciones que configuran cómo aprende cada modelo, como la profundidad de un árbol o el número de neuronas de una red.

Para los modelos de regresión logística, árbol de decisión, Random Forest y XGBoost, los elegimos en el notebook mediante `GridSearchCV`, salvo en Random Forest, donde utilizamos `RandomizedSearchCV` con 30 combinaciones. La búsqueda optimiza el AUC mediante **validación cruzada de 5 folds** sobre el conjunto de entrenamiento: los datos se dividen en cinco grupos y se alterna el grupo utilizado para validar, mientras los restantes se usan para entrenar. La arquitectura de la red neuronal se compara con un conjunto de validación fijo.

| Modelo | Hiperparámetros elegidos |
|---|---|
| Regresión logística | `C=10`, regularización L1, `class_weight="balanced"`, variables escaladas con `RobustScaler` |
| Árbol de decisión | `criterion="entropy"`, `max_depth=15`, `min_samples_split=100`, `min_samples_leaf=10`, `class_weight="balanced"` |
| Random Forest | 200 árboles, `criterion="entropy"`, `min_samples_split=10`, `max_samples=0.8`, `class_weight="balanced"` |
| XGBoost | 300 árboles, `max_depth=12`, `learning_rate=0.05`, `subsample` y `colsample_bytree` 0,8, `scale_pos_weight` |
| Red neuronal (Keras) | 256-128-64 neuronas (ReLU) con 30 % de Dropout, salida sigmoide, Adam, `binary_crossentropy`, Early Stopping y pesos de clase; variables escaladas con `StandardScaler` |

En XGBoost, `max_depth=12` ofrece el mejor resultado entre las profundidades evaluadas. Con árboles más profundos, el AUC de entrenamiento se acerca a 1, pero el de validación disminuye. Este comportamiento indica **sobreajuste**: el modelo aprende cada vez mejor los datos de entrenamiento, pero pierde capacidad para predecir datos que no ha utilizado para aprender.

En la red neuronal comparamos tres arquitecturas en validación: una red base de 64-32 neuronas, que presentaba sobreajuste; una red de 128-64-32 con Dropout; y la arquitectura elegida, de 256-128-64, más ancha y con más Dropout. El **Dropout** desactiva temporalmente parte de las neuronas durante el entrenamiento para reducir el sobreajuste. El **Early Stopping** detiene el entrenamiento cuando el resultado de validación deja de mejorar.

El escalado se ajusta únicamente con los datos de entrenamiento y después se aplica al test. Este último conjunto se reserva para la evaluación final, de modo que los resultados se calculen sobre datos que los modelos no han utilizado para aprender.


## 5. Resultados y elección final

La ejecución de `uv run m5-train` obtiene los siguientes resultados en el conjunto de test:

| Modelo | Accuracy | Precisión | Recall | F1 | **ROC-AUC** |
|---|---|---|---|---|---|
| **XGBoost** | 0,815 | 0,639 | 0,763 | 0,696 | **0,891** |
| Random Forest | 0,809 | 0,626 | 0,772 | 0,691 | 0,887 |
| Red neuronal (Keras) | 0,791 | 0,592 | 0,787 | 0,676 | 0,881 |
| Árbol de decisión | 0,764 | 0,551 | 0,792 | 0,650 | 0,858 |
| Regresión logística | 0,732 | 0,511 | 0,733 | 0,602 | 0,810 |

![Curvas ROC comparadas](../outputs/curvas_roc.png)

**Elegimos XGBoost porque obtiene el mayor ROC-AUC: 0,891.** Random Forest obtiene un resultado cercano, seguido de la red neuronal; el árbol de decisión y la regresión logística quedan claramente por detrás.

Decidimos con el ROC-AUC, y no con las otras columnas, por los dos motivos del apartado 2:

1. **Por el desbalanceo, la accuracy no sirve para elegir.** Todos los modelos superan el 72 % que se consigue diciendo siempre «no se cancela», y la accuracy no dice cuántas cancelaciones detecta cada uno.
2. **Como el umbral todavía no está decidido, precisión, recall y F1 no son definitivos.** Están calculados con un umbral de 0,5 y cambiarían con otro. Por ejemplo, el árbol de decisión tiene el mayor recall (0,792), pero no porque sea mejor modelo: con ese umbral marca más reservas como cancelación, y por eso también tiene más falsas alarmas (precisión de 0,551). El ROC-AUC compara cómo ordena cada modelo las reservas por riesgo con cualquier umbral, y ahí XGBoost es el mejor.

Además, con el umbral de 0,5 XGBoost también tiene la mejor accuracy, la mejor precisión y el mejor F1, así que las métricas secundarias no contradicen la elección.

Con el umbral de 0,5, XGBoost detecta aproximadamente el **76 % de las cancelaciones reales**: este es su recall. Su precisión es de aproximadamente el **64 %**, lo que significa que, de cada 100 reservas que señala como posibles cancelaciones, 64 se cancelan realmente. Son dos perspectivas distintas: el recall mide cuántas cancelaciones encontramos; la precisión, cuántas de nuestras alertas son correctas. Estos porcentajes corresponden al umbral elegido y no deben confundirse con el AUC.

![Matriz de confusión de XGBoost](../outputs/matriz_confusion_XGBoost.png)

Las variables con mayor importancia para XGBoost describen cómo se hizo la reserva: el tipo de depósito, el país, el segmento de mercado, el canal de venta, el tipo de cliente y las cancelaciones previas. Todas ellas se conocen al hacer la reserva.

![Variables más importantes de XGBoost](../outputs/importancia_XGBoost.png)


## 6. Reflexión crítica: limitaciones y mejoras

### Limitaciones

- **Variables que pueden cambiar después de reservar.** Además de las dos variables eliminadas por este motivo, `booking_changes` y `total_of_special_requests` pueden modificarse hasta la llegada. Por tanto, sus valores en el dataset pueden contener información posterior al momento en que se quiere predecir. Las mantuvimos porque no muestran un patrón anómalo, pero esta decisión podría hacer que el rendimiento evaluado sea superior al que se obtendría en el uso real.
- **Partición aleatoria.** La tasa de cancelación aumenta del 20 % al 32 % entre los años analizados. Al repartir aleatoriamente los datos, tanto entrenamiento como test contienen reservas de todos los periodos. Esta evaluación no reproduce por completo la situación de aprender con el pasado y predecir reservas futuras, en la que el rendimiento podría ser menor.
- **Eliminación de duplicados.** Sin un identificador de reserva no podemos determinar si las filas idénticas eran errores o reservas distintas con las mismas características, como podría ocurrir en un grupo. Al eliminarlas, podríamos haber perdido información válida.
- **Depósitos no reembolsables.** Cerca del 95 % de estas reservas se cancela, un resultado contrario a lo esperable. Una posible explicación es que correspondan a reservas de grupos que se cancelan en bloque, pero no está confirmada. El modelo aprende este patrón y no sabemos si se mantendría en otros hoteles.
- **Validación de la red neuronal.** Su arquitectura se eligió con un conjunto de validación fijo, en lugar de validación cruzada, debido al coste de entrenar varias redes.
- **Umbral fijo.** Utilizamos 0,5 para clasificar las reservas, pero el umbral adecuado depende del coste de cada tipo de error para el hotel. No disponemos de esos costes, por lo que no podemos determinar qué umbral sería el más conveniente para el negocio.

### Mejoras

- **Validar con una partición temporal.** Entrenar con 2015-2016 y evaluar con 2017 permitiría comprobar cómo se comporta el modelo al predecir un periodo posterior al utilizado para aprender.
- **Elegir el umbral con el hotel.** Habría que comparar el coste de una falsa alarma —por ejemplo, aceptar overbooking y que el cliente finalmente se presente— con el de una cancelación no detectada.
- **Ampliar la comparación de modelos.** Probar LightGBM o CatBoost y ampliar la búsqueda de hiperparámetros de XGBoost y de la red neuronal.
- **Calibrar las probabilidades.** Comprobar y ajustar las estimaciones para que, entre las reservas a las que se asigna una probabilidad de 0,7, aproximadamente el 70 % se cancele. Ordenar bien las reservas por riesgo, que es lo que evalúa el AUC, no garantiza por sí solo esta correspondencia.
- **Explicar predicciones individuales con SHAP.** Mostrar qué variables contribuyen a que una reserva concreta reciba una estimación de riesgo alta o baja.