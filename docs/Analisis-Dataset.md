# Informe de datos: `data/raw`

## Archivos analizados
Solo hay un CSV en `./data/raw`: `dataset_practica_final.csv` (≈16,9 MB).

- **Filas:** 119.390
- **Columnas:** 32
- **Contenido:** reservas de dos hoteles (City Hotel y Resort Hotel). Fechas de llegada de 2015 a 2017. Fechas de estado de reserva del 2014-10-17 al 2017-09-14.

## Calidad de datos
| Aspecto | Hallazgo |
|---|---|
| Nulos (`NULL`/`NA`) | `company`: 112.593 (94,3 %), `agent`: 16.340 (13,7 %), `country`: 488, `children`: 4 |
| Duplicados exactos | 31.994 filas (≈26,8 %) |
| Duplicados al quitar las columnas con fuga | 258 filas más, que solo difieren en `reservation_status` o `reservation_status_date` |
| Etiquetas contradictorias | 265 parejas de reservas (530 filas, ≈0,6 % del dataset limpio) con las mismas variables y distinto `is_canceled` |
| `adr` ≤ 0 | 1.960 filas (mínimo −6,38) |
| `adults` = 0 | 403 filas |
| Valores atípicos | `adr` máx. 5.400; `adults` máx. 55; `lead_time` máx. 737; `children` y `babies` máx. 10 |
| Categorías `Undefined` | `meal` (1,0 %), `market_segment` y `distribution_channel` (casi 0 %) |

## Variable objetivo: `is_canceled`
- Canceladas: **37 %**. No canceladas: 63 %.
- City Hotel (79.330 reservas): **41,7 %** de cancelación.
- Resort Hotel (40.060 reservas): **27,8 %** de cancelación.

## Resumen numérico
| Variable | Media | Mediana | Mín. | Máx. |
|---|---|---|---|---|
| `lead_time` | 104,0 | 69 | 0 | 737 |
| `stays_in_weekend_nights` | 0,93 | 1 | 0 | 19 |
| `stays_in_week_nights` | 2,50 | 2 | 0 | 50 |
| `adults` | 1,86 | 2 | 0 | 55 |
| `children` | 0,10 | 0 | 0 | 10 |
| `babies` | 0,01 | 0 | 0 | 10 |
| `booking_changes` | 0,22 | 0 | 0 | 21 |
| `days_in_waiting_list` | 2,32 | 0 | 0 | 391 |
| `adr` | 101,8 | 94,6 | −6,38 | 5.400 |

## Variables categóricas (proporciones principales)
- **hotel:** City 66,4 %, Resort 33,6 %.
- **arrival_date_year:** 2016 47,5 %, 2017 34,1 %, 2015 18,4 %.
- **meal:** BB 77,3 %, HB 12,1 %, SC 8,9 %, Undefined 1,0 %, FB 0,7 %.
- **market_segment:** Online TA 47,3 %, Offline TA/TO 20,3 %, Groups 16,6 %, Direct 10,6 %, Corporate 4,4 %.
- **distribution_channel:** TA/TO 82,0 %, Direct 12,3 %, Corporate 5,6 %.
- **deposit_type:** No Deposit 87,6 %, Non Refund 12,2 %, Refundable 0,1 %.
- **customer_type:** Transient 75,1 %, Transient-Party 21,0 %, Contract 3,4 %, Group 0,5 %.
- **reservation_status:** Check-Out 63 %, Canceled 36 %, No-Show 1 %.
- **country:** 178 países. Los más frecuentes son PRT (48.590), GBR (12.129), FRA (10.415), ESP (8.568) y DEU (7.287).

## Observaciones y recomendaciones
1. **Fuga de información:** `reservation_status` y `reservation_status_date` revelan el resultado de la reserva. Hay que excluirlas si el objetivo es predecir `is_canceled`.
2. **Duplicados:** conviene revisar si los 31.994 duplicados son reservas legítimas idénticas o errores. El dataset no tiene identificador de reserva.
3. **Nulos:** `company` tiene demasiados nulos para usarse tal cual. Se puede convertir en un indicador binario. `agent` y `country` pueden imputarse con una categoría "desconocido".
4. **Atípicos:** hay que tratar `adr` negativo o extremo, y las reservas con 0 adultos o más de 10 personas.
5. **Desbalance moderado:** 63/37. Es manejable, pero conviene estratificar la partición y evaluar con métricas como F1 o AUC.
6. **Valores `Undefined`:** se pueden agrupar con los nulos o tratar como una categoría propia.
7. **Etiquetas contradictorias:** tras la limpieza quedan 265 parejas de reservas idénticas en todas las variables predictoras, en las que una se cancela y la otra no. No son duplicados: dos reservas iguales pueden tener resultados distintos. **Se mantienen** en el dataset por tres motivos: son reservas reales, eliminarlas ocultaría la incertidumbre propia del problema y su peso es muy pequeño (≈0,6 %). En consecuencia:
   - Ningún modelo puede acertar ambas filas de una pareja, lo que fija un pequeño límite al rendimiento alcanzable.
   - Algunas parejas quedan repartidas entre train, validación y test. Como sus etiquetas son opuestas, no inflan las métricas.

## Limpieza aplicada (`src/data_loader.py`)
`clean_data()` aplica estos pasos en orden:

1. Quita las columnas con fuga (`reservation_status`, `reservation_status_date`).
2. Elimina los duplicados: 32.252 filas, es decir, los 31.994 exactos más los 258 que aparecen al quitar esas columnas. Por eso las columnas se quitan antes de deduplicar.
3. Elimina las filas con `adr` negativo: 1 fila.

El resultado son **87.137 filas**, con un 27,3 % de cancelaciones. Se dividen de forma estratificada en train, validación y test (70/15/15): 60.995, 13.071 y 13.071 filas.
