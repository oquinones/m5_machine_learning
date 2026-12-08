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
| Etiquetas contradictorias | 290 parejas de reservas (580 filas, ≈0,7 % del dataset limpio) con las mismas variables y distinto `is_canceled` |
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
1. **Redundancia:** `reservation_status` y `reservation_status_date` revelan el resultado de la reserva. Hay que excluirlas si el objetivo es predecir `is_canceled`.
2. **Duplicados:** conviene revisar si los 31.994 duplicados son reservas legítimas idénticas o errores. El dataset no tiene identificador de reserva.
3. **Nulos:** `company` tiene demasiados nulos para usarse tal cual. Se puede convertir en un indicador binario. `agent` y `country` pueden imputarse con una categoría "desconocido".
4. **Atípicos:** hay que tratar `adr` negativo o extremo, y las reservas con 0 adultos o más de 10 personas.
5. **Muestra desbalanceada:** 63/37. Es manejable, pero conviene estratificar la partición y evaluar con métricas como F1 o AUC.
6. **Valores `Undefined`:** se pueden agrupar con los nulos o tratar como una categoría propia.
7. **Variables que no se conocen al hacer la reserva:** el modelo se usa al recibir la reserva, pero algunas columnas se rellenan cuando el cliente llega al hotel, y una reserva cancelada nunca llega. Por eso delatan el resultado (fuga de información), aunque su correlación con `is_canceled` sea baja (≈ −0,2):
   - `required_car_parking_spaces`: **ninguna** de las 7.306 reservas con plaza de parking está cancelada, frente al 29,8 % del resto. La plaza se registra al llegar.
   - `assigned_room_type`: cuando la habitación asignada es distinta de la reservada (12.984 reservas) solo se cancela el 4,7 %, frente al 31,3 % del resto. Las pocas excepciones son *no-shows* y cancelaciones de última hora: la habitación se asigna al llegar o en los días previos.

   Además, son de las variables con más peso. Estas son las seis más correlacionadas con la cancelación (en valor absoluto), con `room_changed` = `assigned_room_type` distinta de `reserved_room_type`:

   | Posición | Variable | Correlación con `is_canceled` |
   |---|---|---|
   | 1 | `market_segment_Online TA` | +0,212 |
   | 2 | **`room_changed`** | **−0,211** |
   | 3 | `lead_time` | +0,185 |
   | 4 | **`required_car_parking_spaces`** | **−0,185** |
   | 5 | `deposit_type_Non Refund` | +0,164 |
   | 6 | `distribution_channel_TA/TO` | +0,152 |

   El cambio de habitación es la segunda variable más correlacionada y la plaza de parking la cuarta: el modelo se apoyaría en ellas como dos de sus principales pistas, con información que solo existe cuando el cliente llega. 
8. **Variables redundantes:** `arrival_date_week_number` no aporta información nueva y no se usa en los modelos.
9.  **Resto de variables:** las otras columnas se conocen al hacer la reserva y se usan, salvo `agent` y `company`, que se sustituyen por los indicadores `has_agent` y `has_company` (punto 3), y `reserved_room_type`, que no se usa porque con el one-hot encoding crearía muchas columnas más.

