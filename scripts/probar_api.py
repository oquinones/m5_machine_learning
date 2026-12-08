"""Prueba la API de predicción con una reserva de ejemplo.

Uso: arrancar la API con `uv run uvicorn src.api:app` y, en otra terminal,
`uv run python scripts/probar_api.py`
"""

import requests

reserva = {
    "hotel": "City Hotel",
    "lead_time": 100,
    "arrival_date_year": 2015,
    "arrival_date_month": "July",
    "arrival_date_day_of_month": 2,
    "stays_in_weekend_nights": 0,
    "stays_in_week_nights": 2,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "meal": "BB",
    "country": "PRT",
    "market_segment": "Online TA",
    "distribution_channel": "TA/TO",
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "booking_changes": 0,
    "deposit_type": "No Deposit",
    "agent": 9,
    "company": None,
    "days_in_waiting_list": 0,
    "customer_type": "Transient",
    "adr": 76.5,
    "total_of_special_requests": 1,
}

respuesta = requests.post("http://127.0.0.1:8000/predict", json=[reserva], timeout=60)
print(respuesta.json())
