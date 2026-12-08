FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY models/best_model.pkl ./models/
COPY data/raw/dataset_practica_final.csv ./data/raw/

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0"]
