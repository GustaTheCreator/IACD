FROM python:3.11-slim

WORKDIR /app

# Instalar dependências (o analytics consumer não usa Spark)
RUN pip install --no-cache-dir "kafka-python>=2.2,<3" requests influxdb-client

# Copiar projeto inteiro
COPY . .

ENV PYTHONPATH=/app:/app/src

# Rodar analytics consumer
CMD ["python", "src/spark/analytics_consumer.py"]
