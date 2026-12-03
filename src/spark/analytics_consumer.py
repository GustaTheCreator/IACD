"""
Analytics Consumer - Processa dados do Kafka em batches (cliente kafka-python, sem Spark)
Faz agregações e análises estatísticas
Publica resultados no Kafka e InfluxDB
"""

import os
import json
import time
import sys
import requests
from datetime import datetime
from kafka import KafkaConsumer, KafkaProducer
from kafka.errors import NoBrokersAvailable
from influxdb_client.client.influxdb_client import InfluxDBClient
from influxdb_client.client.write.point import Point
from influxdb_client.client.write_api import SYNCHRONOUS
from pathlib import Path

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_TOPIC_INPUT,
    BATCH_SIZE,
    BATCH_TIMEOUT,
    API_URL,
    INFLUXDB_BUCKET
)
from utils import create_influxdb_client

# Configurações
KAFKA_GROUP_ID = "spark-analytics-group"

influx_client = None
kafka_producer = None
batch_counter = 0
total_rows_processed = 0


def init_influxdb():
    """Inicializa cliente InfluxDB"""
    global influx_client
    influx_client = create_influxdb_client()
    return influx_client is not None


def init_kafka_producer():
    """Inicializa produtor Kafka para analytics"""
    global kafka_producer
    try:
        kafka_producer = KafkaProducer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS.split(','),
            value_serializer=lambda v: json.dumps(v).encode('utf-8')
        )
        print("Kafka Producer (Analytics) conectado")
        return True
    except Exception as e:
        print(f"Kafka Producer não disponível: {e}")
        kafka_producer = None
    return False


def call_prediction_api(patient_data):
    """Chama API de predição"""
    try:
        features = {
            "age": int(patient_data['age']),
            "sex": int(patient_data['sex']),
            "cp": int(patient_data['cp']),
            "trestbps": int(patient_data['trestbps']),
            "chol": int(patient_data['chol']),
            "fbs": int(patient_data['fbs']),
            "restecg": int(patient_data['restecg']),
            "thalach": int(patient_data['thalach']),
            "exang": int(patient_data['exang']),
            "oldpeak": float(patient_data['oldpeak']),
            "slope": int(patient_data['slope']),
            "ca": int(patient_data['ca']),
            "thal": int(patient_data['thal'])
        }
        
        response = requests.post(f"{API_URL}/predict", json=features, timeout=5)
        
        if response.status_code == 200:
            result = response.json()
            return {
                "has_disease": result['prediction'] == 1,
                "probability": result['confianca']
            }
    except Exception as e:
        print(f"Erro ao chamar API: {e}")
    
    return None


def save_aggregation_to_influxdb(agg_data):
    """Salva estatísticas agregadas no InfluxDB"""
    global influx_client
    if not influx_client:
        return
    
    try:
        write_api = influx_client.write_api(write_options=SYNCHRONOUS)
        
        point = Point("spark_analytics") \
            .tag("source", "Spark") \
            .tag("batch_type", "aggregated") \
            .field("batch_id", agg_data['batch_id']) \
            .field("total_patients", agg_data['total_patients']) \
            .field("disease_detected_count", agg_data['disease_detected_count']) \
            .field("disease_rate_percentage", float(agg_data['disease_rate_percentage'])) \
            .field("average_confidence", float(agg_data['average_confidence'])) \
            .field("average_age", float(agg_data['average_age'])) \
            .field("average_heart_rate", float(agg_data['average_heart_rate'])) \
            .field("average_cholesterol", float(agg_data['average_cholesterol'])) \
            .time(datetime.utcnow())
        
        write_api.write(bucket=INFLUXDB_BUCKET, record=point)
        
    except Exception as e:
        print(f"Erro ao salvar analytics no InfluxDB: {e}")


def save_spark_metrics_to_influxdb(batch_id, row_count, processing_time_ms):
    """Salva métricas operacionais do Spark no InfluxDB"""
    global influx_client, total_rows_processed, batch_counter
    if not influx_client:
        return
    
    try:
        write_api = influx_client.write_api(write_options=SYNCHRONOUS)
        
        # Atualizar totais
        total_rows_processed += row_count
        
        # Calcular throughput (rows/sec)
        throughput_rows_per_sec = (row_count / (processing_time_ms / 1000)) if processing_time_ms > 0 else 0
        
        point = Point("spark_metrics") \
            .tag("source", "SparkStreaming") \
            .field("batch_id", batch_id) \
            .field("input_rows", row_count) \
            .field("processing_time_ms", processing_time_ms) \
            .field("throughput_rows_per_sec", throughput_rows_per_sec) \
            .field("total_batches_processed", batch_counter) \
            .field("total_rows_processed", total_rows_processed) \
            .time(datetime.utcnow())
        
        write_api.write(bucket=INFLUXDB_BUCKET, record=point)
        
    except Exception as e:
        print(f"Erro ao salvar métricas Spark no InfluxDB: {e}")


def publish_to_kafka_analytics(agg_data):
    """Publica estatísticas agregadas no tópico Kafka de analytics"""
    global kafka_producer
    if not kafka_producer:
        return
    
    try:
        kafka_producer.send('heart-disease-analytics', value=agg_data)
        kafka_producer.flush()
    except Exception as e:
        print(f"Erro ao publicar no Kafka: {e}")


def process_batch(batch):
    """Processa um batch de mensagens e gera analytics"""
    global batch_counter
    batch_counter += 1
    
    batch_start_time = time.time()
    
    print(f"\n{'='*80}")
    print(f"Processando Batch #{batch_counter} (Spark Analytics)")
    print(f"{'='*80}")
    
    if not batch:
        print("Batch vazio")
        print(f"{'='*80}\n")
        return
    
    count = len(batch)
    print(f"Analisando {count} pacientes...")
    
    # Extrair dados
    ages = [msg['age'] for msg in batch]
    heart_rates = [msg['thalach'] for msg in batch]
    cholesterols = [msg['chol'] for msg in batch]
    
    # Fazer predições
    predictions = []
    disease_count = 0
    total_confidence = 0
    
    for patient_data in batch:
        prediction = call_prediction_api(patient_data)
        if prediction is None:
            continue  # sem resposta da API: não conta como "sem doença"
        predictions.append(prediction)
        
        if prediction['has_disease']:
            disease_count += 1
        total_confidence += prediction['probability']
    
    if not predictions:
        print("Nenhuma predição obtida para este batch")
        return
    count = len(predictions)

    # Calcular estatísticas
    disease_rate = (disease_count / count) * 100 if count > 0 else 0
    avg_confidence = (total_confidence / count) if count > 0 else 0
    avg_age = sum(ages) / len(ages) if ages else 0
    avg_heart_rate = sum(heart_rates) / len(heart_rates) if heart_rates else 0
    avg_cholesterol = sum(cholesterols) / len(cholesterols) if cholesterols else 0
    
    # Criar payload agregado
    aggregated_data = {
        "batch_id": batch_counter,
        "timestamp": datetime.utcnow().isoformat(),
        "total_patients": count,
        "disease_detected_count": disease_count,
        "disease_rate_percentage": disease_rate,
        "average_confidence": avg_confidence,
        "average_age": avg_age,
        "average_heart_rate": avg_heart_rate,
        "average_cholesterol": avg_cholesterol,
        "source": "Spark_Analytics"
    }
    
    # Salvar agregação no InfluxDB
    save_aggregation_to_influxdb(aggregated_data)
    
    # Publicar no Kafka
    publish_to_kafka_analytics(aggregated_data)
    
    # Calcular tempo de processamento e salvar métricas
    processing_time_ms = (time.time() - batch_start_time) * 1000
    save_spark_metrics_to_influxdb(batch_counter, count, processing_time_ms)
    
    # Exibir resumo
    print(f"\nESTATÍSTICAS DO BATCH:")
    print(f"   Total Pacientes: {count}")
    print(f"   Com Doença: {disease_count} ({disease_rate:.1f}%)")
    print(f"   Sem Doença: {count - disease_count} ({100-disease_rate:.1f}%)")
    print(f"   Confiança Média: {avg_confidence:.1%}")
    print(f"   Idade Média: {avg_age:.1f} anos")
    print(f"   Freq. Cardíaca Média: {avg_heart_rate:.0f} bpm")
    print(f"   Colesterol Médio: {avg_cholesterol:.0f} mg/dL")
    print(f"   Analytics salvos no InfluxDB e Kafka")
    print(f"   Tempo processamento: {processing_time_ms:.2f} ms")
    
    print(f"\n{'='*80}")
    print(f"Batch #{batch_counter} processado - {count} registros analisados")
    print(f"{'='*80}\n")


def create_consumer(max_retries=12, retry_interval=5):
    """Cria o consumer, esperando que o Kafka arranque"""
    for attempt in range(max_retries):
        try:
            return KafkaConsumer(
                KAFKA_TOPIC_INPUT,
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS.split(','),
                group_id=KAFKA_GROUP_ID,
                value_deserializer=lambda m: json.loads(m.decode('utf-8')),
                auto_offset_reset='latest',
                enable_auto_commit=True
            )
        except NoBrokersAvailable:
            print(f"Tentativa {attempt + 1}/{max_retries}: Aguardando Kafka...")
            time.sleep(retry_interval)
    raise Exception("Não foi possível conectar ao Kafka")


def main():
    """Função principal"""
    print("Iniciando Spark Analytics Consumer...")
    print(f"Kafka: {KAFKA_BOOTSTRAP_SERVERS}")
    print(f"Tópico Input: {KAFKA_TOPIC_INPUT}")
    print(f"Tópico Analytics: heart-disease-analytics")
    print(f"API: {API_URL}")
    print(f"Batch Size: {BATCH_SIZE} mensagens")
    print(f"Batch Timeout: {BATCH_TIMEOUT} segundos\n")
    
    # Inicializar clientes (o producer só depois de o Kafka responder ao consumer)
    init_influxdb()
    consumer = create_consumer()
    init_kafka_producer()
    
    print("Kafka Consumer conectado")
    print("Aguardando mensagens para análise agregada...\n")
    
    # Processar em batches
    batch = []
    last_batch_time = time.time()
    
    try:
        for message in consumer:
            patient_data = message.value
            batch.append(patient_data)
            
            current_time = time.time()
            time_elapsed = current_time - last_batch_time
            
            # Processar se atingir batch size ou timeout
            if len(batch) >= BATCH_SIZE or time_elapsed >= BATCH_TIMEOUT:
                if batch:
                    process_batch(batch)
                    batch = []
                    last_batch_time = current_time
                    
    except KeyboardInterrupt:
        print("\nEncerrando...")
    finally:
        consumer.close()
        if influx_client:
            influx_client.close()
        if kafka_producer:
            kafka_producer.close()
        print("Desconectado")


if __name__ == "__main__":
    main()
