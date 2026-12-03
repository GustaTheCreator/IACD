"""
Kafka Producer - Envia dados de pacientes para o tópico Kafka
Simula casos de teste para a API de predição de doença cardíaca
Rastreia métricas de ingestion rate e lag
"""

import json
import time
import random
import sys
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable
from datetime import datetime
from collections import deque
from pathlib import Path

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_TOPIC_INPUT,
    PRODUCER_INTERVAL,
    INFLUXDB_BUCKET
)
from utils import create_influxdb_client
from influxdb_client.client.write.point import Point
from influxdb_client.client.write_api import SYNCHRONOUS


class ProducerMetrics:
    """Rastreia métricas do producer"""
    def __init__(self):
        self.message_count = 0
        self.bytes_sent = 0
        self.start_time = time.time()
        self.message_times = deque(maxlen=100)
    
    def record_message(self, size_bytes):
        self.message_count += 1
        self.bytes_sent += size_bytes
        self.message_times.append(time.time())
    
    def get_ingestion_rate(self):
        if len(self.message_times) < 2:
            return 0.0
        time_span = self.message_times[-1] - self.message_times[0]
        return len(self.message_times) / time_span if time_span > 0 else 0.0
    
    def get_throughput_mbps(self):
        elapsed = time.time() - self.start_time
        return (self.bytes_sent / (1024 * 1024)) / elapsed if elapsed > 0 else 0.0


# Instância global de métricas
producer_metrics = ProducerMetrics()

# Primeiras linhas do dataset UCI Heart Disease (mesma codificação usada no treino)
SAMPLE_PATIENTS = [
    {"age": 63, "sex": 1, "cp": 1, "trestbps": 145, "chol": 233, "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
     "patient_id": "UCI_001_HEALTHY"},
    {"age": 67, "sex": 1, "cp": 4, "trestbps": 160, "chol": 286, "fbs": 0, "restecg": 2, "thalach": 108, "exang": 1, "oldpeak": 1.5, "slope": 2, "ca": 3, "thal": 3,
     "patient_id": "UCI_002_DISEASE"},
    {"age": 67, "sex": 1, "cp": 4, "trestbps": 120, "chol": 229, "fbs": 0, "restecg": 2, "thalach": 129, "exang": 1, "oldpeak": 2.6, "slope": 2, "ca": 2, "thal": 7,
     "patient_id": "UCI_003_DISEASE"},
    {"age": 37, "sex": 1, "cp": 3, "trestbps": 130, "chol": 250, "fbs": 0, "restecg": 0, "thalach": 187, "exang": 0, "oldpeak": 3.5, "slope": 3, "ca": 0, "thal": 3,
     "patient_id": "UCI_004_HEALTHY"},
    {"age": 41, "sex": 0, "cp": 2, "trestbps": 130, "chol": 204, "fbs": 0, "restecg": 2, "thalach": 172, "exang": 0, "oldpeak": 1.4, "slope": 1, "ca": 0, "thal": 3,
     "patient_id": "UCI_005_HEALTHY"},
    {"age": 56, "sex": 1, "cp": 2, "trestbps": 120, "chol": 236, "fbs": 0, "restecg": 0, "thalach": 178, "exang": 0, "oldpeak": 0.8, "slope": 1, "ca": 0, "thal": 3,
     "patient_id": "UCI_006_HEALTHY"},
    {"age": 62, "sex": 0, "cp": 4, "trestbps": 140, "chol": 268, "fbs": 0, "restecg": 2, "thalach": 160, "exang": 0, "oldpeak": 3.6, "slope": 3, "ca": 2, "thal": 3,
     "patient_id": "UCI_007_DISEASE"},
    {"age": 57, "sex": 0, "cp": 4, "trestbps": 120, "chol": 354, "fbs": 0, "restecg": 0, "thalach": 163, "exang": 1, "oldpeak": 0.6, "slope": 1, "ca": 0, "thal": 3,
     "patient_id": "UCI_008_HEALTHY"},
]


def create_producer():
    """Cria e retorna um produtor Kafka com retry"""
    max_retries = 10
    retry_interval = 5
    
    for attempt in range(max_retries):
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v).encode('utf-8'),
                acks='all',
                retries=3
            )
            print(f"Conectado ao Kafka em {KAFKA_BOOTSTRAP_SERVERS}")
            return producer
        except NoBrokersAvailable:
            print(f"Tentativa {attempt + 1}/{max_retries}: Aguardando Kafka...")
            time.sleep(retry_interval)
    
    raise Exception("Não foi possível conectar ao Kafka")


def generate_random_patient():
    """Gera dados aleatórios de um paciente"""
    return {
        "age": random.randint(29, 77),
        "sex": random.randint(0, 1),
        "cp": random.randint(1, 4),
        "trestbps": random.randint(94, 200),
        "chol": random.randint(126, 564),
        "fbs": random.randint(0, 1),
        "restecg": random.randint(0, 2),
        "thalach": random.randint(71, 202),
        "exang": random.randint(0, 1),
        "oldpeak": round(random.uniform(0, 6.2), 1),
        "slope": random.randint(1, 3),
        "ca": random.randint(0, 3),
        "thal": random.choice([3, 6, 7]),
        "patient_id": f"RANDOM_{random.randint(1000, 9999)}"
    }


def save_producer_metrics_to_influxdb():
    """Salva métricas do producer no InfluxDB"""
    try:
        client = create_influxdb_client(max_retries=1)  # Não fazer retry aqui (já está rodando)
        if not client:
            return
        
        write_api = client.write_api(write_options=SYNCHRONOUS)
        
        point = Point("producer_metrics") \
            .tag("source", "KafkaProducer") \
            .field("total_messages", producer_metrics.message_count) \
            .field("ingestion_rate_msg_per_sec", producer_metrics.get_ingestion_rate()) \
            .field("throughput_mbps", producer_metrics.get_throughput_mbps()) \
            .field("total_bytes_sent", producer_metrics.bytes_sent) \
            .time(datetime.utcnow())
        
        write_api.write(bucket=INFLUXDB_BUCKET, record=point)
        client.close()
        
    except Exception as e:
        print(f"Erro ao salvar métricas no InfluxDB: {e}")


def main():
    """Loop principal do producer"""
    print("Iniciando Kafka Producer...")
    
    producer = create_producer()
    message_count = 0
    last_metrics_save = time.time()
    
    try:
        while True:
            # Alternar entre pacientes de exemplo e aleatórios
            if message_count % 3 == 0:
                patient_data = random.choice(SAMPLE_PATIENTS).copy()
            else:
                patient_data = generate_random_patient()
            
            # Adicionar timestamp
            patient_data['timestamp'] = time.time()
            
            # Enviar (async - não esperar resultado)
            producer.send(KAFKA_TOPIC_INPUT, value=patient_data)  # Envio assíncrono
            
            message_count += 1
            json_data = json.dumps(patient_data).encode('utf-8')
            producer_metrics.record_message(len(json_data))
            
            print(f"Mensagem {message_count} enviada: {patient_data['patient_id']} "
                  f"(age={patient_data['age']})")
            
            # Intervalo entre mensagens
            time.sleep(PRODUCER_INTERVAL)
            
            # Salvar métricas a cada 10 mensagens
            if message_count % 10 == 0:
                save_producer_metrics_to_influxdb()
                print(f"\nMÉTRICAS PRODUCER:")
                print(f"   Taxa de ingestion: {producer_metrics.get_ingestion_rate():.2f} msg/s")
                print(f"   Throughput: {producer_metrics.get_throughput_mbps():.4f} MB/s")
                print(f"   Total enviado: {producer_metrics.bytes_sent / 1024:.2f} KB\n")
            
    except KeyboardInterrupt:
        print("\nProducer interrompido pelo usuário")
    except Exception as e:
        print(f"Erro no producer: {e}")
    finally:
        producer.close()
        print("Producer encerrado")


if __name__ == "__main__":
    main()
