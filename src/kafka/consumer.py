"""
Kafka Consumer - Consome dados do Kafka e chama a API de predição
Processa mensagens de pacientes e envia para a API REST
Salva predições no InfluxDB para análise histórica
"""

import json
import time
import requests
from datetime import datetime
from kafka import KafkaConsumer
from influxdb_client.client.write.point import Point
from influxdb_client.client.write_api import SYNCHRONOUS
from collections import deque
import sys
from pathlib import Path

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    KAFKA_BOOTSTRAP_SERVERS,
    KAFKA_TOPIC_INPUT,
    API_URL,
    KAFKA_GROUP_ID,
    INFLUXDB_BUCKET
)
from utils import create_influxdb_client

# Métricas operacionais
class ConsumerMetrics:
    """Rastreia métricas operacionais do consumer"""
    def __init__(self):
        self.msg_count = 0
        self.prob_low = 0      # p < 0.33
        self.prob_medium = 0   # 0.33–0.66
        self.prob_high = 0     # p > 0.66
        self.api_latencies = deque(maxlen=100)  # Últimas 100 latências
        self.kafka_lag_samples = deque(maxlen=100)  # Últimos lags
        self.start_time = datetime.utcnow()
    
    def add_prediction(self, probability):
        """Incrementa buckets de probabilidade"""
        self.msg_count += 1
        if probability < 0.33:
            self.prob_low += 1
        elif probability <= 0.66:
            self.prob_medium += 1
        else:
            self.prob_high += 1
    
    def add_latency(self, latency_ms):
        """Adiciona latência da API"""
        self.api_latencies.append(latency_ms)
    
    def get_avg_latency(self):
        """Retorna latência média"""
        return sum(self.api_latencies) / len(self.api_latencies) if self.api_latencies else 0
    
    def get_metrics_summary(self):
        """Retorna sumário das métricas"""
        if self.msg_count == 0:
            return {}
        
        return {
            'total_messages': self.msg_count,
            'prob_low_count': self.prob_low,
            'prob_low_pct': (self.prob_low / self.msg_count) * 100,
            'prob_medium_count': self.prob_medium,
            'prob_medium_pct': (self.prob_medium / self.msg_count) * 100,
            'prob_high_count': self.prob_high,
            'prob_high_pct': (self.prob_high / self.msg_count) * 100,
            'avg_api_latency_ms': self.get_avg_latency(),
        }

metrics = ConsumerMetrics()
model_name = "unknown"  # preenchido a partir de /model/info


def save_to_influxdb(influx_client, patient_data, prediction_result):
    """Salva predição no InfluxDB"""
    if not influx_client:
        return
    
    try:
        write_api = influx_client.write_api(write_options=SYNCHRONOUS)
        
        confidence = float(prediction_result['confianca'])
        
        # Determinar bucket de probabilidade de doença
        probability = float(prediction_result['probabilidade_com_doenca'])
        if probability < 0.33:
            prob_bucket = "low"
        elif probability <= 0.66:
            prob_bucket = "medium"
        else:
            prob_bucket = "high"
        
        point = Point("predictions") \
            .tag("source", "Kafka") \
            .tag("model", model_name) \
            .tag("disease_detected", "Yes" if prediction_result['prediction'] == 1 else "No") \
            .tag("probability_bucket", prob_bucket) \
            .field("patient_id", patient_data.get('patient_id', 'UNKNOWN')) \
            .field("age_years", int(patient_data.get('age', 0))) \
            .field("sex_male", int(patient_data.get('sex', 0))) \
            .field("chest_pain_type", int(patient_data.get('cp', 0))) \
            .field("blood_pressure_mmhg", int(patient_data.get('trestbps', 0))) \
            .field("cholesterol_mgdl", int(patient_data.get('chol', 0))) \
            .field("fasting_blood_sugar_high", int(patient_data.get('fbs', 0))) \
            .field("resting_ecg_result", int(patient_data.get('restecg', 0))) \
            .field("max_heart_rate_bpm", int(patient_data.get('thalach', 0))) \
            .field("exercise_induced_angina", int(patient_data.get('exang', 0))) \
            .field("st_depression", float(patient_data.get('oldpeak', 0.0))) \
            .field("st_slope", int(patient_data.get('slope', 0))) \
            .field("vessels_colored", int(patient_data.get('ca', 0))) \
            .field("thalassemia_type", int(patient_data.get('thal', 0))) \
            .field("prediction_disease", int(prediction_result['prediction'])) \
            .field("confidence_percentage", confidence * 100) \
            .field("probability_no_disease_pct", float(prediction_result.get('probabilidade_sem_doenca', 0)) * 100) \
            .field("probability_disease_pct", float(prediction_result.get('probabilidade_com_doenca', 0)) * 100) \
            .time(datetime.utcnow())
        
        write_api.write(bucket=INFLUXDB_BUCKET, record=point)
        
    except Exception as e:
        print(f"Erro ao salvar no InfluxDB: {e}")


def save_metrics_to_influxdb(influx_client):
    """Salva métricas operacionais no InfluxDB"""
    if not influx_client:
        return
    
    try:
        write_api = influx_client.write_api(write_options=SYNCHRONOUS)
        summary = metrics.get_metrics_summary()
        
        if not summary:
            return
        
        point = Point("consumer_metrics") \
            .tag("source", "KafkaConsumer") \
            .field("total_messages", summary['total_messages']) \
            .field("prob_low_count", summary['prob_low_count']) \
            .field("prob_low_pct", summary['prob_low_pct']) \
            .field("prob_medium_count", summary['prob_medium_count']) \
            .field("prob_medium_pct", summary['prob_medium_pct']) \
            .field("prob_high_count", summary['prob_high_count']) \
            .field("prob_high_pct", summary['prob_high_pct']) \
            .field("avg_api_latency_ms", summary['avg_api_latency_ms']) \
            .time(datetime.utcnow())
        
        write_api.write(bucket=INFLUXDB_BUCKET, record=point)
        
    except Exception as e:
        print(f"Erro ao salvar métricas no InfluxDB: {e}")


def create_consumer():
    """Cria e retorna um consumidor Kafka com retry"""
    max_retries = 10
    retry_interval = 5
    
    for attempt in range(max_retries):
        try:
            consumer = KafkaConsumer(
                KAFKA_TOPIC_INPUT,
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                auto_offset_reset='latest',
                enable_auto_commit=True,
                group_id=KAFKA_GROUP_ID,
                value_deserializer=lambda x: json.loads(x.decode('utf-8'))
            )
            print(f"Consumer conectado ao Kafka em {KAFKA_BOOTSTRAP_SERVERS}")
            print(f"Consumindo do tópico: {KAFKA_TOPIC_INPUT}")
            return consumer
        except Exception:
            print(f"Tentativa {attempt + 1}/{max_retries}: Aguardando Kafka...")
            time.sleep(retry_interval)
    
    raise Exception("Não foi possível conectar ao Kafka")


def wait_for_api():
    """Aguarda a API ficar disponível"""
    max_retries = 20
    retry_interval = 3
    
    for attempt in range(max_retries):
        try:
            response = requests.get(f"{API_URL}/health", timeout=5)
            if response.status_code == 200:
                global model_name
                model_name = requests.get(f"{API_URL}/model/info", timeout=5).json()["model_type"]
                print(f"API disponível em {API_URL}")
                return True
        except requests.exceptions.RequestException:
            print(f"Tentativa {attempt + 1}/{max_retries}: Aguardando API...")
            time.sleep(retry_interval)
    
    raise Exception("API não respondeu")


def call_prediction_api(patient_data):
    """Chama a API de predição com os dados do paciente"""
    try:
        # Preparar dados (remover campos extras)
        features = {k: v for k, v in patient_data.items() 
                   if k not in ['patient_id', 'timestamp']}
        
        # Medir latência
        start = time.time()
        
        # Chamar API
        response = requests.post(
            f"{API_URL}/predict",
            json=features,
            timeout=10
        )
        
        latency_ms = (time.time() - start) * 1000
        
        if response.status_code == 200:
            result = response.json()
            # Registrar latência e atualizar buckets
            metrics.add_latency(latency_ms)
            metrics.add_prediction(result['probabilidade_com_doenca'])
            return result
        else:
            print(f"API retornou status {response.status_code}: {response.text}")
            return None
            
    except requests.exceptions.RequestException as e:
        print(f"Erro ao chamar API: {e}")
        return None


def main():
    """Loop principal do consumer"""
    print("Iniciando Kafka Consumer...")
    
    # Aguardar serviços
    wait_for_api()
    consumer = create_consumer()
    influx_client = create_influxdb_client()
    
    message_count = 0
    last_metrics_save = time.time()
    
    try:
        print("Aguardando mensagens...")
        
        for message in consumer:
            patient_data = message.value
            patient_id = patient_data.get('patient_id', 'UNKNOWN')
            message_count += 1
            
            print(f"\nMensagem {message_count} recebida:")
            print(f"   Patient ID: {patient_id}")
            print(f"   Age: {patient_data.get('age')}, Sex: {patient_data.get('sex')}")
            
            # Chamar API para predição
            prediction = call_prediction_api(patient_data)
            
            if prediction:
                has_disease = prediction['prediction'] == 1
                probability = prediction['probabilidade_com_doenca']
                
                # Determinar bucket de probabilidade
                if probability < 0.33:
                    prob_bucket = "LOW"
                elif probability <= 0.66:
                    prob_bucket = "MEDIUM"
                else:
                    prob_bucket = "HIGH"
                
                print(f"   Predição: {'DOENÇA DETECTADA' if has_disease else 'SEM DOENÇA'}")
                print(f"   Probabilidade de doença: {probability:.2%} [{prob_bucket}]")
                print(f"   Modelo: {model_name}")
                
                # Salvar no InfluxDB
                save_to_influxdb(influx_client, patient_data, prediction)
                print(f"   Salvo no InfluxDB")
            
            # Salvar métricas a cada 10 mensagens
            if message_count % 10 == 0:
                save_metrics_to_influxdb(influx_client)
                summary = metrics.get_metrics_summary()
                print(f"\nMÉTRICAS (Últimas {message_count} mensagens):")
                print(f"   Prob. Baixa (<0.33):  {summary['prob_low_count']:3d} ({summary['prob_low_pct']:5.1f}%)")
                print(f"   Prob. Média (0.33-0.66): {summary['prob_medium_count']:3d} ({summary['prob_medium_pct']:5.1f}%)")
                print(f"   Prob. Alta (>0.66):   {summary['prob_high_count']:3d} ({summary['prob_high_pct']:5.1f}%)")
                print(f"   Latência API (média):  {summary['avg_api_latency_ms']:.2f} ms")
        
    except KeyboardInterrupt:
        print("\nConsumer interrompido pelo usuário")
    except Exception as e:
        print(f"Erro no consumer: {e}")
    finally:
        if influx_client:
            influx_client.close()
        consumer.close()
        print("Consumer encerrado")


if __name__ == "__main__":
    main()
