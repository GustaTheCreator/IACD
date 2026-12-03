"""
Utilidades para InfluxDB - Conexão e operações compartilhadas
Centraliza a lógica de conexão e retry para evitar duplicação
"""

import time
from influxdb_client.client.influxdb_client import InfluxDBClient
from config import INFLUXDB_URL, INFLUXDB_TOKEN, INFLUXDB_ORG


def create_influxdb_client(max_retries=10, retry_interval=5):
    """
    Cria cliente InfluxDB com retry automático
    
    Args:
        max_retries: Número máximo de tentativas
        retry_interval: Intervalo entre tentativas em segundos
    
    Returns:
        InfluxDBClient ou None se falhar
    """
    for attempt in range(max_retries):
        try:
            client = InfluxDBClient(
                url=INFLUXDB_URL,
                token=INFLUXDB_TOKEN,
                org=INFLUXDB_ORG
            )
            # Testar conexão
            health = client.health()
            if health.status == "pass":
                print(f"InfluxDB conectado em {INFLUXDB_URL}")
                return client
        except Exception as e:
            print(f"Tentativa {attempt + 1}/{max_retries}: Aguardando InfluxDB... ({e})")
            time.sleep(retry_interval)
    
    print("InfluxDB não disponível - continuando sem persistência")
    return None


def get_write_api(client):
    """
    Obtém API de escrita sincronizada do cliente InfluxDB
    
    Args:
        client: Cliente InfluxDB (ou None)
    
    Returns:
        Write API ou None
    """
    if not client:
        return None
    
    try:
        from influxdb_client.client.write_api import SYNCHRONOUS
        return client.write_api(write_options=SYNCHRONOUS)
    except Exception as e:
        print(f"Erro ao obter write_api: {e}")
        return None
