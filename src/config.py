"""
Configurações centralizadas da aplicação
Define variáveis de ambiente com valores padrão
"""

import os

# ============================================================================
# KAFKA CONFIGURATION
# ============================================================================
KAFKA_BOOTSTRAP_SERVERS = os.getenv('KAFKA_BOOTSTRAP_SERVERS', 'kafka:29092')
KAFKA_TOPIC_INPUT = os.getenv('KAFKA_TOPIC_INPUT', 'heart-disease-input')
KAFKA_TOPIC_OUTPUT = os.getenv('KAFKA_TOPIC_OUTPUT', 'heart-disease-predictions')
KAFKA_TOPIC_ANALYTICS = os.getenv('KAFKA_TOPIC_ANALYTICS', 'heart-disease-analytics')
KAFKA_GROUP_ID = os.getenv('KAFKA_GROUP_ID', 'heart-disease-consumer-group')

# ============================================================================
# INFLUXDB CONFIGURATION
# ============================================================================
INFLUXDB_URL = os.getenv('INFLUXDB_URL', 'http://influxdb:8086')
INFLUXDB_TOKEN = os.getenv('INFLUXDB_TOKEN', 'my-super-secret-auth-token')
INFLUXDB_ORG = os.getenv('INFLUXDB_ORG', 'heart-disease')
INFLUXDB_BUCKET = os.getenv('INFLUXDB_BUCKET', 'predictions')

# ============================================================================
# API CONFIGURATION
# ============================================================================
API_URL = os.getenv('API_URL', 'http://heart-disease-api:8000')
API_TIMEOUT = int(os.getenv('API_TIMEOUT', '10'))

# ============================================================================
# PRODUCER CONFIGURATION
# ============================================================================
PRODUCER_INTERVAL = float(os.getenv('PRODUCER_INTERVAL', '0.1'))

# ============================================================================
# SPARK/ANALYTICS CONFIGURATION
# ============================================================================
BATCH_SIZE = int(os.getenv('BATCH_SIZE', '10'))
BATCH_TIMEOUT = int(os.getenv('BATCH_TIMEOUT', '30'))
SPARK_MASTER_URL = os.getenv('SPARK_MASTER_URL', 'spark://spark-master:7077')
