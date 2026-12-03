"""
Script de Predição para Doença Cardíaca
Carrega o modelo treinado e faz predições sobre novos dados
Suporta CLI para leitura de JSON/CSV de stdin
"""

import joblib
import numpy as np
import pandas as pd
import json
import csv
import sys
import logging
from pathlib import Path
from typing import Union, List, Dict
from io import StringIO


class HeartDiseasePredictor:
    """Classe para fazer predições de doença cardíaca"""
    
    def __init__(self, model_path=None, 
                 scaler_path=None,
                 feature_names_path=None):
        """
        Inicializa o preditor carregando o modelo e scaler
        
        Args:
            model_path: Caminho para o ficheiro do modelo
            scaler_path: Caminho para o ficheiro do scaler
            feature_names_path: Caminho para os nomes das features
        """
        # Definir diretório base (pasta models na raiz do projeto)
        base_dir = Path(__file__).parent.parent.parent / 'models'
        
        # Usar caminhos padrão se não fornecidos
        if model_path is None:
            model_path = base_dir / 'heart_disease_model.pkl'
        if scaler_path is None:
            scaler_path = base_dir / 'scaler.pkl'
        if feature_names_path is None:
            feature_names_path = base_dir / 'feature_names.pkl'
        
        # Verificar se os ficheiros existem
        for path, name in [(model_path, 'modelo'), (scaler_path, 'scaler'), (feature_names_path, 'feature_names')]:
            if not Path(path).exists():
                raise FileNotFoundError(
                    f"Ficheiro de {name} não encontrado: {path}\n"
                    f"Execute primeiro: python -m src.machine_learning.train"
                )
        
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.feature_names = joblib.load(feature_names_path)
        
        print(f"Modelo carregado: {type(self.model).__name__}")
        print(f"Features esperadas ({len(self.feature_names)}): {self.feature_names}")
    
    def predict(self, features: Union[np.ndarray, pd.DataFrame, List, Dict]) -> Dict:
        """
        Faz predição sobre as features fornecidas
        
        Args:
            features: Features do paciente (array, DataFrame, lista ou dicionário)
        
        Returns:
            Dicionário com a predição e probabilidade
        """
        # Converter para DataFrame se necessário
        if isinstance(features, dict):
            features_df = pd.DataFrame([features])
        elif isinstance(features, list):
            features_df = pd.DataFrame([features], columns=self.feature_names)
        elif isinstance(features, np.ndarray):
            if features.ndim == 1:
                features = features.reshape(1, -1)
            features_df = pd.DataFrame(features, columns=self.feature_names)
        elif isinstance(features, pd.DataFrame):
            features_df = features
        else:
            raise ValueError("Formato de features não suportado")
        
        # Validar que temos todas as features necessárias
        if not all(col in features_df.columns for col in self.feature_names):
            missing = [col for col in self.feature_names if col not in features_df.columns]
            raise ValueError(f"Features em falta: {missing}")
        
        # Ordenar colunas na ordem correta
        features_df = features_df[self.feature_names]
        
        # Normalizar
        features_scaled = self.scaler.transform(features_df)
        
        # Predição
        prediction = self.model.predict(features_scaled)[0]
        probability = self.model.predict_proba(features_scaled)[0]
        
        # Resultado
        result = {
            'prediction': int(prediction),
            'resultado': 'TEM doença cardíaca' if prediction == 1 else 'NÃO TEM doença cardíaca',
            'probabilidade_sem_doenca': float(probability[0]),
            'probabilidade_com_doenca': float(probability[1]),
            'confianca': float(max(probability))
        }
        
        return result
    
    def predict_batch(self, features_list: Union[pd.DataFrame, List[Dict]]) -> List[Dict]:
        """
        Faz predições em lote
        
        Args:
            features_list: Lista de features ou DataFrame
        
        Returns:
            Lista de dicionários com predições
        """
        if isinstance(features_list, pd.DataFrame):
            return [self.predict(row.to_dict()) for _, row in features_list.iterrows()]
        else:
            return [self.predict(features) for features in features_list]


# ============================================================================
# CLI UTILITIES - Para integração com pipelines (stdin/stdout)
# ============================================================================

def parse_json_input(data: str) -> Union[Dict, List, None]:
    """Parse input JSON"""
    try:
        return json.loads(data)
    except json.JSONDecodeError as e:
        logging.error(f"Erro ao fazer parse de JSON: {e}")
        return None


def parse_csv_input(data: str) -> Union[List[Dict], None]:
    """Parse input CSV com header"""
    try:
        reader = csv.DictReader(StringIO(data))
        return list(reader)
    except Exception as e:
        logging.error(f"Erro ao fazer parse de CSV: {e}")
        return None


def convert_to_numbers(data: Union[Dict, List]) -> Union[Dict, List]:
    """Converte strings para números"""
    if isinstance(data, dict):
        return {
            k: float(v) if isinstance(v, str) and v.replace('.', '').replace('-', '').isdigit() else v
            for k, v in data.items()
        }
    return data


def run_cli():
    """
    Modo CLI - Lê JSON/CSV de stdin e escreve predições em stdout
    Útil para integração com pipelines Kafka/Spark
    """
    # Configurar logging para stderr (não mistura com output)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        stream=sys.stderr
    )
    logger = logging.getLogger(__name__)
    
    # Carregar modelo
    try:
        predictor = HeartDiseasePredictor()
        logger.info("Modelo carregado com sucesso")
    except Exception as e:
        logger.error(f"Erro ao carregar modelo: {e}")
        sys.exit(1)
    
    # Ler dados de stdin
    logger.info("Aguardando dados via stdin...")
    logger.info("Formato esperado: JSON ou CSV")
    logger.info("Exemplo JSON: {\"age\": 63, \"sex\": 1, \"cp\": 3, ...}")
    logger.info("Exemplo CSV: age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal")
    
    input_data = sys.stdin.read().strip()
    
    if not input_data:
        logger.error("Nenhum dado recebido")
        sys.exit(1)
    
    # Detectar formato
    is_json = input_data.startswith('{') or input_data.startswith('[')
    
    if is_json:
        logger.info("Detectado formato JSON")
        data = parse_json_input(input_data)
    else:
        logger.info("Detectado formato CSV")
        data = parse_csv_input(input_data)
    
    if data is None:
        logger.error("Erro ao processar dados de entrada")
        sys.exit(1)
    
    # Processar predições
    try:
        if isinstance(data, list):
            logger.info(f"Processando {len(data)} pacientes")
            data = [convert_to_numbers(item) for item in data]
            results = predictor.predict_batch(data)
            output = {
                "predictions": results,
                "total": len(results)
            }
        else:
            logger.info("Processando 1 paciente")
            data = convert_to_numbers(data)
            result = predictor.predict(data)
            output = result
        
        # Escrever resultado para stdout como JSON
        print(json.dumps(output, indent=2, ensure_ascii=False))
        logger.info("Predição concluída com sucesso")
    
    except Exception as e:
        logger.error(f"Erro ao fazer predição: {e}")
        sys.exit(1)


# Exemplo de uso disponível em example_usage.py ou ml.ipynb


if __name__ == "__main__":
    # Se chamado via CLI, executar modo CLI
    run_cli()
