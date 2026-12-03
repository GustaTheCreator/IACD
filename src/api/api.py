"""
API REST para servir o modelo de predição de doença cardíaca
Usa FastAPI para criar endpoints que podem ser chamados pelo pipeline Spark/Kafka
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List, Dict
import uvicorn
import sys
from pathlib import Path

# Adicionar pasta src ao path para imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from machine_learning.predict import HeartDiseasePredictor
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Criar app FastAPI
app = FastAPI(
    title="Heart Disease Prediction API",
    description="API para predição de doença cardíaca usando modelo treinado",
    version="1.0.0"
)

# Carregar modelo ao iniciar a API
try:
    predictor = HeartDiseasePredictor()
    logger.info("Modelo carregado com sucesso!")
except Exception as e:
    logger.error(f"Erro ao carregar modelo: {e}")
    predictor = None


# Modelos Pydantic para validação de dados
class PatientFeatures(BaseModel):
    """Features de um paciente para predição"""
    age: float = Field(..., description="Idade do paciente")
    sex: float = Field(..., description="Sexo (1 = masculino, 0 = feminino)")
    cp: float = Field(..., description="Tipo de dor no peito (1-4)")
    trestbps: float = Field(..., description="Pressão arterial em repouso (mm Hg)")
    chol: float = Field(..., description="Colesterol sérico (mg/dl)")
    fbs: float = Field(..., description="Glicemia em jejum > 120 mg/dl (1 = true, 0 = false)")
    restecg: float = Field(..., description="Resultados eletrocardiográficos em repouso (0-2)")
    thalach: float = Field(..., description="Frequência cardíaca máxima alcançada")
    exang: float = Field(..., description="Angina induzida por exercício (1 = sim, 0 = não)")
    oldpeak: float = Field(..., description="Depressão ST induzida por exercício")
    slope: float = Field(..., description="Inclinação do segmento ST de pico (1-3)")
    ca: float = Field(..., description="Número de vasos principais coloridos por fluoroscopia (0-3)")
    thal: float = Field(..., description="Thalassemia (3 = normal, 6 = defeito fixo, 7 = reversível)")

    class Config:
        json_schema_extra = {
            "example": {
                "age": 63,
                "sex": 1,
                "cp": 1,
                "trestbps": 145,
                "chol": 233,
                "fbs": 1,
                "restecg": 2,
                "thalach": 150,
                "exang": 0,
                "oldpeak": 2.3,
                "slope": 3,
                "ca": 0,
                "thal": 6
            }
        }


class PredictionResponse(BaseModel):
    """Resposta da predição"""
    prediction: int = Field(..., description="Predição binária (0 = sem doença, 1 = com doença)")
    resultado: str = Field(..., description="Resultado em texto")
    probabilidade_sem_doenca: float = Field(..., description="Probabilidade de não ter doença")
    probabilidade_com_doenca: float = Field(..., description="Probabilidade de ter doença")
    confianca: float = Field(..., description="Confiança da predição")


class BatchPredictionRequest(BaseModel):
    """Request para predições em lote"""
    patients: List[PatientFeatures]


class BatchPredictionResponse(BaseModel):
    """Resposta para predições em lote"""
    predictions: List[PredictionResponse]
    total: int


# Endpoints da API
@app.get("/")
async def root():
    """Endpoint raiz - informação sobre a API"""
    return {
        "message": "Heart Disease Prediction API",
        "version": "1.0.0",
        "status": "running" if predictor else "error",
        "endpoints": {
            "GET /": "Informação da API",
            "GET /health": "Health check",
            "POST /predict": "Predição para um paciente",
            "POST /predict/batch": "Predições em lote",
            "GET /model/info": "Informação sobre o modelo"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.get("/model/info")
async def model_info():
    """Informação sobre o modelo carregado"""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    
    return {
        "model_type": type(predictor.model).__name__,
        "features": predictor.feature_names,
        "num_features": len(predictor.feature_names)
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(patient: PatientFeatures):
    """
    Endpoint principal para predição de doença cardíaca
    
    Recebe as features de um paciente e retorna a predição
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    
    try:
        # Converter Pydantic model para dict
        features = patient.model_dump()
        
        # Fazer predição
        result = predictor.predict(features)
        
        logger.info(f"Predição realizada: {result['resultado']}")
        
        return result
    
    except Exception as e:
        logger.error(f"Erro na predição: {e}")
        raise HTTPException(status_code=500, detail=f"Erro na predição: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Endpoint para predições em lote
    
    Recebe uma lista de pacientes e retorna predições para todos
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado")
    
    try:
        # Converter lista de Pydantic models para lista de dicts
        patients_data = [patient.model_dump() for patient in request.patients]
        
        # Fazer predições em lote
        results = predictor.predict_batch(patients_data)
        
        logger.info(f"Predições em lote realizadas: {len(results)} pacientes")
        
        return {
            "predictions": results,
            "total": len(results)
        }
    
    except Exception as e:
        logger.error(f"Erro na predição em lote: {e}")
        raise HTTPException(status_code=500, detail=f"Erro na predição: {str(e)}")


# Script para rodar a API
if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
