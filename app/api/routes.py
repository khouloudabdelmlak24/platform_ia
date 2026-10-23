from fastapi import APIRouter, HTTPException

from app.schemas.predict import PredictRequest, PredictResponse, ModelInfo
from app.services.prediction_service import predict_risk
from app.ml.model_loader import model_loader

router = APIRouter()


@router.get("/health")
def health_check():
    return {"status": "ok"}


@router.post("/predict", response_model=PredictResponse)
def predict(data: PredictRequest):
    try:
        result = predict_risk(data)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la prédiction : {str(e)}")


@router.post("/explain", response_model=PredictResponse)
def explain(data: PredictRequest):
    """
    Identique à /predict : l'explication SHAP est déjà incluse dans top_factors.
    Endpoint séparé fourni pour respecter le contrat du guide Sprint 3.
    """
    try:
        result = predict_risk(data, top_n=10)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'explication : {str(e)}")


@router.get("/model/info", response_model=ModelInfo)
def model_info():
    return model_loader.model_info