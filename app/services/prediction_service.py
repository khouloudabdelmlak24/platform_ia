import pandas as pd

from app.core.config import (
    RISK_THRESHOLDS, DEFAULT_SMOKE, DEFAULT_ALCO, DEFAULT_ACTIVE, DEFAULT_GLUC
)
from app.ml.model_loader import model_loader
from app.schemas.predict import PredictRequest, RiskFactor


def get_risk_level(score: float) -> str:
    if score < RISK_THRESHOLDS["low"]:
        return "LOW"
    elif score < RISK_THRESHOLDS["moderate"]:
        return "MODERATE"
    else:
        return "HIGH"


def build_features(data: PredictRequest) -> pd.DataFrame:
    """
    Construit la ligne de données dans l'ordre exact attendu par le modèle,
    en appliquant les valeurs par défaut pour les facteurs de mode de vie
    non encore collectés côté application (Sprint 4).
    """
    bmi = round(data.weight / ((data.height / 100) ** 2), 1)
    pulse_pressure = data.systolic_pressure - data.diastolic_pressure

    row = {
        "age_years": data.age_years,
        "gender": data.gender,
        "height": data.height,
        "weight": data.weight,
        "bmi": bmi,
        "ap_hi": data.systolic_pressure,
        "ap_lo": data.diastolic_pressure,
        "pulse_pressure": pulse_pressure,
        "cholesterol": data.cholesterol,
        "gluc": data.blood_glucose if data.blood_glucose is not None else DEFAULT_GLUC,
        "smoke": data.smoke if data.smoke is not None else DEFAULT_SMOKE,
        "alco": data.alcohol if data.alcohol is not None else DEFAULT_ALCO,
        "active": data.physical_activity if data.physical_activity is not None else DEFAULT_ACTIVE,
    }

    return pd.DataFrame([row])[model_loader.feature_columns]


def get_top_factors(shap_row, feature_names, top_n=5):
    factors = []
    for name, value in zip(feature_names, shap_row):
        factors.append(RiskFactor(
            feature=name,
            impact=round(float(value), 4),
            direction="increase" if value > 0 else "decrease"
        ))
    factors.sort(key=lambda f: abs(f.impact), reverse=True)
    return factors[:top_n]


def predict_risk(data: PredictRequest, top_n: int = 5) -> dict:
    X_patient = build_features(data)

    risk_score = float(model_loader.model.predict_proba(X_patient)[0, 1])
    risk_level = get_risk_level(risk_score)

    shap_values = model_loader.explainer.shap_values(X_patient)[0]
    top_factors = get_top_factors(shap_values, model_loader.feature_columns, top_n)

    return {
        "risk_score": round(risk_score, 4),
        "risk_level": risk_level,
        "model_version": model_loader.model_info["model_version"],
        "top_factors": top_factors
    }