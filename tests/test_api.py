"""Tests de l'API FastAPI du service IA (Sprint 3)."""
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

# Patient plutot sain
LOW_RISK = {
    "age_years": 30,
    "gender": 1,
    "height": 168,
    "weight": 60,
    "systolic_pressure": 110,
    "diastolic_pressure": 70,
    "cholesterol": 1,
    "blood_glucose": 1,
    "smoke": 0,
    "alcohol": 0,
    "physical_activity": 1,
}

# Patient cumulant les facteurs de risque
HIGH_RISK = {
    "age_years": 62,
    "gender": 2,
    "height": 170,
    "weight": 105,
    "systolic_pressure": 160,
    "diastolic_pressure": 100,
    "cholesterol": 3,
    "blood_glucose": 3,
    "smoke": 1,
    "alcohol": 1,
    "physical_activity": 0,
}


# Seuils du service : LOW < 0.30, MODERATE < 0.60, sinon HIGH
def expected_level(score: float) -> str:
    if score < 0.30:
        return "LOW"
    if score < 0.60:
        return "MODERATE"
    return "HIGH"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid_returns_score_between_0_and_1():
    response = client.post("/predict", json=LOW_RISK)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["risk_score"] <= 1.0
    assert body["risk_level"] in {"LOW", "MODERATE", "HIGH"}
    assert isinstance(body["model_version"], str)
    assert len(body["top_factors"]) > 0


def test_predict_risk_level_matches_thresholds():
    for payload in (LOW_RISK, HIGH_RISK):
        body = client.post("/predict", json=payload).json()
        assert body["risk_level"] == expected_level(body["risk_score"])


def test_high_risk_patient_scores_higher_than_low_risk_patient():
    low = client.post("/predict", json=LOW_RISK).json()["risk_score"]
    high = client.post("/predict", json=HIGH_RISK).json()["risk_score"]
    assert high > low


def test_predict_top_factors_have_expected_shape():
    body = client.post("/predict", json=HIGH_RISK).json()
    assert len(body["top_factors"]) <= 5
    for factor in body["top_factors"]:
        assert isinstance(factor["feature"], str)
        assert isinstance(factor["impact"], float)
        assert factor["direction"] in {"increase", "decrease"}


def test_predict_works_without_optional_fields():
    payload = {
        "age_years": 45,
        "gender": 2,
        "height": 175,
        "weight": 80,
        "systolic_pressure": 130,
        "diastolic_pressure": 85,
        "cholesterol": 2,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert 0.0 <= response.json()["risk_score"] <= 1.0


def test_predict_missing_required_field_is_rejected():
    payload = dict(LOW_RISK)
    del payload["cholesterol"]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_cholesterol_out_of_range_is_rejected():
    payload = dict(LOW_RISK)
    payload["cholesterol"] = 5
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_explain_returns_more_factors_than_predict():
    predict_factors = client.post("/predict", json=HIGH_RISK).json()["top_factors"]
    explain_factors = client.post("/explain", json=HIGH_RISK).json()["top_factors"]
    assert len(explain_factors) >= len(predict_factors)


def test_model_info():
    response = client.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert len(body["features"]) == 13
    assert isinstance(body["test_metrics"], dict) and body["test_metrics"]