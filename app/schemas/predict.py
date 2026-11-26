from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field

class PredictRequest(BaseModel):
    age_years: float = Field(..., description="Âge du patient en années")
    gender: int = Field(..., description="1 = femme, 2 = homme (convention du dataset)")
    height: float = Field(..., description="Taille en centimètres")
    weight: float = Field(..., description="Poids en kilogrammes")
    systolic_pressure: int = Field(..., description="Pression systolique (mmHg)")
    diastolic_pressure: int = Field(..., description="Pression diastolique (mmHg)")
    cholesterol: int = Field(..., ge=1, le=3, description="1=normal, 2=au-dessus, 3=bien au-dessus")
    blood_glucose: Optional[int] = Field(None, ge=1, le=3, description="1=normal, 2=au-dessus, 3=bien au-dessus")
    smoke: Optional[int] = Field(None, description="0=non, 1=oui")
    alcohol: Optional[int] = Field(None, description="0=non, 1=oui")
    physical_activity: Optional[int] = Field(None, description="0=non, 1=oui")


class RiskFactor(BaseModel):
    feature: str
    impact: float
    direction: str  # "increase" ou "decrease"


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    risk_score: float
    risk_level: str
    model_version: str
    top_factors: List[RiskFactor]


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_version: str
    model_type: str
    training_date: str
    n_samples_train: int
    features: List[str]
    test_metrics: dict