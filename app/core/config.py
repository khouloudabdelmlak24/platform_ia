MODEL_PATH = "models/xgboost_model.pkl"
FEATURE_COLUMNS_PATH = "models/feature_columns.json"
MODEL_INFO_PATH = "models/model_info.json"

RISK_THRESHOLDS = {"low": 0.30, "moderate": 0.60}

# Valeurs par défaut pour les facteurs de mode de vie, non encore collectés
# côté application (prévu au Sprint 4). Correspondent aux valeurs majoritaires
# observées dans le dataset d'entraînement.
DEFAULT_SMOKE = 0
DEFAULT_ALCO = 0
DEFAULT_ACTIVE = 1
DEFAULT_GLUC = 1  # glycémie "normale" sur l'échelle 1-3 du dataset