import json
import joblib
import shap

from app.core.config import MODEL_PATH, FEATURE_COLUMNS_PATH, MODEL_INFO_PATH


class ModelLoader:
    """
    Charge le modèle, la liste des features et l'explainer SHAP une seule fois
    au démarrage de l'application, pour ne pas recharger ces fichiers à chaque requête.
    """

    def __init__(self):
        self.model = joblib.load(MODEL_PATH)

        with open(FEATURE_COLUMNS_PATH) as f:
            self.feature_columns = json.load(f)

        with open(MODEL_INFO_PATH) as f:
            self.model_info = json.load(f)

        self.explainer = shap.TreeExplainer(self.model)


# Instance unique, importée partout où le modèle est nécessaire
model_loader = ModelLoader()