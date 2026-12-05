import logging
import os
import secrets

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import router

logger = logging.getLogger("ia_service")

# Clé que le backend Spring doit envoyer dans l'en-tête X-API-Key
API_KEY = os.getenv("IA_API_KEY", "")

# Routes accessibles sans clé (contrôle d'état de Docker et documentation)
PUBLIC_PATHS = {"/", "/health", "/docs", "/redoc", "/openapi.json"}

if not API_KEY:
    logger.warning("IA_API_KEY n'est pas défini : le service IA accepte tous les appels (mode développement).")

app = FastAPI(
    title="Service IA — Prédiction du risque cardiovasculaire",
    version="1.0"
)


@app.middleware("http")
async def check_api_key(request: Request, call_next):
    if API_KEY and request.url.path not in PUBLIC_PATHS:
        received = request.headers.get("X-API-Key", "")
        if not secrets.compare_digest(received, API_KEY):
            return JSONResponse(
                status_code=401,
                content={"detail": "Clé API invalide ou manquante"}
            )
    return await call_next(request)


app.include_router(router)