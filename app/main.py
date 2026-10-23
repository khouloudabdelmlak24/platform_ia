from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(
    title="Service IA — Prédiction du risque cardiovasculaire",
    version="1.0"
)

app.include_router(router)