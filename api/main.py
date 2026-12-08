import os
import pandas as pd
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "CryptoForecaster")

mlflow.set_tracking_uri(MLFLOW_URI)
client = MlflowClient()

app = FastAPI(title="Crypto Price Forecaster API")

# Кэш текущей модели в памяти
model_cache = {
    "version": None,
    "model": None
}


class PredictionRequest(BaseModel):
    current_price: float
    total_volume: float
    high_24h: float
    low_24h: float
    market_cap: float
    price_change_pct_24h: float


def get_latest_prod_model():
    prod_versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
    if not prod_versions:
        return None, None

    latest_version = prod_versions[0].version
    if model_cache["version"] != latest_version:
        model_uri = f"models:/{MODEL_NAME}/Production"
        model_cache["model"] = mlflow.sklearn.load_model(model_uri)
        model_cache["version"] = latest_version

    return model_cache["model"], model_cache["version"]

# Ну и пошли эндпоинты по закоулочкам
@app.get("/health")
def health():
    _, version = get_latest_prod_model()
    return {"status": "ok", "loaded_model_version": version}

# Это для логгирования
@app.post("/predict")
def predict(req: PredictionRequest):
    model, version = get_latest_prod_model()
    if model is None:
        raise HTTPException(status_code=503, detail="production модель еще не обучена")

    spread_24h = req.high_24h - req.low_24h
    volume_to_cap = req.total_volume / (req.market_cap + 1e-6)

    features = pd.DataFrame([{
        "current_price": req.current_price,
        "total_volume": req.total_volume,
        "high_24h": req.high_24h,
        "low_24h": req.low_24h,
        "spread_24h": spread_24h,
        "volume_to_cap": volume_to_cap,
        "price_change_pct_24h": req.price_change_pct_24h
    }])

    prediction = model.predict(features)[0]
    return {
        "model_version": version,
        "predicted_next_price": float(prediction)
    }
