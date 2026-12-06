import json
import math
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


MODEL_PATH = Path(__file__).resolve().parents[1] / "solar_weights.json"
with MODEL_PATH.open(encoding="utf-8") as model_file:
    model = json.load(model_file)

coefficients = model["coef"]
intercept = model["intercept"]
if len(coefficients) != 3:
    raise ValueError("solar_weights.json must contain exactly three coefficients")
if not all(math.isfinite(value) for value in [*coefficients, intercept]):
    raise ValueError("solar_weights.json coefficients and intercept must be finite numbers")


app = FastAPI(
    title="Solar Power Prediction API",
    description="Predict plant AC power from the trained solar model.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)


class PredictionInput(BaseModel):
    ambient_temperature: float = Field(allow_inf_nan=False)
    module_temperature: float = Field(allow_inf_nan=False)
    irradiation: float = Field(ge=0, allow_inf_nan=False)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict_power(values: PredictionInput) -> dict[str, float]:
    features = [
        values.ambient_temperature,
        values.module_temperature,
        values.irradiation,
    ]
    ac_power_w = intercept + sum(
        coefficient * feature
        for coefficient, feature in zip(coefficients, features)
    )
    return {
        "ac_power_w": ac_power_w,
        "ac_power_kw": ac_power_w / 1000,
    }
