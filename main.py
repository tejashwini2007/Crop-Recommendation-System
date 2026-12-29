
import os
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict

BASE_DIR = Path(__file__).resolve().parent

bundle = joblib.load(BASE_DIR / "model.joblib")

model = bundle["pipeline"]
features = bundle["features"]

app = FastAPI()

frontend_origin = os.getenv(
    "FRONTEND_ORIGIN",
    "http://localhost:8080"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in frontend_origin.split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

class CropInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    N: float | None = None
    P: float | None = None
    K: float | None = None
    temperature: float | None = None
    humidity: float | None = None
    ph: float | None = None
    rainfall: float | None = None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "features": features,
        "target": "label"
    }


@app.post("/predict")
def predict(data: CropInput):

    values = data.model_dump()

    missing = [
        f for f in features
        if values.get(f) is None
    ]

    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing values: {missing}"
        )

    input_data = pd.DataFrame(
        [{f: values[f] for f in features}]
    )

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    return {
        "prediction": str(prediction),
        "confidence": float(max(probabilities)),
        "target": "label"
    }
