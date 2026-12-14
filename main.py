from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).with_name("model_pipeline.joblib")
models: dict = {}

# Update these labels to match what 0 and 1 represent in your training target
LABEL_MAP: dict[str, str] = {
    "0": "No Sleep Disorder",
    "1": "Sleep Disorder",
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace "*" with your actual frontend origin(s) in production
    allow_credentials=False,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)

class SleepInput(BaseModel):
    age: int = Field(..., ge=1, le=120)
    gender: str = Field(..., min_length=1)
    occupation: str = Field(..., min_length=1)
    work_hours_week: float = Field(..., ge=0.0, le=120.0)
    shift_work: Literal[0, 1]
    stress_level: int = Field(..., ge=1, le=10)
    bmi: float = Field(..., ge=10.0, le=80.0)
    smoker: Literal[0, 1]
    alcohol_drinks_week: int = Field(..., ge=0, le=100)
    caffeine_mg_day: int = Field(..., ge=0, le=2000)
    screen_min_before_bed: int = Field(..., ge=0, le=600)
    exercise_min_week: int = Field(..., ge=0, le=2500)
    steps_per_day: int = Field(..., ge=0, le=100000)
    resting_heart_rate: int = Field(..., ge=30, le=220)
    bedtime_hour: float = Field(..., ge=0.0, le=24.0)
    sleep_hours: float = Field(..., ge=0.0, le=24.0)
    sleep_quality: int = Field(..., ge=1, le=10)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    models["pipeline"] = joblib.load(MODEL_PATH)
    yield
    models.clear()


app = FastAPI(title="Sleep Disorder Prediction API", lifespan=lifespan)


@app.get("/")
def home():
    return {"status": "ok", "project": "sleepDisorderPrediction"}


@app.post("/predict")
def predict(payload: SleepInput):
    pipeline = models.get("pipeline")
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model pipeline is not loaded")

    input_df = pd.DataFrame([payload.model_dump()])
    prediction_key = str(pipeline.predict(input_df)[0])

    result: dict = {
        "prediction": prediction_key,
        "prediction_label": LABEL_MAP.get(prediction_key, prediction_key),
    }

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(input_df)[0].tolist()
        classes = [str(c) for c in getattr(pipeline, "classes_", range(len(probs)))]
        result["probabilities"] = dict(zip(classes, probs))
        result["labeled_probabilities"] = {
            LABEL_MAP.get(cls, cls): prob for cls, prob in zip(classes, probs)
        }

    return result