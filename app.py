from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd

from features import add_features


ROOT = Path(__file__).resolve().parent
ARTIFACT = joblib.load(ROOT / "models" / "final_pipeline.joblib")
PIPELINE = ARTIFACT["pipeline"]
FEATURE_COLUMNS = ARTIFACT["feature_columns"]

app = FastAPI(title="Industrial Compressor Unscheduled-Stop API")


class CompressorInput(BaseModel):
    discharge_pressure: float = Field(ge=5.0, le=12.0)
    motor_temperature: float = Field(ge=45.0, le=105.0)
    vibration: float = Field(ge=0.0)
    duty_cycle: float = Field(ge=0.0, le=100.0)
    days_since_service: float = Field(ge=0.0, le=180.0)
    filter_pressure_drop: float = Field(ge=0.1, le=2.0)
    cooling_airflow: float = Field(ge=40.0, le=100.0)
    standby_compressor: int = Field(ge=0, le=1)


@app.get("/health")
def health():
    return {"status": "healthy", "model": ARTIFACT["model_name"]}


@app.post("/predict")
def predict(payload: CompressorInput):
    frame = pd.DataFrame([payload.model_dump()])
    frame = add_features(frame)
    prediction = int(PIPELINE.predict(frame[FEATURE_COLUMNS])[0])
    label = "Shutdown Risk" if prediction == 1 else "Normal Operation"
    return {"prediction": prediction, "status": label}
