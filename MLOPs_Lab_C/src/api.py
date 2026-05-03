from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import json
from datetime import datetime
import os

# Load model
model = joblib.load("models/best_model.pkl")

app = FastAPI()

# Ensure logs folder exists
os.makedirs("logs", exist_ok=True)


# -------------------------
# Input Validation Schema
# -------------------------
class JobInput(BaseModel):
    gpu_memory_gb: int = Field(ge=8, le=80)
    batch_size: int = Field(ge=8, le=256)
    model_params_millions: int = Field(ge=10, le=7000)
    queue_depth: int = Field(ge=1, le=20)


# -------------------------
# Health Check
# -------------------------
@app.get("/status")
def status():
    return {
        "status": "running",
        "model": "best_model",
        "version": "1.0"
    }


# -------------------------
# Prediction Endpoint
# -------------------------
@app.post("/estimate")
def estimate(data: JobInput):

    input_data = [[
        data.gpu_memory_gb,
        data.batch_size,
        data.model_params_millions,
        data.queue_depth
    ]]

    prediction = model.predict(input_data)[0]

    log_entry = {
        "timestamp": str(datetime.now()),
        "input": data.dict(),
        "prediction": float(prediction),
        "endpoint": "/estimate"
    }

    # Save log
    with open("logs/predictions.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return {"prediction": float(prediction)}