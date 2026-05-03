import requests
import json
import os

# Ensure results folder exists
os.makedirs("results", exist_ok=True)

# 1. Health check
health = requests.get("http://127.0.0.1:8500/status").json()

# 2. Test prediction
payload = {
    "gpu_memory_gb": 40,
    "batch_size": 64,
    "model_params_millions": 1500,
    "queue_depth": 8
}

pred = requests.post(
    "http://127.0.0.1:8500/estimate",
    json=payload
).json()

# 3. Build final output
output = {
    "health_endpoint": "/status",
    "predict_endpoint": "/estimate",
    "port": 8500,
    "health_response": health,
    "test_input": payload,
    "prediction": float(pred["prediction"])
}

# 4. Save file
with open("results/step2_serving.json", "w") as f:
    json.dump(output, f, indent=4)

print("step2_serving.json created successfully")