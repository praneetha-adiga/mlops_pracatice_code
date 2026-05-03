import requests
import json
import time
import os
import random
import pandas as pd

os.makedirs("logs", exist_ok=True)

url = "http://127.0.0.1:8500/estimate"

# Load drift data (for last 10 requests)
df = pd.read_csv("data/new_data.csv")

logs_file = "logs/predictions.jsonl"


def send_request(payload):
    response = requests.post(url, json=payload).json()

    log = {
        "input": payload,
        "prediction": response["prediction"]
    }

    with open(logs_file, "a") as f:
        f.write(json.dumps(log) + "\n")

    return response["prediction"]


# -------------------------
# 40 NORMAL REQUESTS
# -------------------------
for i in range(40):
    payload = {
        "gpu_memory_gb": random.choice([8, 16, 24, 32, 40, 48, 64]),
        "batch_size": random.choice([16, 32, 64, 128]),
        "model_params_millions": random.choice([50, 100, 200, 500, 800, 1000]),
        "queue_depth": random.randint(1, 10)
    }

    send_request(payload)
    time.sleep(0.1)


# -------------------------
# 10 DRIFT REQUESTS
# -------------------------
drift_samples = df.sample(10)

for _, row in drift_samples.iterrows():
    payload = {
        "gpu_memory_gb": int(row["gpu_memory_gb"]),
        "batch_size": int(row["batch_size"]),
        "model_params_millions": int(row["model_params_millions"]),
        "queue_depth": int(row["queue_depth"])
    }

    send_request(payload)
    time.sleep(0.1)

print("Traffic simulation completed")