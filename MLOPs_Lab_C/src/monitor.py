import pandas as pd
import json
import os

os.makedirs("results", exist_ok=True)

# -------------------------
# Load training data stats
# -------------------------
train_df = pd.read_csv("data/training_data.csv")

train_mean_params = train_df["model_params_millions"].mean()
train_mean_queue = train_df["queue_depth"].mean()


# -------------------------
# Load prediction logs
# -------------------------
logs = []
with open("logs/predictions.jsonl", "r") as f:
    for line in f:
        logs.append(json.loads(line))

live_df = pd.DataFrame([x["input"] for x in logs])

live_mean_params = live_df["model_params_millions"].mean()
live_mean_queue = live_df["queue_depth"].mean()


# -------------------------
# Drift calculation
# -------------------------
shift_params = abs(live_mean_params - train_mean_params)
shift_queue = abs(live_mean_queue - train_mean_queue)


alerts = []

# Rule 1
if shift_params > 500:
    status = "ALERT"
else:
    status = "OK"

alerts.append({
    "feature": "model_params_millions",
    "train_mean": train_mean_params,
    "live_mean": live_mean_params,
    "shift": shift_params,
    "threshold": 500,
    "status": status
})

# Rule 2
if shift_queue > 5:
    status = "ALERT"
else:
    status = "OK"

alerts.append({
    "feature": "queue_depth",
    "train_mean": train_mean_queue,
    "live_mean": live_mean_queue,
    "shift": shift_queue,
    "threshold": 5,
    "status": status
})


# -------------------------
# Final JSON output
# -------------------------
output = {
    "total_predictions": len(logs),
    "mean_prediction": sum(x["prediction"] for x in logs) / len(logs),
    "drift_detected": any(a["status"] == "ALERT" for a in alerts),
    "alerts": alerts
}

with open("results/step3_monitoring.json", "w") as f:
    json.dump(output, f, indent=4)

print("Monitoring completed")