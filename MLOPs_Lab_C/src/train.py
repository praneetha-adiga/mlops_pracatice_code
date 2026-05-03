import os

os.environ["MLFLOW_TRACKING_URI"] = "file:./mlruns"
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import joblib
import os
import json

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("job_completion_min", axis=1)
y = df["job_completion_min"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# MLflow setup
mlflow.set_experiment("gpuforge-job-completion")


# MAPE function
def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


results = []


# =========================
# Ridge Model
# =========================
ridge = Ridge()
ridge.fit(X_train, y_train)

ridge_pred = ridge.predict(X_test)

ridge_mae = mean_absolute_error(y_test, ridge_pred)
ridge_rmse = np.sqrt(mean_squared_error(y_test, ridge_pred))
ridge_r2 = r2_score(y_test, ridge_pred)
ridge_mape = mape(y_test, ridge_pred)

with mlflow.start_run():
    mlflow.log_param("model", "Ridge")
    mlflow.log_metric("mae", ridge_mae)
    mlflow.log_metric("rmse", ridge_rmse)
    mlflow.log_metric("r2", ridge_r2)
    mlflow.log_metric("mape", ridge_mape)
    mlflow.set_tag("experiment_type", "baseline_comparison")

results.append({
    "name": "Ridge",
    "mae": ridge_mae,
    "rmse": ridge_rmse,
    "r2": ridge_r2,
    "mape": ridge_mape,
    "model": ridge
})


# =========================
# Gradient Boosting Model
# =========================
gbr = GradientBoostingRegressor(random_state=42)
gbr.fit(X_train, y_train)

gbr_pred = gbr.predict(X_test)

gbr_mae = mean_absolute_error(y_test, gbr_pred)
gbr_rmse = np.sqrt(mean_squared_error(y_test, gbr_pred))
gbr_r2 = r2_score(y_test, gbr_pred)
gbr_mape = mape(y_test, gbr_pred)

with mlflow.start_run():
    mlflow.log_param("model", "GradientBoosting")
    mlflow.log_metric("mae", gbr_mae)
    mlflow.log_metric("rmse", gbr_rmse)
    mlflow.log_metric("r2", gbr_r2)
    mlflow.log_metric("mape", gbr_mape)
    mlflow.set_tag("experiment_type", "baseline_comparison")

results.append({
    "name": "GradientBoosting",
    "mae": gbr_mae,
    "rmse": gbr_rmse,
    "r2": gbr_r2,
    "mape": gbr_mape,
    "model": gbr
})


# =========================
# Select best model
# =========================
best = min(results, key=lambda x: x["rmse"])


# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(best["model"], "models/best_model.pkl")


# Save JSON
os.makedirs("results", exist_ok=True)

output = {
    "experiment_name": "gpuforge-job-completion",
    "models": [
        {
            "name": r["name"],
            "mae": r["mae"],
            "rmse": r["rmse"],
            "r2": r["r2"],
            "mape": r["mape"]
        } for r in results
    ],
    "best_model": best["name"],
    "best_metric_name": "rmse",
    "best_metric_value": best["rmse"]
}

with open("results/step1_tracking.json", "w") as f:
    json.dump(output, f, indent=4)