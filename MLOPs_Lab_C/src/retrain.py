import pandas as pd
import numpy as np
import json
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)


# -------------------------
# Load datasets
# -------------------------
train = pd.read_csv("data/training_data.csv")
new = pd.read_csv("data/new_data.csv")

combined = pd.concat([train, new])

X = combined.drop("job_completion_min", axis=1)
y = combined["job_completion_min"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -------------------------
# Load CHAMPION model
# (from Task 1)
# -------------------------
champion_model = joblib.load("models/best_model.pkl")


# -------------------------
# Evaluate old model
# -------------------------
champ_pred = champion_model.predict(X_test)
champion_rmse = np.sqrt(mean_squared_error(y_test, champ_pred))


# -------------------------
# Retrain SAME model type
# -------------------------
if isinstance(champion_model, Ridge):
    new_model = Ridge()
else:
    new_model = GradientBoostingRegressor(random_state=42)

new_model.fit(X_train, y_train)

retrained_pred = new_model.predict(X_test)
retrained_rmse = np.sqrt(mean_squared_error(y_test, retrained_pred))


# -------------------------
# Compare performance
# -------------------------
improvement = champion_rmse - retrained_rmse

if improvement >= 0.5:
    action = "promoted"
    joblib.dump(new_model, "models/best_model.pkl")
else:
    action = "kept_champion"


# -------------------------
# Save results JSON
# -------------------------
output = {
    "original_data_rows": len(train),
    "new_data_rows": len(new),
    "combined_data_rows": len(combined),
    "champion_rmse": float(champion_rmse),
    "retrained_rmse": float(retrained_rmse),
    "improvement": float(improvement),
    "min_improvement_threshold": 0.5,
    "action": action,
    "comparison_metric": "rmse"
}

with open("results/step4_retraining.json", "w") as f:
    json.dump(output, f, indent=4)

print("Retraining completed:", action)