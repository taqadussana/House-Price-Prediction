"""
train_model.py
Trains a RandomForestRegressor on the housing dataset, saves the model,
and also saves accuracy metrics + feature importances so the Streamlit
app can display them (model accuracy card, feature importance chart).
"""

import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import numpy as np

# ---------- Load data ----------
data = pd.read_csv("house_data.csv")

X = data.drop("medv", axis=1)
y = data["medv"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------- Train model ----------
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

# ---------- Evaluate ----------
preds = model.predict(X_test)

r2 = r2_score(y_test, preds)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))

print(f"R2 Score: {r2:.4f}")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

# ---------- Feature importance ----------
importances = dict(zip(X.columns, model.feature_importances_.tolist()))
importances = dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))

# ---------- Save everything ----------
joblib.dump(model, "model.pkl")

metrics = {
    "r2_score": round(r2, 4),
    "mae": round(mae, 4),
    "rmse": round(rmse, 4),
    "n_train": len(X_train),
    "n_test": len(X_test),
    "feature_importances": importances,
    "feature_columns": list(X.columns),
}

with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("\nModel saved to model.pkl")
print("Metrics saved to metrics.json")
