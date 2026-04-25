"""
Download historical daily weather data from Open-Meteo API and train ML models.
Location: Multan, Pakistan (Lat: 30.1978, Lon: 71.4697)
Timeframe: 2013-01-01 to 2023-12-31
"""

import requests
import pandas as pd
import numpy as np
import os
import json
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score
)

print("[*] Fetching historical weather data from Open-Meteo API...")

url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": 30.1978,
    "longitude": 71.4697,
    "start_date": "2013-01-01",
    "end_date": "2023-12-31",
    "daily": ["temperature_2m_mean", "relative_humidity_2m_mean", "surface_pressure_mean", 
              "wind_speed_10m_max", "cloud_cover_mean", "precipitation_sum"],
    "timezone": "auto"
}

response = requests.get(url, params=params)
if response.status_code != 200:
    print(f"Error fetching data: {response.text}")
    exit(1)

data = response.json()
daily = data["daily"]

df = pd.DataFrame({
    "date": pd.to_datetime(daily["time"]),
    "temperature": daily["temperature_2m_mean"],
    "humidity": daily["relative_humidity_2m_mean"],
    "pressure": daily["surface_pressure_mean"],
    "wind_speed": daily["wind_speed_10m_max"],
    "cloud_cover": daily["cloud_cover_mean"],
    "precipitation": daily["precipitation_sum"]
})

# Drop missing values
df = df.dropna()

# Compute dew point approximation
df["dew_point"] = df["temperature"] - ((100 - df["humidity"]) / 5)

# Target variable: rain (1 if precipitation > 0.5 mm, else 0)
df["rain"] = (df["precipitation"] > 0.5).astype(int)

# Reorder columns
FEATURES = ["temperature", "humidity", "pressure", "wind_speed", "cloud_cover", "dew_point"]
df = df[["date"] + FEATURES + ["rain"]]

print(f"[OK] Fetched {len(df)} days of historical data.")
print(f"[OK] Rain ratio: {df['rain'].mean()*100:.1f}%")

# Save the real dataset
os.makedirs("models", exist_ok=True)
df.to_csv("models/real_weather_data.csv", index=False)

# ── Prepare features / target ──────────────────────────────────────────────
X = df[FEATURES].values
y = df["rain"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features (needed for LR & SVM)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Define & train models ──────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM":                 SVC(kernel="rbf", probability=True, random_state=42),
}

results = {}

for name, model in models.items():
    print(f"\n[>>] Training: {name}")
    use_scaled = name in ("Logistic Regression", "SVM")
    Xtr = X_train_sc if use_scaled else X_train
    Xte = X_test_sc  if use_scaled else X_test

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob)
    cm   = confusion_matrix(y_test, y_pred).tolist()

    cv_scores = cross_val_score(model, Xtr, y_train, cv=5, scoring="accuracy")

    results[name] = {
        "accuracy":  round(acc  * 100, 2),
        "precision": round(prec * 100, 2),
        "recall":    round(rec  * 100, 2),
        "f1_score":  round(f1   * 100, 2),
        "auc_roc":   round(auc  * 100, 2),
        "cv_mean":   round(cv_scores.mean() * 100, 2),
        "cv_std":    round(cv_scores.std()  * 100, 2),
        "confusion_matrix": cm,
    }

    print(f"    Acc={acc*100:.2f}%  Prec={prec*100:.2f}%  Rec={rec*100:.2f}%  F1={f1*100:.2f}%  AUC={auc*100:.2f}%")

# ── Feature importance (Random Forest) ────────────────────────────────────
rf_model = models["Random Forest"]
importances = rf_model.feature_importances_
feature_importance = {f: round(float(i) * 100, 2)
                      for f, i in zip(FEATURES, importances)}
feature_importance = dict(sorted(feature_importance.items(),
                                  key=lambda x: x[1], reverse=True))

# ── Persist everything ─────────────────────────────────────────────────────
for name, model in models.items():
    fname = name.lower().replace(" ", "_")
    joblib.dump(model, f"models/{fname}.pkl")

joblib.dump(scaler, "models/scaler.pkl")

with open("models/results.json", "w") as f:
    json.dump(results, f, indent=2)

with open("models/feature_importance.json", "w") as f:
    json.dump(feature_importance, f, indent=2)

with open("models/features.json", "w") as f:
    json.dump(FEATURES, f)

print("\n\n[DONE] All real dataset models saved to models/")
