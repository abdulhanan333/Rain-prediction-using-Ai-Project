"""
Rain Prediction - Model Training Script
Generates synthetic weather data and trains multiple ML models.
"""

import numpy as np
import pandas as pd
import joblib
import os
import json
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

# ── Reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

# ── Output directories ────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)

# ── 1. Generate realistic synthetic weather dataset ───────────────────────────
def generate_dataset(n=5000):
    temperature  = np.random.uniform(10, 40, n)          # °C
    humidity     = np.random.uniform(30, 100, n)          # %
    pressure     = np.random.uniform(990, 1020, n)        # hPa
    wind_speed   = np.random.uniform(0, 50, n)            # km/h
    cloud_cover  = np.random.uniform(0, 100, n)           # %
    dew_point    = temperature - ((100 - humidity) / 5)   # °C (approx)

    # Rain logic: high humidity + low pressure + high cloud cover → rain
    rain_score = (
          0.40 * (humidity / 100)
        + 0.25 * ((1020 - pressure) / 30)
        + 0.20 * (cloud_cover / 100)
        + 0.10 * (wind_speed / 50)
        - 0.05 * ((temperature - 10) / 30)
        + np.random.normal(0, 0.08, n)          # noise
    )
    rain = (rain_score > 0.45).astype(int)

    df = pd.DataFrame({
        "temperature": temperature.round(2),
        "humidity":    humidity.round(2),
        "pressure":    pressure.round(2),
        "wind_speed":  wind_speed.round(2),
        "cloud_cover": cloud_cover.round(2),
        "dew_point":   dew_point.round(2),
        "rain":        rain,
    })
    return df

print("[*] Generating dataset...")
df = generate_dataset(5000)
df.to_csv("models/weather_data.csv", index=False)
print(f"[OK] Dataset: {len(df)} rows  |  Rain ratio: {df['rain'].mean()*100:.1f}%")

# ── 2. Prepare features / target ──────────────────────────────────────────────
FEATURES = ["temperature", "humidity", "pressure", "wind_speed", "cloud_cover", "dew_point"]
X = df[FEATURES].values
y = df["rain"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features (needed for LR & SVM)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 3. Define & train models ──────────────────────────────────────────────────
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

# ── 4. Feature importance (Random Forest) ────────────────────────────────────
rf_model = models["Random Forest"]
importances = rf_model.feature_importances_
feature_importance = {f: round(float(i) * 100, 2)
                      for f, i in zip(FEATURES, importances)}
feature_importance = dict(sorted(feature_importance.items(),
                                  key=lambda x: x[1], reverse=True))

# ── 5. Persist everything ─────────────────────────────────────────────────────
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

print("\n\n[DONE] All models saved to models/")
print("[Results]")
for name, r in results.items():
    print(f"  {name:22s}  Acc={r['accuracy']}%  F1={r['f1_score']}%  AUC={r['auc_roc']}%")
print("\n[Feature Importances - Random Forest]")
for feat, imp in feature_importance.items():
    bar = "-" * int(imp // 3)
    print(f"  {feat:12s}  {imp:5.2f}%  {bar}")
