"""
Rain Prediction - Flask API
Endpoints:
  POST /predict        – predict rain from weather inputs
  GET  /models         – return all model accuracy metrics
  GET  /feature-importance – return RF feature importances
  GET  /health         – health check
"""

import os, json
import numpy as np
import joblib
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__, static_folder='../frontend', static_url_path='/')
CORS(app)

@app.route("/")
def index():
    return app.send_static_file("index.html")

# ── Load artefacts ─────────────────────────────────────────────────────────────
BASE = os.path.join(os.path.dirname(__file__), "models")

scaler   = joblib.load(os.path.join(BASE, "scaler.pkl"))
FEATURES = json.load(open(os.path.join(BASE, "features.json")))
RESULTS  = json.load(open(os.path.join(BASE, "results.json")))
FI       = json.load(open(os.path.join(BASE, "feature_importance.json")))

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree":       "decision_tree.pkl",
    "Random Forest":       "random_forest.pkl",
    "SVM":                 "svm.pkl",
}
SCALED_MODELS = {"Logistic Regression", "SVM"}

MODELS = {}
for name, fname in MODEL_FILES.items():
    MODELS[name] = joblib.load(os.path.join(BASE, fname))

print("[OK] All models loaded.")

# ── Helper ─────────────────────────────────────────────────────────────────────
def build_feature_vector(data: dict) -> np.ndarray:
    """Build a 1-row numpy array from request JSON."""
    row = []
    for feat in FEATURES:
        val = data.get(feat)
        if val is None:
            raise ValueError(f"Missing feature: {feat}")
        row.append(float(val))
    return np.array([row])

# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/health")
def health():
    return jsonify({"status": "ok", "models_loaded": list(MODELS.keys())})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)

    try:
        X_raw = build_feature_vector(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    X_scaled = scaler.transform(X_raw)

    predictions = {}
    for name, model in MODELS.items():
        X_in = X_scaled if name in SCALED_MODELS else X_raw
        pred  = int(model.predict(X_in)[0])
        prob  = float(model.predict_proba(X_in)[0][1])
        predictions[name] = {
            "prediction": pred,
            "label":      "Rain" if pred == 1 else "No Rain",
            "probability": round(prob * 100, 2),
        }

    # Majority vote
    votes      = sum(1 for p in predictions.values() if p["prediction"] == 1)
    consensus  = "Rain" if votes >= 2 else "No Rain"
    avg_prob   = round(
        sum(p["probability"] for p in predictions.values()) / len(predictions), 2
    )

    return jsonify({
        "input":      {f: data[f] for f in FEATURES},
        "predictions": predictions,
        "consensus":  consensus,
        "avg_probability": avg_prob,
        "votes_for_rain": votes,
        "total_models": len(MODELS),
    })


@app.route("/models")
def models_info():
    return jsonify(RESULTS)


@app.route("/feature-importance")
def feature_importance():
    return jsonify(FI)


@app.route("/forecast")
def forecast():
    lat = request.args.get("lat", 30.1978, type=float)
    lon = request.args.get("lon", 71.4697, type=float)
    
    # Fetch live forecast from Open-Meteo for today and tomorrow
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": ["temperature_2m_max", "relative_humidity_2m_max", "surface_pressure_mean", 
                  "wind_speed_10m_max", "cloud_cover_mean"],
        "timezone": "auto",
        "forecast_days": 2
    }
    
    try:
        res = requests.get(url, params=params)
        res.raise_for_status()
        data = res.json()
        daily = data["daily"]
    except Exception as e:
        return jsonify({"error": f"Failed to fetch live weather: {str(e)}"}), 500

    results = []
    
    for i in range(2):
        temp = daily["temperature_2m_max"][i]
        humidity = daily["relative_humidity_2m_max"][i]
        pressure = daily["surface_pressure_mean"][i]
        wind_speed = daily["wind_speed_10m_max"][i]
        cloud_cover = daily["cloud_cover_mean"][i]
        
        # Approximate dew point
        dew_point = temp - ((100 - humidity) / 5)
        
        day_data = {
            "temperature": round(temp, 2),
            "humidity": round(humidity, 2),
            "pressure": round(pressure, 2),
            "wind_speed": round(wind_speed, 2),
            "cloud_cover": round(cloud_cover, 2),
            "dew_point": round(dew_point, 2)
        }
        
        X_raw = build_feature_vector(day_data)
        X_scaled = scaler.transform(X_raw)
        
        predictions = {}
        for name, model in MODELS.items():
            X_in = X_scaled if name in SCALED_MODELS else X_raw
            pred  = int(model.predict(X_in)[0])
            prob  = float(model.predict_proba(X_in)[0][1])
            predictions[name] = {
                "prediction": pred,
                "label":      "Rain" if pred == 1 else "No Rain",
                "probability": round(prob * 100, 2),
            }
            
        votes      = sum(1 for p in predictions.values() if p["prediction"] == 1)
        consensus  = "Rain" if votes >= 2 else "No Rain"
        avg_prob   = round(sum(p["probability"] for p in predictions.values()) / len(predictions), 2)
        
        results.append({
            "day": "Today" if i == 0 else "Tomorrow",
            "date": daily["time"][i],
            "weather": day_data,
            "predictions": predictions,
            "consensus": consensus,
            "avg_probability": avg_prob,
            "votes_for_rain": votes,
            "total_models": len(MODELS)
        })

    return jsonify({"forecast": results})


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=5000)
