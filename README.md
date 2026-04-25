# RainAI — Rain Prediction Using Machine Learning

> **Team:** Abdul Hanan (2024-CS-F004) · Muhammad Ali Azam (2024-CS-F046)

---
Frontend:
http://localhost:5000/

## 🚀 Quick Start

**Just double-click `START.bat`** — it will:
1. Install all Python dependencies
2. Train all 4 ML models on synthetic weather data
3. Launch the Flask API server
4. Open the beautiful dashboard in your browser

---

## 📁 Project Structure

```
AI Project/
├── START.bat                    ← One-click launcher
├── README.md
├── backend/
│   ├── app.py                   ← Flask REST API
│   ├── train_model.py           ← Model training script
│   ├── requirements.txt         ← Python dependencies
│   └── models/                  ← Auto-generated after training
│       ├── logistic_regression.pkl
│       ├── decision_tree.pkl
│       ├── random_forest.pkl
│       ├── svm.pkl
│       ├── scaler.pkl
│       ├── results.json
│       ├── feature_importance.json
│       └── weather_data.csv
└── frontend/
    ├── index.html               ← Dashboard UI
    ├── style.css                ← Design system
    └── app.js                   ← Frontend logic
```

---

## 🤖 ML Models

| Model               | Description                              |
|---------------------|------------------------------------------|
| Logistic Regression | Linear probabilistic classifier          |
| Decision Tree       | Rule-based tree classifier (depth=8)     |
| Random Forest       | Ensemble of 100 decision trees           |
| SVM (RBF Kernel)    | Support vector machine with RBF kernel   |

---

## 🌦️ Input Features

| Feature      | Range        | Unit  |
|--------------|-------------|-------|
| Temperature  | 10 – 40     | °C    |
| Humidity     | 30 – 100    | %     |
| Pressure     | 990 – 1020  | hPa   |
| Wind Speed   | 0 – 50      | km/h  |
| Cloud Cover  | 0 – 100     | %     |
| Dew Point    | -10 – 30    | °C    |

---

## 🌐 API Endpoints

| Method | Endpoint              | Description                        |
|--------|-----------------------|------------------------------------|
| GET    | `/health`             | API health check                   |
| POST   | `/predict`            | Predict rain from weather inputs   |
| GET    | `/models`             | All model performance metrics      |
| GET    | `/feature-importance` | Random Forest feature importances  |

### Example POST `/predict`
```json
{
  "temperature": 22.5,
  "humidity": 80,
  "pressure": 1002,
  "wind_speed": 20,
  "cloud_cover": 75,
  "dew_point": 18
}
```

---

## 🛠️ Manual Setup

```bash
# 1. Install dependencies
cd backend
pip install -r requirements.txt

# 2. Train models
python train_model.py

# 3. Start API
python app.py

# 4. Open frontend/index.html in your browser
```

---

## 📊 Dashboard Features

- 🎯 **Live Prediction** — Interactive sliders for all 6 weather features
- 📊 **Model Comparison** — Bar & radar charts for 5 performance metrics
- 🔍 **Feature Importance** — Doughnut chart + animated progress bars
- 🌧️ **Consensus Voting** — All 4 models vote, majority wins
- 🎨 **Beautiful UI** — Dark glassmorphism design with animations
