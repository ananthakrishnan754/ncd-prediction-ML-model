# NCD Predict — Kerala Health Screening

Non-invasive diabetes & hypertension risk prediction for Kerala's 35+ population. Designed for ASHA/Kudumbashree community health workers.

## Features

- **Dual-target prediction** — Diabetes (ROC-AUC 0.76) and Hypertension (ROC-AUC 0.75) from 13 non-invasive features
- **Explainable AI** — SHAP-based risk factor breakdown for every prediction
- **Offline-capable field worker UI** — Mobile-friendly web app
- **Wearable data integration** — Accepts Google Fit / Health Connect data
- **JWT authentication** — Per-user prediction history

## Screenshots

| Prediction Form | Results |
|:---:|:---:|
| ![Form](img/Screenshot%20From%202026-05-29%2000-30-44.png) | ![Results](img/Screenshot%20From%202026-05-29%2000-31-49.png) |

## Tech Stack

| Layer | Tech |
|-------|------|
| Backend | FastAPI (async), SQLAlchemy 2.0, PostgreSQL 16 |
| ML | LightGBM, Optuna, SHAP, scikit-learn |
| Auth | JWT (python-jose + passlib/bcrypt) |
| Frontend | Vanilla HTML/CSS/JS (no build tools) |
| Infra | Docker Compose, Alembic migrations, GitHub Actions |

## Model Performance

| Target | ROC-AUC | PR-AUC | Sens@90%Spec |
|--------|---------|--------|-------------|
| Diabetes | 0.758 | 0.458 | 0.401 |
| Hypertension | 0.748 | 0.528 | 0.362 |

Top features (diabetes): family history, BMI, waist circumference, resting HR, age.

## Quick Start

```bash
# Clone
git clone https://github.com/ananthakrishnan754/ncd-prediction-ML-model.git
cd ncd-prediction-ML-model

# Python setup
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Generate data & train models
python data/generate_synthetic_data.py
python models/train_model.py

# Run with PostgreSQL (Docker)
docker compose up -d db
alembic upgrade head
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/user/create` | Register user |
| POST | `/token` | Login (JWT) |
| POST | `/predict` | Predict both targets |
| POST | `/predict?target=has_diabetes` | Predict diabetes only |
| GET | `/user/{id}/history` | Prediction history |
| POST | `/health-data` | Submit wearable data |
| GET | `/health-data` | Get wearable records |
| GET | `/health` | Health check |
| GET | `/user/me` | Current user info |

## Project Structure

```
├── backend/          # FastAPI app (async SQLAlchemy + JWT)
├── data/             # Synthetic data generator
├── frontend/         # HTML/CSS/JS dashboard
├── migrations/       # Alembic migrations
├── models/           # ML training pipeline (LightGBM + Optuna + SHAP)
├── tests/            # 35 pytest tests
├── docker-compose.yml
└── .github/workflows/ci.yml
```

## Data Sources

Current: **synthetic data** (10K rows, calibrated to Kerala prevalence).  
Planned: NFHS-5 Kerala, NHM Kerala screening data, or medical college partnerships.
