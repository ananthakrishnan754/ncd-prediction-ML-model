import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends, status, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from jose import JWTError, jwt
from passlib.context import CryptContext

from backend.database import init_db, get_db
from backend.models import User, PredictionHistory, HealthData
from backend.schemas import (
    PredictInput, PredictOutput, UserCreate, UserOut, Token, HistoryOut, HealthDataInput,
)

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

with open(MODEL_DIR / "model_config.json") as f:
    MODEL_CONFIG = json.load(f)

FEATURES = MODEL_CONFIG["features"]
MODELS = {}


def load_models():
    for target, cfg in MODEL_CONFIG["models"].items():
        MODELS[target] = {
            "model": joblib.load(MODEL_DIR / cfg["model_file"]),
            "scaler": joblib.load(MODEL_DIR / cfg["scaler_file"]),
            "explainer": joblib.load(MODEL_DIR / cfg["explainer_file"]),
            "cfg": cfg,
        }


load_models()

SECRET_KEY = "change-this-in-production-to-a-long-random-string"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield


app = FastAPI(
    title="NCD Predict API",
    description="Non-invasive NCD risk prediction (Diabetes, Hypertension)",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def verify_password(plain, hashed):
    return pwd_context.verify(plain, hashed)


def get_password_hash(password):
    return pwd_context.hash(password)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (expires_delta or timedelta(minutes=15))
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db),
):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception

    result = await db.execute(select(User).where(User.username == username))
    user = result.scalar_one_or_none()
    if user is None:
        raise credentials_exception
    return user


def compute_risk_category(score: float) -> str:
    if score < 0.15:
        return "low"
    elif score < 0.30:
        return "moderate"
    elif score < 0.50:
        return "high"
    return "very high"


def predict_target(target: str, features: dict) -> tuple:
    engine = MODELS[target]
    df = pd.DataFrame([features])[FEATURES]
    is_lr = engine["cfg"]["model_name"] == "LogisticRegression"
    X_input = engine["scaler"].transform(df) if is_lr else df.values
    prob = engine["model"].predict_proba(X_input)[0, 1]
    risk_score = round(float(prob), 4)
    risk_category = compute_risk_category(risk_score)

    shap_values = engine["explainer"].shap_values(df.values if not is_lr else X_input)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_vals = shap_values[0]

    contributions = sorted(zip(FEATURES, shap_vals), key=lambda x: abs(x[1]), reverse=True)
    risk_factors = []
    for feat, contrib in contributions[:5]:
        risk_factors.append({
            "feature": feat,
            "value": features[feat],
            "impact": round(float(contrib), 4),
            "direction": "increases" if contrib > 0 else "decreases",
        })

    return {
        "label": engine["cfg"]["label"],
        "target": target,
        "risk_score": risk_score,
        "risk_category": risk_category,
        "risk_factors": risk_factors,
    }


@app.get("/")
async def root():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "NCD Predict API v2"}


@app.get("/health")
def health():
    targets = {t: c["label"] for t, c in MODEL_CONFIG["models"].items()}
    return {"status": "ok", "version": MODEL_CONFIG["version"], "targets": targets}


@app.get("/user/me", response_model=UserOut)
async def get_me(current_user: User = Depends(get_current_user)):
    return UserOut(id=current_user.id, username=current_user.username)


@app.post("/user/create", response_model=UserOut)
async def create_user(user: UserCreate, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(User).where(User.username == user.username))
    existing = result.scalar_one_or_none()
    if existing:
        raise HTTPException(status_code=400, detail="Username already exists")

    db_user = User(username=user.username, hashed_password=get_password_hash(user.password))
    db.add(db_user)
    await db.commit()
    await db.refresh(db_user)
    return UserOut(id=db_user.id, username=db_user.username)


@app.post("/health-data")
async def post_health_data(
    data: HealthDataInput,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    record = HealthData(
        user_id=current_user.id,
        avg_daily_steps=data.avg_daily_steps,
        avg_resting_hr=data.avg_resting_hr,
        avg_active_minutes=data.avg_active_minutes,
        source=data.source,
    )
    db.add(record)
    await db.commit()
    return {"status": "ok", "id": record.id}


@app.get("/health-data")
async def get_health_data(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    limit: int = Query(10, ge=1, le=100),
):
    result = await db.execute(
        select(HealthData)
        .where(HealthData.user_id == current_user.id)
        .order_by(HealthData.recorded_at.desc())
        .limit(limit)
    )
    records = result.scalars().all()
    return [
        {
            "id": r.id,
            "avg_daily_steps": r.avg_daily_steps,
            "avg_resting_hr": r.avg_resting_hr,
            "avg_active_minutes": r.avg_active_minutes,
            "source": r.source,
            "recorded_at": r.recorded_at.isoformat(),
        }
        for r in records
    ]


@app.post("/token", response_model=Token)
async def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(User).where(User.username == form_data.username))
    user = result.scalar_one_or_none()
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(status_code=400, detail="Incorrect username or password")
    token = create_access_token({"sub": user.username})
    return {"access_token": token, "token_type": "bearer"}


@app.get("/user/{user_id}/history", response_model=list[HistoryOut])
async def get_user_history(
    user_id: int,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.id != user_id:
        raise HTTPException(status_code=403, detail="Access denied")

    result = await db.execute(
        select(PredictionHistory)
        .where(PredictionHistory.user_id == user_id)
        .order_by(PredictionHistory.created_at.desc())
        .limit(50)
    )
    records = result.scalars().all()
    return [
        HistoryOut(
            id=r.id,
            input_data=r.input_data,
            risk_score=r.risk_score,
            risk_category=r.risk_category,
            risk_factors=r.risk_factors,
            created_at=r.created_at.isoformat(),
        )
        for r in records
    ]


@app.post("/predict")
async def predict(
    input_data: PredictInput,
    target: Optional[str] = Query(None, description="Target: has_diabetes or has_hypertension. Omit for both."),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    features = {f: getattr(input_data, f) for f in FEATURES}

    if target:
        if target not in MODELS:
            raise HTTPException(status_code=400, detail=f"Unknown target '{target}'. Choose from {list(MODELS.keys())}")
        targets = [target]
    else:
        targets = list(MODELS.keys())

    results = [predict_target(t, features) for t in targets]

    # Store first result in history (primary = diabetes)
    primary = results[0]
    record = PredictionHistory(
        user_id=current_user.id,
        input_data=features,
        risk_score=primary["risk_score"],
        risk_category=primary["risk_category"],
        risk_factors=primary["risk_factors"],
    )
    db.add(record)
    await db.commit()

    return {
        "results": results,
        "model_version": MODEL_CONFIG["version"],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
