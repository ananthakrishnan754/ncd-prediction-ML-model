from pydantic import BaseModel, Field, field_validator
from typing import Optional


class PredictInput(BaseModel):
    age: int = Field(..., ge=30, le=80, description="Age in years")
    gender: int = Field(..., ge=0, le=1, description="0=Female, 1=Male")
    bmi: float = Field(..., ge=12, le=50, description="Body Mass Index")
    waist_cm: int = Field(..., ge=50, le=160, description="Waist circumference in cm")
    family_history_diabetes: int = Field(0, ge=0, le=1)
    family_history_hypertension: int = Field(0, ge=0, le=1)
    physical_activity_days_per_week: int = Field(..., ge=0, le=7)
    diet_score: int = Field(..., ge=1, le=10)
    salt_intake: int = Field(..., ge=1, le=5)
    smoking: int = Field(0, ge=0, le=1)
    alcohol: int = Field(0, ge=0, le=1)
    resting_hr: int = Field(..., ge=40, le=150, description="Resting heart rate (bpm)")
    sleep_hours: float = Field(..., ge=3, le=14)

    @field_validator("bmi")
    @classmethod
    def bmi_reasonable(cls, v):
        if v < 12 or v > 50:
            raise ValueError("BMI must be between 12 and 50")
        return v

    @field_validator("waist_cm")
    @classmethod
    def waist_reasonable(cls, v):
        if v < 50 or v > 160:
            raise ValueError("Waist circumference must be between 50 and 160 cm")
        return v

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 45,
                "gender": 1,
                "bmi": 27.5,
                "waist_cm": 92,
                "family_history_diabetes": 1,
                "family_history_hypertension": 0,
                "physical_activity_days_per_week": 2,
                "diet_score": 5,
                "salt_intake": 4,
                "smoking": 0,
                "alcohol": 1,
                "resting_hr": 78,
                "sleep_hours": 6.0,
            }
        }
    }


class PredictOutput(BaseModel):
    risk_score: float
    risk_category: str
    risk_factors: list
    model_version: str


class UserCreate(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    id: int
    username: str


class Token(BaseModel):
    access_token: str
    token_type: str


class HistoryOut(BaseModel):
    id: int
    input_data: dict
    risk_score: float
    risk_category: str
    risk_factors: list
    created_at: str


class HealthDataInput(BaseModel):
    avg_daily_steps: int = Field(..., ge=0, le=50000)
    avg_resting_hr: int = Field(..., ge=40, le=150)
    avg_active_minutes: int = Field(..., ge=0, le=600)
    source: str = "health_connect"
