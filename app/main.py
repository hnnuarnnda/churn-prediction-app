"""Aplikasi prediksi churn: FastAPI + Vue.js. Jalankan: uvicorn app.main:app --reload"""
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .model import ChurnModel

BASE = Path(__file__).resolve().parent.parent
model = ChurnModel()

app = FastAPI(title="Aplikasi Prediksi Customer Churn")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")

YN = Literal["Yes", "No"]
YN_NI = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YN
    Dependents: YN
    tenure: int = Field(ge=0, le=100, description="Lama berlangganan (bulan)")
    PhoneService: YN
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YN_NI
    OnlineBackup: YN_NI
    DeviceProtection: YN_NI
    TechSupport: YN_NI
    StreamingTV: YN_NI
    StreamingMovies: YN_NI
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YN
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(default=None, ge=0, description="Kosongkan untuk dihitung otomatis")


@app.get("/health")
def health():
    return {"status": "ok", "model": "Neural Network (PyTorch)", "threshold": model.threshold, "metrics": model.metrics}


@app.post("/predict")
def predict(c: Customer):
    row = c.model_dump()
    if row["TotalCharges"] is None:
        row["TotalCharges"] = round(row["tenure"] * row["MonthlyCharges"], 2)
    p = model.predict_proba(row)
    return {"churn_probability": round(p, 4), "will_churn": p >= model.threshold,
            "risk": model.risk_level(p), "threshold": model.threshold}


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")
