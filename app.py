"""
app.py
FastAPI application for credit card / loan approval prediction.
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "loan_approval_pipeline.pkl"

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    if not MODEL_PATH.exists():
        raise RuntimeError(
            "Model file not found. Run 'python train_model.py' first."
        )

    model = joblib.load(MODEL_PATH)
    print(f"Model loaded from: {MODEL_PATH}")

    yield

    model = None


app = FastAPI(
    title="Credit Card Loan Approval API",
    description="Educational ML project for loan approval prediction.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)

templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


class LoanApplication(BaseModel):
    age: int = Field(..., ge=21, le=65)
    annual_income: float = Field(..., ge=20_000, le=200_000)
    employment_length: float = Field(..., ge=0, le=35)
    credit_score: int = Field(..., ge=300, le=850)
    existing_debt: float = Field(..., ge=0, le=100_000)
    loan_amount: float = Field(..., ge=1_000, le=50_000)
    loan_term_months: Literal[12, 24, 36, 48, 60]
    num_credit_cards: int = Field(..., ge=0, le=10)
    late_payments: int = Field(..., ge=0, le=10)
    defaults: int = Field(..., ge=0, le=3)
    dependents: int = Field(..., ge=0, le=5)
    home_ownership: Literal["RENT", "MORTGAGE", "OWN"]
    loan_purpose: Literal[
        "personal",
        "education",
        "medical",
        "business",
        "home_improvement",
    ]


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
    )


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(application: LoanApplication):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded.",
        )

    payload = application.model_dump()
    input_df = pd.DataFrame([payload])

    try:
        probability = float(model.predict_proba(input_df)[0][1])
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}",
        )

    approved = probability >= 0.50

    if probability >= 0.75:
        risk_level = "Low"
    elif probability >= 0.50:
        risk_level = "Medium"
    else:
        risk_level = "High"

    debt_to_income = payload["existing_debt"] / payload["annual_income"]
    loan_to_income = payload["loan_amount"] / payload["annual_income"]

    return {
        "approved": approved,
        "decision": "Approved" if approved else "Rejected",
        "approval_probability": round(probability, 4),
        "risk_level": risk_level,
        "debt_to_income": round(debt_to_income, 4),
        "loan_to_income": round(loan_to_income, 4),
        "message": (
            "The application is likely to be approved."
            if approved
            else "The application is likely to be rejected."
        ),
    }