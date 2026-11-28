"""FastAPI service.   uvicorn api:app --reload   ->  docs at http://127.0.0.1:8000/docs"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI
from pydantic import BaseModel, Field, create_model

from fraud.data import add_features

bundle = joblib.load(Path(__file__).parent / "artifacts" / "model.joblib")
MODEL, FEATURES, THRESHOLD = bundle["model"], bundle["features"], bundle["threshold"]
EXPLAINER = shap.TreeExplainer(MODEL)

# Request schema: V1..V28 (PCA features, default 0 = average transaction) + Amount
Transaction = create_model(
    "Transaction",
    **{f"V{i}": (float, 0.0) for i in range(1, 29)},
    Amount=(float, Field(..., ge=0, description="Transaction amount in EUR")),
)


class Reason(BaseModel):
    feature: str
    value: float
    impact: float = Field(description="SHAP contribution (log-odds); positive pushes towards fraud")


class Prediction(BaseModel):
    fraud_probability: float
    decision: str
    threshold: float
    top_reasons: list[Reason]


app = FastAPI(title="Fraud Detection API", version="1.0",
              description="LightGBM fraud scorer with a cost-optimised threshold and SHAP explanations.")


@app.get("/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD, "features": len(FEATURES)}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):  # type: ignore[valid-type]
    X = add_features(pd.DataFrame([tx.model_dump()]))[FEATURES]
    p = float(MODEL.predict_proba(X)[0, 1])
    sv = EXPLAINER.shap_values(X)
    sv = (sv[1] if isinstance(sv, list) else sv)[0]
    order = np.argsort(-np.abs(sv))[:3]
    return Prediction(
        fraud_probability=round(p, 6),
        decision="review" if p >= THRESHOLD else "approve",
        threshold=round(THRESHOLD, 4),
        top_reasons=[Reason(feature=FEATURES[i], value=float(X.iloc[0, i]), impact=float(sv[i])) for i in order],
    )
