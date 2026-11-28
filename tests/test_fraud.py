from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud.costs import total_cost, best_threshold
from fraud.data import add_features, time_split


def test_time_split_has_no_leakage():
    df = pd.DataFrame({"order": np.random.permutation(1000), "Class": 0})
    tr, va, te = time_split(df)
    assert tr.order.max() < va.order.min() and va.order.max() < te.order.min()
    assert len(tr) + len(va) + len(te) == 1000


def test_features():
    out = add_features(pd.DataFrame({"Amount": [0.0, np.e - 1]}))
    assert np.allclose(out.log_amount, [0.0, 1.0])


def test_cost_counts_reviews_and_missed_fraud():
    y = np.array([1, 1, 0, 0]); amount = np.array([100.0, 50.0, 10.0, 10.0])
    proba = np.array([0.9, 0.1, 0.8, 0.1])
    # flagged: tx0, tx2 -> 2 reviews * 5 ; missed fraud: tx1 -> 50
    assert total_cost(y, proba, amount, 0.5, review_cost=5) == 60


def test_best_threshold_finds_minimum():
    y = np.array([1, 0, 0]); amount = np.array([1000.0, 1, 1]); proba = np.array([0.3, 0.2, 0.1])
    thr, *_ = best_threshold(y, proba, amount, review_cost=5)
    assert 0.2 < thr <= 0.3          # flag only the fraud


ARTIFACT = Path(__file__).parents[1] / "artifacts" / "model.joblib"


@pytest.mark.skipif(not ARTIFACT.exists(), reason="run train.py first")
def test_api_predict():
    from fastapi.testclient import TestClient
    from api import app
    client = TestClient(app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/predict", json={"Amount": 42.5, "V1": -1.2, "V14": -5.0})
    body = r.json()
    assert r.status_code == 200
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"approve", "review"}
    assert len(body["top_reasons"]) == 3


@pytest.mark.skipif(not ARTIFACT.exists(), reason="run train.py first")
def test_api_rejects_negative_amount():
    from fastapi.testclient import TestClient
    from api import app
    assert TestClient(app).post("/predict", json={"Amount": -1}).status_code == 422
