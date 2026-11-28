# 💳 Credit Card Fraud Detection — cost-aware & explainable

End-to-end ML pipeline on **284,807 real card transactions (0.17% fraud)**: time-ordered split, model
comparison with the right metric, a **decision threshold tuned for business cost**, **SHAP explanations**,
and a **FastAPI** service with Docker and tests.

## Results (test set = the most recent 20% of transactions, never used for any decision)

| Model | PR-AUC | ROC-AUC | Precision | Recall | Cost (EUR) |
|---|---:|---:|---:|---:|---:|
| No model (every fraud goes through) | – | – | – | 0% | 7,729 |
| Logistic Regression (balanced) | 0.744 | 0.982 | 22.9% | 85.3% | 3,762 |
| **LightGBM, cost-tuned threshold** | **0.751** | **0.984** | **38.9%** | **84.0%** | **3,178** |
| LightGBM, default 0.5 threshold | 0.751 | 0.984 | – | – | 4,246 |

- The LightGBM model **prevents 59% of fraud losses**, compared with having no model.
- Tuning the threshold for cost cuts total cost by **25% compared with the default 0.5 threshold**.
- PR-AUC of 0.75 vs **0.0013 for random guessing**.
- The model was **chosen on validation cost** (LightGBM €4,525 vs LR €4,789). Test results were only looked at afterwards.

![Precision-recall](artifacts/pr_curve.png)

## Key decisions (and why)

| Decision | Why |
|---|---|
| **Time-ordered split** (60/20/20 by transaction order) | A random split lets the model "see the future". Real fraud models score *new* transactions. |
| **PR-AUC, not accuracy** | Predicting "never fraud" gives 99.83% accuracy and is useless. PR-AUC focuses on the rare class. |
| **Cost-based threshold** | Cost = €5 per manual review × flagged transactions + the amount of every missed fraud. The threshold minimising this on validation is used. |
| **SHAP** | Analysts need to know *why* a transaction was flagged. The API returns the top 3 reasons. |

![Cost vs threshold](artifacts/cost_curve.png)

**Honest caveat:** the minimum at 0.010 sits right next to a sharp jump in cost caused by a single
high-value fraud in the validation set. The curve is fairly flat between ~0.02 and ~0.6, so a more
robust choice would be to smooth the curve or use a bootstrapped threshold. This is listed in the next steps.

![SHAP importance](artifacts/shap_importance.png)

## API

```bash
uvicorn api:app --reload          # docs: http://127.0.0.1:8000/docs
```

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"Amount": 42.5, "V1": -1.2, "V14": -5.0}'
```

```json
{ "fraud_probability": 0.0007, "decision": "approve", "threshold": 0.01,
  "top_reasons": [{"feature": "V14", "value": -5.0, "impact": 3.62},
                  {"feature": "V12", "value": 0.0,  "impact": -2.16},
                  {"feature": "V20", "value": 0.0,  "impact": 0.374}] }
```
Here a very low V14 pushes towards fraud (+3.62 log-odds), but the other features pull the score back down,
so the transaction is approved.

Docker: `docker build -t fraud-api . && docker run -p 8000:8000 fraud-api`

## Run it

```bash
pip install -r requirements.txt -r requirements-dev.txt
python train.py       # downloads data (~150 MB, OpenML id 1597), trains, writes artifacts/
pytest -q             # 6 tests: leakage-free split, cost maths, API contract & validation
```

## Data

[Credit Card Fraud Detection](https://www.openml.org/d/1597): ULB Machine Learning Group with Worldline,
European cardholders, September 2013. Features V1–V28 are PCA components; the bank anonymised the raw features.
The OpenML copy has no `Time` column but keeps chronological row order, which is used for the split.

## Limitations & next steps

- The anonymised PCA features limit feature engineering and make explanations less intuitive.
- Only 57 frauds in validation and 75 in test, so the metrics have wide uncertainty. Next step: bootstrap confidence intervals.
- Make the threshold more robust (smoothed or bootstrapped cost curve), and monitor for drift over time.
- Try probability calibration and a cost-sensitive loss.
