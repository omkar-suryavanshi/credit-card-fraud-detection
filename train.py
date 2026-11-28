"""Train, compare and package fraud models.

1. Time-ordered split: 60% train / 20% validation / 20% test.
2. Models: Logistic Regression (baseline) vs LightGBM.
3. Metric: PR-AUC (average precision) — accuracy is useless at 0.17% fraud.
4. Pick the decision threshold that minimises business cost on VALIDATION.
5. Report everything once on the untouched TEST set.
6. Save model + threshold + SHAP global importance for the API.

Usage:  python train.py
"""
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud.data import load_raw, add_features, time_split, FEATURES
from fraud.costs import best_threshold, total_cost, REVIEW_COST

OUT = Path("artifacts")


def main():
    OUT.mkdir(exist_ok=True)
    df = add_features(load_raw())
    train, val, test = time_split(df)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(f"{name:5s} {len(part):7d} rows  fraud={part.Class.sum():4d} ({part.Class.mean():.3%})")
    Xtr, ytr = train[FEATURES], train.Class.values
    Xva, yva, ava = val[FEATURES], val.Class.values, val.Amount.values
    Xte, yte, ate = test[FEATURES], test.Class.values, test.Amount.values

    models = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "lightgbm": lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                       reg_lambda=1.0, scale_pos_weight=5, random_state=42, verbose=-1),
    }
    report, val_proba, test_proba = {}, {}, {}
    for name, m in models.items():
        if name == "lightgbm":
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        else:
            m.fit(Xtr, ytr)
        val_proba[name], test_proba[name] = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
        thr, grid, costs = best_threshold(yva, val_proba[name], ava)
        p = test_proba[name]
        no_model = float(ate[yte == 1].sum())
        r = {
            "val_pr_auc": average_precision_score(yva, val_proba[name]),
            "test_pr_auc": average_precision_score(yte, p),
            "test_roc_auc": roc_auc_score(yte, p),
            "threshold": thr,
            "val_cost_tuned": float(costs.min()),
            "test_precision": precision_score(yte, p >= thr),
            "test_recall": recall_score(yte, p >= thr),
            "test_cost_tuned": total_cost(yte, p, ate, thr),
            "test_cost_default_0.5": total_cost(yte, p, ate, 0.5),
            "test_cost_no_model": no_model,
        }
        r["loss_prevented_pct"] = 1 - r["test_cost_tuned"] / no_model
        report[name] = r
        print(f"\n{name}\n" + "\n".join(f"  {k:24s} {v:,.4f}" for k, v in r.items()))
        if name == "lightgbm":
            best_grid, best_costs = grid, costs

    # ---- model selection on VALIDATION cost (the test set never influences choices) ----
    chosen = min(report, key=lambda n: report[n]["val_cost_tuned"])
    print(f"\nSelected on validation cost: {chosen}")
    if chosen != "lightgbm":
        print("Note: the API + SHAP explanations use the tree model; packaging lightgbm anyway.")

    # ---- package the LightGBM model ----
    model, thr = models["lightgbm"], report["lightgbm"]["threshold"]
    sample = Xte.sample(3000, random_state=0)
    shap_vals = shap.TreeExplainer(model).shap_values(sample)
    shap_vals = shap_vals[1] if isinstance(shap_vals, list) else shap_vals
    importance = dict(sorted(zip(FEATURES, np.abs(shap_vals).mean(0).round(5).tolist()), key=lambda kv: -kv[1]))
    joblib.dump({"model": model, "features": FEATURES, "threshold": thr, "review_cost": REVIEW_COST}, OUT / "model.joblib")

    # ---- plots ----
    plt.figure(figsize=(6, 5))
    for name in models:
        pr, rc, _ = precision_recall_curve(yte, test_proba[name])
        plt.plot(rc, pr, label=f"{name} (AP={report[name]['test_pr_auc']:.3f})")
    plt.axhline(yte.mean(), ls=":", c="grey", label=f"random ({yte.mean():.4f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision–Recall (test set)"); plt.legend()
    plt.tight_layout(); plt.savefig(OUT / "pr_curve.png", dpi=150)

    plt.figure(figsize=(6, 4))
    plt.plot(best_grid, best_costs); plt.axvline(thr, c="#ff5a1f", ls="--", label=f"chosen = {thr:.3f}")
    plt.axvline(0.5, c="grey", ls=":", label="default 0.5"); plt.xscale("log")
    plt.xlabel("Decision threshold"); plt.ylabel("Total cost on validation (EUR)")
    plt.title("Cost vs threshold (LightGBM)"); plt.legend(); plt.tight_layout(); plt.savefig(OUT / "cost_curve.png", dpi=150)

    plt.figure(figsize=(6, 5))
    top = list(importance.items())[:12][::-1]
    plt.barh([k for k, _ in top], [v for _, v in top], color="#ff5a1f")
    plt.xlabel("mean |SHAP value|"); plt.title("What drives fraud predictions"); plt.tight_layout()
    plt.savefig(OUT / "shap_importance.png", dpi=150)

    (OUT / "metrics.json").write_text(json.dumps({"review_cost_eur": REVIEW_COST, "selected_on_val_cost": chosen,
                                                  "models": report,
                                                  "shap_importance": importance}, indent=2))
    print(f"\nSaved model + plots to {OUT}/")


if __name__ == "__main__":
    main()
