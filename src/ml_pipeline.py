"""Probabilistic sea-effect-snow classifier vs. threshold-rule baseline.

DEMO MODE (default): trains on SYNTHETIC data drawn from the physical ingredients.
This validates the pipeline only; it says nothing about real-world skill.

REAL MODE: pass --csv path with columns
  time, sst_c, t850_c, wind_kt, dir_sfc_deg, dir_850_deg, fetch_km, ml_km, event
(event = 1 if a sea-effect snow day was observed; see data/README.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from indicators import delta_t, direction_change, rule_baseline, rule_baseline_tr

FEATURES = ["dt", "wind_kt", "shear_deg", "fetch_km", "ml_km"]


def synthetic(n: int = 6000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sst = rng.normal(11, 3, n)
    t850 = rng.normal(-4, 6, n)
    wind = np.clip(rng.gamma(4, 4, n), 0, 45)
    d_sfc = rng.uniform(0, 360, n)
    d_850 = d_sfc + rng.normal(0, 35, n)
    fetch = np.clip(rng.gamma(3, 120, n), 0, 900)
    ml = np.clip(rng.normal(1.4, 0.8, n), 0.1, 4)
    df = pd.DataFrame(
        dict(
            time=pd.date_range("2000-01-01", periods=n, freq="6h"),
            sst_c=sst, t850_c=t850, wind_kt=wind,
            dir_sfc_deg=d_sfc, dir_850_deg=d_850, fetch_km=fetch, ml_km=ml,
        )
    )
    df["dt"] = delta_t(df.sst_c, df.t850_c)
    df["shear_deg"] = direction_change(df.dir_sfc_deg, df.dir_850_deg)
    # smooth latent score (soft thresholds + noise) -> not identical to the rule
    z = (
        0.35 * (df.dt - 13) + 0.006 * (df.fetch_km - 160)
        - 0.05 * (df.shear_deg - 25) - 0.004 * (df.wind_kt - 17) ** 2
        + 0.8 * (df.ml_km - 1) - 4.0 + rng.normal(0, 1.0, n)
    )
    df["event"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(int)
    return df


def load_real(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["time"]).sort_values("time")
    df["dt"] = delta_t(df.sst_c, df.t850_c)
    df["shear_deg"] = direction_change(df.dir_sfc_deg, df.dir_850_deg)
    return df


def categorical_scores(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    hits, miss, fa = (y & pred).sum(), (y & ~pred).sum(), (~y & pred).sum()
    pod = hits / max(hits + miss, 1)
    far = fa / max(hits + fa, 1)
    csi = hits / max(hits + miss + fa, 1)
    return dict(POD=round(float(pod), 3), FAR=round(float(far), 3), CSI=round(float(csi), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--out", default="results/metrics.json")
    args = ap.parse_args()

    df = load_real(args.csv) if args.csv else synthetic()
    mode = "real" if args.csv else "SYNTHETIC-DEMO"
    cut = int(len(df) * 0.75)  # time-ordered split, no shuffling
    tr, te = df.iloc[:cut], df.iloc[cut:]
    Xtr, Xte, ytr, yte = tr[FEATURES], te[FEATURES], tr.event, te.event

    base = rule_baseline(te.dt, te.wind_kt, te.shear_deg, te.fetch_km, te.ml_km).to_numpy()
    base_tr = rule_baseline_tr(te.dt, te.wind_kt, te.shear_deg, te.fetch_km, te.ml_km).to_numpy()
    out = {"mode": mode, "n_train": len(tr), "n_test": len(te),
           "event_rate_test": round(float(yte.mean()), 4),
           "baseline_rule_textbook_30deg": categorical_scores(yte, base),
           "baseline_rule_istanbul_60deg": categorical_scores(yte, base_tr)}

    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "hist_gbm": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08,
                                                   max_iter=200, random_state=0),
    }
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        out[name] = {
            "ROC_AUC": round(float(roc_auc_score(yte, p)), 3),
            "Brier": round(float(brier_score_loss(yte, p)), 4),
            **categorical_scores(yte, p >= 0.5),
        }
        if name == "hist_gbm":
            imp = permutation_importance(m, Xte, yte, n_repeats=10, random_state=0,
                                         scoring="roc_auc")
            out["permutation_importance_auc"] = {
                f: round(float(v), 4) for f, v in zip(FEATURES, imp.importances_mean)
            }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
