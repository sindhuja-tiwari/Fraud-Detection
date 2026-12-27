"""
Card-fraud detection on synthetic transactions.
All data is synthetic. Fraud signals are deliberately noisy and overlapping so that a simple
model does not score 100%, but the scores still say nothing about real card fraud.
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

SEED = 42
CATEGORIES = ["retail", "grocery", "restaurant", "gas_station", "online",
              "travel", "entertainment", "utilities", "healthcare", "other"]
CATEGORY_P = [0.15, 0.12, 0.18, 0.10, 0.15, 0.05, 0.08, 0.07, 0.05, 0.05]
FRAUD_PRONE = ["online", "travel", "entertainment"]

# How often each fraud indicator shows up on a fraudulent transaction, and how often the
# same pattern shows up on a legitimate one (travellers, night owls, new customers).
SIGNAL = 0.5
NOISE = 0.04

RAW_FIELDS = [
    "timestamp", "amount", "merchant_category", "distance_from_home",
    "distance_from_last_transaction", "ratio_to_median_purchase_price", "repeat_retailer",
    "used_chip", "used_pin_number", "online_order", "card_present", "international",
    "customer_age", "account_age_days", "transactions_last_hour", "avg_amount_last_30_days",
]
FEATURES = [
    "amount", "amount_log", "distance_from_home", "distance_from_last_transaction",
    "ratio_to_median_purchase_price", "repeat_retailer", "used_chip", "used_pin_number",
    "online_order", "hour", "day_of_week", "is_weekend", "card_present", "international",
    "customer_age", "account_age_days", "transactions_last_hour", "merchant_category_encoded",
    "avg_amount_last_30_days", "amount_deviation", "is_high_amount", "is_unusual_hour",
    "is_high_risk_category", "no_security_features", "distance_ratio",
]
ENSEMBLE_WEIGHTS = {"xgboost": 0.5, "random_forest": 0.3, "hist_gradient_boosting": 0.2}


# ---------------------------------------------------------------- data

def generate_transactions(n_samples=500_000, fraud_ratio=0.002, seed=SEED):
    """Synthetic card transactions, sorted by time. Fully determined by `seed`."""
    rng = np.random.default_rng(seed)
    n = n_samples
    n_fraud = max(int(n * fraud_ratio), 1)
    is_fraud = np.zeros(n, dtype=int)
    is_fraud[rng.choice(n, n_fraud, replace=False)] = 1
    f = is_fraud == 1

    def shows():
        """Per-feature switch: does this row show the fraud-like pattern?"""
        u = rng.random(n)
        return np.where(f, u < SIGNAL, u < NOISE)

    def pick(fraud_like, legit_like):
        return np.where(shows(), fraud_like, legit_like)

    # time of day: legitimate traffic is mostly daytime, fraud-like traffic is at night
    day_weights = np.where(np.isin(np.arange(24), [22, 23, 0, 1, 2, 3, 4, 5]), 0.3, 1.0)
    legit_hour = rng.choice(24, n, p=day_weights / day_weights.sum())
    night_hour = rng.choice([22, 23, 0, 1, 2, 3, 4, 5], n)
    hour = pick(night_hour, legit_hour)
    seconds = rng.integers(0, 365, n) * 86400 + hour * 3600 + rng.integers(0, 3600, n)
    timestamp = pd.Timestamp("2025-01-01") + pd.to_timedelta(seconds, unit="s")

    legit_cat = rng.choice(CATEGORIES, n, p=CATEGORY_P)
    fraud_cat = rng.choice(FRAUD_PRONE, n)

    df = pd.DataFrame({
        "timestamp": timestamp,
        "amount": np.clip(pick(rng.lognormal(4.8, 1.1, n), rng.lognormal(3.8, 1.0, n)), 1, 50000),
        "merchant_category": pick(fraud_cat, legit_cat),
        "distance_from_home": np.clip(pick(rng.exponential(120, n), rng.exponential(25, n)), 0, 1000),
        "distance_from_last_transaction": np.clip(
            pick(rng.exponential(150, n), rng.exponential(15, n)), 0, 1500),
        "ratio_to_median_purchase_price": pick(rng.uniform(1.5, 6.0, n), rng.uniform(0.4, 2.2, n)),
        "repeat_retailer": pick(rng.random(n) < 0.1, rng.random(n) < 0.7).astype(int),
        "used_chip": pick(rng.random(n) < 0.3, rng.random(n) < 0.9).astype(int),
        "used_pin_number": pick(rng.random(n) < 0.15, rng.random(n) < 0.8).astype(int),
        "online_order": pick(rng.random(n) < 0.8, rng.random(n) < 0.3).astype(int),
        "card_present": pick(rng.random(n) < 0.2, rng.random(n) < 0.7).astype(int),
        "international": pick(rng.random(n) < 0.6, rng.random(n) < 0.05).astype(int),
        "customer_age": rng.integers(18, 80, n),
        "account_age_days": pick(rng.integers(1, 180, n), rng.integers(30, 3650, n)),
        "transactions_last_hour": pick(rng.poisson(3.5, n), rng.poisson(0.5, n)),
        "avg_amount_last_30_days": rng.lognormal(3.8, 0.5, n),   # independent of fraud
        "is_fraud": is_fraud,
    })
    return df.sort_values("timestamp").reset_index(drop=True)


def fit_feature_state(train_df):
    """Statistics learned on the training split only."""
    return {"amount_p95": float(train_df["amount"].quantile(0.95))}


def make_features(df, state):
    """Raw fields -> model features. Works for one row or many, uses no other rows."""
    ts = pd.to_datetime(df["timestamp"])
    out = pd.DataFrame(index=df.index)
    out["amount"] = df["amount"].astype(float)
    out["amount_log"] = np.log1p(out["amount"])
    for c in ["distance_from_home", "distance_from_last_transaction",
              "ratio_to_median_purchase_price", "repeat_retailer", "used_chip",
              "used_pin_number", "online_order", "card_present", "international",
              "customer_age", "account_age_days", "transactions_last_hour",
              "avg_amount_last_30_days"]:
        out[c] = df[c].astype(float)
    out["hour"] = ts.dt.hour.astype(float)
    out["day_of_week"] = ts.dt.day_of_week.astype(float)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(float)
    out["merchant_category_encoded"] = df["merchant_category"].map(
        {c: i for i, c in enumerate(CATEGORIES)}).fillna(-1).astype(float)
    out["amount_deviation"] = (
        (out["amount"] - out["avg_amount_last_30_days"]).abs() / (out["avg_amount_last_30_days"] + 1))
    out["is_high_amount"] = (out["amount"] > state["amount_p95"]).astype(float)
    out["is_unusual_hour"] = ((out["hour"] < 6) | (out["hour"] >= 22)).astype(float)
    out["is_high_risk_category"] = df["merchant_category"].isin(["online", "travel"]).astype(float)
    out["no_security_features"] = ((out["used_chip"] == 0) & (out["used_pin_number"] == 0)).astype(float)
    out["distance_ratio"] = out["distance_from_last_transaction"] / (out["distance_from_home"] + 1)
    return out[FEATURES]


def time_split(df, train=0.6, valid=0.2):
    """Oldest 60% to train, next 20% to validate (threshold, early stopping), newest 20% to test."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    a, b = int(len(df) * train), int(len(df) * (train + valid))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


# ---------------------------------------------------------------- models

def train_models(Xtr, ytr, Xva, yva, quick=False, seed=SEED):
    """Train the baseline and the three ensemble members. No resampling: probabilities stay
    close to real frequencies, which the cost-based threshold below relies on."""
    Xtr, Xva = np.asarray(Xtr, dtype=np.float32), np.asarray(Xva, dtype=np.float32)
    models = {}
    models["logistic_baseline"] = make_pipeline(
        RobustScaler(), LogisticRegression(max_iter=500)).fit(Xtr, ytr)
    models["xgboost"] = XGBClassifier(
        n_estimators=60 if quick else 600, max_depth=6, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, eval_metric="aucpr",
        early_stopping_rounds=30, tree_method="hist", n_jobs=-1, random_state=seed,
    ).fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    models["random_forest"] = RandomForestClassifier(
        n_estimators=30 if quick else 150, max_depth=12, min_samples_leaf=20, max_samples=0.3,
        n_jobs=-1, random_state=seed).fit(Xtr, ytr)
    models["hist_gradient_boosting"] = HistGradientBoostingClassifier(
        max_iter=50 if quick else 300, learning_rate=0.05, max_leaf_nodes=31,
        random_state=seed).fit(Xtr, ytr)
    return models


def scores(models, X):
    X = np.asarray(X, dtype=np.float32)
    p = {name: m.predict_proba(X)[:, 1] for name, m in models.items()}
    p["ensemble"] = sum(w * p[name] for name, w in ENSEMBLE_WEIGHTS.items())
    return p


def choose_threshold(y_true, p, cost_fp=10.0, cost_fn=500.0):
    """Threshold with the lowest expected cost on the data given (the validation set)."""
    y = np.asarray(y_true)
    order = np.argsort(-p)
    ys, ps = y[order], p[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    fn = ys.sum() - tp
    cost = fp * cost_fp + fn * cost_fn
    # alert on the top-k scores for k = 0..n; pick the cheapest k, ties go to fewer alerts
    cost = np.concatenate([[ys.sum() * cost_fn], cost])
    k = int(np.argmin(cost))
    if k == 0:
        return float(ps[0]) + 1e-9
    return float(ps[k - 1])


def confusion(y_true, y_pred):
    y, yp = np.asarray(y_true), np.asarray(y_pred)
    return (int(((yp == 0) & (y == 0)).sum()), int(((yp == 1) & (y == 0)).sum()),
            int(((yp == 0) & (y == 1)).sum()), int(((yp == 1) & (y == 1)).sum()))


def summarise(y_true, p, threshold, cost_fp=10.0, cost_fn=500.0):
    y = np.asarray(y_true)
    tn, fp, fn, tp = confusion(y, p >= threshold)
    return {
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),
        "recall": tp / (tp + fn) if tp + fn else float("nan"),
        "false_positive_rate": fp / (fp + tn),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "cost": fp * cost_fp + fn * cost_fn,
    }


def operating_points(y_val, p_val, y_test, p_test, fractions=(0.0005, 0.001, 0.0025, 0.005, 0.01)):
    """Alert-budget view: 'if we can review the top X% of transactions, what do we catch?'
    The threshold for each budget comes from the validation set, then is applied to the test set."""
    rows = []
    for frac in fractions:
        thr = float(np.quantile(p_val, 1 - frac))
        _, fp, fn, tp = confusion(y_test, p_test >= thr)
        rows.append({"alert_fraction": frac, "threshold": thr,
                     "alerts_per_100k": int(round((tp + fp) / len(y_test) * 100_000)),
                     "precision": tp / (tp + fp) if tp + fp else float("nan"),
                     "recall": tp / (tp + fn) if tp + fn else float("nan")})
    return rows


def bootstrap_ci(y_true, p, threshold, n_boot=1000, seed=SEED):
    """95% intervals for precision and recall. With a few hundred frauds the test-set
    numbers are noisy, so they should never be quoted without these."""
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y_true), (p >= threshold).astype(int)
    prec, rec = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        _, fp, fn, tp = confusion(y[i], pred[i])
        if tp + fp:
            prec.append(tp / (tp + fp))
        if tp + fn:
            rec.append(tp / (tp + fn))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"precision": q(prec), "recall": q(rec)}


# ---------------------------------------------------------------- real-time scoring

def predict_fraud_realtime(transaction, artifacts):
    """Score one raw transaction (a dict with the RAW_FIELDS). Returns probability and decision."""
    row = pd.DataFrame([{k: transaction[k] for k in RAW_FIELDS}])
    X = make_features(row, artifacts["feature_state"])
    p = scores(artifacts["models"], X)["ensemble"][0]
    return {"fraud_probability": float(p), "is_fraud": bool(p >= artifacts["threshold"]),
            "threshold": artifacts["threshold"]}


def benchmark_latency(artifacts, df_raw, n_single=500, n_batch=50_000):
    """Measured on this machine: one transaction at a time, and in a batch."""
    rows = df_raw[RAW_FIELDS].head(n_single).to_dict("records")
    predict_fraud_realtime(rows[0], artifacts)                      # warm-up
    times = []
    for r in rows:
        t = time.perf_counter()
        predict_fraud_realtime(r, artifacts)
        times.append((time.perf_counter() - t) * 1000)
    batch = df_raw.head(n_batch)
    t = time.perf_counter()
    scores(artifacts["models"], make_features(batch, artifacts["feature_state"]))
    batch_s = time.perf_counter() - t
    return {"single_median_ms": float(np.median(times)),
            "single_p95_ms": float(np.percentile(times, 95)),
            "single_p99_ms": float(np.percentile(times, 99)),
            "batch_rows_per_second": float(len(batch) / batch_s), "cpu_count": os.cpu_count()}


# ---------------------------------------------------------------- plots

def make_plots(path, models, p_test, y_test, p_val, y_val, threshold, cost_curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for name, label in [("ensemble", "Ensemble"), ("xgboost", "XGBoost"),
                        ("logistic_baseline", "Logistic baseline")]:
        pr, rc, _ = precision_recall_curve(y_test, p_test[name])
        ax[0, 0].plot(rc, pr, label=f"{label} (AP {average_precision_score(y_test, p_test[name]):.2f})")
    ax[0, 0].axhline(np.mean(y_test), color="grey", ls=":", label="No skill")
    ax[0, 0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall on the test set")
    ax[0, 0].legend()

    bins = np.logspace(-5, 0, 50)
    ax[0, 1].hist(p_test["ensemble"][y_test == 0], bins=bins, alpha=0.6, label="Legitimate", density=True)
    ax[0, 1].hist(p_test["ensemble"][y_test == 1], bins=bins, alpha=0.6, label="Fraud", density=True)
    ax[0, 1].set_yscale("log")
    ax[0, 1].axvline(threshold, color="k", ls="--", label=f"Threshold {threshold:.3f}")
    ax[0, 1].set(xscale="log", xlabel="Ensemble score", title="Score distribution (test, each class normalised)")
    ax[0, 1].legend()

    ts, costs = cost_curve
    ax[1, 0].plot(ts, costs)
    ax[1, 0].axvline(threshold, color="k", ls="--")
    ax[1, 0].set(xscale="log", xlabel="Threshold", ylabel="Cost on validation set ($)",
                 title="Threshold chosen on validation, not test")

    imp = pd.Series(models["xgboost"].feature_importances_, index=FEATURES).sort_values().tail(12)
    ax[1, 1].barh(imp.index, imp.values)
    ax[1, 1].set(title="XGBoost feature importance (top 12)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main

def run(n_samples=500_000, fraud_ratio=0.002, seed=SEED, quick=False, out_dir="artifacts",
        plots=True, cost_fp=10.0, cost_fn=500.0):
    os.makedirs(out_dir, exist_ok=True)
    df = generate_transactions(n_samples, fraud_ratio, seed)
    train, valid, test = time_split(df)
    print(f"{len(df):,} transactions, {int(df.is_fraud.sum()):,} fraud "
          f"({df.is_fraud.mean():.3%}); train/valid/test frauds: "
          f"{int(train.is_fraud.sum())}/{int(valid.is_fraud.sum())}/{int(test.is_fraud.sum())}")

    state = fit_feature_state(train)
    Xtr, Xva, Xte = (make_features(d, state) for d in (train, valid, test))
    ytr, yva, yte = train.is_fraud.values, valid.is_fraud.values, test.is_fraud.values

    t = time.time()
    models = train_models(Xtr, ytr, Xva, yva, quick=quick, seed=seed)
    print(f"trained in {time.time() - t:.0f}s")

    p_val, p_test = scores(models, Xva), scores(models, Xte)
    threshold = choose_threshold(yva, p_val["ensemble"], cost_fp, cost_fn)
    print(f"threshold {threshold:.4f} (lowest cost on the validation set)")

    # every model is scored at its own validation-chosen threshold, so the comparison is fair
    results = {}
    for name, p in p_test.items():
        thr = threshold if name == "ensemble" else choose_threshold(yva, p_val[name], cost_fp, cost_fn)
        results[name] = summarise(yte, p, thr, cost_fp, cost_fn)
        results[name]["threshold"] = thr
    ci = bootstrap_ci(yte, p_test["ensemble"], threshold)
    budgets = operating_points(yva, p_val["ensemble"], yte, p_test["ensemble"])

    print(f"\n{'model':26s} {'ROC-AUC':>8s} {'PR-AUC':>7s} {'prec':>6s} {'recall':>7s} {'FP':>6s} {'FN':>4s} {'cost($)':>9s}")
    for name, r in results.items():
        print(f"{name:26s} {r['roc_auc']:8.4f} {r['pr_auc']:7.3f} {r['precision']:6.3f} "
              f"{r['recall']:7.3f} {r['fp']:6d} {r['fn']:4d} {r['cost']:9,.0f}")
    e = results["ensemble"]
    print(f"\nensemble on test: precision {e['precision']:.3f} (95% CI {ci['precision'][0]:.3f}-"
          f"{ci['precision'][1]:.3f}), recall {e['recall']:.3f} (95% CI {ci['recall'][0]:.3f}-"
          f"{ci['recall'][1]:.3f}), false positive rate {e['false_positive_rate']:.4%}")

    print("\nalert budget (threshold from validation, applied to test):")
    for b in budgets:
        print(f"  review top {b['alert_fraction']:.2%} of transactions ({b['alerts_per_100k']} per 100k): "
              f"precision {b['precision']:.3f}, recall {b['recall']:.3f}")

    artifacts = {"models": models, "feature_state": state, "threshold": threshold,
                 "weights": ENSEMBLE_WEIGHTS, "features": FEATURES}
    latency = benchmark_latency(artifacts, test)
    print(f"latency (this machine, {latency['cpu_count']} CPU): single transaction median "
          f"{latency['single_median_ms']:.1f} ms, p95 {latency['single_p95_ms']:.1f} ms; "
          f"batch {latency['batch_rows_per_second']:,.0f} rows/s")

    with open(os.path.join(out_dir, "fraud_detection_model.pkl"), "wb") as fh:
        pickle.dump(artifacts, fh)
    report = {"n_samples": n_samples, "fraud_ratio": fraud_ratio, "seed": seed, "quick": quick,
              "frauds": {"train": int(ytr.sum()), "valid": int(yva.sum()), "test": int(yte.sum())},
              "threshold": threshold, "test": results, "ensemble_ci_95": ci, "alert_budgets": budgets,
              "latency": latency}
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    if plots:
        grid = np.unique(np.quantile(p_val["ensemble"], np.linspace(0.5, 0.99995, 300)))
        costs = [confusion(yva, p_val["ensemble"] >= g)[1] * cost_fp
                 + confusion(yva, p_val["ensemble"] >= g)[2] * cost_fn for g in grid]
        make_plots(os.path.join(out_dir, "fraud_detection_analysis.png"), models, p_test, yte,
                   p_val, yva, threshold, (grid, costs))
    print(f"saved model, metrics.json and plots to {out_dir}/")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-samples", type=int, default=500_000)
    ap.add_argument("--fraud-ratio", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--quick", action="store_true", help="fewer trees, for a fast smoke test")
    ap.add_argument("--out-dir", default="artifacts")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    run(a.n_samples, a.fraud_ratio, a.seed, a.quick, a.out_dir, not a.no_plots)
