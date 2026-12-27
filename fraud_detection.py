"""Fast tests (a few seconds): no test touches the 500,000-row default run."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

import fraud_detection as fd


@pytest.fixture(scope="module")
def data():
    df = fd.generate_transactions(30_000, 0.02, seed=1)
    train, valid, test = fd.time_split(df)
    state = fd.fit_feature_state(train)
    return df, train, valid, test, state


def test_generation_is_deterministic():
    a = fd.generate_transactions(2_000, 0.05, seed=3)
    b = fd.generate_transactions(2_000, 0.05, seed=3)
    c = fd.generate_transactions(2_000, 0.05, seed=4)
    pd.testing.assert_frame_equal(a, b)
    assert not a["amount"].equals(c["amount"])


def test_fraud_count_matches_ratio():
    df = fd.generate_transactions(10_000, 0.01, seed=0)
    assert df["is_fraud"].sum() == 100


def test_time_split_is_ordered_and_disjoint(data):
    df, train, valid, test = data[:4]
    assert train["timestamp"].max() <= valid["timestamp"].min()
    assert valid["timestamp"].max() <= test["timestamp"].min()
    assert len(train) + len(valid) + len(test) == len(df)


def test_features_for_one_row_equal_the_batch(data):
    _, _, _, test, state = data
    batch = fd.make_features(test.head(20), state)
    for i in (0, 7, 19):
        single = fd.make_features(test.iloc[[i]], state)
        np.testing.assert_allclose(single.values[0], batch.values[i])


def test_unseen_category_is_encoded_as_minus_one(data):
    _, _, _, test, state = data
    row = test.head(1).copy()
    row["merchant_category"] = "casino"
    assert fd.make_features(row, state)["merchant_category_encoded"].iloc[0] == -1


def test_threshold_has_the_lowest_cost():
    rng = np.random.default_rng(0)
    y = (rng.random(2_000) < 0.05).astype(int)
    p = np.clip(0.05 + 0.5 * y * rng.random(2_000) + 0.2 * rng.random(2_000), 0, 1)
    thr = fd.choose_threshold(y, p, cost_fp=10, cost_fn=500)

    def cost(t):
        _, fp, fn, _ = fd.confusion(y, p >= t)
        return fp * 10 + fn * 500

    assert cost(thr) <= min(cost(t) for t in np.unique(p)) + 1e-9


def test_data_is_not_trivially_separable(data):
    """The original generator let a logistic regression score 100%; guard against going back."""
    _, train, _, test, state = data
    Xtr, Xte = fd.make_features(train, state), fd.make_features(test, state)
    model = make_pipeline(RobustScaler(), LogisticRegression(max_iter=500)).fit(Xtr, train["is_fraud"])
    assert roc_auc_score(test["is_fraud"], model.predict_proba(Xte)[:, 1]) < 0.995
    for col in Xte.columns:
        auc = roc_auc_score(test["is_fraud"], Xte[col])
        assert max(auc, 1 - auc) < 0.95, col


def test_realtime_prediction_matches_batch_scoring(data):
    _, train, valid, test, state = data
    X = [fd.make_features(d, state) for d in (train, valid, test)]
    models = fd.train_models(X[0], train["is_fraud"].values, X[1], valid["is_fraud"].values, quick=True)
    threshold = fd.choose_threshold(valid["is_fraud"].values, fd.scores(models, X[1])["ensemble"])
    artifacts = {"models": models, "feature_state": state, "threshold": threshold}

    row = test.iloc[3]
    out = fd.predict_fraud_realtime({k: row[k] for k in fd.RAW_FIELDS}, artifacts)
    batch = fd.scores(models, X[2].iloc[[3]])["ensemble"][0]
    assert 0.0 <= out["fraud_probability"] <= 1.0
    assert out["fraud_probability"] == pytest.approx(batch, abs=1e-6)
    assert out["is_fraud"] == bool(batch >= threshold)

    budgets = fd.operating_points(valid["is_fraud"].values, fd.scores(models, X[1])["ensemble"],
                                  test["is_fraud"].values, fd.scores(models, X[2])["ensemble"])
    recalls = [b["recall"] for b in budgets]
    assert recalls == sorted(recalls)            # a bigger review budget never catches less
