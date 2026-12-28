# Fraud detection on synthetic card transactions

[![CI](https://github.com/sindhuja-tiwari/Fraud-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/sindhuja-tiwari/Fraud-Detection/actions/workflows/ci.yml)

A complete fraud-detection pipeline: data generation, a time-ordered split, a three-model ensemble
compared against a logistic regression baseline, a decision threshold chosen by expected cost, an
evaluation with confidence intervals, and a single-transaction scoring function with a measured
latency benchmark.

**All data is synthetic.** The fraud patterns are noisy and overlapping so that a simple model does not
score 100%, but the results below say nothing about real card fraud.

## Run it

```bash
pip install -r requirements.txt
python fraud_detection.py            # 500,000 transactions, about a minute on one CPU
python fraud_detection.py --quick    # fewer trees, for a smoke test
pytest -q                            # 8 tests, a few seconds
```

It writes the trained models, `metrics.json` and the figure below to `artifacts/`. The run is
deterministic: two runs on the same machine gave identical test results. Other machines may differ in
the last decimals.

## How it works

1. **Data.** 500,000 transactions over one year, 0.2% fraud (1,000 frauds). Each fraud indicator
   (night-time, high amount ratio, new account, no chip, international and so on) appears on about half
   of fraudulent transactions and on about 4% of legitimate ones, so the classes overlap.
2. **Split by time, not at random.** The oldest 60% trains the models, the next 20% is used for early
   stopping and for choosing the threshold, and the newest 20% is the test set. The test set is scored
   once. It holds 100,000 transactions and 207 frauds.
3. **Models.** XGBoost, Random Forest and histogram gradient boosting, averaged with weights
   0.5, 0.3 and 0.2, plus a logistic regression baseline. There is no resampling, so the scores stay
   close to real probabilities.
4. **Threshold by cost.** A false alarm costs $10 to review and a missed fraud costs $500, so the
   threshold is the one with the lowest total cost on the validation set (about 0.021, close to the
   textbook 10 / 510).
5. **Fair comparison.** Every model gets its own threshold chosen on validation data.

![Analysis](fraud_detection_analysis.png)

## Results (test set: 100,000 transactions, 207 frauds)

| Model | ROC-AUC | PR-AUC | Precision | Recall | False alarms | Missed | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic regression (baseline) | 0.970 | 0.349 | 0.122 | 0.643 | 958 | 74 | $46,580 |
| XGBoost | **0.974** | **0.476** | 0.124 | 0.691 | 1,009 | 64 | **$42,090** |
| Random Forest | 0.958 | 0.383 | 0.103 | 0.700 | 1,267 | 62 | $43,670 |
| Histogram gradient boosting | 0.946 | 0.221 | 0.093 | 0.604 | 1,219 | 82 | $53,190 |
| Ensemble | 0.971 | 0.442 | 0.114 | 0.696 | 1,122 | 63 | $42,720 |

At its cost-optimal threshold the ensemble has precision 0.114 (95% CI 0.097 to 0.130) and recall
0.696 (95% CI 0.633 to 0.759), and flags 1.12% of legitimate transactions. The intervals come from
bootstrapping the test set: with only 207 frauds, differences of a few points between models are within
noise.

**Reading the table honestly:**

- **The ensemble does not beat XGBoost alone** (PR-AUC 0.442 against 0.476, cost $42,720 against
  $42,090). Tree models are better than the logistic baseline, but averaging three of them adds nothing
  here. A simpler design would use XGBoost alone.
- **Precision looks low because fraud is rare and misses are expensive.** At a 0.2% fraud rate, even a
  good model raises many false alarms if it is told that missing a fraud costs fifty times a false alarm.
  If analysts can only review a fixed number of alerts, the alert-budget table is the better view.

### If you can only review a fixed share of transactions

Thresholds come from the validation set and are then applied to the test set.

| Review the top | Alerts per 100,000 | Precision | Recall |
| --- | --- | --- | --- |
| 0.05% | 57 | 0.825 | 0.227 |
| 0.10% | 107 | 0.682 | 0.353 |
| 0.25% | 274 | 0.383 | 0.507 |
| 0.50% | 559 | 0.225 | 0.609 |
| 1.00% | 1,073 | 0.134 | 0.696 |

### Speed

Measured on one CPU core in a sandbox, so a laptop or server will differ:

| | Result |
| --- | --- |
| One transaction at a time (raw fields to decision) | median 12.4 ms, p95 13.9 ms, p99 16.4 ms |
| Batch scoring | about 107,000 transactions per second |

About half of the single-transaction time is the Random Forest and most of the rest is pandas feature
building. Dropping the Random Forest, or writing the feature code without pandas, would be the next
speed-ups.

## Using the model

```python
import pickle
from fraud_detection import predict_fraud_realtime

artifacts = pickle.load(open("artifacts/fraud_detection_model.pkl", "rb"))   # only load files you trained
predict_fraud_realtime({
    "timestamp": "2025-11-03 02:14:00", "amount": 640.0, "merchant_category": "online",
    "distance_from_home": 310.0, "distance_from_last_transaction": 450.0,
    "ratio_to_median_purchase_price": 4.2, "repeat_retailer": 0, "used_chip": 0,
    "used_pin_number": 0, "online_order": 1, "card_present": 0, "international": 1,
    "customer_age": 34, "account_age_days": 45, "transactions_last_hour": 4,
    "avg_amount_last_30_days": 55.0,
}, artifacts)
# {'fraud_probability': ..., 'is_fraud': ..., 'threshold': 0.021...}
```

## Limitations

- **Synthetic data.** The signal strength was chosen by hand, so the scores show how the pipeline
  behaves, not how it would perform on real transactions.
- **Few frauds.** There are 207 in the test set, so the precision and recall estimates are wide.
- **Not a service.** There is no API or dashboard. The scoring function and the benchmark are in
  `fraud_detection.py`.
- **Pickle files can run code when loaded.** Only load model files you created yourself.

## Files

```
fraud_detection.py        data, features, models, threshold, evaluation, scoring, benchmark
test_fraud_detection.py   tests, including a guard against data that is too easy
requirements.txt
docs/fraud_detection_analysis.png
```
