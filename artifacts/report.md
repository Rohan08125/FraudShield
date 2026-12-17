# ULB chronological evaluation

Model bundle `7bf6bfa06be6f9d8` · [Machine-readable results](report.json)

| Window | Elapsed seconds | Transactions | Fraud | Rate |
| --- | ---: | ---: | ---: | ---: |
| Training | 0–120395 | 170,882 | 360 | 0.211% |
| Validation | 120396–145247 | 56,963 | 57 | 0.100% |
| Test | 145248–172792 | 56,962 | 75 | 0.132% |

## Held-out detection quality

| Model | Precision | Recall | F1 | PR-AUC | AP | ROC-AUC | Recall @100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.7465 | 0.7067 | 0.7260 | 0.7447 | 0.7450 | 0.9804 | 0.8000 |
| Isolation Forest | 0.0000 | 0.0000 | 0.0000 | 0.0578 | 0.0594 | 0.9488 | 0.0667 |
| XGBoost | 0.8833 | 0.7067 | 0.7852 | 0.7782 | 0.7785 | 0.9815 | 0.7600 |

PR-AUC uses trapezoids. AP is average precision. Budget recall ranks the entire test window independently of the operating cutoff, breaking ties by arrival order.

## Validation-selected policies on test

| Model | Cutoff | Alerts | TP | FP | FN | Assumed cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.999765543 | 71 | 53 | 18 | 22 | 2343 |
| Isolation Forest | 0.76903133 | 1 | 0 | 1 | 75 | 7505 |
| XGBoost | 0.876070201 | 60 | 53 | 7 | 22 | 2288 |

Cost in hypothetical units = 1 × alerts + 4 × false positives + 100 × missed frauds. Reviewing nothing would cost 7500 units under these assumptions. No realized loss reduction was measured.

## XGBoost latency

Median **46.167 ms** and p95 **142.619 ms** across 500 sequential single-row calls after 20 warmups on Windows-11-10.0.28120-SP0. Timed with perf_counter_ns. Includes median imputation, prediction, TreeSHAP and reason sorting. Excludes history lookup, feature computation, HTTP and persistence.

Only a single short historical holdout is available. Validation-selected costs can shift under a different prevalence, time period or intervention policy. Synthetic events and reviewer verdicts are excluded from this benchmark.
