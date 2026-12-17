# Validation policy lab

Historical ULB validation only · 56,963 payments · 57 frauds. These are in-sample policy comparisons. A future queue may behave differently.

![Budget and precision curves](policies.svg)

## Exactly K reviews

Ties follow arrival order. A cutoff can select a different number when scores tie.

| K | Model | Hits | False alerts | Precision | Recall |
|---:|---|---:|---:|---:|---:|
| 20 | logistic | 20 | 0 | 100.00% | 35.09% |
| 20 | xgb | 20 | 0 | 100.00% | 35.09% |
| 20 | isolation | 0 | 20 | 0.00% | 0.00% |
| 50 | logistic | 39 | 11 | 78.00% | 68.42% |
| 50 | xgb | 42 | 8 | 84.00% | 73.68% |
| 50 | isolation | 0 | 50 | 0.00% | 0.00% |
| 100 | logistic | 44 | 56 | 44.00% | 77.19% |
| 100 | xgb | 43 | 57 | 43.00% | 75.44% |
| 100 | isolation | 1 | 99 | 1.00% | 1.75% |
| 200 | logistic | 46 | 154 | 23.00% | 80.70% |
| 200 | xgb | 45 | 155 | 22.50% | 78.95% |
| 200 | isolation | 1 | 199 | 0.50% | 1.75% |
| 500 | logistic | 49 | 451 | 9.80% | 85.96% |
| 500 | xgb | 48 | 452 | 9.60% | 84.21% |
| 500 | isolation | 18 | 482 | 3.60% | 31.58% |

## Cost-minimizing thresholds

All costs use illustrative units. Every alert consumes one review. FP adds customer friction. Each FN incurs a flat miss cost plus a fraction of its amount in the exposure scenario. Assume one amount unit equals one cost unit and a reviewed fraud has no residual cost beyond review. These are deliberately simplified sensitivity tests. No intervention effectiveness was measured. Compare within each scenario.

Each block gives review / extra FP / flat FN / missed amount fraction. Rate floors and capacity apply to this entire validation window. Minimum-cost ties favor fewer alerts. No feasible cutoff is distinct from reviewing nothing.

### Default · 1 / 4 / 100 / 0%

| Model | Threshold | Alerts | TP | FP | FN | Precision | Recall | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic | 0.99976554290855868 | 71 | 44 | 27 | 13 | 61.97% | 77.19% | 1,479.00 |
| xgb | 0.87607020139694214 | 48 | 42 | 6 | 15 | 87.50% | 73.68% | 1,572.00 |
| isolation | 0.76903132969332888 | 0 | 0 | 0 | 57 | 0.00% | 0.00% | 5,700.00 |

### At most 40 · 1 / 4 / 100 / 0%

| Model | Threshold | Alerts | TP | FP | FN | Precision | Recall | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic | 0.99999660349107367 | 40 | 37 | 3 | 20 | 92.50% | 64.91% | 2,052.00 |
| xgb | 0.96661144495010376 | 40 | 39 | 1 | 18 | 97.50% | 68.42% | 1,844.00 |
| isolation | 0.76903132969332888 | 0 | 0 | 0 | 57 | 0.00% | 0.00% | 5,700.00 |

### Precision ≥ 90% · 1 / 4 / 100 / 0%

| Model | Threshold | Alerts | TP | FP | FN | Precision | Recall | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic | 0.99999615016185928 | 41 | 38 | 3 | 19 | 92.68% | 66.67% | 1,953.00 |
| xgb | 0.95293545722961426 | 45 | 41 | 4 | 16 | 91.11% | 71.93% | 1,661.00 |
| isolation | infeasible | — | — | — | — | — | — | — |

### Recall ≥ 80% · 1 / 4 / 100 / 0%

| Model | Threshold | Alerts | TP | FP | FN | Precision | Recall | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic | 0.98046449709001038 | 161 | 46 | 115 | 11 | 28.57% | 80.70% | 1,721.00 |
| xgb | 0.085429035127162933 | 214 | 46 | 168 | 11 | 21.50% | 80.70% | 1,986.00 |
| isolation | 0.48260174105950349 | 1597 | 46 | 1551 | 11 | 2.88% | 80.70% | 8,901.00 |

### High friction · 1 / 25 / 100 / 0%

| Model | Threshold | Alerts | TP | FP | FN | Precision | Recall | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic | 0.99992727808235193 | 65 | 43 | 22 | 14 | 66.15% | 75.44% | 2,015.00 |
| xgb | 0.87607020139694214 | 48 | 42 | 6 | 15 | 87.50% | 73.68% | 1,698.00 |
| isolation | 0.76903132969332888 | 0 | 0 | 0 | 57 | 0.00% | 0.00% | 5,700.00 |

### High miss · 1 / 4 / 500 / 0%

| Model | Threshold | Alerts | TP | FP | FN | Precision | Recall | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic | 0.92941390918890388 | 357 | 49 | 308 | 8 | 13.73% | 85.96% | 5,589.00 |
| xgb | 0.07309228926897049 | 244 | 47 | 197 | 10 | 19.26% | 82.46% | 6,032.00 |
| isolation | 0.48260174105950349 | 1597 | 46 | 1551 | 11 | 2.88% | 80.70% | 13,301.00 |

### Amount exposure · 1 / 4 / 20 / 70%

| Model | Threshold | Alerts | TP | FP | FN | Precision | Recall | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| logistic | 0.99992727808235193 | 65 | 43 | 22 | 14 | 66.15% | 75.44% | 3,565.56 |
| xgb | 0.35120067000389099 | 82 | 43 | 39 | 14 | 52.44% | 75.44% | 3,650.40 |
| isolation | 0.55228525122637262 | 550 | 21 | 529 | 36 | 3.82% | 36.84% | 7,832.67 |

## Fixed score cutoffs

Scores are model-specific. An Isolation Forest value of 0.7 has no probability interpretation. Empty queues use zero as a display convention for undefined precision.

| Model | Cutoff | Alerts | Precision | Recall | Default cost |
|---|---:|---:|---:|---:|---:|
| logistic | 0.1 | 13471 | 0.39% | 92.98% | 67543 |
| logistic | 0.5 | 2645 | 1.93% | 89.47% | 13621 |
| logistic | 0.9 | 442 | 11.09% | 85.96% | 2814 |
| logistic | 0.99 | 130 | 34.62% | 78.95% | 1670 |
| logistic | 0.999 | 78 | 56.41% | 77.19% | 1514 |
| xgb | 0.1 | 190 | 23.68% | 78.95% | 1970 |
| xgb | 0.5 | 63 | 66.67% | 73.68% | 1647 |
| xgb | 0.9 | 47 | 87.23% | 71.93% | 1671 |
| xgb | 0.99 | 28 | 96.43% | 47.37% | 3032 |
| xgb | 0.999 | 0 | 0.00% | 0.00% | 5700 |
| isolation | 0.5 | 1237 | 3.15% | 68.42% | 7829 |
| isolation | 0.6 | 232 | 0.86% | 3.51% | 6652 |
| isolation | 0.7 | 29 | 0.00% | 0.00% | 5845 |
| isolation | 0.75 | 6 | 0.00% | 0.00% | 5730 |
| isolation | 0.77 | 0 | 0.00% | 0.00% | 5700 |
