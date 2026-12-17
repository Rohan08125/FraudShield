# FraudShield project audit

**Scope** — Local historical benchmark, synthetic event service, illustrative decision policies and learning materials. Frozen model bundle `7bf6bfa06be6f9d8`. [Independent calculations](../artifacts/audit.json) · [Original benchmark](../artifacts/report.md) · [Validation scenarios](POLICIES.md) · [Architecture](architecture.md).

## Verdict

The saved models reproduce the reported benchmark. The comparison supports a conditional choice of model. XGBoost works well for a small high-precision queue. Logistic regression is competitive at a 100-case budget and wins the default validation cost comparison. Isolation Forest should not be the primary alert source under these assumptions. No operational financial benefit has been measured.

The assessment covers the repository's Python modules, tests, reports, model artifact, data file, dashboard, documentation, dependency manifests, ignore rules and container configuration. The local working tree began without a committed baseline. Inspection cannot establish the full development history, the original PCA fit period or whether earlier human decisions were influenced by prior holdout observations.

## Findings by severity

Critical means invalidating the benchmark or making the intended local workflow unsafe. Major means a material decision, reliability or deployment risk. Minor means a narrower correctness or maintainability gap. No critical issue was confirmed for the stated synthetic, local-only use.

| Severity | Finding and impact | Resolution or residual exposure |
|---|---|---|
| Major | The interactive threshold slider repeatedly exposed the final test curve. This invited selecting policy on test. | Fixed. The UI now uses a validation sweep. Added validation rows to the original JSON without changing its fitted models or frozen test metrics. The original test sweep remains for provenance only. |
| Major | The review list used positional indices, which can move when new scores arrive. | Switched the selector to stable transaction IDs and namespaced the review form. The API checks open status inside a write transaction. A stale submission can still receive 409. |
| Major | Pydantic coercion accepted string amounts and boolean numeric values. Nonfinite error inputs could fail JSON serialization. | Strict event and review schemas, forbidden extras and a sanitized 422 response. Regression tests cover malformed values including NaN and infinity. |
| Major | A stream could silently continue across model versions. Review logs could attribute old decisions to the current model. | Reject new events on a stream whose latest version differs. Preserve the original decision version in review entries. Old duplicate requests still recover their stored decisions. No retroactive repair of historical databases. |
| Major | The previous Dockerfile copied the entire build context, potentially including local settings. | Explicit copy list and expanded exclusions. Docker execution was unavailable. |
| Major | No user authentication, trustworthy reviewer identity, ingress limits or tamper-resistant audit trail. Loading an untrusted joblib file is unsafe. | Deliberate local-use boundary. Keep on loopback, restrict file access and use trusted bundles only. The short digest checks pairing, not authenticity. The replay loader also trusts its local bundle. No network deployment clearance. |
| Major | Dataset coverage, repeated inputs and delayed-label uncertainty limit performance claims. | Quantified below. Keep source events intact. Obtain longer, identified, mature cohorts before deployment. |
| Minor | Bursts previously loaded all events in the last minute into memory. | SQL counts the longer window while Python reads only 100 amounts. Range counting and the single writer can still limit throughput. |
| Minor | Replay IDs could exceed API length limits and nonfinite delays could stall a run. | Validate generated ID length, grammar, seed, count, stress and pacing. |
| Minor | The original tests recomputed only XGBoost and reused the reporting function. | Independent calculation for all models, new audit CLI and expanded integration coverage. A Starlette/AnyIO deprecation warning remains. |
| Minor | Legacy result tables omit TN and map undefined precision to zero. | Full counts below and in audit JSON. Treat zero-alert precision as undefined regardless of display. |

## Historical source and preprocessing

The public CSV has SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. The audit checked the expected 31 columns, finite values, binary outcomes, nonnegative amounts and chronological order. There are 284,807 rows and 492 positives, about 0.173%.

| Split | Elapsed seconds inclusive | Rows | Fraud | Legitimate |
|---|---:|---:|---:|---:|
| Training | 0–120395 | 170,882 | 360 | 170,522 |
| Validation | 120396–145247 | 56,963 | 57 | 56,906 |
| Test | 145248–172792 | 56,962 | 75 | 56,887 |

- The split moves each boundary to the start of its second. Full-row repeats therefore stay in a single window. There are 1,081 extra exact rows including 19 positive repeats. The source lacks an event identifier, so dropping them could remove real events and change velocity.
- Counting all members of repeated V1–V28 plus amount groups yields 14,293 rows. A hash comparison finds 561 validation inputs seen in training and 1,722 test inputs seen earlier. Zero test positives match an earlier input under that definition. Hash matching is a diagnostic, not an entity linkage guarantee. No customer-level disjointness can be asserted.
- The outcome never enters features. Time and amount history use earlier arrivals, including earlier ties. The audit independently checks the past-only rolling mean and prior-minute count across all rows, training medians and logistic scaler moments. Training-only class summaries generate synthetic vectors. No synthetic records enter any historical metric.
- All three models receive imputed inputs. Only the logistic branch is standardized. Balanced logistic weights and the square-root training imbalance ratio for XGBoost change fitted score interpretation. No oversampling, probability calibration, early stopping or hyperparameter search is implemented. The mixed training population for Isolation Forest contains 360 frauds.
- Source PCA, adjacent observations and same-second order remain limitations. A short two-day history cannot establish weekly seasonality, geography transfer, customer behavior or future attack coverage.

## Independent holdout checks

The audit uses the frozen scorers, recomputes validation minima through an independent grouped frontier and checks each stored cutoff. It derives ROC area via average ranks, PR area via trapezoids on grouped hits, AP via recall increments, top K via stable ordered rows and the confusion matrix via sklearn. Every recorded model metric agreed within numerical tolerance. The scorer and original matrix builder are reused, with separate rolling-feature checks.

| Model | TN | FP | FN | TP | Alerts | Cost |
|---|---:|---:|---:|---:|---:|---:|
| Logistic | 56,869 | 18 | 22 | 53 | 71 | 2,343 |
| Isolation Forest | 56,886 | 1 | 75 | 0 | 1 | 7,505 |
| XGBoost | 56,880 | 7 | 22 | 53 | 60 | 2,288 |

| Model | Precision | Recall | F1 | PR-AUC | AP | ROC-AUC | P@100 | R@100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic | .7465 | .7067 | .7260 | .7447 | .7450 | .9804 | .60 | .8000 |
| Isolation Forest | .0000 | .0000 | .0000 | .0578 | .0594 | .9488 | .05 | .0667 |
| XGBoost | .8833 | .7067 | .7852 | .7782 | .7785 | .9815 | .57 | .7600 |

**Isolation Forest diagnosis.** The cost minimum was the next representable float above the validation maximum, 0.7690313296933289. This produced zero validation alerts and a cost of 5,700 for 57 missed frauds. The boundary is a finite score, not a permanent disable switch. The highest test fraud score was 0.638653 and the highest overall test score was 0.804122. One legitimate event crossed. The automatic offset of −0.5 instead surfaced 39 validation frauds among 1,237 cases, costing 7,829 units. At a miss cost of 500 the validation optimum changes to 1,597 alerts. This distinguishes a cost choice from poor extreme-tail ranking.

The forest still found five holdout frauds in 100 versus an expected 0.132 in a random queue. It ranks many legitimate points below frauds yet lets extreme legitimate outliers crowd the very top. Changing the built-in contamination cutoff does not directly change the raw ordering used here. A separate standardized train-only forest diagnostic had validation rank correlation 0.99999998 with the original, identical AP 0.026995 and one fraud in the top 100. Units do not explain this failure. Rarity and fraud are distinct objectives. The experiment cannot identify the exact business reasons behind anonymous outliers.

**Supervised comparison.** Both methods found 53 frauds at their selected cutoffs. At exactly 100 reviews all 57 frauds retrieved by XGBoost also appeared in logistic regression's 60. PR area integrates performance across thresholds, so it permits that local reversal. With 75 test frauds each case changes recall by 1.33 percentage points. There is no claim of statistical superiority.

## Validation-only business simulations

![Validation review budgets](policies.svg)

The [policy lab](POLICIES.md) contains exact score cutoffs, fixed volumes, minimum precision, minimum recall and separate friction, miss and exposure scenarios. All minima are estimates on the same validation window used to select them. Ties enter as a complete group except in explicitly ranked top-K queues. The finite threshold immediately above the maximum represents an empty validation queue.

The objective is $r(TP+FP)+fFP+mFN+\rho\sum_{i\in FN}a_i$. Review consumes analyst effort regardless of outcome. Additional friction approximates support burden or customer disruption on legitimate alerts. A miss carries a flat cost and optional unrecovered amount share. Default assumptions are 1, 4, 100 and 0. The amount scenario assumes a 20-unit flat cost plus 70% of each missed amount in common units. Reviewed frauds incur only review cost. No capacity carryover, investigation errors, recovery delays, heterogeneous handling time or customer lifetime effects are modeled.

| Validation requirement | Lower simulated cost | Evidence |
|---|---|---|
| Default | Logistic | 1,479 vs 1,572 for XGBoost. Test ordering reversed. |
| At most 40 | XGBoost | 39 hits vs 37, both with 40 alerts |
| Precision at least 90% | XGBoost | 41/45 vs 38/41. Forest infeasible. |
| Recall at least 80% | Logistic | 161 alerts vs 214 to reach 46/57 |
| Friction raised to 25 | XGBoost | 1,698 vs 2,015 |
| Miss raised to 500 | Logistic | 5,589 vs 6,032 |
| Amount exposure | Logistic | 3,565.56 vs 3,650.40 |

The simulator optimizes one common score cutoff per model. It cannot ensure a hard future quota. A true capacity policy needs an ordered queue, admission rules and a review horizon. Never interpret differences as prevented losses.

## Serving, explanations and monitoring

Native TreeSHAP contributions plus the base margin reconstruct the score through the sigmoid. Across 32 evenly spaced validation positions and 57 positive positions the largest absolute discrepancy from batch scores was $1.23\times10^{-7}$. This checks implementation consistency. It provides no causal feature meaning, independent fairness assessment or validation of an anonymous component's semantics.

The original latency benchmark measured 500 sequential calls after 20 warmups with perf_counter_ns. Median was **46.167 ms** and p95 **142.619 ms**. Includes imputation, scoring, contribution computation and sorting. Input construction, history lookup, writer contention, HTTP, SQL commit and rendering are outside that timing. The API's per-event timer additionally includes feature construction. Do not compare either with a production SLA or infer sustainable throughput.

An isolated clean-environment refit repeated the same benchmark with a median of **6.533 ms** and p95 of **13.608 ms**. Both measurements are retained. The benchmark does not control background load or thread scheduling, so the difference cannot be attributed to a model improvement.

PSI compares the latest 1,000 active-version transactions with validation reference bins for log amount, prior-minute count and risk. The audit reconstructed the stored reference profiles. Synthetic distribution changes, early stream history and small bins complicate interpretation. No automatic retraining or labeled concept-drift detection exists. The reviewed subset is biased. A future evaluation needs independently matured outcomes for cleared cases too.

SQLite serializes prediction and review writes. The service stores both payload and score details locally. A duplicate prediction checks the canonical payload and returns the persisted decision with current status. A second review returns conflict. Retries cover transport, 429 and 5xx with bounded backoff. There is no durable producer checkpoint, retry jitter, dead-letter queue or distributed exactly-once guarantee. Replay with the same seed and model assumes a compatible numerical environment. The database audit table participates in commit. Console logs may precede a failed commit and are diagnostic only.

## Verification and limits

Follow [setup and commands](../README.md). Use standard Python without optimization flags because the audit uses assertions. The local validation cache is derived from the CSV and matched by model version. Keep it trusted and regenerate after changing models. Historical policy sweeps stay descriptive. No candidate trained during this review was promoted.

- The original and separately created Python 3.12 environments each passed **19 tests**. The fresh environment installed the Windows lock plus notebook tooling and passed pip check. One dependency deprecation warning was observed. The checks include actual localhost HTTP replay, Streamlit AppTest, SQLite rollback and racing reviews, invalid payloads, retry exhaustion, exact tie grouping and historical score parity.
- A clean isolated refit using the original configuration reproduced the bundle version, split counts, validation and test sweeps, thresholds and all model metrics exactly. Only the timing field differed. [Clean run record](../artifacts/reproduction.json).
- All nine notebooks passed schema validation and fresh-kernel execution, including exercises, numerical assertions and HTML displays. Jupyter warned about its local TCP transport and Windows event-loop fallback. Use a trusted local machine.
- The clean environment checks local Windows reproducibility. Docker was unavailable for a container run. No production infrastructure, remote payment access, load test, compliance assessment, penetration test or independent business labels were involved.
- Codex assisted with source, analysis, automated tests and learning content. The [interview guide](INTERVIEW_MASTER_GUIDE.md) lists demonstrations to complete before making individual skill claims.
