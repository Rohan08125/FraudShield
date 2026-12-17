# Learning FraudShield from a payment decision

Start with [the architecture](architecture.md), then work through notebooks 01–09 in order. Set up the CSV and validation cache using the [README](../README.md). Before reading each solution, write your predicted numerator, denominator or state transition. Keep a notebook of wrong predictions. They make good interview practice.

Throughout, $Y=1$ means a historical fraud label, $s$ is a score and $A=1$ means an alert. A review verdict in the local demo is a separate observation. Numbers in classroom examples are invented arithmetic. The [audit](PROJECT_AUDIT.md) identifies measured results.

## 1 · Payment fraud and intervention

A payment request arrives before the eventual outcome is known. The scorer only sees what has arrived so far. The decision can send a case to an investigator. In real payments a dispute may arrive much later and a transaction may be reversed. The demo ends at a simulated review. It neither authorizes nor reverses a payment.

Think of a decision as minimizing conditional expected harm $E[C(A,Y) | X=x]$. If a 200-unit payment has an independently calibrated fraud probability of 2% and loss given fraud of 50% of amount, expected exposure is 2 units. That calculation needs three assumptions. The model's raw score alone cannot supply them.

**Trace** `shield/api.py::predict` stores a score, `review` closes a case, and `trail` records the sequence. A decline policy would need evidence about legitimate customer harm and recovery. A suspicious event is not a confirmed theft.

**Interview** What evidence would distinguish an alert, a chargeback and prevented loss? Explain the missing counterfactual for a blocked payment.

## 2 · Event time and leakage

Leakage means a feature depends on information unavailable at the decision instant. Define velocity $v_i$ as the count of earlier indices $j<i$ with $t_j>t_i-60$. For times 0, 50, 60, 60 the last event sees 50 and the earlier 60. The event at 0 has expired. Input order breaks ties.

Amount surprise is $\log(1+a_i)-\log(1+\bar a_{past})$. A payment of 99 after a prior mean of 9 gives $\log(10)$. This is the log of a ratio of shifted amounts. Averaging past logs gives a different statistic. Phase uses sine and cosine of $2\pi t/86400$ so adjacent cycles meet smoothly. There is no known local midnight.

**Trace** `shield/model.py::features`, `shield/train.py::matrix` and `shield/api.py::predict`. Offline search finds the left boundary and SQL reads the latest 100 amounts plus a longer count for bursts. The first gap and deviation are missing. Training medians fill them. A centered rolling mean would see future payments. Per-card aggregation would need a real identifier. A synthetic stream ID only partitions simulations.

**Interview** Why can the first test row use the last validation amount? It was observable. Its eventual label is unnecessary. See notebook 01.

## 3 · Rare events and class weights

Prevalence $\pi=P(Y=1)$ sets the base rate. At 10 frauds in 10,000, always predicting legitimate gives 99.9% accuracy and catches none. At 80% recall and 1% false positive rate, expected precision is $0.8\pi/(0.8\pi+0.01(1-\pi))$, about 7.4%. A low false positive rate can still flood a queue.

Balanced weights $w_c=n/(2n_c)$ give both classes equal total training weight. For 99 legitimate and one fraud they are about 0.505 and 50. This changes the optimization target without adding rows. The validation and test prevalence remain observed.

**Trace** `shield/train.py::main` uses balanced logistic regression and a milder square-root ratio for XGBoost. Isolation Forest sees unlabeled mixed traffic. Undersampling can discard hard negatives. Synthetic interpolation may violate anonymous feature structure and must stay inside training. Weights do not create additional independent fraud examples.

**Interview** If prevalence halves while sensitivity and specificity stay constant, derive the new precision. Rework notebook 02 with an amount-only rule.

## 4 · Logistic regression

The model maps an additive margin $z=b+w^Tx$ through $\sigma(z)=1/(1+e^{-z})$. Taking log odds recovers $z$. With margin $\log 3$ the output is 0.75. One extra standardized feature unit with coefficient 0.7 multiplies fitted odds by $e^{0.7}$, holding all other terms fixed.

The loss per example is $-w_y[y\log p+(1-y)\log(1-p)]$. The unregularized derivative with respect to margin is $w_y(p-y)$. Regularization penalizes large coefficients. Standardizing using training means and standard deviations makes that penalty more comparable across features.

**Trace** `shield/train.py::main` creates the scaler and classifier pipeline. Notebook 03 reconstructs a margin. A linear boundary is a useful baseline, but a rule where an amount is risky only at high velocity may require a product term. Coefficients for anonymous correlated components have limited operational meaning.

**Interview** Why can 0.9997 be a sensible cutoff for a weighted model? Derive weighted odds in section 11.

## 5 · XGBoost

Boosting adds shallow trees to correct the current margin, $F_m=F_{m-1}+\eta f_m$. For logistic loss the gradient is $p-y$ and the curvature is $p(1-p)$ before weighting. A simplified regularized leaf update minimizes $Gw+\tfrac12(H+\lambda)w^2$, so $w=-G/(H+\lambda)$. Here G and H sum gradients and curvatures in that leaf.

For $G=-2,H=3,\lambda=1$, the leaf weight is 0.5. At learning rate 0.08 the margin increases by 0.04. Multiple tree paths can represent interactions. The model can also memorize scarce patterns, which makes temporal evaluation important.

**Trace** `shield/train.py::main` fixes 140 trees, depth 4 and learning rate 0.08. `shield/model.py::score` calls the fitted booster. No hyperparameter search was recorded. Random forests average independently randomized trees and have different bias and calibration behavior. More trees alone do not establish better queue performance.

**Interview** Which part of the boosted objective handles imbalance and which part controls the alert count? Notebook 03 inspects both classifiers.

## 6 · Anomaly detection

An anomaly is rare relative to a reference distribution. Fraud is a label. An unusual legitimate corporate payment can be an anomaly while many repeated fraudulent micro-payments may look ordinary. If the 100 rarest events contain five frauds out of 75 total, precision is 5% and recall is 6.67%. The ranking has some signal even if a stringent threshold catches no fraud.

**Trace** `shield/train.py::main` reverses the sign of score_samples so higher means more unusual. `shield/audit.py::main` checks its score distribution. A density estimator would model local neighborhoods but can become fragile in high dimensions. Training only on known legitimate examples needs trustworthy, mature labels and changes the experiment.

**Interview** Why is selecting an anomaly cutoff using validation labels a supervised decision step even when model fitting is unsupervised?

## 7 · Isolation Forest mathematics

Randomly choose a feature and a split between its sampled extremes. Sparse points tend to reach a small leaf in fewer splits. Average path length across trees smooths the randomness. A conventional score is $2^{-E[h(x)]/c(\psi)}$, where $c(n)=2H_{n-1}-2(n-1)/n$ for $n>1$, $H_k=\sum_{j=1}^k1/j$, and $c(1)=0$. A non-singleton leaf receives a remaining-path correction. Implementations approximate harmonic numbers for larger leaves.

A path of half the reference length gives about 0.707. A reference-length path gives 0.5. Neither is a posterior probability. Positive affine scaling largely preserves random split order and fractions. A nonlinear log transformation can change those fractions.

**Trace** `shield/train.py::main` uses 120 trees and subsamples of 1,024. The automatic offset affects the built-in decision boundary. The project ranks negative score_samples directly. Notebook 04 compares that boundary to a cost cutoff. Changing contamination alone shifts the offset without learning fraud patterns.

**Interview** Explain why a score above the maximum validation score can still appear tomorrow. Use the measured values in the audit.

## 8 · Confusion matrices

Rows represent truth and columns represent action. For 1,000 events with 10 frauds, 8 caught frauds and 12 false alerts, reconstruct the table.

| Truth | Clear | Alert |
|---|---:|---:|
| Legitimate | TN 978 | FP 12 |
| Fraud | FN 2 | TP 8 |

All cells sum to 1,000. Alerts are the right column. Misses are the lower left. Specificity is $978/990$ and the false positive rate is $12/990$. The false discovery fraction is $12/20$. Confusing these denominators can understate reviewer workload.

**Trace** `shield/train.py::decisions` counts threshold decisions. `shield/audit.py::verify` independently computes the full matrix. An amount-weighted matrix measures exposure instead of event count and lets a few large payments dominate.

**Interview** Derive TN from queue size and total negatives. Check the XGBoost table by hand.

## 9 · Precision, recall and F1

Precision $P=TP/(TP+FP)$ asks how often reviewers see actual fraud. Recall $R=TP/(TP+FN)$ asks which fraction of frauds enter review. The harmonic mean $F_1=2PR/(P+R)=2TP/(2TP+FP+FN)$ penalizes a very low component. The previous example gives 40%, 80% and 53.33%.

With no alerts, precision is undefined. Here zero is a reporting convention. High recall can be obtained trivially by reviewing every transaction. F1 ignores TN, monetary severity and investigation capacity. A constrained optimization is often easier to defend.

**Trace** `shield/train.py::decisions`, `shield/audit.py::verify`, notebook 05. An $F_\beta$ score weights recall more when $\beta>1$, but it still requires choosing a relative priority.

**Interview** Can two systems have identical F1 and very different queues? Swap precision and recall in the example while keeping the number of actual frauds fixed.

## 10 · ROC area, PR area and average precision

Sweep descending thresholds. ROC plots TPR against FPR. Its area equals the probability that a randomly selected positive outranks a negative, with half credit for a tie. PR plots precision against recall and directly reflects the base rate. A random ordering has expected precision near prevalence at ordinary budgets.

For labels 1, 0, 1 in decreasing score order, one positive beats the negative and the other loses. ROC-AUC is 0.5. Average precision is $(1+2/3)/2=5/6$. Trapezoidal PR area starts at recall 0 with precision 1, adds 0.5 for the first positive, then $0.5(0.5+2/3)/2$ for the last. It is about 0.792. Group equal scores before integrating.

**Trace** `shield/train.py::evaluate` uses sklearn curves. `shield/audit.py::verify` uses tied ranks and grouped cumulative hits. AP weights precision by recall increments. Interpolated PR area and AP cannot be silently interchanged.

**Interview** Explain how a detector with 0.949 ROC-AUC can still miss every fraud at one cutoff.

## 11 · Ranking, thresholds and costs

### A fixed review budget

Sort descending, break ties by arrival order and take K. For $h_K$ hits among K and M total frauds, $P@K=h_K/K$ and $R@K=h_K/M$. With 60 hits among 100 reviews and 75 frauds, these are 60% and 80%. This is an offline queue calculation. A live stream cannot know the next day's top scores in advance.

**Trace** `shield/policy.py::topk` and `shield/compare.py::main`. A rolling quota limits bursts but may spend capacity before a later attack. A fixed cutoff offers variable volume. **Interview** Why can a model with better PR area lose exactly at K=100? Compare the crossing curves in [the policy lab](POLICIES.md).

### A score threshold

Alert when $s\ge t$. For scores .9, .8, .8, a cutoff of .8 selects all three. There is no cutoff selecting exactly two. Evaluate complete tie groups plus the option above the validation maximum. If the maximum is .9, that last option can still flag tomorrow's .95.

**Trace** `shield/train.py::choose` and `shield/policy.py::frontier`. One sort costs $O(n\log n)$ and cumulative counts are linear. A coarse grid can miss a narrow high-precision interval. A validation precision floor is a sample constraint, never a guarantee. **Interview** Why does 0.5 have no privileged role here?

### Cost-sensitive learning and decisions

For real posterior $p$ and positive and negative weights $w_1,w_0$, minimizing weighted log loss in a flexible model gives fitted odds $q/(1-q)=(w_1/w_0)p/(1-p)$. Set the derivative of $-w_1p\log q-w_0(1-p)\log(1-q)$ to zero. For $p=.01$ and weight ratio 99, $q=.5$. Regularization and specification error complicate inversion. Calibration needs fresh representative data.

Given calibrated $p$, review costs $r+(1-p)f$ in expectation, clear costs $pm$. Review if $p>(r+f)/(m+f)$ for positive denominator. With 1, 4 and 100 the break-even probability is 5/104. Applying it directly to the weighted scores would be a mistake. The code estimates empirical cost instead.

For the earlier matrix, cost is $20+12(4)+2(100)=268$. In the optional exposure model each miss adds $\rho a_i$. Missing a 200-unit payment at 70% exposure adds 140 units. Under limited capacity, optimizing a single cutoff differs from ranking expected loss reductions per case. The latter requires calibrated probabilities, estimated review efficacy and a defensible severity model.

**Trace** `shield/policy.py::frontier` and `select`, notebook 06. A minimum recall may conflict with capacity. Report infeasibility explicitly. **Interview** How would a 50% successful intervention rate change the break-even inequality? Replace $pm$ with $0.5pm$ on the benefit side.

## 12 · TreeSHAP explanations

A Shapley contribution averages the incremental effect of admitting a feature across different orders. For two features with coalition values 0, 2, 1 and 4 for empty, A, B and both, A receives $[2+(4-1)]/2=2.5$ and B receives 1.5. The allocations sum to the model difference from the baseline.

For this binary booster the sum is in raw margin units. A base of −3 with effects +2 and +1 yields margin 0 and risk 0.5. Omitting negative contributions exaggerates risk. Displaying the six largest effects is a summary. Reconstruct with all 34.

**Trace** `shield/model.py::score` requests native contributions. `dashboard.py::explain` shows the tail on expansion. Notebook 07 checks additivity. Permutation importance describes a global performance change and may break correlations. A mathematically consistent explanation can still be misleading when inputs are correlated or anonymous. Do not call V14 a merchant attribute.

**Interview** What does the additivity test verify? Numerical consistency of the explanation with the prediction. Causality and fairness require separate evidence.

## 13 · Drift and delayed labels

Feature drift changes $P(X)$. Score drift changes the distribution of $s(X)$. Prior shift changes $P(Y)$. Concept drift changes $P(Y|X)$. The last can occur with stable feature histograms. A new attack can imitate ordinary amounts.

For fixed reference bin proportions p and current proportions q, $PSI=\sum(q_i-p_i)\log(q_i/p_i)$. For (.5,.5) becoming (.75,.25), PSI is $0.25\log 3$ or 0.275. Small windows and near-empty bins can amplify noise.

**Trace** `shield/model.py::profile` fixes validation quantile edges, `drift` floors shares at 0.00001 and `shield/api.py::monitor` uses up to 1,000 active-version events. Notebook 09 holds scores fixed while changing labels. A KS statistic is another univariate measure and also misses joint shifts. Establish baselines on comparable traffic before escalating. Reviewing alerts alone cannot estimate missed frauds.

**Interview** What would you join to measure recall drift? Mature outcomes on flagged and cleared events, keyed by transaction and decision time.

## 14 · Async execution and streaming

### Async I/O

A coroutine can suspend at an await so another task can run. If each HTTP response takes 40 ms and delay is 100 ms, a single sequential producer can submit roughly $1/.14$ or 7.1 events per second under those assumed timings. This arithmetic is not a throughput measurement.

**Trace** `shield/replay.py::replay` awaits a response and then sleeps. `send` uses an async HTTP client. CPU-bound model calls still consume compute. Concurrent producers for independent streams can hide network waits but compete for a database writer. **Interview** Why avoid unrestricted gather on a single stream? Requests could commit out of event order.

### Event processing

An event has a stable ID, stream, simulated elapsed time, amount and 28 components. The generator draws $\mu+Lz$ with $z$ standard normal and $LL^T$ the regularized class covariance. If a one-dimensional mean is 10, scale 2 and draw −1, the synthetic value is 8. Mixture membership does not establish ground truth.

**Trace** `shield/replay.py::generate` and `shield/train.py::main`. Exponential gaps advance simulated time. The CLI delay controls wall time. A late event after second 90 with time 80 returns 409. A reorder buffer could absorb lateness at the price of delayed decisions. The Gaussian approximation can produce unrealistic feature combinations. **Interview** Why never report classifier accuracy on these fabricated vectors?

### Idempotency and retries

An operation is idempotent with respect to durable effects if repeating it leaves the same business state. Suppose the insert commits but the response is lost. A retry using the same ID and canonical payload returns the stored score and current status. Reusing that ID for a different amount returns 409.

**Trace** `shield/replay.py::send` allows four attempts with 0.1, 0.2 and 0.4 second sleeps. Total backoff is 0.7 seconds plus request time. `shield/api.py::predict` checks the ID inside a write transaction. A retry cannot fix an invalid vector. Jitter reduces synchronized retries at larger scale. A fresh ID per retry defeats deduplication. **Interview** Why is this weaker than global exactly-once delivery? External side effects and producer checkpoints are outside SQLite.

## 15 · FastAPI, SQL and deployment

### Request boundary

FastAPI maps routes to Python functions and validates input using Pydantic. The vector must have length 28. For 27 elements the request fails with 422 before scoring. An existing ID with different valid data produces 409. Schema validation does not prove source authenticity.

**Trace** `shield/api.py::Event`, `Review`, `invalid_input`, `predict` and `search`. Synchronous handlers allow FastAPI to run blocking code outside the async event loop. An async handler that performs blocking SQL directly can stall unrelated requests. **Interview** Which route can change a review verdict? Only a first submission for an open alert is accepted.

### SQLite persistence

A transaction groups state changes. The invariant for a new payment is one payment row and one scored audit row. A review adds a second audit row. If an insert fails before commit both changes roll back. Two reviewers racing for one open alert should produce one success and one conflict.

**Trace** `shield/api.py::database`, `initialize`, `audit`, `review`, `trail`. BEGIN IMMEDIATE acquires a writer lock before reading state. The unique ID protects identity. Parameters bind data values safely. SQL ordering comes from fixed clauses. A client-server database could support more writers but still needs explicit concurrency control. **Interview** Does an append-only application API make the file tamper-proof? Anyone with file write access can alter it.

### Artifact and service lifecycle

A deployment must pair the feature order, imputer, model, threshold and reference profile. The API checks the first 16 hexadecimal SHA-256 characters against the report. That is a 64-bit identifier. Replacing both files can defeat the check. Load only trusted local bundles.

**Trace** `shield/train.py::main`, module initialization in `shield/api.py`, `Dockerfile` and `compose.yaml`. A threshold override changes the decision without changing model weights. Each record stores both. Restart after replacing files. A signing system would add provenance and key management. A Docker image alone supplies neither authentication nor operational readiness.

**Interview** Why is p95 model time different from user-visible delay? Queueing, history lookup, HTTP, commit and rendering are outside the benchmark. Demonstrate notebook 08, then explain what its in-process client omits.
