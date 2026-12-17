# FraudShield interview master guide

These are original practice prompts for payment processor, issuer, wallet and network roles, including roles at Razorpay, PhonePe, Paytm, Mastercard and Visa. They are not attributed to any employer. Use the introductions after personally reproducing the claims. Separate your work from the AI-assisted implementation.

## Thirty seconds

“FraudShield is an AI-assisted local project that compares three fraud models on anonymized historical card transactions. I evaluated them chronologically and looked at the workload behind each score. XGBoost caught 53 of 75 holdout frauds with seven false alerts. Logistic regression found three more frauds in an exactly 100-case queue. A separate synthetic replay lets me demonstrate duplicate handling, explanations and review history without touching payment accounts.”

## Two minutes

“The question I wanted to answer was which payments a small investigation team should review. The public ULB file has 492 frauds in 284,807 events and no customer or merchant IDs. I used elapsed time to separate training, validation and holdout. I can calculate recent stream volume and amount deviations, but I cannot claim to learn individual customer habits.

“The project compares balanced logistic regression, weighted XGBoost and an unsupervised Isolation Forest. It fits preprocessing on training and chooses a cutoff separately for each model on validation. The default simulation charges one unit per review, four extra per false positive and 100 per missed fraud. Those numbers are assumptions.

“On the holdout, both classifiers caught 53 frauds. XGBoost needed 60 alerts and logistic regression needed 71. If investigators review exactly 100 cases, logistic regression finds 60 frauds against XGBoost’s 57. Isolation Forest ranks some frauds unusually high but validation cost favors an empty queue. That taught me to distinguish unusual events, useful rankings and decision thresholds.

“The demo uses simulated vectors. A replay client sends them to FastAPI, SQLite stores decisions and audit history atomically, and the reviewer can see TreeSHAP effects. Tests cover retries, racing reviews and rollback. This is a local experiment. The limited historical window, anonymous features and lack of mature live outcomes prevent claims about production accuracy or prevented losses.”

## Whiteboard walkthrough

Draw the two paths in [architecture.md](architecture.md) from memory. At each boundary name one invariant and one failure.

1. **Offline source.** Verify SHA-256, timestamps and labels. Time ties stay in one split. A changed file should fail verification.
2. **Feature computation.** Past-only stream statistics join V1–V28. Never pass Class into the feature matrix. Compare batch and online history on a tied timestamp.
3. **Training.** Fit imputation on 170,882 earlier events. Only logistic regression receives scaling. Weights reflect training prevalence. The forest receives no targets during fitting.
4. **Validation.** Use 57 positives to choose each score boundary. Cumulative hits at complete tie groups define feasible queues. Record the objective and limits. A hard precision requirement can be infeasible.
5. **Holdout.** Keep 75 positive events for the frozen comparison. Account for every cell. A new policy requires a new future test window for an unbiased claim.
6. **Serving.** Load trusted bundle and paired report. Generate a synthetic vector with a stable ID. Validate fields, acquire the SQLite writer lock and inspect earlier events. Reject conflicting IDs or late events.
7. **Decision.** Reuse imputation and feature order. Compute risk and margin contributions. Persist decision and audit entry in one transaction. A lost response permits a safe retry.
8. **Review and monitoring.** Search open cases, record one simulated verdict and compare recent feature and score bins to validation. Cleared cases have no reviewer labels, so feedback alone cannot determine recall.

## Questions and worked answers

### Data, labels and leakage

1. **What exactly is predicted?** A ranking score for the historical binary Class outcome. In the demo it determines whether to open a simulated review.
2. **Why is fraud scoring different from underwriting?** The unit here is an event arriving under a latency constraint. Repeated attempts, delayed disputes and finite review capacity matter immediately.
3. **Can you identify account takeover in ULB?** No account identifier or fraud subtype is available. I can discuss potential signals but cannot evaluate that subtype.
4. **Why avoid a random split?** Later behavior, bursts and repeated patterns could inform earlier predictions. Chronological evaluation better represents a deployment boundary.
5. **How did you split equal timestamps?** Locate the first index of each chosen boundary second and assign the full second to the later window. Preserve file order inside ties.
6. **Can you prove the source PCA is leakage-free?** No. The original transformation and fit period are unavailable. I can audit only downstream features and preprocessing.
7. **What do 1,081 repeated rows imply?** Some patterns receive repeated weight. No reliable event ID distinguishes duplicate exports from genuine repeats. Exact rows share time and stay together.
8. **What if a validation row matches a training vector?** Measure overlap on V1–V28 plus amount. Matching anonymous values do not imply identical event identity. Context can differ.
9. **How do you prevent rolling leakage?** Exclude the current amount from its own reference window. Do not center or backfill from future rows. Verify the first row has no history.
10. **Can you call the phase feature midnight activity?** No. Elapsed seconds have an arbitrary origin. Sine and cosine encode relative periodic position only.

### Models and derivations

11. **Derive the sigmoid from log odds.** If $z=\log(p/(1-p))$, then $e^z=p/(1-p)$, hence $p=e^z/(1+e^z)$.
12. **Differentiate binary cross-entropy.** The derivative in p is $(p-y)/(p(1-p))$. Multiply by $p(1-p)$ from the sigmoid to obtain $p-y$ in the margin.
13. **Why does balancing change calibration?** The expected weighted loss is minimized at odds multiplied by the positive-to-negative weight ratio. A score of 0.5 can correspond to a rare true outcome.
14. **Derive the balanced weights.** Require each class to contribute total weight $n/2$. Solving $n_c w_c=n/2$ gives $n/(2n_c)$.
15. **Why scale logistic features?** L2 penalizes coefficients. Different feature units change coefficient magnitudes needed for equivalent effects and can worsen conditioning.
16. **How does a tree learn an interaction?** A first split partitions by velocity. A later amount split applies only in that branch, allowing the amount effect to depend on velocity.
17. **Derive an XGBoost leaf update.** Differentiate $Gw+(H+\lambda)w^2/2$ and solve $G+(H+\lambda)w=0$. The result is $-G/(H+\lambda)$ before shrinkage.
18. **Why use a square-root weight ratio?** It is a milder fixed heuristic than the full imbalance ratio. No evidence here establishes optimality. Compare alternatives on earlier temporal folds.
19. **What hyperparameters did you tune?** No documented search. The tree depth, count, learning rate and forest size were fixed. Only score cutoffs were optimized.
20. **What is the Isolation Forest intuition?** Random partitions isolate sparse observations with short paths. The score decreases as expected path length increases.
21. **Why normalize path length?** Sample size affects the expected random search depth. Dividing by $c(\psi)$ makes scores more comparable across subsample sizes.
22. **Can contamination fix the forest's ranking?** The built-in offset changes, while score_samples ordering remains the same for the same trained trees. This project uses its own cutoff.
23. **Did scaling rescue the detector?** The training-only scaling diagnostic gave validation rank correlation about 0.99999998 and unchanged AP. Evidence points away from units as the main explanation.
24. **Would you train it solely on negatives?** That is a legitimate separate experiment if labels are mature. It introduces label dependence and should be compared on a fresh validation window.

### Metrics and hard questions about the results

25. **Rebuild the XGBoost confusion matrix.** TN 56,880, FP 7, FN 22 and TP 53. The positive row totals 75 and the prediction-positive column totals 60.
26. **Compute precision and recall from that table.** $53/60=88.33\%$ and $53/75=70.67\%$. Precision conditions on alerts. Recall conditions on fraud.
27. **Derive count-form F1.** Substitute precision and recall into $2PR/(P+R)$ and cancel TP to get $2TP/(2TP+FP+FN)$. Here $106/135$ is about 0.7852.
28. **What accuracy would always clearing obtain?** $56887/56962$, about 99.87%, while missing every fraud.
29. **How do tied scores affect ROC-AUC?** Tied positive-negative pairs receive half credit. Average ranks implement that convention in the rank-sum formula.
30. **Why can ROC area look deceptively high?** Many easy legitimate cases inflate pairwise wins. A modest tail of unusual legitimate events still consumes investigation capacity.
31. **How is PR area different from AP?** Trapezoids average adjacent precision values. AP weights precision at each step by its recall increment. They differ on jagged curves.
32. **Why did Isolation Forest score zero?** Validation cost chose a boundary immediately above its maximum. The highest holdout fraud score was 0.63865, below 0.76903. One legitimate event exceeded it.
33. **Does the forest have any signal?** Five holdout frauds in 100 reviews exceed the random expected count of roughly 0.132. That is still far behind both classifiers.
34. **Why did logistic regression win at 100?** Its top 100 included every one of XGBoost's 57 retrieved frauds and three others. A local crossing of ranked hit curves can coexist with lower integrated PR area.
35. **Is that three-case difference significant?** No significance claim is justified by the reported counts alone. Use more windows and paired block resampling that respects temporal dependence.
36. **Why serve XGBoost at all?** The existing demo supports native local explanations and precise queues. Validation favors it under a 40-case cap and high friction. Logistic regression wins default validation cost.
37. **Why did validation and test cost winners differ?** Fraud share and score tails vary across small windows. The measured reversal argues for monitoring and repeated temporal evaluation.
38. **How many extra recall points is one test fraud?** $100/75=1.33$ percentage points. Small changes can shift headline rankings.
39. **Can a threshold enforce exactly 100 alerts tomorrow?** No. The score distribution changes and ties can skip 100. Use a ranked queue over a defined window or explicit quotas.
40. **How would you improve the experiment without contaminating test?** Predefine candidate features and costs, use rolling folds within earlier history, lock the design, then collect a new test period.

### Business cases and simulations

41. **Compute the default XGBoost cost.** Sixty reviews plus $7\times4$ friction and $22\times100$ misses total 2,288 hypothetical units.
42. **Where does the extra 55 cost for logistic arise?** Eleven additional false alerts each consume one review plus four friction units. Both models miss 22.
43. **Derive a calibrated probability cutoff.** Equate review cost $r+(1-p)f$ to miss exposure $pm$. Solve $p=(r+f)/(m+f)$. Weighted scores need separate calibration.
44. **What if reviews prevent only half of losses?** Expected avoided cost becomes $0.5pm$. Review when that exceeds $r+(1-p)f$. Costs and intervention effects require independent estimates.
45. **A processor has 40 investigators each handling one case this window. What do you recommend?** Under default validation costs XGBoost found 39 frauds in 40, logistic 37. Plan a fallback if tomorrow's queue exceeds 40.
46. **A wallet team requires 90% precision. Which policy?** Validation-selected XGBoost yielded 41/45 versus logistic 38/41. The former caught more under the assumed costs. The constraint may fail on future data.
47. **An issuer wants at least 80% recall. What is the consequence?** Both supervised frontiers reached 46/57. Logistic took 161 reviews against XGBoost's 214. Confirm staffing for the additional legitimate alerts.
48. **A network sees high-value fraud. What changes?** Compare missed exposure using the amount scenario. Consider expected benefit per review after calibration. Do not equate transaction face value with unrecoverable loss.
49. **A festival doubles legitimate traffic. Do you immediately retrain?** Check score distributions, approval mix and queue capacity by comparable periods. Obtain mature outcomes before attributing a spike to concept drift.
50. **A merchant complains about false positives. Can this dataset answer?** No merchant key exists. Request appropriately governed merchant-level outcomes and denominator traffic. Evaluate review and false-positive rates with uncertainty.
51. **Why avoid claiming recovered money?** There is no observed intervention, recovery history or counterfactual control. The simulator assigns hypothetical unit costs only.
52. **How would you analyze delayed disputes?** Freeze decision-time features and join outcomes after a defined maturity period. Compare cohorts with equal follow-up and track unresolved events separately.

### Explanations, operations and deployment

53. **What does a positive TreeSHAP value mean?** A positive contribution increases the raw margin relative to the model's baseline under its feature attribution convention.
54. **Can you add SHAP effects to probability directly?** No. Sum all contributions and the bias term first, then apply the sigmoid.
55. **What did you verify about SHAP?** On 89 validation checks the maximum absolute reconstructed-score discrepancy was about 0.000000123. This validates arithmetic, without establishing causality.
56. **What can an investigator infer from V14?** Direction and size of a model effect. The anonymous component cannot identify a person, device or fraud mechanism.
57. **How does async replay handle backpressure?** One producer awaits the API before advancing. Slow responses slow delivery and preserve stream order.
58. **Why can a synchronous API handler coexist with async replay?** Client and server have independent execution models. The handler performs blocking SQLite and ML work while the async client can yield during I/O.
59. **The client times out after commit. What happens?** Retry the unchanged payload and ID. The service returns the stored decision and current status without counting another event.
60. **What if the same ID carries a different amount?** Return 409. Silently overwriting would erase the relationship between original input, score and audit evidence.
61. **Why use BEGIN IMMEDIATE?** Two workers could otherwise read the same open state before either update. Serializing writers protects the check-and-write sequence at the cost of contention.
62. **How do two reviewers race?** The first transaction closes the alert. The next observes the closed status and receives 409. Tests assert one successful verdict.
63. **What exactly is retried?** Transport failures, 429 and server errors. Four total attempts use three exponentially increasing waits. Invalid payloads and conflicts fail immediately.
64. **Does review submission have the same replay semantics?** No. A duplicate decision receives 409. After a lost response inspect audit history. The decision still cannot be applied twice.
65. **How is latency measured?** Twenty warmups then 500 sequential single-row calls timed with perf_counter_ns. The measured scope includes SHAP but excludes HTTP, feature creation and database work.
66. **Why avoid converting median latency into service capacity?** Queueing, tail behavior, contention, hardware and concurrency affect sustainable rate. A controlled load test is absent.
67. **What is PSI measuring?** Binned distribution divergence using fixed validation edges. It cannot establish that the fraud relationship changed.
68. **What is the strongest deployment limitation?** This is an unauthenticated local sandbox loading trusted serialized artifacts. No access control, signed provenance, production load evidence or compliance certification is established.

### Coding rounds

69. **Write stable top K without sklearn.** Use the code below with arrays and test a tie at K.

```python
import numpy as np

def queue_metrics(y, scores, k):
    y = np.asarray(y)
    if not 1 <= k <= len(y) or len(scores) != len(y):
        raise ValueError("invalid dimensions")
    order = np.argsort(-np.asarray(scores, float), kind="stable")
    hits = y[order[:k]].sum()
    return hits/k, hits/y.sum() if y.sum() else np.nan

assert queue_metrics([1, 0, 1], [.9, .9, .1], 1) == (1, .5)
```

70. **Write a streaming minute counter.** Keep a deque per ordered stream. Each timestamp enters and leaves once, giving amortized constant time per event.

```python
from collections import deque

def velocities(times):
    q = deque()
    for t in times:
        if q and t < q[-1]:
            raise ValueError("late")
        while q and q[0] <= t-60:
            q.popleft()
        yield len(q)
        q.append(t)

assert list(velocities([0, 50, 60, 60])) == [0, 1, 1, 2]
```

71. **Find the lowest-cost threshold without splitting ties.** Sort once, accumulate positives, evaluate the last position of each tie group and include an empty candidate. Derive the implementation in `shield/policy.py::frontier`. Test scores [.9,.9,.1] and verify attainable counts 0, 2, 3.
72. **Write a SQL query for outstanding reviews per stream.** Group only open payments and order by workload. This measures backlog, not accuracy.

```sql
SELECT stream, COUNT(*) AS pending, MAX(risk) AS highest_risk
FROM payments
WHERE status = 'open'
GROUP BY stream
ORDER BY pending DESC, stream
```

73. **How do you prove inference parity in Python?** Load the serialized imputer, transform an ordered row, compare predict_proba with `score` and then reconstruct sigmoid of bias plus impacts. Test first-event NaNs and a high-risk example. See `tests/test_report.py` and `tests/test_system.py`.
74. **How would you test a lost-response scenario?** Use a mock transport that records the request and raises a timeout on the first response. Reissue through `send` with the same ID. Assert identical bodies and exactly one scored row against the local service.
75. **How do you test atomicity without crashing the process?** Replace the audit writer with a function that raises after payment insertion. Verify rollback leaves no payment. Restore it and retry. See `tests/test_audit.py::test_atomicity_and_concurrent_review`.

## CV readiness checks

Only use a skill claim once you can perform its check without relying on an AI-generated explanation.

| Claim | Personal demonstration |
|---|---|
| Fraud analytics | Reconstruct both classifier matrices, explain the 57 shared top hits and calculate the 55-unit cost difference. |
| Data engineering | Recreate the temporal split, tied-second velocity and no-future rolling mean. Explain the repeated-row caveat. |
| Machine learning | Fit a weighted pipeline, derive its gradient and compare against an unsupervised ranking. |
| Model evaluation | Implement stable top K, grouped thresholds and empirical cost. Explain the difference between AP and PR area. |
| Explainability | Recover a score from all contributions and state what anonymous components cannot tell you. |
| Python async | Write a bounded retry coroutine and demonstrate why a late event is rejected. |
| REST and SQL | Create an isolated DB, reproduce a duplicate, race two reviews and inspect the audit history. |
| Monitoring | Compute a two-bin PSI by hand, then show changing labels with identical scores. |
| Deployment | Recreate the environment and start both services. Claim Docker execution only after running and diagnosing the containers yourself. |

Record your own experiment, prediction, observed result and correction for each section. If you only read the result, describe it as a study exercise.
