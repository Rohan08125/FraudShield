# Interview preparation

### What exactly does the model observe?

ULB supplies 28 anonymous components, elapsed seconds, amount and a binary outcome. Explain a high V14 contribution as a model association. Its business meaning is unknown. A 24-hour sine/cosine pair captures relative phase because the wall-clock origin is unavailable. Velocity belongs to the entire observed stream. Per-account velocity would need a stable account token and point-in-time event history.

### Where could leakage enter?

A random split can mix future distribution shifts into training. A centered rolling mean includes the future. Global median imputation leaks holdout statistics. Oversampling before splitting can put near-duplicates on both sides. Here the model learns on the first window and thresholds use the next. Test features may use prior unlabeled validation events because those would already have arrived. The original PCA transformation is upstream and cannot be independently audited.

### How should a team choose an operating point?

Rank by risk when reviewer capacity is fixed. Compare recall among the first K alerts under identical budgets. For a fixed cutoff, estimate costs on validation at each distinct score including the option to review nothing. Ties can make an exact K impossible with a cutoff. In a live queue, top K over an entire future day is an offline benchmark. Consider hourly quotas and queue age.

### Why can ROC-AUC look strong despite an overloaded team?

The false positive rate divides by all negatives. With many legitimate payments even a small rate can swamp true positives. Inspect precision, absolute workload, PR-AUC and missed cases together. Distinguish trapezoidal PR area from step-weighted average precision. Report the fraud count behind recall and test across additional time periods before making general claims.

### Why include Isolation Forest?

Unusual examples can be legitimate. A fraud pattern can also be common enough to avoid isolation. The detector fits without outcomes, while selecting its cutoff still consumes validation labels. Its negative score_samples values after sign reversal rank unusual events higher. Never interpret this scale as a calibrated probability.

### Can risk be multiplied by the transaction amount?

Class weighting changes the probability interpretation. A business loss estimate would require calibration on a separate representative window, recoveries, dispute costs and intervention effectiveness. The demonstration assumes flat costs and cannot establish prevented losses.

### What would you monitor after launch?

Track latency percentiles, queue backlog, review rate and feature and score drift by cohort. Join delayed disputes using outcome maturity windows. Compare recall and calibration on mature cohorts. Sample cleared payments for unbiased review because feedback from flagged cases alone suffers from selection bias.

### How would you demonstrate reliability?

Run the same seeded replay twice and inspect one transaction's audit history. Change its payload under the same ID to demonstrate a conflict. Review an alert and try a second decision. Explain the throughput cost of serializing writes, how backpressure works in the replay client, and why a local demo makes no service-level guarantee.
