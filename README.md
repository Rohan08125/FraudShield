# FraudShield — Real-Time Payment Fraud Detection and Transaction Risk Intelligence

[![Dataset-free CI on main](https://github.com/Rohan08125/FraudShield/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/Rohan08125/FraudShield/actions/workflows/ci.yml)

**Which payments should a fraud team investigate when it can review only a fraction of incoming traffic?** FraudShield compares models on historical card payments, then demonstrates how a score becomes an explainable alert in a local review queue.

The benchmark uses public, anonymized ULB data. A separate synthetic stream drives FastAPI, SQLite and Streamlit. No payment account, hosted service or API key is required.

[Technical audit](docs/PROJECT_AUDIT.md) · [Measured evaluation](artifacts/report.md) · [Architecture and transaction flow](docs/architecture.md) · [Policy comparisons](docs/POLICIES.md)

**Study path** — [Learning guide](docs/LEARNING_GUIDE.md) · [Nine hands-on notebooks](notebooks/) · [75 interview questions and CV readiness checks](docs/INTERVIEW_MASTER_GUIDE.md)

## What the benchmark found

The final 56,962 transactions contained 75 frauds. The bundled run used validation-selected cutoffs and a separate 100-review ranking benchmark.

| Model | Fraud caught | False alerts | Precision | Recall | F1 | PR-AUC | ROC-AUC | Recall in top 100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 53 | 18 | 74.65% | 70.67% | 0.7260 | 0.7447 | 0.9804 | 80.0% |
| XGBoost | 53 | 7 | 88.33% | 70.67% | 0.7852 | 0.7782 | 0.9815 | 76.0% |
| Isolation Forest | 0 | 1 | 0% | 0% | 0 | 0.0578 | 0.9488 | 6.7% |

At the chosen cutoffs, XGBoost required 11 fewer reviews at the same observed recall as logistic regression. In a queue of exactly 100 cases, logistic regression retrieved three additional frauds. Isolation Forest's validation cost minimum was an empty queue. Only one legitimate holdout payment exceeded its cutoff. With 75 holdout positives, these differences merit further temporal testing.

**Why the ranking changes.** PR-AUC integrates across thresholds. At rank 100 logistic regression retrieved every one of the 57 frauds in XGBoost’s top 100 plus three others. Isolation Forest ranked five frauds in its top 100. Unusual legitimate payments also receive high anomaly scores, so a high ROC-AUC can coexist with a low-yield queue. Standardizing inputs barely changed the forest's ranking.

**Local inference.** The [original run](artifacts/report.md) timed 500 warm single-row calls including TreeSHAP at 46.167 ms median and 142.619 ms p95. A [repeat run](artifacts/reproduction.json) measured 6.533 ms and 13.608 ms. Both exclude feature construction, networking and database work. The variation limits any inference about service latency or capacity.

![Validation recall and precision across review budgets](docs/policies.svg)

The chart uses **validation** data. With at most 40 reviews XGBoost caught 39 of 57 frauds. At a minimum recall of 80%, logistic regression reached 46 of 57 with 161 alerts compared with 214 for XGBoost. The [scenario tables](docs/POLICIES.md) compare costs, capacities and minimum rates.

## Dashboard

The screenshots show a local replay of 120 **synthetic** payments, eight of which triggered alerts. This demonstration has no verified fraud outcomes. The evaluation screen uses the separate historical benchmark.

![Synthetic alert queue and signed TreeSHAP contributions](docs/screenshots/review.png)

| Synthetic payments and drift | Historical model evaluation |
|---|---|
| ![Incoming simulation](docs/screenshots/live.png) | ![Holdout metrics and validation thresholds](docs/screenshots/metrics.png) |

## System architecture

```mermaid
flowchart LR
  U[ULB historical CSV] --> T[Chronological training]
  T --> B[Local model bundle]
  T --> R[Evaluation report]
  B --> G[Synthetic event generator]
  B --> A[FastAPI scorer]
  R --> A
  G -->|Async replay| A
  A <-->|Atomic writes and queries| D[(SQLite)]
  S[Streamlit dashboard] <-->|REST| A
```

### Transaction flow

```mermaid
sequenceDiagram
    participant C as Replay client
    participant A as FastAPI
    participant D as SQLite
    participant U as Reviewer
    C->>A: Synthetic event with stable ID
    A->>D: Lock and check ID
    alt Existing ID
        A-->>C: Stored decision or conflict
    else New ordered event
        D-->>A: Prior stream history
        A->>A: Features, XGBoost score and TreeSHAP
        A->>D: Commit payment and audit entry
        A-->>C: Decision and explanation
    end
    U->>A: Submit simulated verdict for an open alert
    A->>D: Close case and append review atomically
```

## Continuous integration

The badge tracks [dataset-free CI](.github/workflows/ci.yml) on pushes to `main`. Pushes and pull requests run **11 of 19 tests** on Python 3.12. They cover causal features, scoring policies, retry handling, drift calculations and accounting checks on the published aggregate report. After installing dependencies, run this subset without a CSV or trained model with `python -m pytest -v --strict-markers -m "not benchmark"`.

The [full benchmark workflow](.github/workflows/benchmark.yml) is manual. Review the [dataset terms](#license-and-attribution), then open [Actions → Full benchmark and integration](https://github.com/Rohan08125/FraudShield/actions/workflows/benchmark.yml) and choose **Run workflow** only if the intended use is permitted. Confirm permission to download the public CSV. The workflow verifies SHA-256, trains all three models and runs **all 19 tests**, including eight checks requiring trained models or historical data. Both workflows fail on skipped tests. Neither uploads data, models or test artifacts. Training changes only the temporary runner workspace.

## Run locally

Use Python 3.12 and run commands from the repository root. This source release includes aggregate reports. **Train once before starting either service, running the full suite or building Docker images.** The dataset, trained binary and local databases are excluded. Review the dataset terms below before downloading.

```powershell
git clone https://github.com/Rohan08125/FraudShield.git
cd FraudShield
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.lock
.\.venv\Scripts\python.exe -m shield.download
.\.venv\Scripts\python.exe -m shield.train --budget 100 --costs 1 4 100
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn shield.api:app --host 127.0.0.1 --port 8000
```

In another terminal start the dashboard.

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py --server.address 127.0.0.1
```

On macOS or Linux use `.venv/bin/python` and install `requirements.txt` instead of the Windows lock. After training, Docker Compose v2 users can run `docker compose up --build` in place of the two service commands. Compose persists the database in the `state` volume. Container execution has not been verified.

1. Open [Streamlit](http://127.0.0.1:8501) and generate 100 synthetic payments. For paced arrival, use the CLI below while watching Live payments.
2. Open Alert review. Inspect signed contributions, select a verdict and record a simulated decision. Filter by closed status to see the audit entry.
3. Open Model evaluation to compare frozen holdout results and explore validation thresholds. The slider only changes the displayed retrospective policy.
4. Explore the [interactive OpenAPI documentation](http://127.0.0.1:8000/docs).

```powershell
.\.venv\Scripts\python.exe -m shield.replay --stream demo1 --count 300 --delay 0.15 --seed 42 --stress 0.08
.\.venv\Scripts\python.exe -m pytest -q
```

Repeat the command unchanged to test idempotency. Pick a fresh stream ID for new traffic. The generator fits separate multivariate Gaussian summaries of V1–V28 and log amount to each training class. It samples new vectors and clips log amount to [0, 10]. Exponential arrival gaps average 0.6 simulated seconds. Stress controls the fraction drawn from the fraud-class distribution. It is deliberately exaggerated for triage demonstrations. Generated samples have no verified outcomes and do not measure detection performance.

## Reproduce the experiment

The [ULB / Worldline credit card dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains European card transactions across roughly two days in September 2013. The download uses the [TensorFlow tutorial mirror](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data). Review the dataset terms before reuse. Raw data stays outside Git and Docker.

```powershell
.\.venv\Scripts\python.exe -m shield.download
.\.venv\Scripts\python.exe -m shield.train --budget 100 --costs 1 4 100
```

Stop both services before retraining. Training verifies the CSV hash and replaces the bundle and JSON report. Restart both services afterward. Fits use fixed seeds where applicable. Platform, CPU and library builds can affect results and timing.

- Sort by elapsed seconds, retaining source order within ties. Split at the first row of the timestamps around 60% and 80%. The training, validation and final test windows have disjoint timestamps.
- Use anonymous components, log amount, deviation from the log of one plus the preceding 100-event mean amount, count of prior events in the trailing 60 seconds, prior gap and cyclical elapsed-day phase. All history is stream-wide. There are no cardholder, merchant or device IDs. The first event has no prior gap or amount history.
- Fit median imputation on training only. Ignore missing historical amounts in the rolling mean. Accept null components online, reject missing event times and invalid amounts. Fit scaling only inside the logistic pipeline. No resampling occurs.
- Compare balanced logistic regression, XGBoost weighted by the square root of the training negative-to-positive ratio and unlabeled Isolation Forest. Negate Isolation Forest score_samples for descending risk. Use XGBoost for serving and exact native TreeSHAP via pred_contribs. The sigmoid of the base margin plus all signed impacts recovers the risk score. Scores are uncalibrated.
- Select each model's cutoff independently by minimizing validation cost across distinct scores, including no alerts. Apply it once to test. Each review costs 1 hypothetical unit, each false positive adds 4 and each miss costs 100. The formula is alerts × review cost + FP × additional friction + FN × miss cost. These illustrative costs assume no residual cost on detected fraud beyond review. They do not estimate realized savings.
- PR-AUC uses trapezoidal integration. Average precision is also reported. Recall at budget uses the first K ranked test events with stable ties, independent of the cutoff. The holdout sweep is descriptive only. Short time coverage limits generalization.

## Audit and notebook setup

Use the trained project and an activated virtual environment. The audit checks all three models and builds a local validation-only score cache for the policy lab. Run the audit and comparison again after retraining. The static write-ups describe the original bundle.

```powershell
python -m shield.audit
python -m shield.compare
python -m shield.policy --costs 1 4 100 --capacity 40 --precision 0.90
python -m shield.policy --costs 1 4 20 --loss-rate 0.70 --recall 0.80
python -m pip install -r requirements-study.txt
python notebooks/check.py
python -m pytest -q
```

Open the notebooks in a Jupyter-compatible editor with the same interpreter. The checker runs a fresh kernel per notebook and leaves the files unmodified. Keep Jupyter local. The full test suite needs the CSV for its historical parity test.

| Notebook | Learning task |
|---|---|
| [01 · Dataset](notebooks/01_dataset.ipynb) | Recreate tied-second history |
| [02 · Imbalance](notebooks/02_imbalance.ipynb) | Estimate workload and weights |
| [03 · Classifiers](notebooks/03_supervised.ipynb) | Rebuild a margin and refit a training subset |
| [04 · Isolation Forest](notebooks/04_isolation.ipynb) | Diagnose an empty alert queue |
| [05 · Ranking](notebooks/05_ranking.ipynb) | Compare PR area with top-K retrieval |
| [06 · Costs](notebooks/06_costs.ipynb) | Test capacity and exposure assumptions |
| [07 · TreeSHAP](notebooks/07_shap.ipynb) | Recover a validation prediction |
| [08 · Streaming](notebooks/08_streaming.ipynb) | Simulate a retry, review and conflict in temporary SQLite |
| [09 · Drift](notebooks/09_drift.ipynb) | Separate distribution shift from accuracy changes |

## API contract

| Route | Purpose |
| --- | --- |
| POST /predict | Persist and score one synthetic event. Same ID and payload returns its stored decision. |
| GET /transactions | Newest first. Supports stream, q (ID substring), status, min_risk, offset and limit. |
| GET /alerts | Same filters, excludes clear payments, highest risk first. |
| POST /alerts/{id}/review | Record reviewer, verdict (fraud or legitimate) and optional note. |
| GET /audit/{id} | UTC decision and feedback history. |
| GET /metrics | Holdout report and active threshold. |
| GET /monitor | Recent score, amount and velocity PSI plus review counts. Optional stream filter. |

Example from a Python shell with the API running

```python
import httpx
from shield.replay import generate
event = next(generate("example", 1, 42, 0.5))
response = httpx.post("http://127.0.0.1:8000/predict", json=event)
response.raise_for_status()
print(response.json()["reasons"][:3])
```

Set `RISK_THRESHOLD` between 0 and 1 before API startup for a live override. The historical report retains its original thresholds. `FRAUD_DB` selects the SQLite file and `API_URL` points the dashboard at the API. Use only locally trusted model bundles. This unauthenticated sandbox is for synthetic inputs only. Keep it on loopback.

## Repository map

- `shield/model.py` shares causal features, explanations and drift math.
- `shield/train.py` builds the fitted artifacts and measured report.
- `shield/api.py` contains FastAPI routes and SQLite transactions.
- `shield/replay.py` generates and asynchronously posts synthetic events.
- `dashboard.py` renders the analyst workflow.
- `tests/` exercises features, decision costs, API concurrency, retries and the dashboard against an ephemeral HTTP server.

## License and attribution

The [MIT License](LICENSE) applies to original FraudShield code and accompanying documentation. Historical aggregate results use the [Credit Card Fraud Detection database](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from the Machine Learning Group at Université Libre de Bruxelles and Worldline. The database is available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and its contents under the [Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). Preserve attribution and follow the applicable share-alike terms if distributing an adapted database. The MIT grant does not cover the dataset.

Dependencies are installed separately under their own licenses. Direct packages include Apache-2.0 (XGBoost, Streamlit), MIT (FastAPI, Pydantic, pytest) and BSD-family licenses (NumPy, pandas, scikit-learn, joblib, HTTPX, Uvicorn and the Jupyter tools). Consult the installed distributions for bundled third-party notices before redistributing a runtime.

## Authorship and scope

Development was AI-assisted. Codex generated substantial implementation, tests, analysis and teaching materials. The local runs and results are documented in the audit. The student’s independent contributions should be described only after personally reproducing and explaining them. No production deployment, regulatory certification, employer endorsement or realized savings are claimed.

**Suggested CV wording after personal verification** — Evaluated three fraud models on 284,807 historical ULB payments in an AI-assisted Python project. Compared validation-selected costs with fixed review budgets and tested idempotent synthetic replay through FastAPI and SQLite.
