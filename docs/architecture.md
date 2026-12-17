# Architecture

```mermaid
flowchart LR
  D[ULB CSV] --> T[Offline trainer]
  T --> M[Versioned model bundle]
  T --> R[Evaluation JSON]
  D --> C[Independent historical audit]
  M --> C
  R --> C
  C --> V[Validation scores only]
  V --> L[Capacity and cost scenarios]
  M --> G[Synthetic generator]
  M --> P[FastAPI scorer]
  R --> P
  G -->|async HTTP| P
  P <-->|SQL| S[(SQLite)]
  U[Streamlit] <-->|REST| P
  U -->|demo batch| G
```

## Data flow

```mermaid
sequenceDiagram
  participant G as Synthetic client
  participant A as API
  participant D as SQLite
  participant X as XGBoost
  G->>A: POST /predict with stable ID
  A->>D: Acquire writer lock and check ID
  alt Existing ID
    D-->>A: Stored input and decision
    A-->>G: Original decision with current status or 409
  else New ID
    A->>D: Read preceding stream history
  alt Late or wrong model version
    A-->>G: Reject with 409
  else Ordered event
    A->>X: Causal features and train medians
    X-->>A: Risk and TreeSHAP contributions
    A->>D: Insert decision and audit entry together
    A-->>G: Commit then respond
  end
  end
  participant U as Reviewer
  U->>A: Search open alerts by risk
  U->>A: Submit simulated verdict
  A->>D: Close alert and append audit entry atomically
```

### Operational semantics

- Single local writer. BEGIN IMMEDIATE serializes history reads, model inference and inserts. A crash before commit rolls back the pair. A lost response after commit is safe to retry. The replay client retries transport errors, HTTP 429 and 5xx up to three times with exponential backoff. Rerun the same stream, seed, model, stress and count to resume. Use a new stream ID after retraining.
- Time is nondecreasing per stream. Earlier arrivals at a tied second count as history. Out-of-order data returns 409. The replay delay controls wall-clock pacing independently of event time.
- A transaction is itself the alert record when status is open, fraud or legitimate. Only open alerts accept a decision. Reviewer names are self-reported. The application appends to audit history, but the database has no tamper protection.
- Model version is a digest of the fitted bundle. Keep report and bundle together. Restart both services after replacing them. Load only trusted local joblib files. Each record retains its own threshold and version.
- Monitor the latest 1,000 active-version decisions against validation quantiles. PSI sums (observed share − reference share) × log(observed share / reference share), flooring each share at 0.00001. Duplicate edges collapse. Score drift is a proxy for model output change. Actual performance drift requires mature outcome labels, including unflagged events.
- For higher throughput, partition ordered consumers by stream, store unique IDs and decisions in a transactional database and publish committed alerts via an outbox. Measure contention before replacing SQLite. Before handling actual customer data, add authentication, authorization, retention controls, encryption and independently verified audit storage.
