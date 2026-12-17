import hashlib
import json
import logging
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import joblib
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from typing import Annotated, Literal

from .model import features, score, drift

log = logging.getLogger("uvicorn.error")
app = FastAPI(title="FraudShield | Synthetic payments")
root = Path("artifacts")
report = json.loads((root / "report.json").read_text())
model_path = root / "models.joblib"
if hashlib.sha256(model_path.read_bytes()).hexdigest()[:16] != report["version"]:
    raise RuntimeError("Report/model mismatch")
bundle = joblib.load(model_path)
threshold = float(os.getenv("RISK_THRESHOLD", bundle["threshold"]))
if not 0 <= threshold <= 1:
    raise ValueError("Invalid risk threshold")
Key = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")]
Number = Annotated[FiniteFloat, Field(ge=-1e6, le=1e6)]


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, exc: RequestValidationError):
    # Never echo full payloads or non-JSON floats in validation errors.
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": e["loc"], "type": e["type"]} for e in exc.errors()]})


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    source: Literal["synthetic"]
    id: Key
    stream: Key
    time: int = Field(ge=0, le=10**10)
    amount: FiniteFloat = Field(ge=0, le=1e9)
    vector: list[Number | None] = Field(min_length=28, max_length=28)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    verdict: Literal["fraud", "legitimate"]
    reviewer: Key
    note: str = Field(default="", max_length=500)


@contextmanager
def database(write=False):
    db = sqlite3.connect(os.getenv("FRAUD_DB", "fraud.db"), timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
    finally:
        db.close()


def initialize():
    with database(True) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS payments(
          seq INTEGER PRIMARY KEY, id TEXT UNIQUE, stream TEXT, time INTEGER,
          amount REAL, payload TEXT, risk REAL, velocity INTEGER, result TEXT,
          status TEXT, version TEXT);
        CREATE INDEX IF NOT EXISTS timeline ON payments(stream,time,seq);
        CREATE INDEX IF NOT EXISTS queue ON payments(status,risk);
        CREATE TABLE IF NOT EXISTS audit(
          seq INTEGER PRIMARY KEY, id TEXT, action TEXT, detail TEXT,
          created TEXT DEFAULT CURRENT_TIMESTAMP);
        """)


initialize()


def audit(db, key, action, detail):
    db.execute("INSERT INTO audit(id,action,detail) VALUES(?,?,?)",
               (key, action, json.dumps(detail)))
    log.info(json.dumps(dict(event=action, id=key, version=detail["version"])))


def payment(row):
    return {**json.loads(row["result"]), "status": row["status"]}


@app.get("/metrics")
def metrics():
    return {**report, "active_threshold": threshold}


@app.post("/predict")
def predict(event: Event):
    payload = event.model_dump_json()
    with database(True) as db:
        prev = db.execute("SELECT * FROM payments WHERE id=?", (event.id,)).fetchone()
        if prev:
            if prev["payload"] != payload:
                raise HTTPException(409, "ID already used for different data")
            return payment(prev)
        latest = db.execute("""SELECT version FROM payments WHERE stream=?
            ORDER BY time DESC,seq DESC LIMIT 1""", (event.stream,)).fetchone()
        if latest and latest[0] != report["version"]:
            raise HTTPException(409, "Start a new stream after changing model versions")
        rows = db.execute("""SELECT time,amount FROM payments WHERE stream=?
            ORDER BY time DESC,seq DESC LIMIT 100""", (event.stream,)).fetchall()
        if rows and rows[0]["time"] > event.time:
            raise HTTPException(409, "Late event. Use a new stream for a fresh replay.")
        velocity = None
        if len(rows) == 100 and rows[-1]["time"] > event.time-60:
            velocity = db.execute("""SELECT count(*) FROM payments WHERE stream=? AND time>?""",
                                  (event.stream, event.time-60)).fetchone()[0]
        start = perf_counter()
        row = features(event.time, event.amount, event.vector, rows[::-1])
        if velocity is not None:
            row[30] = velocity
        result = score(bundle, row)
        result.update(event.model_dump(exclude={"vector"}), threshold=threshold,
                      version=report["version"], prior_60s=row[30],
                      latency_ms=(perf_counter()-start)*1000)
        status = "open" if result["risk"] >= threshold else "clear"
        db.execute("""INSERT INTO payments(id,stream,time,amount,payload,risk,velocity,
                   result,status,version) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                   (event.id, event.stream, event.time, event.amount, payload, result["risk"],
                    row[30], json.dumps(result), status, report["version"]))
        audit(db, event.id, "scored", dict(status=status, risk=result["risk"],
                                           threshold=threshold, version=report["version"]))
        return dict(result, status=status)


@app.get("/transactions")
@app.get("/alerts")
def search(request: Request, q: str = "", stream: str = "",
           status: Literal["open", "fraud", "legitimate", "clear"] | None = None,
           min_risk: float = Query(0, ge=0, le=1), limit: int = Query(100, ge=1, le=500),
           offset: int = Query(0, ge=0)):
    alerts = request.url.path.endswith("/alerts")
    order = "risk DESC,seq DESC" if alerts else "seq DESC"
    with database() as db:
        rows = db.execute(f"""SELECT result,status FROM payments WHERE instr(id,?)>0
          AND (?='' OR stream=?) AND (? IS NULL OR status=?) AND risk>=?
          AND (?=0 OR status!='clear') ORDER BY {order} LIMIT ? OFFSET ?""",
          (q, stream, stream, status, status, min_risk, alerts, limit, offset))
        return [payment(r) for r in rows]


@app.post("/alerts/{key}/review")
def review(key: str, body: Review):
    with database(True) as db:
        row = db.execute("SELECT status,version FROM payments WHERE id=?", (key,)).fetchone()
        if not row or row[0] == "clear":
            raise HTTPException(404, "Unknown alert")
        if row[0] != "open":
            raise HTTPException(409, "Already reviewed")
        db.execute("UPDATE payments SET status=? WHERE id=?", (body.verdict, key))
        audit(db, key, "reviewed", {**body.model_dump(), "version": row["version"]})
        return body


@app.get("/audit/{key}")
def trail(key: str):
    with database() as db:
        return [dict(action=r["action"], created=r["created"], detail=json.loads(r["detail"]))
                for r in db.execute("SELECT * FROM audit WHERE id=? ORDER BY seq", (key,))]


@app.get("/monitor")
def monitor(stream: str = ""):
    import math
    with database() as db:
        rows = db.execute("""SELECT risk,amount,velocity,status FROM payments WHERE version=?
              AND (?='' OR stream=?) ORDER BY seq DESC LIMIT 1000""",
              (report["version"], stream, stream)).fetchall()
    values = dict(risk=[r[0] for r in rows], log_amount=[math.log1p(r[1]) for r in rows],
                  prior_60s=[r[2] for r in rows])
    reviewed = [r for r in rows if r[3] in ("fraud", "legitimate")]
    return dict(n=len(rows), alerts=sum(r[3] != "clear" for r in rows),
                reviewed=len(reviewed), confirmed=sum(r[3]=="fraud" for r in reviewed),
                psi={k: drift(bundle["reference"][k], v) for k, v in values.items()} if rows else {})
