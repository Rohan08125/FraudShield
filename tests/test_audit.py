import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from shield.policy import frontier, select, topk
from shield.replay import generate, send


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_DB", str(tmp_path/"state.db"))
    from shield import api
    api.initialize()
    monkeypatch.setattr(api, "threshold", 0.)
    with TestClient(api.app) as client:
        yield api, client, next(generate("audit", 1, 123, .1))


@pytest.mark.benchmark
def test_strict_and_nonfinite(local):
    _, client, e = local
    for bad in [dict(time=True), dict(amount="1"), dict(vector=[False]*28),
                dict(amount=float("nan")), dict(amount=float("inf"))]:
        r = client.post("/predict", content=json.dumps(dict(e, **bad)),
                        headers={"Content-Type": "application/json"})
        assert r.status_code == 422
    assert client.get("/transactions").json() == []


@pytest.mark.benchmark
def test_atomicity_and_concurrent_review(local, monkeypatch):
    api, c, e = local
    def fail(*args):
        raise RuntimeError("simulated database failure")
    with monkeypatch.context() as patch:
        patch.setattr(api, "audit", fail)
        with pytest.raises(RuntimeError):
            c.post("/predict", json=e)
    assert not c.get("/transactions").json()
    c.post("/predict", json=e)
    url = "/alerts/"+e["id"]+"/review"
    with ThreadPoolExecutor(2) as pool:
        statuses = list(pool.map(lambda v: c.post(url, json={"reviewer":"A","verdict":v}).status_code,
                                 ["fraud","legitimate"]))
    assert sorted(statuses) == [200,409]
    api.initialize()
    assert len(c.get("/audit/"+e["id"]).json()) == 2
    assert c.post("/predict", json=e).json()["status"] != "open"


@pytest.mark.benchmark
def test_burst_and_version(local):
    api, c, e = local
    with api.database(True) as db:
        db.executemany("INSERT INTO payments(id,stream,time,amount,version) VALUES(?,?,?,?,?)",
                       [(str(i), e["stream"], 0, i, api.report["version"]) for i in range(130)])
    assert c.post("/predict", json=dict(e,time=59)).json()["prior_60s"] == 130
    with api.database(True) as db:
        db.execute("UPDATE payments SET version='other'")
    assert c.post("/predict", json=dict(e,id="next",time=60)).status_code == 409


def test_policy_constraints():
    table = frontier([1,0,1], [.9,.9,.1], [1,4,20], [100,5,10], .7)
    assert table.alerts.tolist() == [0,2,3]
    assert table.cost.tolist() == pytest.approx([117,33,7])
    assert select(table, capacity=1).alerts == 0
    assert select(table, precision=.9) is None
    assert select(table, recall=.8).alerts == 3
    assert topk([1,0,1], [.9,.9,.1], 1)["tp"] == 1
    with pytest.raises(ValueError):
        frontier([1], [1], loss_rate=.1)


@pytest.mark.parametrize("status,attempts", [(409,1),(422,1),(429,4),(503,4)])
def test_retry_limits(status, attempts):
    calls = []
    def handle(req):
        calls.append(req)
        return httpx.Response(status)
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle),
                                     base_url="http://test") as c:
            with pytest.raises(httpx.HTTPStatusError):
                await send(c,{})
    asyncio.run(run())
    assert len(calls) == attempts


def test_validation_dashboard():
    r = json.loads(Path("artifacts/report.json").read_text())
    for m in r["validation_tradeoffs"]:
        assert m["tp"]+m["fn"] == r["splits"][1]["fraud"]
    assert len(r["validation_tradeoffs"]) == len(r["tradeoffs"])
    with pytest.raises(ValueError):
        next(generate("x"*80,1,1,.1))
