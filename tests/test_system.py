import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from shield.model import V, features, drift, profile
from shield.train import matrix, choose, decisions, evaluate
from shield.replay import generate, send


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_DB", str(tmp_path/"test.db"))
    from shield import api
    api.initialize()
    monkeypatch.setattr(api, "threshold", 0.)
    with TestClient(api.app) as client:
        yield client


@pytest.fixture
def event():
    return next(generate("demo", 1, 12, .1))


def test_features_causal_and_aligned():
    times = [0]*115+[1, 60, 61]
    df = pd.DataFrame({**dict.fromkeys(V, 0.), "Time": times, "Amount": range(len(times))})
    rows = matrix(df)
    assert rows[-2, 30] == 1
    assert rows[110, 30] == 110
    for i in range(len(df)):
        np.testing.assert_allclose(rows[i], features(times[i], i, [0]*28,
                                   list(zip(times[:i], range(i)))), equal_nan=True)
    df.loc[len(times)-1, "Amount"] = np.nan
    np.testing.assert_allclose(matrix(df)[:-1], rows[:-1], equal_nan=True)


def test_policy():
    y = np.array([0, 1, 0, 1])
    s = np.array([.8, .9, .8, .1])
    for costs in ([1, 5, 4], [0, 1, 100], [10, 5, 1]):
        threshold = choose(y, s, costs)
        result = evaluate(y, s, threshold, costs, 1)
        assert result["recall_at_budget"] == .5
        assert result["cost"] == min(decisions(y, s, t, costs)["cost"] for t in [0, *s, 1])


def test_psi():
    ref = profile(np.arange(100))
    assert drift(ref, np.arange(100)) == 0
    assert drift(ref, np.arange(100)+50) > 0


@pytest.mark.benchmark
def test_idempotency_and_explanation(service, event):
    event["vector"][0] = None
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: service.post("/predict", json=event).json(), range(4)))
    assert all(r == results[0] for r in results)
    r = results[0]
    assert len(service.get("/transactions").json()) == 1
    assert len(service.get("/audit/"+event["id"]).json()) == 1
    margin = r["base_margin"] + sum(p["impact"] for p in r["reasons"])
    assert r["risk"] == pytest.approx(1/(1+np.exp(-margin)), abs=1e-5)
    assert service.post("/predict", json=dict(event, amount=999999)).status_code == 409


@pytest.mark.benchmark
def test_review(service, event):
    service.post("/predict", json=event)
    assert service.get("/alerts?q=demo&status=open").json()[0]["id"] == event["id"]
    body = dict(verdict="fraud", reviewer="alex", note="simulated")
    url = "/alerts/"+event["id"]+"/review"
    assert service.post(url, json=body).json() == body
    assert service.post(url, json=body).status_code == 409
    assert not service.get("/alerts?status=open").json()
    assert service.get("/audit/"+event["id"]).json()[1]["detail"] == {
        **body, "version": service.get("/metrics").json()["version"]}
    assert service.get("/monitor").json()["confirmed"] == 1


@pytest.mark.benchmark
def test_order_and_schema(service, event):
    for patch in [dict(vector=[]), dict(amount=-1), dict(source="live"), dict(Class=1)]:
        assert service.post("/predict", json=dict(event, **patch)).status_code == 422
    service.post("/predict", json=dict(event, time=90))
    late = dict(event, id="late", time=0)
    assert service.post("/predict", json=late).status_code == 409
    assert service.post("/predict", json=dict(late, stream="new")).json()["prior_60s"] == 0


def test_retry():
    # Retry safety depends on payload identity, not a fitted generator.
    event = dict(source="synthetic", id="retry-1", stream="retry", time=1,
                 amount=12.5, vector=[0.0] * 28)
    calls = []

    def handle(request):
        calls.append(json.loads(request.content))
        return httpx.Response(503 if len(calls)==1 else 200, json={"ok": True})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle),
                                      base_url="http://test") as client:
            assert (await send(client, event))["ok"]

    asyncio.run(run())
    assert calls == [event, event]
