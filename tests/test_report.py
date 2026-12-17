import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from shield.train import matrix, evaluate
from shield.model import score


def test_accounting():
    report = json.loads(Path("artifacts/report.json").read_text())
    test = report["splits"][-1]
    assert sum(s["rows"] for s in report["splits"]) == 284807
    assert sum(s["fraud"] for s in report["splits"]) == 492
    for first, second in zip(report["splits"], report["splits"][1:]):
        assert first["end"] < second["start"]
    review, friction, miss = report["costs"]
    for m in [*report["models"].values(), *report["tradeoffs"]]:
        assert m["alerts"] == m["tp"] + m["fp"]
        assert m["tp"] + m["fn"] == test["fraud"]
        assert m["cost"] == pytest.approx(review*m["alerts"]+friction*m["fp"]+miss*m["fn"])


@pytest.mark.skipif(not Path("data/creditcard.csv").exists(), reason="Requires public CSV")
def test_saved_model_holdout():
    report = json.loads(Path("artifacts/report.json").read_text())
    bundle = joblib.load("artifacts/models.joblib")
    df = pd.read_csv("data/creditcard.csv").sort_values("Time", kind="stable")
    start = report["splits"][-1]["start"]
    # Keep enough preceding history to reconstruct every holdout feature.
    index = int(np.searchsorted(df.Time, start))
    first = min(index-100, int(np.searchsorted(df.Time, start-60)))
    raw = matrix(df.iloc[first:])[index-first:]
    batch = bundle["xgb"].predict_proba(bundle["imputer"].transform(raw))[:, 1]
    for i in np.argsort(-batch)[:5]:
        assert score(bundle, raw[i])["risk"] == pytest.approx(batch[i])
    measured = evaluate(df.Class.to_numpy()[index:], batch.astype(float),
                        bundle["threshold"], report["costs"], report["budget"])
    assert measured == pytest.approx(report["models"]["xgb"])
