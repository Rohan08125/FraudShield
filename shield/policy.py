"""Offline validation policies. No live state or holdout inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def frontier(y, scores, costs=(1, 4, 100), amounts=None, loss_rate=0.0):
    """One row per attainable threshold, including a no-review policy."""
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if (y.ndim != 1 or not len(y) or y.shape != scores.shape or
            not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all()):
        raise ValueError("Expected paired binary outcomes and finite scores")
    review, friction, miss = costs
    if not all(np.isfinite(c) and c >= 0 for c in costs) or not 0 <= loss_rate <= 1:
        raise ValueError("Invalid cost assumption")
    if amounts is None and loss_rate:
        raise ValueError("Amount exposure required")
    a = np.zeros_like(scores) if amounts is None else np.asarray(amounts, float)
    if a.shape != y.shape or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Invalid amounts")
    idx = np.argsort(-scores, kind="stable")
    s, z = scores[idx], y[idx].astype(int)
    k = np.r_[0, np.flatnonzero(np.diff(s))+1, len(s)]
    tp = np.r_[0, z.cumsum()][k]
    fp, fn = k-tp, z.sum()-tp
    exposure = np.r_[0., (z*a[idx]).cumsum()]
    missed = np.maximum(0, exposure[-1]-exposure[k])
    return pd.DataFrame(dict(threshold=np.r_[np.nextafter(s[0], np.inf), s[k[1:]-1]],
        alerts=k, tp=tp, fp=fp, fn=fn, tn=len(y)-k-fn,
        precision=tp/np.maximum(1,k), recall=tp/max(1,z.sum()),
        cost=k*review+fp*friction+fn*miss+loss_rate*missed))


def select(table, capacity=None, precision=0., recall=0.):
    if not 0 <= precision <= 1 or not 0 <= recall <= 1:
        raise ValueError("Minimum rates must be in [0,1]")
    valid = table[(table.precision >= precision) & (table.recall >= recall)]
    if capacity is not None:
        if capacity < 0:
            raise ValueError("Negative capacity")
        valid = valid[valid.alerts <= capacity]
    return None if valid.empty else valid.loc[valid.cost.idxmin()]


def topk(y, scores, k):
    if not 1 <= k <= len(y):
        raise ValueError("Invalid review budget")
    indices = np.argsort(-np.asarray(scores, float), kind="stable")[:k]
    tp = int(np.asarray(y)[indices].sum())
    return dict(alerts=k, tp=tp, fp=k-tp, precision=tp/k, recall=tp/max(1,int(np.sum(y))))


def validation():
    meta = json.loads(Path("artifacts/report.json").read_text())
    with np.load("data/validation.npz", allow_pickle=False) as cache:
        if str(cache["version"]) != meta["version"]:
            raise ValueError("Run python -m shield.audit after training")
        return pd.DataFrame({k: cache[k] for k in cache.files if k != "version"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--costs", nargs=3, type=float, default=[1,4,100])
    parser.add_argument("--loss-rate", type=float, default=0.)
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--precision", type=float, default=0.)
    parser.add_argument("--recall", type=float, default=0.)
    args = parser.parse_args()
    v = validation()
    print("Validation only | Illustrative units", vars(args))
    for name in ("logistic", "isolation", "xgb"):
        table = frontier(v.y, v[name], args.costs, v.amount, args.loss_rate)
        row = select(table, args.capacity, args.precision, args.recall)
        print(name, "infeasible" if row is None else row.to_dict())


if __name__ == "__main__":
    main()
