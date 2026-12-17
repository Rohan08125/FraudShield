"""Reconstruct the frozen historical benchmark. Write only audit outputs."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics as m
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from .model import V, score, profile
from .policy import frontier, select, topk
from .train import matrix, SHA

ROOT = Path("artifacts")


def verify(y, scores, cutoff, costs, budget):
    """Independent sklearn counts, grouped empirical PR curve and rank-sum ROC."""
    predicted = scores >= cutoff
    tn, fp, fn, tp = map(int, m.confusion_matrix(y, predicted).ravel())
    precision, recall, f1, _ = m.precision_recall_fscore_support(
        y, predicted, average="binary", zero_division=0)
    ranked = pd.DataFrame(dict(s=scores, y=y)).sort_values("s", ascending=False, kind="stable")
    ends = ~ranked.s.duplicated(keep="last")
    hits = ranked.y.cumsum().to_numpy()[ends]
    r = np.r_[0, hits/y.sum()]
    p = np.r_[1, hits/(np.flatnonzero(ends)+1)]
    positives = int(y.sum())
    rank_sum = ranked.s.rank()[ranked.y == 1].sum()
    return dict(tn=tn, tp=tp, fp=fp, fn=fn, alerts=tp+fp, threshold=float(cutoff),
        precision=float(precision), recall=float(recall), f1=float(f1),
        pr_auc=float(np.trapezoid(p,r)), average_precision=float(np.diff(r)@p[1:]),
        roc_auc=float((rank_sum-positives*(positives+1)/2)/(positives*(len(y)-positives))),
        recall_at_budget=float(ranked.y.iloc[:budget].sum()/positives),
        cost=costs[0]*tp+(costs[0]+costs[1])*fp+costs[2]*fn)


def main():
    meta = json.loads((ROOT/"report.json").read_text())
    version = meta["version"]
    path = Path("data/creditcard.csv")
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA == meta["sha256"]
    model = ROOT/"models.joblib"
    assert hashlib.sha256(model.read_bytes()).hexdigest()[:16] == version
    bundle = joblib.load(model)
    d = pd.read_csv(path)
    assert list(d) == ["Time", *V, "Amount", "Class"]
    assert d.Time.is_monotonic_increasing and d.Class.isin([0,1]).all()
    assert np.isfinite(d.to_numpy()).all() and d.Amount.min() >= 0
    a, b = [int((d.Time < d.Time.iloc[int(q*len(d))]).sum()) for q in (.6,.8)]
    groups = (d.iloc[:a], d.iloc[a:b], d.iloc[b:])
    for g, expected in zip(groups, meta["splits"]):
        assert expected == dict(rows=len(g), fraud=g.Class.sum(), start=g.Time.min(), end=g.Time.max())
    repeated = d.duplicated(subset=V+["Amount"], keep=False)
    keys = pd.util.hash_pandas_object(d[V+["Amount"]], index=False)
    audit = dict(version=version, exact_extra_rows=int(d.duplicated().sum()),
                 duplicated_fraud_extra=int(d[d.Class==1].duplicated().sum()),
                 repeated_inputs=int(repeated.sum()),
                 validation_seen_train=int(keys[a:b].isin(keys[:a]).sum()),
                 test_seen_earlier=int(keys[b:].isin(keys[:b]).sum()),
                 test_fraud_seen_earlier=int((keys[b:].isin(keys[:b]) & (d.Class[b:]==1)).sum()),
                 holdout={}, validation={})
    raw = matrix(d)
    np.testing.assert_allclose(raw[:,29], np.log1p(d.Amount)-np.log1p(
        d.Amount.shift().rolling(100,min_periods=1).mean()), atol=1e-9)
    np.testing.assert_array_equal(raw[:,30], np.arange(len(d))-np.searchsorted(
        d.Time, d.Time-60, side="right"))
    np.testing.assert_allclose(bundle["imputer"].statistics_, np.nanmedian(raw[:a], axis=0))
    x = bundle["imputer"].transform(raw)
    scaler = bundle["logistic"][0]
    np.testing.assert_allclose(scaler.mean_, x[:a].mean(0), atol=1e-10)
    np.testing.assert_allclose(scaler.var_, x[:a].var(0))
    valid, test = d.Class.to_numpy()[a:b], d.Class.to_numpy()[b:]
    scores, caught = {}, {}
    for name, recorded in meta["models"].items():
        clf = bundle[name]
        s = (-clf.score_samples(x[a:]) if name=="isolation" else
             clf.predict_proba(x[a:])[:,1].astype(float))
        v, t = s[:b-a], s[b-a:]
        scores[name] = v
        cutoff = select(frontier(valid, v, meta["costs"]))["threshold"]
        assert cutoff == recorded["threshold"]
        check = verify(test, t, cutoff, meta["costs"], meta["budget"])
        for key, value in recorded.items():
            np.testing.assert_allclose(check[key], value, atol=1e-12, rtol=1e-10)
        audit["holdout"][name] = check
        audit["validation"][name] = verify(valid, v, cutoff, meta["costs"], meta["budget"])
        top = np.argsort(-t, kind="stable")[:meta["budget"]]
        caught[name] = set(top[test[top]==1])
        if name=="isolation":
            audit["if_detail"] = dict(max_test_fraud=float(t[test==1].max()),
                max_test=float(t.max()), automatic_offset=float(clf.offset_),
                automatic_alerts=int((v > -clf.offset_).sum()),
                automatic_frauds=int(valid[v > -clf.offset_].sum()))
        print("Verified", name, check, flush=True)
    audit["common_supervised_top_frauds"] = len(caught["logistic"] & caught["xgb"])
    assert bundle["threshold"] == meta["models"]["xgb"]["threshold"]
    for key, values in dict(risk=scores["xgb"], log_amount=x[a:b,28], prior_60s=x[a:b,30]).items():
        assert profile(values) == bundle["reference"][key]
    errors = []
    for i in np.r_[np.linspace(a,b-1,32,dtype=int), np.where(valid==1)[0]+a]:
        result = score(bundle,raw[i])
        margin = result["base_margin"] + sum(z["impact"] for z in result["reasons"])
        errors.append(abs(1/(1+np.exp(-margin))-scores["xgb"][i-a]))
    audit["shap"] = dict(n=len(errors), max_abs_error=float(max(errors)))
    assert max(errors) < 1e-5
    np.savez_compressed("data/validation.npz", version=version, **scores,
                        y=valid, amount=d.Amount.to_numpy()[a:b])
    # Diagnostic only. Refit with a positive affine transform on train.
    scaled = StandardScaler().fit(x[:a]).transform(x[:b])
    forest = clone(bundle["isolation"]).fit(scaled[:a])
    alt = -forest.score_samples(scaled[a:b])
    audit["scaled_if_validation"] = dict(ap=float(m.average_precision_score(valid, alt)),
        top100=topk(valid, alt,100), rank_corr=float(pd.Series(alt).rank().corr(
            pd.Series(scores["isolation"]).rank())))
    (ROOT/"audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
