import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, auc, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .model import features, V, score, profile
from .report import render

SHA = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"


def matrix(df):
    times = df.Time.to_numpy()
    amounts = [None if pd.isna(x) else x for x in df.Amount]
    history = list(zip(times.tolist(), amounts))
    starts = np.searchsorted(times, times - 60, side="right")
    return np.array([features(t, a, v, history[max(0, min(i-100, starts[i])):i])
                     for i, ((t, a), v) in enumerate(zip(history, df[V].to_numpy()))])


def decisions(y, s, threshold, costs):
    alert = s >= threshold
    tp = int(y[alert].sum())
    fp = int(alert.sum()) - tp
    fn = int(y.sum()) - tp
    review, friction, miss = costs
    return dict(threshold=float(threshold), alerts=tp+fp, tp=tp, fp=fp, fn=fn,
                precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                f1=2*tp/max(2*tp+fp+fn, 1), cost=review*(tp+fp)+friction*fp+miss*fn)


def choose(y, s, costs):
    order = np.argsort(-s, kind="stable")
    sorted_s = s[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_s)), len(s)-1]
    tp = y[order].cumsum()[ends]
    review, friction, miss = costs
    cost = (ends+1)*review + (ends+1-tp)*friction + (y.sum()-tp)*miss
    return float(np.r_[np.nextafter(float(sorted_s[0]), np.inf), sorted_s[ends]][
        np.argmin(np.r_[y.sum()*miss, cost])])


def evaluate(y, s, threshold, costs, budget):
    p, r, _ = precision_recall_curve(y, s)
    top = np.argsort(-s, kind="stable")[:budget]
    return dict(**decisions(y, s, threshold, costs), roc_auc=float(roc_auc_score(y, s)),
                pr_auc=float(auc(r, p)), average_precision=float(average_precision_score(y, s)),
                recall_at_budget=float(y[top].sum()/y.sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--costs", nargs=3, type=float, default=[1, 4, 100],
                        metavar=("REVIEW", "FALSE_POSITIVE", "MISS"))
    parser.add_argument("--budget", type=int, default=100)
    args = parser.parse_args()
    if args.budget < 1 or not all(np.isfinite(c) and c >= 0 for c in args.costs):
        parser.error("Expected positive budget and finite nonnegative costs")
    path = Path("data/creditcard.csv")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected data checksum")
    df = pd.read_csv(path).sort_values("Time", kind="stable")
    y = df.Class.to_numpy()
    a, b = np.searchsorted(df.Time, df.Time.iloc[[int(len(y)*.6), int(len(y)*.8)]])
    raw = matrix(df)
    imp = SimpleImputer(strategy="median").fit(raw[:a])
    x = imp.transform(raw)
    bundle = dict(imputer=imp, logistic=make_pipeline(StandardScaler(),
                  LogisticRegression(class_weight="balanced", max_iter=500)),
                  xgb=XGBClassifier(n_estimators=140, max_depth=4, learning_rate=.08,
                  scale_pos_weight=np.sqrt((a-y[:a].sum())/y[:a].sum()),
                  tree_method="hist", n_jobs=2, random_state=42),
                  isolation=IsolationForest(n_estimators=120, max_samples=1024,
                                            random_state=42, n_jobs=2))
    report = dict(sha256=SHA, costs=args.costs, budget=args.budget, models={},
                  splits=[dict(rows=len(d), fraud=int(d.Class.sum()), start=int(d.Time.min()),
                               end=int(d.Time.max())) for d in (df.iloc[:a], df.iloc[a:b], df.iloc[b:])])
    for name in ("logistic", "isolation", "xgb"):
        model = bundle[name]
        if name == "isolation":
            model.fit(x[:a])
            s = -model.score_samples(x[a:])
        else:
            model.fit(x[:a], y[:a])
            s = model.predict_proba(x[a:])[:, 1].astype(float)
        threshold = choose(y[a:b], s[:b-a], args.costs)
        test = s[b-a:]
        report["models"][name] = evaluate(y[b:], test, threshold, args.costs, args.budget)
        print(name, report["models"][name], flush=True)
    bundle["threshold"] = threshold
    report["tradeoffs"] = [decisions(y[b:], test, t, args.costs)
                           for t in sorted(set([threshold, .001, .005, .01, .025, .05,
                                                .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99]))]
    report["validation_tradeoffs"] = [decisions(y[a:b], s[:b-a], r["threshold"], args.costs)
                                      for r in report["tradeoffs"]]
    bundle["reference"] = dict(risk=profile(s[:b-a]), log_amount=profile(x[a:b, 28]),
                               prior_60s=profile(x[a:b, 30]))
    bundle["simulation"] = []
    for label in (0, 1):
        group = x[:a, :29][y[:a] == label]
        bundle["simulation"].append((group.mean(0), np.linalg.cholesky(
            np.cov(group.T) + np.eye(29)*1e-7)))
    timings = []
    for row in raw[b:b+520]:
        start = perf_counter_ns()
        score(bundle, row)
        timings.append((perf_counter_ns()-start)/1e6)
    report["latency_ms"] = dict(n=500, p50=float(np.median(timings[20:])),
                               p95=float(np.percentile(timings[20:], 95)), host=platform.platform())
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    joblib.dump(bundle, out/"models.joblib", compress=3)
    report["version"] = hashlib.sha256((out/"models.joblib").read_bytes()).hexdigest()[:16]
    (out/"report.json").write_text(json.dumps(report, indent=2))
    (out/"report.md").write_text(render(report), encoding="utf-8")


if __name__ == "__main__":
    main()
