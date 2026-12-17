import math
import numpy as np
import xgboost as xgb

V = [f"V{i}" for i in range(1, 29)]
NAMES = V + ["log_amount", "amount_vs_prior_100", "prior_60s", "gap_seconds",
             "phase_sin", "phase_cos"]


def features(t, amount, vector, history):
    # history in ascending ingestion order, including earlier ties
    a = math.log1p(amount) if amount is not None else math.nan
    past = [x for _, x in history[-100:] if x is not None]
    delta = a - math.log1p(sum(past) / len(past)) if past else math.nan
    phase = 2 * math.pi * t / 86400
    return [*vector, a, delta, sum(s > t - 60 for s, _ in history),
            t - history[-1][0] if history else math.nan, math.sin(phase), math.cos(phase)]


def score(bundle, row):
    x = bundle["imputer"].transform(np.asarray([row], dtype=float))
    booster = bundle["xgb"].get_booster()
    parts = booster.predict(xgb.DMatrix(x, nthread=1), pred_contribs=True)[0]
    risk = float(booster.inplace_predict(x)[0])
    return dict(risk=risk, base_margin=float(parts[-1]),
                reasons=[dict(feature=NAMES[i], value=float(x[0, i]), impact=float(parts[i]))
                         for i in np.argsort(-abs(parts[:-1]))])


def profile(values, bins=None):
    if bins is None:
        bins = np.unique(np.quantile(values, np.arange(1, 10) / 10)).tolist()
    counts = np.histogram(values, [-np.inf, *bins, np.inf])[0]
    return {"bins": bins, "shares": (counts / len(values)).tolist()}


def drift(ref, values):
    p = np.array(ref["shares"]).clip(1e-5)
    q = np.array(profile(values, ref["bins"])["shares"]).clip(1e-5)
    return float(((q - p) * np.log(q / p)).sum())
