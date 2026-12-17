"""Render the measured report without recomputing predictions."""
import json
from pathlib import Path


def render(r):
    test = r["splits"][-1]
    review, friction, miss = r["costs"]
    latency = r["latency_ms"]
    lines = [
        "# ULB chronological evaluation",
        "",
        f"Model bundle `{r['version']}` · [Machine-readable results](report.json)",
        "",
        "| Window | Elapsed seconds | Transactions | Fraud | Rate |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, d in zip(["Training", "Validation", "Test"], r["splits"]):
        lines.append(f"| {name} | {d['start']}–{d['end']} | {d['rows']:,} | "
                     f"{d['fraud']} | {d['fraud']/d['rows']:.3%} |")
    lines += [
        "",
        "## Held-out detection quality",
        "",
        f"| Model | Precision | Recall | F1 | PR-AUC | AP | ROC-AUC | Recall @{r['budget']} |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    names = {"logistic": "Logistic regression", "isolation": "Isolation Forest", "xgb": "XGBoost"}
    for key, m in r["models"].items():
        lines.append(f"| {names[key]} | {m['precision']:.4f} | {m['recall']:.4f} | "
                     f"{m['f1']:.4f} | {m['pr_auc']:.4f} | {m['average_precision']:.4f} | "
                     f"{m['roc_auc']:.4f} | {m['recall_at_budget']:.4f} |")
    lines += [
        "",
        "PR-AUC uses trapezoids. AP is average precision. Budget recall ranks the entire "
        "test window independently of the operating cutoff, breaking ties by arrival order.",
        "",
        "## Validation-selected policies on test",
        "",
        "| Model | Cutoff | Alerts | TP | FP | FN | Assumed cost |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, m in r["models"].items():
        lines.append(f"| {names[key]} | {m['threshold']:.9g} | {m['alerts']} | {m['tp']} | "
                     f"{m['fp']} | {m['fn']} | {m['cost']:g} |")
    lines += [
        "",
        f"Cost in hypothetical units = {review:g} × alerts + {friction:g} × false positives "
        f"+ {miss:g} × missed frauds. Reviewing nothing would cost {miss*test['fraud']:g} "
        "units under these assumptions. No realized loss reduction was measured.",
        "",
        "## XGBoost latency",
        "",
        f"Median **{latency['p50']:.3f} ms** and p95 **{latency['p95']:.3f} ms** across "
        f"{latency['n']} sequential single-row calls after 20 warmups on {latency['host']}. "
        "Timed with perf_counter_ns. Includes median imputation, prediction, TreeSHAP and "
        "reason sorting. Excludes history lookup, feature computation, HTTP and persistence.",
        "",
        "Only a single short historical holdout is available. Validation-selected costs can "
        "shift under a different prevalence, time period or intervention policy. Synthetic "
        "events and reviewer verdicts are excluded from this benchmark.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    path = Path("artifacts/report.json")
    path.with_suffix(".md").write_text(render(json.loads(path.read_text())), encoding="utf-8")
