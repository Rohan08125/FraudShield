"""Build validation-only policy tables and compact dependency-free graphics."""
from pathlib import Path

from .policy import validation, frontier, select, topk


SCENARIOS = [
    ("Default", (1, 4, 100), 0, {}),
    ("At most 40", (1, 4, 100), 0, {"capacity": 40}),
    ("Precision ≥ 90%", (1, 4, 100), 0, {"precision": .90}),
    ("Recall ≥ 80%", (1, 4, 100), 0, {"recall": .80}),
    ("High friction", (1, 25, 100), 0, {}),
    ("High miss", (1, 4, 500), 0, {}),
    ("Amount exposure", (1, 4, 20), .7, {}),
]
COLORS = dict(logistic="#1657aa", xgb="#008269", isolation="#ac4720")


def main():
    v = validation()
    dest = Path("docs")
    lines = ["# Validation policy lab", "",
        f"Historical ULB validation only · {len(v):,} payments · {v.y.sum()} frauds. "
        "These are in-sample policy comparisons. A future queue may behave differently.",
        "", "![Budget and precision curves](policies.svg)", "",
        "## Exactly K reviews", "",
        "Ties follow arrival order. A cutoff can select a different number when scores tie.",
        "", "| K | Model | Hits | False alerts | Precision | Recall |",
        "|---:|---|---:|---:|---:|---:|"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 370">',
           '<rect width="920" height="370" fill="#f7fafc"/>',
           '<g font-family="Arial,sans-serif" fill="#152b42" font-size="13">']
    for i,title in enumerate(["Recall by review budget", "Precision by review budget"]):
        base = 55+450*i
        svg.append(f'<text x="{base}" y="35" font-size="19" font-weight="bold">{title}</text>')
        for n in range(5):
            y = 285-55*n
            svg.append(f'<path d="M{base} {y}h375" stroke="#cfdae5"/>'
                       f'<text x="{base-40}" y="{y+4}">{n*25}%</text>'
                       f'<text x="{base+93.75*n-6}" y="306">{125*n}</text>')
        for j,(name,color) in enumerate(COLORS.items()):
            x = base+126*j
            svg.append(f'<text x="{x}" y="342" fill="{color}">{name}</text>')
            hits = v.y.iloc[(-v[name]).argsort(kind="stable").iloc[:500]].cumsum()
            points = " ".join(f"{base+.75*k:.2f},{285-220*h/(k if i else v.y.sum()):.2f}"
                              for k,h in enumerate(hits,1))
            svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2" fill="none"/>')
    (dest/"policies.svg").write_text("\n".join(svg+["</g></svg>"]), encoding="utf-8")
    for k in (20, 50, 100, 200, 500):
        for name in COLORS:
            z = topk(v.y, v[name], k)
            lines.append(f"| {k} | {name} | {z['tp']} | {z['fp']} | {z['precision']:.2%} | {z['recall']:.2%} |")
    lines += ["", "## Cost-minimizing thresholds", "",
        "All costs use illustrative units. Every alert consumes one review. "
        "FP adds customer friction. Each FN incurs a flat miss cost plus a fraction of its "
        "amount in the exposure scenario. Assume one amount unit equals one cost unit and "
        "a reviewed fraud has no residual cost beyond review. These are deliberately simplified "
        "sensitivity tests. No intervention effectiveness was measured. Compare within each scenario.",
        "", "Each block gives review / extra FP / flat FN / missed amount fraction. "
        "Rate floors and capacity apply to this entire validation window. Minimum-cost ties favor fewer alerts. "
        "No feasible cutoff is distinct from reviewing nothing."]
    for title, costs, rate, limits in SCENARIOS:
        lines += ["", f"### {title} · {costs[0]} / {costs[1]} / {costs[2]} / {rate:.0%}", "",
            "| Model | Threshold | Alerts | TP | FP | FN | Precision | Recall | Cost |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name in COLORS:
            z = select(frontier(v.y, v[name], costs, v.amount, rate), **limits)
            if z is None:
                lines.append(f"| {name} | infeasible | — | — | — | — | — | — | — |")
            else:
                lines.append(f"| {name} | {z.threshold:.17g} | {z.alerts:g} | {z.tp:g} | {z.fp:g} | "
                             f"{z.fn:g} | {z.precision:.2%} | {z.recall:.2%} | {z.cost:,.2f} |")
    lines += ["", "## Fixed score cutoffs", "",
        "Scores are model-specific. An Isolation Forest value of 0.7 has no probability interpretation. "
        "Empty queues use zero as a display convention for undefined precision.", "",
        "| Model | Cutoff | Alerts | Precision | Recall | Default cost |", "|---|---:|---:|---:|---:|---:|"]
    for name in COLORS:
        table = frontier(v.y, v[name])
        for cutoff in ([.5,.6,.7,.75,.77] if name=="isolation" else [.1,.5,.9,.99,.999]):
            z = table.iloc[table.alerts.searchsorted((v[name]>=cutoff).sum())]
            lines.append(f"| {name} | {cutoff} | {z.alerts:g} | {z.precision:.2%} | {z.recall:.2%} | {z.cost:g} |")
    (dest/"POLICIES.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
