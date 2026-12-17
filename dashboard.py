import os
import uuid
import asyncio

import httpx
import pandas as pd
import streamlit as st

from shield.replay import replay

st.set_page_config(page_title="FraudShield", page_icon="🛡️", layout="wide")
url = os.getenv("API_URL", "http://127.0.0.1:8000")


@st.cache_resource
def connection():
    return httpx.Client(base_url=url, timeout=15)


def api(path, **params):
    try:
        r = connection().get(path, params=params)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as exc:
        st.error(f"API unavailable · {exc}")
        st.stop()


st.sidebar.title("FraudShield")
st.sidebar.caption("PAYMENT RISK INTELLIGENCE")
page = st.sidebar.radio("Workspace", ["Live payments", "Alert review", "Model evaluation"])
stream = st.sidebar.text_input("Stream filter", placeholder="All synthetic streams")
if st.sidebar.button("Generate 100 synthetic payments", type="primary"):
    with st.spinner("Scoring simulated events…"):
        asyncio.run(replay(url, uuid.uuid4().hex[:8], 100, delay=0))
st.sidebar.info("Simulation only · No payment connections. Reviewer decisions are simulated.")
report = api("/metrics")
st.sidebar.caption(f"XGBoost · {report['version']}  \nActive threshold {report['active_threshold']:.5f}")
st.title(page)


def explain(item):
    st.subheader(item["id"])
    st.caption(f"Risk {item['risk']:.5f} · Threshold {item['threshold']:.5f} · "
               f"{item['latency_ms']:.2f} ms · {item['version']}")
    st.write("Largest TreeSHAP effects on the margin. Positive values raise risk. "
             "V1–V28 are anonymous components.")
    df = pd.DataFrame(item["reasons"]).set_index("feature")
    st.bar_chart(df.head(6)["impact"], horizontal=True, color="#127C76")
    with st.expander("Full explanation and audit history"):
        st.write("Base margin", item["base_margin"])
        st.dataframe(df)
        st.json(api("/audit/"+item["id"]))


@st.fragment(run_every=3)
def live():
    stats = api("/monitor", stream=stream)
    st.caption("SYNTHETIC   /   Latest 1,000 payments on the active model · Refreshes every 3 seconds")
    for c, label, key in zip(st.columns(4), ["Payments", "Flagged", "Reviewed", "Marked fraud"],
                             ["n", "alerts", "reviewed", "confirmed"]):
        c.metric(label, stats[key])
    items = api("/transactions", stream=stream)
    if not items:
        st.info("Start a synthetic batch in the sidebar or run the replay CLI.")
        return
    df = pd.DataFrame(items)
    st.dataframe(df[["id", "time", "amount", "risk", "status", "prior_60s", "latency_ms"]],
        hide_index=True, width="stretch",
        column_config={"risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=1,
                       format="%.4f"), "time": "Elapsed s", "amount": "Amount (units)"})
    st.subheader("Distribution drift")
    st.caption("Population stability index vs ULB validation. Synthetic traffic and small windows "
               "can shift scores substantially. This does not measure accuracy.")
    st.dataframe(pd.DataFrame([stats["psi"]]), hide_index=True)


if page == "Live payments":
    live()
elif page == "Alert review":
    left, right = st.columns([1, 1.4], gap="large")
    with left:
        q = st.text_input("Search transaction ID")
        status = st.selectbox("Status", ["open", "fraud", "legitimate"])
        minimum = st.slider("Minimum risk", 0., 1., 0.)
        offset = st.number_input("Skip results", 0, step=50)
        items = api("/alerts", stream=stream, q=q, status=status, min_risk=minimum,
                    offset=offset, limit=50)
        if not items:
            st.info("No matching alerts.")
            st.stop()
        by_id = {r["id"]: r for r in items}
        selected = st.radio("Highest risk first", list(by_id),
                       format_func=lambda i: f"{by_id[i]['risk']:.4f}   ·   {i}   ·   {by_id[i]['amount']:.2f}")
    with right:
        item = by_id[selected]
        explain(item)
        if status == "open":
            with st.form("review-"+item["id"]):
                reviewer = st.text_input("Simulated reviewer", "analyst")
                verdict = st.radio("Decision", ["legitimate", "fraud"], horizontal=True)
                note = st.text_area("Review note", max_chars=500)
                if st.form_submit_button("Record decision", type="primary"):
                    r = connection().post("/alerts/"+item["id"]+"/review",
                        json=dict(reviewer=reviewer, verdict=verdict, note=note))
                    if r.is_success:
                        st.rerun()
                    st.error(r.text)
else:
    st.caption("ULB   /   Chronological holdout · Independent of synthetic traffic")
    st.write(f"Top {report['budget']} alerts define the recall budget. Each model uses its "
             "own validation-selected threshold.")
    st.dataframe(pd.DataFrame(report["models"]).T, width="stretch")
    st.subheader("XGBoost threshold trade-offs · Validation")
    st.write("Validation window only. Live decisions stay unchanged.")
    curve = pd.DataFrame(report["validation_tradeoffs"]).set_index("threshold")
    st.line_chart(curve[["precision", "recall", "f1"]])
    threshold = st.select_slider("Threshold", list(curve.index),
                                 value=report["models"]["xgb"]["threshold"])
    st.dataframe(curve.loc[[threshold]])
    st.caption(f"Assumed units per review / additional false positive / missed fraud = "
               f"{report['costs']}. Costs are illustrative.")
    st.write("Warm single-row inference including explanations (ms)", report["latency_ms"])
