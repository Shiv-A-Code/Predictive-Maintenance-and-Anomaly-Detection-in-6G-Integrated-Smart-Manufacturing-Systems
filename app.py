"""
Streamlit dashboard - Predictive Maintenance & Anomaly Detection in 6G-Integrated Smart Manufacturing.
Run:  streamlit run app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analytics as an
import pipeline as p

st.set_page_config(page_title="6G Predictive Maintenance", page_icon="🛠️", layout="wide")
COLORS = {"Low": "#2e9e6b", "Medium": "#f0a020", "High": "#d64545"}


@st.cache_data(show_spinner="Loading scored data…")
def load():
    if not p.SCORED_CSV.exists():
        st.error("Scored data not found. Run `python src/pipeline.py` first.")
        st.stop()
    return an.load_all()


scored, metrics = load()
dflt_m, dflt_h = metrics["thresholds"]["medium"], metrics["thresholds"]["high"]
tmin, tmax = scored["ts"].min().date(), scored["ts"].max().date()

# ------------------------------------------------------------------ sidebar controls
st.sidebar.title("Controls")
machines_all = sorted(scored["machine"].unique().tolist())
sel_machines = st.sidebar.multiselect("Machine selector (empty = all)", machines_all, default=[])
modes_all = sorted(scored["mode"].unique().tolist())
sel_modes = st.sidebar.multiselect("Operation mode filter", modes_all, default=modes_all)

preset = st.sidebar.radio("Time window", ["Last 7 days", "Last 14 days", "Last 30 days", "Full period", "Custom"], index=2)
if preset == "Custom":
    rng = st.sidebar.date_input("Custom range", value=(tmin, tmax), min_value=tmin, max_value=tmax)
    start, end = (rng[0], rng[1]) if isinstance(rng, (tuple, list)) and len(rng) == 2 else (tmin, tmax)
else:
    days = {"Last 7 days": 7, "Last 14 days": 14, "Last 30 days": 30, "Full period": 10_000}[preset]
    end = tmax
    start = max(tmin, (pd.Timestamp(tmax) - pd.Timedelta(days=days - 1)).date())

thr_high = st.sidebar.slider("High-risk threshold (anomaly score)", 50.0, 100.0, float(round(dflt_h, 1)), 0.5,
                             help="Records at or above this score are High risk.")
thr_med = st.sidebar.slider("Medium-risk threshold (anomaly score)", 30.0, float(thr_high), float(min(round(dflt_m, 1), thr_high)), 0.5,
                            help="Records between Medium and High thresholds are early warnings.")
st.sidebar.caption(f"Model defaults: Medium ≥ {dflt_m:.1f}, High ≥ {dflt_h:.1f} (90th / 97th percentile of training scores).")

view = an.filter_data(scored, sel_machines, sel_modes, start, end)
if view.empty:
    st.warning("No records for the selected filters.")
    st.stop()
view = an.with_thresholds(view, thr_med, thr_high)


@st.cache_data(show_spinner="Computing risk tables…")
def tables(machines, modes, start, end, thr_med, thr_high):
    v = an.with_thresholds(an.filter_data(scored, list(machines), list(modes), start, end), thr_med, thr_high)
    return {"prio": an.priority_table(v), "mlev": an.machine_levels(v), "esc": p.escalation_table(v),
            "casc": p.cascade_runs(v), "fc": p.fleet_cascade(v), "pm": p.post_maintenance_effect(v),
            "hm": an.daily_heatmap(v)}


T = tables(tuple(sel_machines), tuple(sel_modes), start, end, thr_med, thr_high)

st.title("🛠️ Predictive Maintenance & Anomaly Detection - 6G Smart Manufacturing")
st.caption(f"{len(view):,} records · {view['machine'].nunique()} machines · {start} → {end} · "
           "Isolation Forest + Autoencoder ensemble, scores 0-100 (higher = more abnormal)")

tab1, tab2, tab3, tab4 = st.tabs(["Predictive Maintenance Overview", "Machine Anomaly Dashboard",
                                  "Maintenance Alert Panel", "Historical Risk Analysis"])

# ------------------------------------------------------------------ 1. overview
with tab1:
    prio, mlev = T["prio"], T["mlev"]
    n_hi_assets = int((view.groupby("machine")["risk"].apply(lambda s: (s == "High").any())).sum())
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Records scored", f"{len(view):,}")
    c2.metric("High-risk assets (≥1 High record)", n_hi_assets)
    c3.metric("P1 inspect-now machines", int(prio["tier"].str.startswith("P1").sum()))
    c4.metric("Escalating machines", int(prio["escalating"].fillna(False).sum()))
    c5.metric("Mean anomaly score", f"{view['anomaly_score'].mean():.1f}")

    a, b = st.columns([1, 2])
    rc = an.risk_counts(view)
    fig = px.pie(rc, names="risk", values="records", hole=.55, color="risk", color_discrete_map=COLORS,
                 title="Risk distribution (records)")
    a.plotly_chart(fig, use_container_width=True)
    mix = an.machine_risk_mix(view).head(25)
    fig = px.bar(mix, x="machine", y=["Low", "Medium", "High"], color_discrete_map=COLORS,
                 title="Risk mix per machine (25 highest High-risk share)", labels={"value": "% of records", "machine": "Machine_ID"})
    fig.update_xaxes(type="category")
    b.plotly_chart(fig, use_container_width=True)

    st.subheader("Machine-level risk (share of High records, last 48 h of window)")
    lv = mlev["machine_risk"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0).astype(int)
    st.write(f"**Low:** {lv['Low']} · **Medium:** {lv['Medium']} · **High:** {lv['High']} machines")
    st.caption("Downtime Prevention Index (validated on simulated degradations): "
               f"{metrics['kpis']['downtime_prevention_index']:.0%} of failures warned ≥ 2 h ahead · "
               f"median early-warning lead time {metrics['kpis']['early_warning_lead_time_h_median']:.1f} h.")

# ------------------------------------------------------------------ 2. machine dashboard
with tab2:
    pool = sorted(view["machine"].unique().tolist())
    m = st.selectbox("Machine", pool, index=0, key="m_dash")
    d = view[view["machine"] == m]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["ts"], y=d["anomaly_score"], mode="lines+markers", name="Anomaly score",
                             marker=dict(size=4, color=[COLORS[r] for r in d["risk"]]), line=dict(color="#3b6fb6", width=1)))
    fig.add_hline(y=thr_med, line_dash="dash", line_color=COLORS["Medium"], annotation_text="Medium")
    fig.add_hline(y=thr_high, line_dash="dash", line_color=COLORS["High"], annotation_text="High")
    fig.update_layout(title=f"Anomaly score - machine {m}", yaxis_title="score (0-100)", height=380)
    st.plotly_chart(fig, use_container_width=True)

    sens = st.multiselect("Sensors to inspect", list(an.SENSOR_LABELS.values()),
                          default=[an.SENSOR_LABELS[c] for c in ["temp", "vib", "power", "err"]])
    sd = an.sensor_deviation(view, m)
    sd = sd[sd["sensor"].isin(sens)]
    if not sd.empty:
        fig = px.line(sd, x="ts", y="z", color="sensor", title="Sensor deviation from machine+mode baseline (σ)")
        fig.add_hrect(y0=-2, y1=2, fillcolor="green", opacity=.07, line_width=0)
        st.plotly_chart(fig, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.metric("Records in window", len(d))
    c1.metric("High-risk records", int((d["risk"] == "High").sum()))
    last = d.sort_values("ts").iloc[-1]
    c2.metric("Latest anomaly score", f"{last['anomaly_score']:.1f}")
    c2.write("**Latest top drivers:** " + an.top_drivers(last))

# ------------------------------------------------------------------ 3. alert panel
with tab3:
    st.subheader("Recommended inspection priority")
    show = prio[["rank", "machine", "tier", "priority_index", "recent_score", "peak_score", "high_share",
                 "slope_per_day", "escalating", "action"]].copy()
    show["high_share"] = (show["high_share"] * 100).round(1)
    st.dataframe(show.round(2), use_container_width=True, hide_index=True)
    st.download_button("Download priority list (CSV)", show.to_csv(index=False).encode(), "inspection_priority.csv")

    st.subheader("High-risk alert feed")
    feed = an.alert_feed(view, thr_high)
    st.caption(f"{len(feed)} most recent High-risk alerts (score ≥ {thr_high:.1f}) with the top sensor deviations that triggered them.")
    st.dataframe(feed.round({c: 2 for c in feed.select_dtypes("number").columns}), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ 4. historical risk
with tab4:
    hm = T["hm"]
    fig = px.imshow(hm, aspect="auto", color_continuous_scale="RdYlGn_r", labels=dict(x="Day", y="Machine_ID", color="Mean score"),
                    title="Risk escalation timeline - daily mean anomaly score per machine")
    st.plotly_chart(fig, use_container_width=True)

    esc = T["esc"]
    c1, c2 = st.columns(2)
    c1.subheader("Fastest-rising risk (last 7 days)")
    c1.dataframe(esc.head(10).round(2), use_container_width=True, hide_index=True)
    casc = T["casc"]
    c2.subheader("Cascading-failure signatures")
    c2.caption("≥ 3 consecutive High-risk records on one machine.")
    if len(casc):
        c2.dataframe(casc.sort_values("length", ascending=False).head(10), use_container_width=True, hide_index=True)
    else:
        c2.info("No cascade runs in this window.")
    fc = T["fc"]
    if len(fc):
        st.plotly_chart(px.bar(fc, x="bucket", y="machines_high", color="cascade",
                               title="Distinct machines in High risk per 6 h (fleet-level cascade = red)",
                               color_discrete_map={True: COLORS["High"], False: "#9db7dd"}), use_container_width=True)

    st.subheader("Post-maintenance behaviour comparison")
    pm = T["pm"]
    if pm.empty:
        st.info("Not enough Maintenance-mode events with surrounding records in this window.")
    else:
        agg = pd.DataFrame({"metric": ["Anomaly score", "Error rate (%)", "Maintenance score"],
                            "Before": [pm["score_pre"].mean(), pm["err_pre"].mean(), pm["pm_pre"].mean()],
                            "After": [pm["score_post"].mean(), pm["err_post"].mean(), pm["pm_post"].mean()]})
        st.caption(f"{len(pm):,} maintenance events · mean of the 10 non-maintenance records before vs after.")
        st.plotly_chart(px.bar(agg.melt("metric"), x="metric", y="value", color="variable", barmode="group"),
                        use_container_width=True)
