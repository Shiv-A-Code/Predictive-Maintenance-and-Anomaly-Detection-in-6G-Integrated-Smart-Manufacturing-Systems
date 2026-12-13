"""Dashboard-side analytics (pure pandas, no Streamlit imports so it is unit-testable)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import pipeline as p

SENSOR_LABELS = {"temp": "Temperature (°C)", "vib": "Vibration (Hz)", "power": "Power (kW)",
                 "latency": "Network latency (ms)", "pkt_loss": "Packet loss (%)",
                 "defect": "Defect rate (%)", "speed": "Production speed (u/h)",
                 "err": "Error rate (%)", "pm_score": "Maintenance score"}


def load_all():
    scored = p.load_scored()
    metrics = json.loads(p.METRICS_JSON.read_text())
    return scored, metrics


def filter_data(df: pd.DataFrame, machines, modes, start, end) -> pd.DataFrame:
    m = df["ts"].between(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1))
    if machines:
        m &= df["machine"].isin(machines)
    if modes:
        m &= df["mode"].isin(modes)
    return df[m]


def with_thresholds(df: pd.DataFrame, thr_medium: float, thr_high: float) -> pd.DataFrame:
    d = df.copy()
    d["risk"] = p.classify_risk(d["anomaly_score"], thr_medium, thr_high)
    return d


def risk_counts(df: pd.DataFrame) -> pd.DataFrame:
    c = df["risk"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0).astype(int)
    return c.rename_axis("risk").reset_index(name="records")


def machine_risk_mix(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.crosstab(df["machine"], df["risk"], normalize="index").reindex(columns=["Low", "Medium", "High"], fill_value=0) * 100
    return x.sort_values("High", ascending=False).reset_index()


def machine_levels(df: pd.DataFrame, last_hours: int = 48) -> pd.DataFrame:
    """Machine-level risk from the share of High-risk records in the last `last_hours` of the window.
    Under normal behaviour ~3 % of records are High, so >=10 % (3x expected) = High, >=5 % = Medium."""
    end = df["ts"].max()
    rec = df[df["ts"] > end - pd.Timedelta(hours=last_hours)].assign(is_high=lambda d: d["risk"] == "High")
    t = rec.groupby("machine").agg(recent_score=("anomaly_score", "mean"), high_share=("is_high", "mean")).reset_index()
    lab = np.where(t["high_share"] >= 0.10, "High", np.where(t["high_share"] >= 0.05, "Medium", "Low"))
    t["machine_risk"] = pd.Categorical(lab, categories=["Low", "Medium", "High"], ordered=True)
    return t


def sensor_deviation(df: pd.DataFrame, machine: int) -> pd.DataFrame:
    """Long-format z-scores (vs machine+mode baseline) for the sensor panel."""
    d = df[df["machine"] == machine]
    cols = [f"z_{c}" for c in p.SENSORS]
    out = d[["ts"] + cols].melt("ts", var_name="sensor", value_name="z")
    out["sensor"] = out["sensor"].str[2:].map(SENSOR_LABELS)
    return out


def top_drivers(row: pd.Series, k: int = 3) -> str:
    """Human-readable reason for an alert: the k largest |z| deviations."""
    z = {c: row[f"z_{c}"] for c in p.SENSORS if f"z_{c}" in row}
    top = sorted(z.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]
    return ", ".join(f"{SENSOR_LABELS[c].split(' (')[0]} {v:+.1f}σ" for c, v in top)


def alert_feed(df: pd.DataFrame, thr_high: float, limit: int = 200) -> pd.DataFrame:
    a = df[df["anomaly_score"] >= thr_high].sort_values("ts", ascending=False).head(limit).copy()
    if a.empty:
        return a
    a["drivers"] = a.apply(top_drivers, axis=1)
    return a[["ts", "machine", "mode", "anomaly_score", "drivers", "temp", "vib", "power", "err", "pm_score"]]


def recommended_action(tier: str, escalating: bool) -> str:
    base = {"P1": "Stop-and-inspect: dispatch technician, check bearings/cooling, verify sensor calibration.",
            "P2": "Schedule inspection in next shift; trend sensors every hour.",
            "P3": "Routine plan; no action required."}[tier[:2]]
    return base + (" Risk is rising - bring forward." if escalating and tier[:2] != "P1" else "")


def priority_table(df: pd.DataFrame, window_days: int = 7) -> pd.DataFrame:
    esc = p.escalation_table(df, window_days=window_days)
    pr = p.inspection_priority(df, esc)
    pr["action"] = [recommended_action(t, bool(e)) for t, e in zip(pr["tier"], pr["escalating"].fillna(False))]
    return pr


def daily_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    d = p.daily_scores(df)
    return d.pivot(index="machine", columns="day", values="score")


def downtime_prevention(metrics: dict, n_failures_expected: int, mitigation: float | None = None) -> dict:
    mit = mitigation if mitigation is not None else metrics["kpis"]["assumed_mitigation_rate"]
    dpi = metrics["kpis"]["downtime_prevention_index"]
    return {"dpi": dpi, "avoided": n_failures_expected * dpi * mit}
