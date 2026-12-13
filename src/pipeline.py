"""
Predictive Maintenance & Anomaly Detection in 6G-Integrated Smart Manufacturing.

End-to-end pipeline following the SRS methodology:
  1. Baseline behaviour modelling (per Machine_ID x Operation_Mode)
  2. Feature engineering (rolling deviation, vibration/power ratio, error escalation, PM-score decay)
  3. Anomaly detection (Isolation Forest + neural autoencoder)
  4. Anomaly scoring (0-100, higher = more abnormal)
  5. Risk classification (Low / Medium / High)
  6. Temporal risk-escalation analysis
  7. KPIs
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
# NOTE: scikit-learn and joblib are imported lazily inside the training/validation functions, so the
# dashboard (which only reads pre-scored data) runs even where scikit-learn cannot be loaded.

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "thales_manufacturing.csv"
OUT = ROOT / "outputs"
SCORED_CSV = OUT / "scored.csv.gz"
MODEL_PATH = ROOT / "models" / "models.joblib"
METRICS_JSON = OUT / "metrics.json"

SEED = 42
ROLL_W = 20          # rolling baseline window (records per machine, ~12 h at ~35 min cadence)
FAST_W = 5           # short window for trend features
TRAIN_FRAC = 0.60    # first 60 % of the time range is used to learn "normal"

RENAME = {
    "Temperature_C": "temp", "Vibration_Hz": "vib", "Power_Consumption_kW": "power",
    "Network_Latency_ms": "latency", "Packet_Loss_%": "pkt_loss",
    "Quality_Control_Defect_Rate_%": "defect", "Production_Speed_units_per_hr": "speed",
    "Predictive_Maintenance_Score": "pm_score", "Error_Rate_%": "err",
}
SENSORS = ["temp", "vib", "power", "latency", "pkt_loss", "defect", "speed", "err", "pm_score"]
ROLL_SENSORS = ["temp", "vib", "power", "err", "pm_score"]
ENG_COLS = ["vpr_instab", "err_trend", "err_up_share", "err_streak", "pm_decay", "pm_drop"]


# --------------------------------------------------------------------------- loading
def load_scored(path: Path = SCORED_CSV) -> pd.DataFrame:
    """Load the scored dataset written by run_all() (used by the dashboard and the figure script)."""
    d = pd.read_csv(path, parse_dates=["ts"])
    d["risk"] = pd.Categorical(d["risk"], categories=["Low", "Medium", "High"], ordered=True)
    return d


def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns=RENAME)
    df["ts"] = pd.to_datetime(df["Date"] + " " + df["Timestamp"], format="%d-%m-%Y %H:%M:%S")
    df = df.drop(columns=["Date", "Timestamp"]).rename(columns={
        "Operation_Mode": "mode", "Machine_ID": "machine", "Efficiency_Status": "efficiency"})
    return df.sort_values(["machine", "ts"]).reset_index(drop=True)


def _add_ratio(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["vpr"] = d["vib"] / (d["power"] + 0.5)          # vibration-to-power ratio
    d["log_vpr"] = np.log1p(d["vpr"])
    return d


# --------------------------------------------------------------------------- 1. baselines
def fit_baselines(train: pd.DataFrame, min_n: int = 30) -> dict:
    """Mean/std of each sensor per (machine, mode); falls back to machine level if too few rows."""
    cols = SENSORS + ["log_vpr"]
    return {"machine_mode": train.groupby(["machine", "mode"])[cols].agg(["mean", "std", "count"]),
            "machine": train.groupby("machine")[cols].agg(["mean", "std"]),
            "min_n": min_n}


def apply_baselines(df: pd.DataFrame, base: dict) -> pd.DataFrame:
    """Add z_<sensor>: deviation from the machine+mode baseline in std units."""
    out = df.copy()
    key = pd.MultiIndex.from_arrays([out["machine"], out["mode"]])
    g_mm, g_m = base["machine_mode"], base["machine"]
    for c in SENSORS + ["log_vpr"]:
        mu = g_mm[(c, "mean")].reindex(key).to_numpy()
        sd = g_mm[(c, "std")].reindex(key).to_numpy()
        n = g_mm[(c, "count")].reindex(key).to_numpy()
        mu_m = g_m[(c, "mean")].reindex(out["machine"]).to_numpy()
        sd_m = g_m[(c, "std")].reindex(out["machine"]).to_numpy()
        use_mm = (n >= base["min_n"]) & np.isfinite(mu) & np.isfinite(sd) & (sd > 0)
        mu = np.where(use_mm, mu, mu_m)
        sd = np.where(use_mm, sd, sd_m)
        out[f"z_{c}"] = np.clip((out[c] - mu) / np.where(sd > 0, sd, 1.0), -8, 8)
    return out


# --------------------------------------------------------------------------- 2. features
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling deviations, vibration/power instability, error escalation, PM-score decay."""
    out = df.sort_values(["machine", "ts"]).reset_index(drop=True).copy()
    g = out.groupby("machine", sort=False)

    # (a) deviation from rolling baseline (previous ROLL_W records only -> no leakage)
    for c in ROLL_SENSORS:
        pm_ = g[c].transform(lambda s: s.shift(1).rolling(ROLL_W, min_periods=8).mean())
        ps_ = g[c].transform(lambda s: s.shift(1).rolling(ROLL_W, min_periods=8).std())
        out[f"dev_{c}"] = np.clip((out[c] - pm_) / ps_.replace(0, np.nan), -6, 6)

    # (b) vibration-to-power instability = rolling coefficient of variation of the ratio
    rstd = g["vpr"].transform(lambda s: s.rolling(10, min_periods=4).std())
    rmean = g["vpr"].transform(lambda s: s.rolling(10, min_periods=4).mean())
    out["vpr_instab"] = rstd / rmean.replace(0, np.nan)

    # (c) error escalation: fast-vs-slow mean, share of rising steps, current rising streak
    fast = g["err"].transform(lambda s: s.rolling(FAST_W, min_periods=3).mean())
    slow = g["err"].transform(lambda s: s.rolling(ROLL_W, min_periods=8).mean())
    out["err_trend"] = fast - slow
    up = (g["err"].diff() > 0).astype(float)
    out["err_up_share"] = up.groupby(out["machine"]).transform(lambda s: s.rolling(6, min_periods=3).mean())
    run_id = (up == 0).groupby(out["machine"]).cumsum()
    out["err_streak"] = up.groupby([out["machine"], run_id]).cumsum().clip(upper=6)

    # (d) maintenance-score decay: short-window mean minus long-window mean (negative = decaying)
    pfast = g["pm_score"].transform(lambda s: s.rolling(FAST_W, min_periods=3).mean())
    pslow = g["pm_score"].transform(lambda s: s.rolling(ROLL_W, min_periods=8).mean())
    out["pm_decay"] = pfast - pslow
    drops = g["pm_score"].diff().clip(upper=0)
    out["pm_drop"] = -drops.groupby(out["machine"]).transform(lambda s: s.rolling(5, min_periods=2).sum())

    eng = [c for c in out.columns if c.startswith("dev_")] + ENG_COLS
    out[eng] = out[eng].fillna(0.0)               # warm-up rows -> neutral
    return out


def feature_columns() -> list[str]:
    return ([f"z_{c}" for c in SENSORS] + ["z_log_vpr"] + [f"dev_{c}" for c in ROLL_SENSORS] + ENG_COLS)


def build_features(df: pd.DataFrame, base: dict) -> pd.DataFrame:
    return engineer_features(apply_baselines(_add_ratio(df), base))


# --------------------------------------------------------------------------- 3-4. models + scoring
def _ecdf_rank(ref_sorted: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.searchsorted(ref_sorted, x, side="right") / len(ref_sorted)


def fit_models(Xtr: np.ndarray, seed: int = SEED) -> dict:
    from sklearn.ensemble import IsolationForest
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(Xtr)
    Xs = scaler.transform(Xtr)

    iforest = IsolationForest(n_estimators=300, max_samples=512, contamination="auto",
                              random_state=seed, n_jobs=-1).fit(Xs)
    if_tr = -iforest.score_samples(Xs)

    # autoencoder trained only on pseudo-normal rows (lowest 90 % of IF scores)
    normal = if_tr <= np.quantile(if_tr, 0.90)
    ae = MLPRegressor(hidden_layer_sizes=(16, 8, 16), activation="relu", solver="adam",
                      learning_rate_init=1e-3, max_iter=150, early_stopping=True,
                      n_iter_no_change=8, random_state=seed)
    ae.fit(Xs[normal], Xs[normal])
    ae_tr = ((ae.predict(Xs) - Xs) ** 2).mean(axis=1)

    ref_if, ref_ae = np.sort(if_tr), np.sort(ae_tr)
    ens_tr = 0.5 * _ecdf_rank(ref_if, if_tr) + 0.5 * _ecdf_rank(ref_ae, ae_tr)
    return {"scaler": scaler, "iforest": iforest, "ae": ae, "ref_if": ref_if, "ref_ae": ref_ae,
            "thr_medium": float(np.quantile(ens_tr, 0.90)) * 100,
            "thr_high": float(np.quantile(ens_tr, 0.97)) * 100}


def score(models: dict, X: np.ndarray) -> pd.DataFrame:
    Xs = models["scaler"].transform(X)
    if_raw = -models["iforest"].score_samples(Xs)
    ae_raw = ((models["ae"].predict(Xs) - Xs) ** 2).mean(axis=1)
    return pd.DataFrame({
        "if_raw": if_raw, "ae_raw": ae_raw,
        "anomaly_score": 100 * (0.5 * _ecdf_rank(models["ref_if"], if_raw)
                                + 0.5 * _ecdf_rank(models["ref_ae"], ae_raw))})


# --------------------------------------------------------------------------- 5. risk classes
def classify_risk(s, thr_medium: float, thr_high: float) -> pd.Categorical:
    s = np.asarray(s)
    lab = np.where(s >= thr_high, "High", np.where(s >= thr_medium, "Medium", "Low"))
    return pd.Categorical(lab, categories=["Low", "Medium", "High"], ordered=True)


def run_scoring(df_raw: pd.DataFrame, models: dict, base: dict) -> pd.DataFrame:
    feat = build_features(df_raw, base)
    sc = score(models, feat[feature_columns()].to_numpy())
    feat = pd.concat([feat, sc], axis=1)
    feat["risk"] = classify_risk(feat["anomaly_score"], models["thr_medium"], models["thr_high"])
    return feat


# --------------------------------------------------------------------------- 6. temporal analysis
def daily_scores(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(day=df["ts"].dt.floor("D"), is_high=(df["risk"] == "High"))
    return (d.groupby(["machine", "day"])
             .agg(score=("anomaly_score", "mean"), high_share=("is_high", "mean"), n=("anomaly_score", "size"))
             .reset_index())


def escalation_table(df: pd.DataFrame, window_days: int = 7) -> pd.DataFrame:
    """Per machine: OLS slope (score points/day) over the last `window_days` days vs history."""
    daily = daily_scores(df)
    end = daily["day"].max()
    rows = []
    for m, g in daily.groupby("machine"):
        rec = g[g["day"] > end - pd.Timedelta(days=window_days)]
        hist = g[g["day"] <= end - pd.Timedelta(days=window_days)]
        slope = np.polyfit(np.arange(len(rec)), rec["score"], 1)[0] if len(rec) >= 3 else 0.0
        rows.append({"machine": m, "slope_per_day": slope, "recent_mean": rec["score"].mean(),
                     "history_mean": hist["score"].mean() if len(hist) else np.nan})
    t = pd.DataFrame(rows)
    t["delta_vs_history"] = t["recent_mean"] - t["history_mean"]
    sd = t["slope_per_day"].std()
    sd = sd if np.isfinite(sd) and sd > 0 else 1.0
    t["slope_z"] = (t["slope_per_day"] - t["slope_per_day"].mean()) / sd
    t["escalating"] = (t["slope_z"] >= 1.5) & (t["slope_per_day"] > 0)
    return t.sort_values("slope_z", ascending=False).reset_index(drop=True)


def cascade_runs(df: pd.DataFrame, min_len: int = 3) -> pd.DataFrame:
    """Runs of >= min_len consecutive High-risk records on one machine (cascading-failure signature)."""
    out = []
    for m, g in df.groupby("machine"):
        g = g.sort_values("ts")
        hi = (g["risk"] == "High").to_numpy()
        ts, sc = g["ts"].to_numpy(), g["anomaly_score"].to_numpy()
        i = 0
        while i < len(hi):
            if hi[i]:
                j = i
                while j + 1 < len(hi) and hi[j + 1]:
                    j += 1
                if j - i + 1 >= min_len:
                    out.append({"machine": m, "start": ts[i], "end": ts[j],
                                "length": j - i + 1, "peak_score": sc[i:j + 1].max()})
                i = j + 1
            else:
                i += 1
    return pd.DataFrame(out, columns=["machine", "start", "end", "length", "peak_score"])


def fleet_cascade(df: pd.DataFrame, freq: str = "6h") -> pd.DataFrame:
    """Time buckets where an unusually large number of distinct machines are High-risk simultaneously."""
    hi = df[df["risk"] == "High"].assign(bucket=lambda d: d["ts"].dt.floor(freq))
    c = hi.groupby("bucket")["machine"].nunique().rename("machines_high").reset_index()
    thr = c["machines_high"].mean() + 3 * c["machines_high"].std()
    c["cascade"] = c["machines_high"] >= thr
    return c


def post_maintenance_effect(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Mean anomaly score / error / PM score in the n non-maintenance records before vs after each
    Maintenance-mode record (per machine)."""
    rows = []
    for m, g in df.groupby("machine"):
        g = g.sort_values("ts").reset_index(drop=True)
        nm = g["mode"].ne("Maintenance").to_numpy()
        for i in np.flatnonzero(~nm):
            lo, hi = max(0, i - 2 * n), i + 1 + 2 * n
            pre = g.iloc[lo:i][nm[lo:i]].tail(n)
            post = g.iloc[i + 1:hi][nm[i + 1:hi]].head(n)
            if len(pre) >= 5 and len(post) >= 5:
                rows.append({"machine": m, "ts": g["ts"].iloc[i],
                             "score_pre": pre["anomaly_score"].mean(), "score_post": post["anomaly_score"].mean(),
                             "err_pre": pre["err"].mean(), "err_post": post["err"].mean(),
                             "pm_pre": pre["pm_score"].mean(), "pm_post": post["pm_score"].mean()})
    return pd.DataFrame(rows)


def inspection_priority(df: pd.DataFrame, esc: pd.DataFrame, window_hours: int = 48) -> pd.DataFrame:
    """Machine-level priority table for the alert panel."""
    end = df["ts"].max()
    rec = df[df["ts"] > end - pd.Timedelta(hours=window_hours)].assign(is_high=lambda d: d["risk"] == "High")
    t = (rec.groupby("machine")
            .agg(recent_score=("anomaly_score", "mean"), peak_score=("anomaly_score", "max"),
                 high_share=("is_high", "mean"), n_records=("anomaly_score", "size")).reset_index())
    t = t.merge(esc[["machine", "slope_per_day", "slope_z", "escalating"]], on="machine", how="left")
    r = lambda s: s.rank(pct=True)
    t["priority_index"] = 100 * (0.5 * r(t["recent_score"]) + 0.3 * r(t["slope_z"].fillna(0))
                                 + 0.2 * r(t["high_share"]))
    t = t.sort_values("priority_index", ascending=False).reset_index(drop=True)
    t["rank"] = np.arange(1, len(t) + 1)
    n = len(t)
    t["tier"] = np.where(t["rank"] <= max(3, int(0.1 * n)), "P1 - inspect within 4 h",
                         np.where(t["rank"] <= int(0.3 * n), "P2 - inspect within 24 h", "P3 - routine schedule"))
    return t


# --------------------------------------------------------------------------- validation
def _inject(df: pd.DataFrame, idx: np.ndarray, severity: str, rng) -> pd.DataFrame:
    d = df.copy()
    n = len(idx)
    if severity == "obvious":     # all main signals leave their normal operating range
        d.loc[idx, "temp"] = rng.uniform(92, 110, n)
        d.loc[idx, "vib"] = rng.uniform(5.5, 7.5, n)
        d.loc[idx, "power"] = rng.uniform(11, 14, n)
        d.loc[idx, "err"] = rng.uniform(16, 22, n)
        d.loc[idx, "pm_score"] = rng.uniform(0.0, 0.1, n)
    else:                         # subtle: two sensors only slightly out of range
        d.loc[idx, "temp"] = rng.uniform(88, 95, n)
        d.loc[idx, "err"] = rng.uniform(14, 17, n)
    return d


def _ramp_episodes(df: pd.DataFrame, n_ep: int, length: int, rng, t_start):
    """Simulate gradual degradation: temp/vib/power/err drift upward, pm_score decays, ending in 'failure'."""
    d = df.copy()
    eps = []
    for m in rng.choice(d["machine"].unique(), n_ep, replace=False):
        gi = d.index[(d["machine"] == m) & (d["ts"] >= t_start)]
        if len(gi) < length + 5:
            continue
        s = int(rng.integers(0, len(gi) - length))
        ix = gi[s:s + length]
        r = np.linspace(0, 1, length)
        d.loc[ix, "temp"] = d.loc[ix, "temp"].to_numpy() + 25 * r
        d.loc[ix, "vib"] = d.loc[ix, "vib"].to_numpy() + 2.5 * r
        d.loc[ix, "power"] = d.loc[ix, "power"].to_numpy() + 3.5 * r
        d.loc[ix, "err"] = d.loc[ix, "err"].to_numpy() + 9 * r
        d.loc[ix, "pm_score"] = np.clip(d.loc[ix, "pm_score"].to_numpy() - 0.6 * r, 0, 1)
        eps.append((m, ix))
    return d, eps


def validate(df_raw: pd.DataFrame, models: dict, base: dict, scored: pd.DataFrame, seed: int = SEED) -> dict:
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(seed)
    t_cut = scored["ts"].quantile(TRAIN_FRAC)
    res: dict = {}

    # (1) synthetic-injection test on the held-out period
    for sev in ("obvious", "subtle"):
        test_idx = df_raw.index[df_raw["ts"] > t_cut].to_numpy()
        inj = rng.choice(test_idx, int(0.02 * len(test_idx)), replace=False)
        s = run_scoring(_inject(df_raw, inj, sev, rng), models, base)   # same (machine, ts) order as df_raw
        y = np.zeros(len(s), bool)
        y[inj] = True
        m = (s["ts"] > t_cut).to_numpy()
        hi = (s["anomaly_score"] >= models["thr_high"]).to_numpy()
        md = (s["anomaly_score"] >= models["thr_medium"]).to_numpy()
        res[f"injection_{sev}"] = {
            "roc_auc": float(roc_auc_score(y[m], s["anomaly_score"][m])),
            "pr_auc": float(average_precision_score(y[m], s["anomaly_score"][m])),
            "recall_high": float(hi[m & y].mean()), "recall_medium_plus": float(md[m & y].mean()),
            "precision_high": float(y[m & hi].mean()), "n_injected": int(y[m].sum())}

    # (2) gradual-degradation episodes -> early-warning lead time
    L = 40
    d, eps = _ramp_episodes(df_raw, 30, L, rng, t_cut)
    s = run_scoring(d, models, base)
    leads, lead_high, spans = [], [], []
    for _, ix in eps:
        e = s.loc[ix]
        fail_t = e["ts"].iloc[-1]
        spans.append((fail_t - e["ts"].iloc[0]).total_seconds() / 3600)
        med = (e["anomaly_score"] >= models["thr_medium"]).to_numpy()
        two = np.flatnonzero(med[:-1] & med[1:])              # 2 consecutive Medium+ records
        if len(two):
            leads.append((fail_t - e["ts"].iloc[two[0]]).total_seconds() / 3600)
        fh = np.flatnonzero((e["anomaly_score"] >= models["thr_high"]).to_numpy())
        if len(fh):
            lead_high.append((fail_t - e["ts"].iloc[fh[0]]).total_seconds() / 3600)
    n_ep = max(len(eps), 1)
    res["degradation"] = {
        "episodes": len(eps), "episode_len_records": L,
        "episode_span_h": float(np.mean(spans)) if spans else 0.0,
        "detection_rate": len(leads) / n_ep,
        "median_lead_h": float(np.median(leads)) if leads else 0.0,
        "p25_lead_h": float(np.percentile(leads, 25)) if leads else 0.0,
        "median_lead_high_h": float(np.median(lead_high)) if lead_high else 0.0,
        "actionable_share": sum(x >= 2.0 for x in leads) / n_ep}

    # (3) alert burden on real held-out data
    te = scored[scored["ts"] > t_cut]
    weeks = max((te["ts"].max() - te["ts"].min()).days / 7, 1)
    res["alert_burden"] = {"high_share_test": float((te["risk"] == "High").mean()),
                           "medium_plus_share_test": float((te["risk"] != "Low").mean()),
                           "high_per_machine_week": float((te["risk"] == "High").sum() / te["machine"].nunique() / weeks)}

    # (4) consistency with the dataset's own labels
    low = (scored["efficiency"] == "Low").astype(int)
    top_err = (scored["err"] >= scored["err"].quantile(0.9)).astype(int)
    res["consistency"] = {
        "auc_vs_low_efficiency": float(roc_auc_score(low, scored["anomaly_score"])),
        "auc_vs_error_rate_top10": float(roc_auc_score(top_err, scored["anomaly_score"])),
        "mean_score_by_efficiency": scored.groupby("efficiency")["anomaly_score"].mean().round(2).to_dict()}

    # (5) stability: Isolation Forest re-trained with other seeds on the training window
    tr = scored[scored["ts"] <= t_cut]
    Xs = models["scaler"].transform(tr[feature_columns()].to_numpy())
    ref = pd.Series(-models["iforest"].score_samples(Xs))
    corr = []
    for sd_ in (1, 2, 3):
        f = IsolationForest(n_estimators=300, max_samples=512, random_state=sd_, n_jobs=-1).fit(Xs)
        corr.append(float(ref.corr(pd.Series(-f.score_samples(Xs)), method="spearman")))
    res["stability_spearman_if"] = {"mean": float(np.mean(corr)), "min": float(np.min(corr))}
    return res


# --------------------------------------------------------------------------- orchestration
def run_all(verbose: bool = True) -> dict:
    import joblib
    log = print if verbose else (lambda *a, **k: None)
    OUT.mkdir(exist_ok=True)
    df = load_raw()
    t_cut = df["ts"].quantile(TRAIN_FRAC)
    log(f"Rows {len(df):,} | machines {df['machine'].nunique()} | train cut-off {t_cut}")

    base = fit_baselines(_add_ratio(df[df["ts"] <= t_cut]))          # baselines from training window only
    feat = build_features(df, base)
    cols = feature_columns()
    models = fit_models(feat.loc[feat["ts"] <= t_cut, cols].to_numpy())
    log(f"{len(cols)} features | thresholds medium={models['thr_medium']:.1f} high={models['thr_high']:.1f}")

    scored = run_scoring(df, models, base)
    metrics = validate(df, models, base, scored)

    esc = escalation_table(scored)
    casc = cascade_runs(scored)
    fcasc = fleet_cascade(scored)
    pm = post_maintenance_effect(scored)
    prio = inspection_priority(scored, esc)

    dg, mitig = metrics["degradation"], 0.70
    metrics["kpis"] = {
        "mean_anomaly_score": float(scored["anomaly_score"].mean()),
        "risk_distribution": scored["risk"].value_counts(normalize=True).round(4).to_dict(),
        "p1_machines_now": int(prio["tier"].str.startswith("P1").sum()),
        "escalating_machines": int(esc["escalating"].sum()),
        "cascade_runs": int(len(casc)), "fleet_cascade_buckets": int(fcasc["cascade"].sum()),
        "early_warning_lead_time_h_median": dg["median_lead_h"],
        "downtime_prevention_index": dg["actionable_share"],
        "assumed_mitigation_rate": mitig,
        "avoided_breakdown_share": dg["actionable_share"] * mitig}
    metrics["post_maintenance"] = {
        "events": int(len(pm)),
        "mean_score_delta": float((pm["score_post"] - pm["score_pre"]).mean()) if len(pm) else 0.0,
        "mean_err_delta": float((pm["err_post"] - pm["err_pre"]).mean()) if len(pm) else 0.0,
        "mean_pm_delta": float((pm["pm_post"] - pm["pm_pre"]).mean()) if len(pm) else 0.0}
    metrics["thresholds"] = {"medium": models["thr_medium"], "high": models["thr_high"]}
    metrics["train_cutoff"] = str(t_cut)
    metrics["n_features"] = len(cols)
    metrics["n_rows"] = int(len(df))

    scored.round(4).to_csv(SCORED_CSV, index=False)                  # portable across pandas versions
    joblib.dump({"models": models, "baselines": base, "features": cols}, MODEL_PATH)
    prio.round(3).to_csv(OUT / "high_risk_machine_list.csv", index=False)
    esc.round(3).to_csv(OUT / "escalation_table.csv", index=False)
    casc.to_csv(OUT / "cascade_events.csv", index=False)
    METRICS_JSON.write_text(json.dumps(metrics, indent=2, default=float))
    log(json.dumps(metrics, indent=2, default=float))
    return metrics


if __name__ == "__main__":
    run_all()
