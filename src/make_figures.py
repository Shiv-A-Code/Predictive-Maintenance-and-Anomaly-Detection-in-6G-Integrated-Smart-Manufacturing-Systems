"""Create all figures + EDA facts used by the research paper (outputs/figures, outputs/eda.json)."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import pipeline as p

FIG = p.OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
PAL = {"Low": "#2e9e6b", "Medium": "#f0a020", "High": "#d64545"}
LABELS = {"temp": "Temperature (°C)", "vib": "Vibration (Hz)", "power": "Power (kW)", "latency": "Latency (ms)",
          "pkt_loss": "Packet loss (%)", "defect": "Defect rate (%)", "speed": "Speed (units/h)",
          "pm_score": "PM score", "err": "Error rate (%)"}


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close()


def main():
    scored = None
    raw = p.load_raw()
    scored = p.load_scored()
    art = joblib.load(p.MODEL_PATH)
    models, base = art["models"], art["baselines"]
    metrics = json.loads(p.METRICS_JSON.read_text())
    thr_m, thr_h = models["thr_medium"], models["thr_high"]

    # ---- EDA facts
    eda = {
        "rows": len(raw), "machines": int(raw["machine"].nunique()),
        "start": str(raw["ts"].min()), "end": str(raw["ts"].max()),
        "days": int(raw["ts"].dt.date.nunique()),
        "records_per_machine_min": int(raw.groupby("machine").size().min()),
        "records_per_machine_max": int(raw.groupby("machine").size().max()),
        "median_gap_min": float(raw.groupby("machine")["ts"].apply(lambda s: s.diff().dt.total_seconds().median() / 60).median()),
        "missing": int(raw.isna().sum().sum()), "duplicates": int(raw.duplicated().sum()),
        "mode_share": raw["mode"].value_counts(normalize=True).round(4).to_dict(),
        "efficiency_share": raw["efficiency"].value_counts(normalize=True).round(4).to_dict(),
        "max_abs_corr": float(raw[p.SENSORS].corr().where(~np.eye(9, dtype=bool)).abs().max().max()),
        "err_range_by_eff": raw.groupby("efficiency")["err"].agg(["min", "max"]).round(2).to_dict("index"),
        "sensor_ranges": {c: [round(float(raw[c].min()), 2), round(float(raw[c].max()), 2)] for c in p.SENSORS},
        "mode_means": raw.groupby("mode")[["temp", "vib", "power", "err", "pm_score"]].mean().round(2).to_dict("index"),
    }
    # machine-to-machine spread of means (is "normal varies by machine" true here?)
    mm = raw.groupby("machine")[p.SENSORS].mean()
    eda["machine_mean_cv"] = (mm.std() / mm.mean()).round(4).to_dict()
    (p.OUT / "eda.json").write_text(json.dumps(eda, indent=2))

    # ---- Fig 1 distributions
    fig, ax = plt.subplots(3, 3, figsize=(12, 8))
    for a, c in zip(ax.ravel(), p.SENSORS):
        sns.histplot(raw[c], bins=40, ax=a, color="#3b6fb6")
        a.set_title(LABELS[c], fontsize=10); a.set_xlabel(""); a.set_ylabel("")
    fig.suptitle("Sensor and KPI distributions (all 100,000 records)")
    save("fig1_distributions.png")

    # ---- Fig 2 correlation
    plt.figure(figsize=(7.5, 6))
    sns.heatmap(raw[p.SENSORS].rename(columns=LABELS).corr(), annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, cbar_kws={"shrink": .8}, annot_kws={"size": 7})
    plt.title("Pearson correlation of raw signals")
    save("fig2_correlation.png")

    # ---- Fig 3 efficiency vs error rate + class balance
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    order = ["High", "Medium", "Low"]
    sns.boxplot(data=raw, x="efficiency", y="err", order=order, ax=ax[0], hue="efficiency", palette=["#2e9e6b", "#f0a020", "#d64545"], legend=False)
    ax[0].set(title="Error rate by Efficiency_Status", xlabel="", ylabel="Error rate (%)")
    raw["efficiency"].value_counts(normalize=True).reindex(order).mul(100).plot.bar(
        ax=ax[1], color=["#2e9e6b", "#f0a020", "#d64545"], rot=0)
    ax[1].set(title="Class balance of Efficiency_Status", ylabel="% of records", xlabel="")
    fig.suptitle("Target label behaviour")
    save("fig3_efficiency.png")

    # ---- Fig 4 anomaly score distribution
    plt.figure(figsize=(8, 4))
    sns.histplot(scored["anomaly_score"], bins=60, color="#3b6fb6")
    plt.axvline(thr_m, color=PAL["Medium"], ls="--", label=f"Medium ≥ {thr_m:.1f}")
    plt.axvline(thr_h, color=PAL["High"], ls="--", label=f"High ≥ {thr_h:.1f}")
    plt.legend(); plt.xlabel("Anomaly score (0-100)")
    plt.title("Anomaly-score distribution and risk thresholds")
    save("fig4_score_dist.png")

    # ---- Fig 5 risk distribution by machine (top 20 by high share)
    share = pd.crosstab(scored["machine"], scored["risk"], normalize="index").mul(100)
    top = share.sort_values("High", ascending=False).head(20)[["Low", "Medium", "High"]]
    top.plot.bar(stacked=True, figsize=(11, 4), color=[PAL[c] for c in top.columns], width=.85)
    plt.ylabel("% of records"); plt.xlabel("Machine_ID"); plt.ylim(0, 100)
    plt.title("Risk mix of the 20 machines with the highest High-risk share")
    save("fig5_risk_by_machine.png")

    # ---- Fig 6 feature signature of High vs Low risk
    cols = p.feature_columns()
    sig = pd.DataFrame({"High": scored.loc[scored["risk"] == "High", cols].abs().mean(),
                        "Low": scored.loc[scored["risk"] == "Low", cols].abs().mean()})
    sig["ratio"] = sig["High"] / sig["Low"].replace(0, np.nan)
    sig = sig.sort_values("ratio")
    plt.figure(figsize=(8, 6))
    plt.barh(sig.index, sig["ratio"], color="#3b6fb6")
    plt.axvline(1, color="k", lw=.8)
    plt.xlabel("Mean |feature| in High-risk ÷ Low-risk records")
    plt.title("Which features drive High-risk scores")
    save("fig6_feature_signature.png")

    # ---- Fig 7 trend of the most escalating machine
    esc = p.escalation_table(scored)
    daily = p.daily_scores(scored)
    top_m = daily.groupby("machine")["score"].mean().sort_values(ascending=False).index[:3].tolist()
    esc_m = int(esc.iloc[0]["machine"])
    plt.figure(figsize=(10, 4))
    fleet = daily.groupby("day")["score"].mean()
    plt.plot(fleet.index, fleet.values, color="grey", lw=2, label="Fleet mean")
    for m in dict.fromkeys([esc_m] + top_m[:2]):
        d = daily[daily["machine"] == m]
        plt.plot(d["day"], d["score"].rolling(3, min_periods=1).mean(), lw=1.2, label=f"Machine {m}")
    plt.axhline(thr_m, color=PAL["Medium"], ls=":"); plt.axhline(thr_h, color=PAL["High"], ls=":")
    plt.ylabel("Daily mean anomaly score"); plt.legend(ncol=4, fontsize=8)
    plt.title("Temporal risk trend (3-day smoothed)")
    save("fig7_trend.png")

    # ---- Fig 8 simulated degradation episode
    rng = np.random.default_rng(7)
    t_cut = scored["ts"].quantile(p.TRAIN_FRAC)
    d, eps = p._ramp_episodes(raw, 1, 40, rng, t_cut)
    s = p.run_scoring(d, models, base)
    m, ix = eps[0]
    e = s.loc[ix]
    med = (e["anomaly_score"] >= thr_m).to_numpy()
    first = int(np.flatnonzero(med[:-1] & med[1:])[0])
    fail_t = e["ts"].iloc[-1]
    plt.figure(figsize=(10, 4))
    plt.plot(e["ts"], e["anomaly_score"], marker="o", ms=3, color="#3b6fb6")
    plt.axhline(thr_m, color=PAL["Medium"], ls="--", label="Medium threshold")
    plt.axhline(thr_h, color=PAL["High"], ls="--", label="High threshold")
    plt.axvline(e["ts"].iloc[first], color="k", ls=":", label="First alert")
    plt.axvline(fail_t, color="red", label="Simulated failure")
    lead = (fail_t - e["ts"].iloc[first]).total_seconds() / 3600
    plt.title(f"Simulated gradual degradation on machine {m}: early-warning lead time = {lead:.1f} h")
    plt.legend(fontsize=8); plt.ylabel("Anomaly score")
    save("fig8_degradation_episode.png")

    # ---- Fig 9 validation
    v = metrics
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    keys = ["roc_auc", "recall_medium_plus", "recall_high"]
    w = pd.DataFrame({"Obvious faults": [v["injection_obvious"][k] for k in keys],
                      "Subtle faults": [v["injection_subtle"][k] for k in keys]},
                     index=["ROC-AUC", "Recall\n(Medium+)", "Recall\n(High)"])
    w.plot.bar(ax=ax[0], rot=0, color=["#3b6fb6", "#9db7dd"]); ax[0].set_ylim(0, 1.05)
    ax[0].set_title("Injected-anomaly detection (held-out period)")
    dg = v["degradation"]
    ax[1].bar(["Median lead\n(Medium alert)", "25th pct lead", "Median lead\n(High alert)", "Episode length"],
              [dg["median_lead_h"], dg["p25_lead_h"], dg["median_lead_high_h"], dg["episode_span_h"]],
              color=["#3b6fb6", "#9db7dd", "#d64545", "#bbbbbb"])
    ax[1].set_ylabel("hours"); ax[1].set_title(f"Early-warning lead time ({dg['episodes']} simulated degradations)")
    fig.suptitle("Model validation")
    save("fig9_validation.png")

    # ---- Fig 10 post-maintenance
    pm = p.post_maintenance_effect(scored)
    plt.figure(figsize=(6, 4))
    plt.bar(["Before", "After"], [pm["score_pre"].mean(), pm["score_post"].mean()], color=["#9db7dd", "#3b6fb6"])
    plt.ylabel("Mean anomaly score"); plt.title(f"Pre/post maintenance ({len(pm):,} events)")
    save("fig10_post_maintenance.png")
    print("figures written:", sorted(f.name for f in FIG.iterdir()))


if __name__ == "__main__":
    main()
