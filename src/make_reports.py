"""Build the research paper and executive summary (Word) from outputs/metrics.json, eda.json and figures."""
import json

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

import pipeline as p

FIG = p.OUT / "figures"
REP = p.ROOT / "reports"
REP.mkdir(exist_ok=True)
M = json.loads(p.METRICS_JSON.read_text())
E = json.loads((p.OUT / "eda.json").read_text())
PRIO = pd.read_csv(p.OUT / "high_risk_machine_list.csv")
ESC = pd.read_csv(p.OUT / "escalation_table.csv")

K, DG, IO, IS = M["kpis"], M["degradation"], M["injection_obvious"], M["injection_subtle"]
AB, CON, PM, TH = M["alert_burden"], M["consistency"], M["post_maintenance"], M["thresholds"]
pc = lambda x, d=1: f"{100 * x:.{d}f}%"


# ------------------------------------------------------------------ helpers
def new_doc():
    d = Document()
    for s in d.sections:
        s.left_margin = s.right_margin = Inches(1)
        s.top_margin = s.bottom_margin = Inches(0.9)
    st = d.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(11)
    st.paragraph_format.space_after = Pt(6)
    for name, size in (("Heading 1", 16), ("Heading 2", 13), ("Title", 24)):
        h = d.styles[name]
        h.font.name, h.font.size, h.font.bold = "Calibri", Pt(size), True
        h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
    return d


def para(d, text, bold=False, italic=False, size=None, align=None):
    pr = d.add_paragraph()
    r = pr.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align:
        pr.alignment = align
    return pr


def bullets(d, items):
    for it in items:
        pr = d.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            pr.add_run(it[0]).bold = True
            pr.add_run(it[1])
        else:
            pr.add_run(it)


def shade(cell, hex_):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hex_)
    tcPr.append(sh)


def table(d, header, rows, widths=None):
    t = d.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        c.paragraphs[0].add_run(h).bold = True
        shade(c, "DCE6F2")
    for r in rows:
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = str(v)
    for row in t.rows:
        for c in row.cells:
            for pr in c.paragraphs:
                pr.paragraph_format.space_after = Pt(2)
                for run in pr.runs:
                    run.font.size = Pt(9.5)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    d.add_paragraph()
    return t


def fig(d, name, caption, width=6.2):
    d.add_picture(str(FIG / name), width=Inches(width))
    d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(d, caption, italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER)


# ------------------------------------------------------------------ research paper
def paper():
    d = new_doc()
    d.add_paragraph("Predictive Maintenance and Anomaly Detection in 6G-Integrated Smart Manufacturing Systems",
                    style="Title")
    para(d, "Research paper: EDA, modelling, insights and recommendations", italic=True, size=12)
    para(d, f"Dataset: Thales Group Manufacturing ({E['rows']:,} records, {E['machines']} machines, "
            f"{E['start'][:10]} to {E['end'][:10]})", size=10)

    d.add_heading("Abstract", 1)
    para(d, "Machine failures in intelligent factories are rare but costly, and waiting for efficiency to degrade is "
            "often too late. This study builds a maintenance-centric early-warning system on 6G-enabled sensor "
            "telemetry. We learn per-machine, per-operation-mode baselines, engineer deviation, instability, "
            "error-escalation and maintenance-score-decay features, and score every record with an ensemble of an "
            "Isolation Forest and a neural autoencoder. Scores (0-100) map to Low, Medium and High maintenance-risk "
            "classes and feed a temporal escalation analysis, an inspection-priority list and a Streamlit dashboard. "
            f"Because the dataset contains no failure labels, validation uses held-out-period anomaly injection "
            f"(ROC-AUC {IO['roc_auc']:.2f} for obvious and {IS['roc_auc']:.2f} for subtle faults) and simulated gradual "
            f"degradations (all {DG['episodes']} episodes detected, median early-warning lead time "
            f"{DG['median_lead_h']:.1f} h). EDA also shows that the signals in this dataset are statistically "
            "independent and uniformly distributed, so the risk flags on the real records should be read as "
            "statistical tail events, not confirmed faults. We state this limitation openly and recommend "
            "calibrating on labelled failure history before operational use.")

    # 1 ------------------------------------------------------------------------
    d.add_heading("1. Introduction", 1)
    d.add_heading("1.1 Background and problem statement", 2)
    para(d, "In smart factories, failures are rare but extremely costly, and subtle sensor deviations usually "
            "appear before a breakdown. 6G connectivity provides real-time, high-volume machine data that allows a "
            "shift from reactive to predictive maintenance. Manufacturers nevertheless face unexpected breakdowns, "
            "high downtime cost and difficulty spotting early warning signals in noisy data. Fixed rule-based "
            "thresholds fail because normal behaviour differs by machine and operating mode, and early anomalies "
            "are subtle and multidimensional.")
    d.add_heading("1.2 Objectives", 2)
    bullets(d, ["Learn what is normal for each machine and operating mode.",
                "Detect rare combinations of sensor and error behaviour that are unseen in normal operation.",
                "Give every record an anomaly score and map it to a maintenance risk class.",
                "Track risk over time to find machines whose risk is escalating and to detect cascading patterns.",
                "Deliver KPIs and a live dashboard that support inspection prioritisation.",
                "Differ from efficiency classification: predict future machine-health risk, not current efficiency."])

    # 2 ------------------------------------------------------------------------
    d.add_heading("2. Data and exploratory analysis", 1)
    d.add_heading("2.1 Dataset", 2)
    para(d, f"The dataset holds {E['rows']:,} records from {E['machines']} machines over {E['days']} days "
            f"({E['start'][:16]} to {E['end'][:16]}). Each machine reports {E['records_per_machine_min']:,}-"
            f"{E['records_per_machine_max']:,} records, one roughly every {E['median_gap_min']:.0f} minutes. "
            f"There are {E['missing']} missing values and {E['duplicates']} duplicate rows. Date and Timestamp were "
            "combined into a single datetime and records were sorted by machine and time.")
    table(d, ["Field", "Role in this project"], [
        ["Machine_ID", "Grouping key for per-machine baselines (50 machines)"],
        ["Operation_Mode", "Active / Idle / Maintenance; second baseline key and dashboard filter"],
        ["Temperature_C, Vibration_Hz, Power_Consumption_kW", "Core condition-monitoring signals"],
        ["Network_Latency_ms, Packet_Loss_%", "6G communication health signals"],
        ["Quality_Control_Defect_Rate_%, Production_Speed_units_per_hr", "Process outcome signals"],
        ["Error_Rate_%", "Operational errors; basis of escalation features"],
        ["Predictive_Maintenance_Score", "Provided AI maintenance readiness score; basis of decay features"],
        ["Efficiency_Status", "High / Medium / Low label; used only to check consistency, not as a training target"]],
        widths=[2.6, 3.9])

    d.add_heading("2.2 Key EDA findings", 2)
    fig(d, "fig1_distributions.png", "Figure 1. Distributions of all nine signals.")
    para(d, "Every signal is close to uniformly distributed inside a fixed range (for example temperature 30-90 °C, "
            "vibration 0.1-5.0 Hz, power 1.5-10 kW, error rate 0-15 %, maintenance score 0-1). There are no long "
            "tails or sensor dropouts.")
    fig(d, "fig2_correlation.png", "Figure 2. Correlation matrix of raw signals.", width=5.0)
    para(d, f"The largest absolute pairwise correlation is {E['max_abs_corr']:.3f}, so the signals are effectively "
            "independent. Physical relationships that real equipment shows (temperature with power, vibration with "
            "error rate) are not present.")
    mm = E["mode_means"]
    para(d, f"Operation mode does not change signal levels: mean temperature is {mm['Active']['temp']}, "
            f"{mm['Idle']['temp']} and {mm['Maintenance']['temp']} °C in Active, Idle and Maintenance mode. Machine-"
            f"to-machine differences are also tiny (the coefficient of variation of machine means is at most "
            f"{max(E['machine_mean_cv'].values()) * 100:.1f}%). Per-machine and per-mode baselines are therefore "
            "implemented as the SRS requires, but they add little separation on this particular dataset.")
    fig(d, "fig3_efficiency.png", "Figure 3. Efficiency_Status versus error rate, and class balance.")
    para(d, f"Efficiency_Status is heavily imbalanced (Low {pc(E['efficiency_share']['Low'])}, Medium "
            f"{pc(E['efficiency_share']['Medium'])}, High {pc(E['efficiency_share']['High'])}). Error rate bounds the "
            "label (High records never exceed 2 % errors, Medium never exceed 5 %), but Low spans the whole 0-15 % "
            "range, so the label is only loosely tied to the measured signals.")
    d.add_heading("2.3 What the EDA means for the project", 2)
    bullets(d, [
        ("No failure labels. ", "The data has no breakdown event, so supervised failure prediction is impossible and "
                                "unsupervised anomaly detection is the right choice, as the SRS specifies."),
        ("Independent signals. ", "Anomalies must be defined as rare multivariate combinations and sudden or "
                                  "trending departures from a machine's own history, not as known physical patterns."),
        ("Honest interpretation. ", "Because the records look like independent random draws, the tail of the anomaly "
                                    "score is a statistical tail. It cannot be proven to be true degradation.")])

    # 3 ------------------------------------------------------------------------
    d.add_heading("3. Methodology", 1)
    d.add_heading("3.1 Baseline behaviour modelling", 2)
    para(d, f"To avoid leakage, baselines use only the first {int(p.TRAIN_FRAC * 100)}% of the timeline "
            f"(up to {M['train_cutoff'][:16]}). For each Machine_ID x Operation_Mode pair we store the mean and "
            "standard deviation of every signal; pairs with fewer than 30 records fall back to the machine-level "
            "baseline. Each record receives a z-score against its own machine-and-mode baseline, which captures the "
            "normal ranges of temperature, vibration, power and error patterns.")
    d.add_heading("3.2 Feature engineering", 2)
    table(d, ["Feature group", "Definition", "Count"], [
        ["Baseline deviation", "z-score of each signal and of the vibration/power ratio versus machine+mode baseline", "10"],
        ["Rolling deviation", f"(value - mean of previous {p.ROLL_W} records) / std of previous {p.ROLL_W} records for "
                              "temperature, vibration, power, error rate, maintenance score (no look-ahead)", "5"],
        ["Vibration-to-power instability", "Ratio vibration / (power + 0.5); rolling coefficient of variation over 10 records", "1"],
        ["Error escalation", "5-record mean minus 20-record mean; share of rising steps in last 6; current rising streak", "3"],
        ["Maintenance-score decay", "5-record mean minus 20-record mean; sum of recent score drops over 5 records", "2"]],
        widths=[1.7, 4.2, 0.6])
    para(d, f"In total {M['n_features']} features feed the models. Warm-up rows (the start of each machine's series) "
            "are set to neutral values.")
    d.add_heading("3.3 Anomaly detection and scoring", 2)
    bullets(d, [
        ("Isolation Forest: ", "300 trees, 512 samples per tree. Records that are isolated with few random splits "
                               "are rare combinations of behaviour."),
        ("Autoencoder (optional deep-learning variant): ", "a 21-16-8-16-21 neural network trained to reconstruct "
                                                           "pseudo-normal records only (the lowest 90% of Isolation "
                                                           "Forest scores). Large reconstruction error means behaviour "
                                                           "unseen in normal operation."),
        ("Ensemble anomaly score: ", "each model's raw score is converted to its percentile within the training "
                                     "period; the final score is 100 x the average of the two percentiles. "
                                     "Higher means more abnormal.")])
    d.add_heading("3.4 Risk classification", 2)
    para(d, f"Medium risk (early warning) starts at score {TH['medium']:.1f}, the 90th percentile of training scores. "
            f"High risk (urgent maintenance) starts at {TH['high']:.1f}, the 97th percentile. Everything below is Low "
            "risk (normal). Both thresholds are adjustable in the dashboard. Machine-level risk uses the share of "
            "High records in the last 48 h (10% or more is High, 5% or more is Medium; about 3% is expected by "
            "chance).")
    d.add_heading("3.5 Temporal risk-escalation analysis", 2)
    bullets(d, [
        "Daily mean anomaly score per machine, and the ordinary-least-squares slope over the last 7 days. A machine "
        "is flagged as escalating when its slope is at least 1.5 standard deviations above the fleet and positive.",
        "Cascade signature on one machine: three or more consecutive High-risk records.",
        "Fleet cascade: 6-hour windows in which the number of distinct High-risk machines is more than 3 standard "
        "deviations above its average.",
        "Post-maintenance comparison: mean score, error rate and maintenance score in the 10 non-maintenance "
        "records before and after each Maintenance-mode record."])
    d.add_heading("3.6 Validation design", 2)
    para(d, "Without failure labels, accuracy cannot be measured directly. We therefore used four checks, all on the "
            "held-out last 40% of the timeline unless stated:")
    bullets(d, [
        "Anomaly injection: 2% of held-out records were overwritten with obvious faults (several signals far "
        "outside normal range) or subtle faults (temperature 88-95 °C and error rate 14-17 % only).",
        f"Degradation simulation: {DG['episodes']} episodes of {DG['episode_len_records']} consecutive records in which "
        "temperature (+25 °C), vibration (+2.5 Hz), power (+3.5 kW) and error rate (+9 points) rise linearly and the "
        "maintenance score falls by 0.6, ending in a simulated failure. Lead time is the time from the first two "
        "consecutive Medium-or-higher records to the failure.",
        "Alert burden on the real held-out records.",
        "Consistency with the dataset's own Efficiency_Status label, and stability of the Isolation Forest across "
        "random seeds."])

    # 4 ------------------------------------------------------------------------
    d.add_heading("4. Results", 1)
    d.add_heading("4.1 Anomaly scores and risk classes", 2)
    fig(d, "fig4_score_dist.png", "Figure 4. Score distribution with Medium and High thresholds.", width=5.6)
    rd = K["risk_distribution"]
    para(d, f"Over all records, {pc(rd['Low'])} are Low risk, {pc(rd['Medium'])} Medium and {pc(rd['High'])} High. "
            f"On the held-out period the High share is {pc(AB['high_share_test'], 2)} and Medium-or-higher is "
            f"{pc(AB['medium_plus_share_test'], 2)}, matching the design quantiles, which shows the thresholds "
            f"transfer to unseen data. This equals about {AB['high_per_machine_week']:.1f} High records per machine "
            "per week, a figure operations teams should weigh against inspection capacity.")
    fig(d, "fig5_risk_by_machine.png", "Figure 5. Risk mix of the machines with the highest High-risk share.")
    fig(d, "fig6_feature_signature.png", "Figure 6. Mean absolute feature value in High versus Low risk records.", width=5.3)
    para(d, "High-risk records are characterised by joint deviation across many features rather than by one extreme "
            "sensor, which is the multidimensional behaviour a single-threshold rule would miss.")

    d.add_heading("4.2 Validation", 2)
    fig(d, "fig9_validation.png", "Figure 7. Injection test and early-warning lead time.")
    table(d, ["Test (held-out period)", "ROC-AUC", "PR-AUC", "Recall Medium+", "Recall High", "Precision High"], [
        ["Obvious injected faults", f"{IO['roc_auc']:.3f}", f"{IO['pr_auc']:.3f}", pc(IO['recall_medium_plus']),
         pc(IO['recall_high']), pc(IO['precision_high'])],
        ["Subtle injected faults", f"{IS['roc_auc']:.3f}", f"{IS['pr_auc']:.3f}", pc(IS['recall_medium_plus']),
         pc(IS['recall_high']), pc(IS['precision_high'])]])
    para(d, "Obvious faults are ranked far above normal behaviour (ROC-AUC above 0.9), with about three quarters "
            "caught at Medium or higher. Subtle faults are only moderately separable (ROC-AUC about 0.74), and most "
            "are missed at the High threshold. Precision is limited by the 2% fault prevalence: the 3% of normal records "
            "that exceed the High threshold by design produce false alarms.")
    fig(d, "fig8_degradation_episode.png", "Figure 8. One simulated degradation episode with first alert and failure.")
    para(d, f"All {DG['episodes']} simulated degradations were detected before failure. Median lead time was "
            f"{DG['median_lead_h']:.1f} h (25th percentile {DG['p25_lead_h']:.1f} h) out of an average episode length "
            f"of {DG['episode_span_h']:.1f} h, and every warning came at least 2 h ahead. These figures reflect strong, "
            "monotonic degradation (temperature +25 °C over the episode); real faults that are weaker or "
            "intermittent will be detected later or not at all, as the subtle-fault test shows.")
    para(d, f"Stability: re-training the Isolation Forest with different seeds gives a rank correlation of "
            f"{M['stability_spearman_if']['min']:.3f} or higher with the production model, so scores are reproducible.")
    para(d, f"Consistency with labels: the anomaly score has an AUC of only {CON['auc_vs_low_efficiency']:.2f} against "
            f"Low efficiency and {CON['auc_vs_error_rate_top10']:.2f} against the top-10% error rate. This is expected: "
            "the anomaly score measures abnormal behaviour, not efficiency, and the dataset's efficiency label is only "
            "loosely related to the signals. It confirms the project is not a repackaged efficiency classifier.")

    d.add_heading("4.3 Temporal risk escalation", 2)
    fig(d, "fig7_trend.png", "Figure 9. Daily anomaly-score trend for the fleet and selected machines.")
    top = ESC[ESC["escalating"]]
    names = ", ".join(str(int(x)) for x in top["machine"]) if len(top) else "none"
    para(d, f"In the final 7 days {K['escalating_machines']} machines meet the escalation rule (machines {names}). "
            f"With 50 machines and a threshold of 1.5 standard deviations, about 3 machines would be flagged by chance "
            f"alone in independent data, so these flags are watch-list entries, not diagnoses. "
            f"{K['cascade_runs']} runs of three or more consecutive High records were found "
            f"(longest {int(pd.read_csv(p.OUT / 'cascade_events.csv')['length'].max())}); overlapping rolling-window "
            f"features make consecutive scores correlated, so cascade runs are far more frequent than independent "
            f"records would give. Only {K['fleet_cascade_buckets']} 6-hour window shows a fleet-wide cascade.")
    fig(d, "fig10_post_maintenance.png", "Figure 10. Anomaly score before and after maintenance events.", width=4.2)
    para(d, f"Across {PM['events']:,} Maintenance-mode events the mean anomaly score changes by "
            f"{PM['mean_score_delta']:+.2f} points, error rate by {PM['mean_err_delta']:+.3f} points and maintenance "
            f"score by {PM['mean_pm_delta']:+.4f}. There is no measurable post-maintenance improvement, consistent "
            "with the independence found in EDA. In real data this comparison is the natural test of whether "
            "maintenance actually resets machine health.")

    d.add_heading("4.4 Key performance indicators", 2)
    table(d, ["KPI", "Value", "How it is computed"], [
        ["Anomaly Score", f"Mean {K['mean_anomaly_score']:.1f}; High from {TH['high']:.1f}", "Percentile-ensemble of Isolation Forest and autoencoder, 0-100"],
        ["Maintenance Risk Level", f"Low {pc(rd['Low'])} / Medium {pc(rd['Medium'])} / High {pc(rd['High'])}", "Score thresholds at 90th and 97th training percentile"],
        ["High-Risk Machine List", f"{K['p1_machines_now']} P1 machines now (see Section 5)", "Priority index = 50% recent score + 30% escalation slope + 20% High share"],
        ["Early Warning Lead Time", f"Median {DG['median_lead_h']:.1f} h", "Simulated degradations; first 2 consecutive Medium+ records to failure"],
        ["Downtime Prevention Index", f"{pc(K['downtime_prevention_index'], 0)} warned at least 2 h ahead; est. {pc(K['avoided_breakdown_share'], 0)} avoided",
         f"Warned share x assumed {pc(K['assumed_mitigation_rate'], 0)} intervention success (an assumption to be replaced with site data)"]],
        widths=[1.6, 2.4, 2.5])

    # 5 ------------------------------------------------------------------------
    d.add_heading("5. Dashboard and priority list", 1)
    para(d, "The Streamlit application (app.py) implements the four required modules with a machine selector, "
            "risk-threshold sliders, time-window selector and operation-mode filter:")
    bullets(d, [("Predictive Maintenance Overview: ", "risk distribution, count of high-risk assets, P1 machines, escalating machines."),
                ("Machine Anomaly Dashboard: ", "per-machine anomaly score trend and sensor deviation (sigma) plots."),
                ("Maintenance Alert Panel: ", "inspection priority table with recommended actions and a High-risk alert feed that names the top deviating sensors."),
                ("Historical Risk Analysis: ", "risk-escalation heatmap, fastest-rising machines, cascade signatures, pre/post-maintenance comparison.")])
    para(d, "Current top inspection priorities (final days of the dataset):")
    rows = [[int(r["rank"]), int(r["machine"]), r["tier"], f"{r['priority_index']:.0f}", f"{r['recent_score']:.1f}",
             f"{100 * r['high_share']:.0f}%", "yes" if r["escalating"] else "no"] for _, r in PRIO.head(8).iterrows()]
    table(d, ["Rank", "Machine", "Tier", "Priority idx", "Recent score", "High share", "Escalating"], rows)

    # 6 ------------------------------------------------------------------------
    d.add_heading("6. Discussion and limitations", 1)
    bullets(d, [
        ("No ground-truth failures. ", "Detection quality is shown on injected and simulated faults, which are "
                                       "plausible but artificial. Real accuracy, precision and lead time are unknown."),
        ("Percentile thresholds fix the alert rate. ", "About 3% High and 10% Medium-or-higher is a design choice; it "
                                                       "does not mean 3% of records are faulty."),
        ("Synthetic-looking data. ", "Independent uniform signals mean the baselines and temporal features cannot show "
                                     "their full value here; they are built for data where behaviour differs by machine "
                                     "and mode and drifts before failures."),
        ("Lead-time optimism. ", "The simulated degradation is strong and linear; the 100% detection and 16.7 h "
                                 "lead are upper-end estimates."),
        ("Autoencoder scope. ", "A compact scikit-learn network was used; a deeper or sequence model (LSTM) could "
                                "be tested on real data.")])

    # 7 ------------------------------------------------------------------------
    d.add_heading("7. Recommendations", 1)
    bullets(d, [
        ("Collect failure and maintenance-work-order labels ", "for at least several months, then re-calibrate thresholds "
                                                               "and measure true precision, recall and lead time."),
        ("Run in shadow mode first. ", "Compare alerts with technician findings for 4-8 weeks before using them to "
                                       "schedule work."),
        ("Set thresholds by inspection capacity. ", f"With {AB['high_per_machine_week']:.1f} High alerts per machine per "
                                                   "week at default settings, raise the High threshold or require "
                                                   "consecutive alerts if teams are overloaded."),
        ("Prioritise P1 machines and escalating machines ", "from the dashboard for inspection within 4 h and 24 h respectively."),
        ("Verify sensor and network health. ", "Latency and packet loss are modelled as signals; sustained deviations may "
                                               "point to the 6G link rather than the machine."),
        ("Retrain monthly ", "and monitor score drift; keep baselines per machine and mode as fleets and modes change."),
        ("Track the post-maintenance comparison ", "as a quality measure of maintenance work.")])

    # 8 ------------------------------------------------------------------------
    d.add_heading("8. Conclusion", 1)
    para(d, "The project delivers a complete preventive-intelligence pipeline: per-machine baselines, engineered "
            "degradation features, an Isolation Forest and autoencoder ensemble, calibrated risk classes, temporal "
            "escalation analysis, KPIs and an interactive dashboard. Unlike efficiency classification, it targets "
            "future machine-health risk. On synthetic faults and degradations it warns hours before failure, while the "
            "EDA shows that the supplied data has no real degradation structure to validate against. The system is "
            "ready for a labelled pilot, which is the necessary next step before operational decisions rely on it.")

    d.add_heading("Appendix: reproducibility", 1)
    para(d, "python src/pipeline.py (train, score, validate), python src/make_figures.py, python src/make_reports.py, "
            "streamlit run app.py. Random seed 42; scikit-learn Isolation Forest and MLPRegressor.")
    d.save(REP / "Research_Paper_Predictive_Maintenance_6G.docx")


# ------------------------------------------------------------------ executive summary
def summary():
    d = new_doc()
    d.add_heading("Executive Summary", 1)
    para(d, "Predictive Maintenance and Anomaly Detection in 6G-Integrated Smart Manufacturing", bold=True, size=13)
    para(d, "Prepared for government stakeholders", italic=True, size=10)

    d.add_heading("Purpose", 2)
    para(d, "Unplanned machine breakdowns are costly, and by the time efficiency drops it is usually too late. This "
            "project uses real-time 6G sensor data to spot abnormal machine behaviour early, so that inspections happen "
            "before a failure, not after.")

    d.add_heading("What was built", 2)
    bullets(d, ["A model that learns normal behaviour for each of 50 machines and each operating mode, and scores "
                "every reading from 0 (normal) to 100 (highly abnormal).",
                "A three-level risk rating: Low (normal), Medium (early warning), High (urgent inspection).",
                "A live dashboard that shows which machines to inspect first, which are getting worse over time, "
                "and what is driving each alert."])

    d.add_heading("Headline results", 2)
    table(d, ["Measure", "Result"], [
        ["Records analysed", f"{E['rows']:,} readings, {E['machines']} machines, {E['days']} days"],
        ["Fleet risk mix (share of all readings)", f"Low {pc(K['risk_distribution']['Low'], 0)}, Medium {pc(K['risk_distribution']['Medium'], 0)}, High {pc(K['risk_distribution']['High'], 0)}"],
        ["Machines needing inspection within 4 h", f"{K['p1_machines_now']} (listed in the dashboard)"],
        ["Machines with rising risk, last 7 days", f"{K['escalating_machines']}"],
        ["Obvious faults detected (test)", f"{pc(IO['recall_medium_plus'], 0)} flagged Medium or higher; ranking quality {IO['roc_auc']:.2f} (1.0 = perfect)"],
        ["Subtle faults detected (test)", f"{pc(IS['recall_medium_plus'], 0)} flagged Medium or higher; ranking quality {IS['roc_auc']:.2f}"],
        ["Early-warning time in simulated wear-out", f"All {DG['episodes']} cases flagged; median {DG['median_lead_h']:.0f} hours before simulated failure"],
        ["Estimated breakdowns avoidable", f"up to {pc(K['avoided_breakdown_share'], 0)} in the simulation, assuming {pc(K['assumed_mitigation_rate'], 0)} of warnings lead to a successful fix"]],
        widths=[2.6, 3.9])

    d.add_heading("Important caution", 2)
    para(d, "The supplied data contains no recorded breakdowns, and its sensor readings behave like independent random "
            "values with no machine-to-machine or mode-to-mode differences. Accuracy was therefore tested on faults "
            "inserted artificially, and the early-warning times are best-case estimates. Alerts on the real readings "
            "show unusual behaviour, not confirmed faults. About 3% of readings are rated High by design.")

    d.add_heading("Recommended next steps", 2)
    bullets(d, [
        "Approve a 4-8 week pilot in shadow mode on a few production lines, comparing alerts with technician findings.",
        "Start recording breakdowns and maintenance work orders so thresholds and the lead-time estimate can be based on evidence.",
        "Set alert levels to match the number of inspections crews can handle (default: about 6 High alerts per machine per week).",
        "Review the inspection-priority list daily and inspect P1 machines within 4 hours and P2 within 24 hours.",
        "Check the 6G link when latency or packet loss deviates for long periods, as the cause may be the network and not the machine.",
        "Retrain the model monthly and report the Downtime Prevention Index as a standing performance measure."])

    d.add_heading("Expected value", 2)
    para(d, "If the pilot confirms the simulated performance, planned inspections can replace emergency repairs on the "
            "machines that matter most, reducing downtime and maintenance cost and supporting a shift to predictive "
            "maintenance across 6G-enabled factories.")
    d.save(REP / "Executive_Summary_Government_Stakeholders.docx")


if __name__ == "__main__":
    paper()
    summary()
    print("reports written")
