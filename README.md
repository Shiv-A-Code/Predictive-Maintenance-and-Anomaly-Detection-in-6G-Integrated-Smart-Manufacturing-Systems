# Predictive Maintenance & Anomaly Detection in 6G-Integrated Smart Manufacturing

Implements the SRS end to end: baseline modelling -> feature engineering -> Isolation Forest + autoencoder ->
anomaly score (0-100) -> Low/Medium/High risk -> temporal escalation analysis -> KPIs -> Streamlit dashboard.

## Run
```bash
pip install -r requirements.txt
python src/pipeline.py        # trains, scores, validates (~35 s) -> outputs/, models/
python src/make_figures.py    # figures + EDA facts for the paper
python src/make_reports.py    # research paper + executive summary (reports/)
streamlit run app.py          # dashboard
python tests_smoke.py         # sanity checks
```
`outputs/scored.csv.gz` is pre-built, so the dashboard runs without re-training.

## Layout
| Path | Purpose |
|---|---|
| `src/pipeline.py` | Baselines, 21 features, models, scoring, risk classes, escalation/cascade, validation, KPIs |
| `src/analytics.py` | Dashboard helper functions (no Streamlit dependency) |
| `app.py` | Streamlit dashboard: 4 modules + machine selector, threshold sliders, time window, mode filter |
| `src/make_figures.py`, `src/make_reports.py` | Paper figures; Word deliverables |
| `outputs/` | scored data, metrics.json, eda.json, high_risk_machine_list.csv, escalation_table.csv, cascade_events.csv, figures |
| `reports/` | Research paper and executive summary (.docx) |

## Method notes
* Baselines and model fitting use only the first 60 % of the timeline; the last 40 % is held out for validation.
* Rolling features use previous records only (no look-ahead).
* Medium / High thresholds = 90th / 97th percentile of training scores; adjustable in the dashboard.
* The dataset has no failure labels, so validation uses anomaly injection and simulated gradual degradation
  (see paper section 3.6). The signals in the data are independent and uniform (max |corr| 0.008), so risk flags on
  the real records are statistical tail events, not confirmed faults.
* Downtime Prevention Index assumes a 70 % intervention success rate (`assumed_mitigation_rate`); replace with site data.
