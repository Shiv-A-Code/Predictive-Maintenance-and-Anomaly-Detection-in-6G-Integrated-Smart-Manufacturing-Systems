"""Quick sanity tests: python tests_smoke.py"""
import sys; sys.path.insert(0, "src")
import numpy as np, pipeline as p, analytics as an

df = p.load_raw()
assert df.isna().sum().sum() == 0 and df["ts"].is_monotonic_increasing is False  # sorted per machine, not globally
base = p.fit_baselines(p._add_ratio(df))
f = p.build_features(df.head(5000), base)
assert not f[p.feature_columns()].isna().any().any(), "NaN in features"
# no look-ahead: rolling deviation of a machine's first record must be neutral
first = f.groupby("machine").head(1)
assert (first["dev_temp"] == 0).all()
sc, m = an.load_all()
assert sc["anomaly_score"].between(0, 100).all()
assert set(sc["risk"].astype(str)) == {"Low", "Medium", "High"}
assert abs((sc["risk"] == "High").mean() - 0.03) < 0.01
print("all smoke tests passed")
