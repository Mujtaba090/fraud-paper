"""Classic baselines on the same split and the same 100,000-row training sample (10% fraud, outliers kept)."""
import json, os, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import data

os.makedirs("results/runs", exist_ok=True)
df = data.load(); tr0, va, te = data.split_70_15_15(df)
for seed in (42, 7, 2026):
    tr = data.resample(tr0, 90_000, 10_000, seed)
    (xt, yt), (xv, yv), (xe, ye) = data.to_xy([tr, va, te], fit_on=tr)
    for name, m in {
        "logreg": LogisticRegression(max_iter=2000),
        "rf": RandomForestClassifier(200, n_jobs=1, random_state=seed),
        "xgb": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, n_jobs=1, random_state=seed),
    }.items():
        t = time.time(); m.fit(xt, yt)
        np.savez_compressed(f"results/runs/{name}_s{seed}.npz", yv=yv, pv=m.predict_proba(xv)[:, 1], yt=ye, pt=m.predict_proba(xe)[:, 1])
        json.dump(dict(config=name, seed=seed, seconds=round(time.time() - t, 1)), open(f"results/runs/{name}_s{seed}.json", "w"))
        print(name, seed, round(time.time() - t, 1), flush=True)
