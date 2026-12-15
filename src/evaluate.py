"""Turn saved predictions into metrics, summary tables and figures. No training happens here."""
import glob, json, re
import numpy as np, pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
import data


def best_threshold(y, p):
    """Threshold with the highest F1 on the VALIDATION set."""
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-12)
    return float(th[np.argmax(f[:-1])])


def metrics(y, p, t):
    h = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, h).ravel()
    return dict(threshold=t, precision=precision_score(y, h, zero_division=0), recall=recall_score(y, h),
                f1=f1_score(y, h), mcc=matthews_corrcoef(y, h), auprc=average_precision_score(y, p),
                roc_auc=roc_auc_score(y, p), accuracy=(tp + tn) / len(y), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def collect():
    rows = []
    for f in sorted(glob.glob("results/runs/*.npz")):
        cfg, seed = re.match(r".*/(.+)_s(\d+)\.npz", f).groups()
        z = np.load(f)
        tuned = best_threshold(z["yv"], z["pv"])
        for mode, t in (("0.5", 0.5), ("tuned", tuned)):
            rows.append(dict(config=cfg, seed=int(seed), mode=mode, **metrics(z["yt"], z["pt"], t),
                             val_f1=f1_score(z["yv"], z["pv"] >= t), val_auprc=average_precision_score(z["yv"], z["pv"])))
    return pd.DataFrame(rows)


def extras(df):
    """Paired bootstrap (baseline@0.5 vs improved@tuned) and check without duplicate test rows."""
    d = data.load(); tr, _, te = data.split_70_15_15(d)
    seen = set(pd.util.hash_pandas_object(tr, index=False))
    new = ~pd.util.hash_pandas_object(te, index=False).isin(seen).to_numpy()
    L = lambda c, s: np.load(f"results/runs/{c}_s{s}.npz")
    out = dict(test_rows_duplicated_in_train=int((~new).sum()),
               test_frauds_duplicated_in_train=int((~new & (te.Class == 1).to_numpy()).sum()))
    seeds = sorted(df[df.config == "improved"].seed)
    T = {(r.config, r.seed): r.threshold for r in df[df["mode"] == "tuned"].itertuples()}
    y = L("baseline", seeds[0])["yt"]
    sys_ = {"baseline_0.5": [(L("baseline", s)["pt"], .5) for s in seeds],
            "baseline_tuned": [(L("baseline", s)["pt"], T["baseline", s]) for s in seeds],
            "improved_tuned": [(L("improved", s)["pt"], T["improved", s]) for s in seeds],
            "xgb_tuned": [(L("xgb", s)["pt"], T["xgb", s]) for s in seeds]}
    out["no_duplicates"] = {k: dict(f1=np.mean([f1_score(y[new], p[new] >= t) for p, t in v]),
                                    auprc=np.mean([average_precision_score(y[new], p[new]) for p, _ in v])) for k, v in sys_.items()}
    b = df[(df.config == "baseline") & (df["mode"] == "0.5")]      # same model, test set imagined at 50/50
    tpr, fpr = b.recall, b.fp / (b.fp + b.tn); pb = tpr / (tpr + fpr)
    out["balanced_view"] = dict(fpr=fpr.mean(), precision=pb.mean(), recall=tpr.mean(), f1=(2 * pb * tpr / (pb + tpr)).mean())
    rng = np.random.default_rng(0); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    B = {k: [] for k in sys_}
    for _ in range(1000):                                   # stratified bootstrap over test rows
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        for k, v in sys_.items():
            B[k].append([np.mean([f1_score(y[i], p[i] >= t) for p, t in v]), np.mean([average_precision_score(y[i], p[i]) for p, _ in v])])
    B = {k: np.array(v) for k, v in B.items()}
    ci = lambda a: [float(q) for q in np.percentile(a, [2.5, 97.5])]
    out["bootstrap_95ci"] = {k: dict(f1=ci(v[:, 0]), auprc=ci(v[:, 1])) for k, v in B.items()}
    for a, b in (("improved_tuned", "baseline_0.5"), ("improved_tuned", "baseline_tuned"), ("improved_tuned", "xgb_tuned")):
        dlt = B[a] - B[b]
        out["bootstrap_95ci"][f"{a} - {b}"] = dict(f1=ci(dlt[:, 0]), auprc=ci(dlt[:, 1]))
    return out


if __name__ == "__main__":
    df = collect(); df.to_csv("results/all_runs.csv", index=False)
    cols = ["threshold", "precision", "recall", "f1", "mcc", "auprc", "roc_auc", "accuracy", "tp", "fp", "fn", "val_f1", "val_auprc"]
    s = df.groupby(["config", "mode"])[cols].agg(["mean", "std"]); s.to_csv("results/summary.csv")
    pd.set_option("display.width", 220, "display.max_columns", 40)
    print(df.groupby(["config", "mode"])[cols].mean().round(3)); print(df.groupby(["config", "mode"])[cols].std().round(3))
    e = extras(df); json.dump(e, open("results/extra_checks.json", "w"), indent=1); print(json.dumps(e, indent=1))
