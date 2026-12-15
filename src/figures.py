"""Draw every figure of the paper from saved results:  python src/figures.py"""
import glob, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_curve
import data

NAVY, TEAL, RED, GREY, SOFT = "#1F3A5F", "#1B8A7A", "#C8452F", "#8A94A0", "#EEF2F6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9AA3AD", "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": False})
OUT = "results/figures/"
SEEDS = (42, 7, 2026)


def save(fig, n):
    fig.savefig(OUT + n, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)


def box(ax, x, y, w, h, t, fc=SOFT, ec=NAVY, tc="#1b2430", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=tc, weight="bold" if bold else "normal")


def arrow(ax, a, b):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="#55606c", lw=1.3))


def fig_dataset(df):
    f, ax = plt.subplots(1, 3, figsize=(9, 2.9))
    n = df.Class.value_counts().sort_index()
    b = ax[0].bar(["Legitimate", "Fraud"], n, color=[NAVY, RED], width=.55); ax[0].set_yscale("log"); ax[0].set_ylim(1e2, 1.5e6)
    ax[0].bar_label(b, [f"{v:,}" for v in n]); ax[0].set_title("Transactions (log scale)")
    for a, c in zip(ax[1:], ("V12", "V14")):
        bp = a.boxplot([df[df.Class == k][c] for k in (0, 1)], tick_labels=["Legitimate", "Fraud"], patch_artist=True, widths=.5,
                       flierprops=dict(marker=".", ms=2, alpha=.3, mec=GREY), medianprops=dict(color="white", lw=1.6))
        for p, col in zip(bp["boxes"], (NAVY, RED)): p.set(facecolor=col, edgecolor=col)
        a.set_title(f"Feature {c} by class")
    f.tight_layout(); save(f, "fig1_dataset.png")


def fig_workflow():
    f, ax = plt.subplots(figsize=(9, 3.5)); ax.set(xlim=(0, 18), ylim=(0, 7)); ax.axis("off")
    def row(y, title, steps, hot, col):
        ax.text(0.1, y + 1.75, title, fontsize=10, weight="bold", color=col)
        w, g = 3.05, .65
        for i, s in enumerate(steps):
            x = .1 + i * (w + g); h = i in hot
            box(ax, x, y, w, 1.4, s, fc=col if h else SOFT, ec=col, tc="white" if h else "#1b2430", fs=8.8, bold=h)
            if i: arrow(ax, (x - g, y + .7), (x, y + .7))
    row(4.3, "Protocol A (paper-style): the split comes last, so copies leak into the test set",
        ["All data\n284,807 rows", "Balance 50/50\n(repeat fraud)", "Remove IQR\noutliers", "Split\n70/15/15", "Balanced test set\n(threshold 0.5)"], {3}, RED)
    row(.7, "Our protocol: the split comes first, the test set stays untouched",
        ["All data\n284,807 rows", "Split\n70/15/15", "Resample\ntraining part only", "Train, then tune\non validation", "Real-ratio test\n(74 frauds)"], {1}, TEAL)
    save(f, "fig2_workflow.png")


def fig_arch():
    f, ax = plt.subplots(figsize=(9, 4.9)); ax.set(xlim=(0, 18), ylim=(0, 10)); ax.axis("off")
    def col(x, title, c, steps, changed):
        ax.text(x + 3.9, 9.55, title, ha="center", fontsize=10.5, weight="bold", color=c)
        for i, s in enumerate(steps):
            y = 8.0 - i * 1.5; h = i in changed
            box(ax, x, y, 7.8, 1.05, s, fc=TEAL if h else SOFT, ec=c, tc="white" if h else "#1b2430", fs=8.8, bold=h)
            if i: arrow(ax, (x + 3.9, y + 1.5), (x + 3.9, y + 1.05))
    mid = "2 × Transformer encoder block\n4-head self-attention + feed-forward (64)"
    col(.4, "Baseline (18,241 weights)", NAVY,
        ["30 features (Time, V1–V28, Amount)", "One shared Dense(32) for all features\n+ fixed random position offset", mid,
         "Global average pooling → Dense(32, ReLU)", "Sigmoid → fraud probability", "Decision threshold fixed at 0.5"], set())
    col(9.8, "Improved (20,097 weights)", TEAL,
        ["30 features (Time, V1–V28, Amount)", "Feature tokenizer: own trainable weight\nand bias vector for every feature", mid,
         "Global average pooling → Dense(32, ReLU)", "Sigmoid → fraud probability", "Decision threshold tuned on validation F1"], {1, 5})
    save(f, "fig3_architecture.png")


def hist(c, s): return json.load(open(f"results/runs/{c}_s{s}.json"))["history"]


def fig_curves():
    f, ax = plt.subplots(1, 3, figsize=(9.6, 3))
    for a, c, t, col in ((ax[0], "baseline", "Baseline: loss", NAVY), (ax[1], "improved", "Improved: loss", TEAL)):
        for i, s in enumerate(SEEDS):
            h = hist(c, s); e = range(1, len(h["loss"]) + 1)
            a.plot(e, h["loss"], color=GREY, lw=1.3, ls="--", label="training" if not i else None)
            a.plot(e, h["val_loss"], color=col, lw=1.6, label="validation" if not i else None)
        a.set(title=t, xlabel="Epoch", yscale="log"); a.legend()
    for c, col, lab in (("baseline", NAVY, "baseline"), ("improved", TEAL, "improved")):
        for i, s in enumerate(SEEDS):
            h = hist(c, s); ax[2].plot(range(1, len(h["val_auprc"]) + 1), h["val_auprc"], color=col, lw=1.6, label=lab if not i else None)
    ax[2].set(title="Validation AUPRC", xlabel="Epoch", ylim=(0, 1)); ax[2].legend(loc="lower right")
    f.tight_layout(); save(f, "fig4_training_curves.png")


def fig_pr(df):
    f, ax = plt.subplots(figsize=(5.6, 3.9)); grid = np.linspace(0, 1, 200)
    for c, col, lab in (("baseline", NAVY, "Baseline Transformer"), ("improved", TEAL, "Improved Transformer"), ("xgb", GREY, "XGBoost")):
        cur = []
        for s in SEEDS:
            z = np.load(f"results/runs/{c}_s{s}.npz"); p, r, _ = precision_recall_curve(z["yt"], z["pt"]); cur.append(np.interp(grid, r[::-1], p[::-1]))
        m = df[(df.config == c) & (df["mode"] == "tuned")]
        ax.plot(grid, np.mean(cur, 0), color=col, lw=2, label=f"{lab} (AUPRC {m.auprc.mean():.3f})")
        ax.plot(m.recall.mean(), m.precision.mean(), "o", color=col, ms=7, mec="white")
    m = df[(df.config == "baseline") & (df["mode"] == "0.5")]
    ax.plot(m.recall.mean(), m.precision.mean(), "X", color=RED, ms=10, mec="white", label="Baseline at fixed threshold 0.5")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.02), ylim=(0, 1.03)); ax.legend(loc="lower left", fontsize=8.5)
    save(f, "fig5_pr_curves.png")


def fig_ablation(df):
    cs = ["baseline", "no_iqr", "ratio10", "improved"]; lab = ["Baseline", "+ keep\noutliers", "+ 10% fraud\nin training", "+ feature tokenizer\n(= improved)"]
    f, ax = plt.subplots(figsize=(7.4, 3.4)); x = np.arange(4)
    for k, (mode, col, l) in enumerate((("0.5", GREY, "threshold 0.5"), ("tuned", TEAL, "threshold tuned on validation"))):
        g = [df[(df.config == c) & (df["mode"] == mode)].f1 for c in cs]
        b = ax.bar(x + (k - .5) * .38, [v.mean() for v in g], .36, color=col, label=l)
        ax.bar_label(b, fmt="%.3f", label_type="center", color="white", fontsize=9, weight="bold")
        for i, v in enumerate(g): ax.plot([x[i] + (k - .5) * .38] * len(v), v, "o", ms=3.5, color="#1b2430", mec="white", mew=.5)
    ax.set_xticks(x, lab); ax.set(ylabel="Test F1-score", ylim=(0, 1.0)); ax.legend(ncol=2, loc="upper left"); save(f, "fig6_ablation.png")


def fig_cm(df):
    f, ax = plt.subplots(1, 2, figsize=(7.4, 3))
    for a, c, mode, t, col in ((ax[0], "baseline", "0.5", "Baseline (threshold 0.5)", "Blues"), (ax[1], "improved", "tuned", "Improved (tuned threshold)", "BuGn")):
        r = df[(df.config == c) & (df["mode"] == mode) & (df.seed == 42)].iloc[0]; m = np.array([[r.tn, r.fp], [r.fn, r.tp]], float)
        a.imshow(m / m.sum(1, keepdims=True), cmap=col, vmin=0, vmax=1.15)
        for i in range(2):
            for j in range(2): a.text(j, i, f"{int(m[i, j]):,}", ha="center", va="center", fontsize=13, weight="bold", color="white" if m[i, j] / m[i].sum() > .55 else "#1b2430")
        a.set_xticks([0, 1], ["Legitimate", "Fraud"]); a.set_yticks([0, 1], ["Legitimate", "Fraud"]); a.set(title=t, xlabel="Predicted", ylabel="Actual")
        for s in a.spines.values(): s.set_visible(False)
        a.tick_params(length=0)
    f.tight_layout(); save(f, "fig7_confusion.png")


def fig_errors(df, d):
    _, _, te = data.split_70_15_15(d); hit = np.zeros(len(te))
    for s in SEEDS:
        z = np.load(f"results/runs/improved_s{s}.npz"); t = df[(df.config == "improved") & (df["mode"] == "tuned") & (df.seed == s)].threshold.iloc[0]
        assert (z["yt"] == te.Class.to_numpy()).all(); hit += z["pt"] >= t
    te = te.assign(hit=hit); fr = te[te.Class == 1]; leg = te[te.Class == 0].sample(4000, random_state=0)
    f, ax = plt.subplots(figsize=(5.8, 3.7)); ax.scatter(leg.V14, leg.V12, s=5, color="#C9D0D8", label="Legitimate (sample of 4,000)")
    c, m = fr[fr.hit == 3], fr[fr.hit == 0]; p = fr[(fr.hit > 0) & (fr.hit < 3)]
    ax.scatter(c.V14, c.V12, s=26, color=TEAL, ec="white", lw=.5, label=f"Fraud caught by all 3 seeds ({len(c)})")
    if len(p): ax.scatter(p.V14, p.V12, s=30, color="#D99A2B", marker="s", ec="white", lw=.5, label=f"Fraud caught by some seeds ({len(p)})")
    ax.scatter(m.V14, m.V12, s=38, color=RED, marker="X", ec="white", lw=.5, label=f"Fraud missed by all 3 seeds ({len(m)})")
    ax.set(xlabel="V14", ylabel="V12"); ax.legend(fontsize=8, loc="upper left"); save(f, "fig8_errors.png")
    r = dict(caught_all=len(c), some=len(p), missed_all=len(m), caught_median_V14=float(c.V14.median()), missed_median_V14=float(m.V14.median()),
             caught_median_V12=float(c.V12.median()), missed_median_V12=float(m.V12.median()), legit_median_V14=float(te[te.Class == 0].V14.median()),
             caught_median_amount=float(c.Amount.median()), missed_median_amount=float(m.Amount.median()),
             legit_flagged_by_all=int(((te.Class == 0) & (te.hit == 3)).sum()))
    json.dump(r, open("results/error_analysis.json", "w"), indent=1); print(r)


if __name__ == "__main__":
    import sys
    d = data.load(); fig_dataset(d); fig_workflow(); fig_arch()
    if "static" not in sys.argv:
        df = pd.read_csv("results/all_runs.csv", dtype={"mode": str})
        fig_curves(); fig_pr(df); fig_ablation(df); fig_cm(df); fig_errors(df, d)
