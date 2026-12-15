"""Data loading, leak-free splitting and the training-set samplers."""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

CSV = os.environ.get("CREDITCARD_CSV", "data/creditcard.csv")
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
SPLIT_SEED = 42


def load():
    df = pd.read_csv(CSV)
    assert df.shape == (284807, 31) and int(df["Class"].sum()) == 492
    return df


def split_70_15_15(df, seed=SPLIT_SEED):
    tr, rest = train_test_split(df, test_size=0.30, stratify=df["Class"], random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=rest["Class"], random_state=seed)
    return tr, va, te


def resample(df, n_legit, n_fraud, seed):
    """Take n_legit legitimate rows and repeat fraud rows (with replacement) to n_fraud."""
    legit = df[df.Class == 0].sample(n_legit, random_state=seed)
    fraud = df[df.Class == 1].sample(n_fraud, replace=True, random_state=seed)
    return pd.concat([legit, fraud]).sample(frac=1, random_state=seed)


def iqr_filter(df, cols=("V12", "V14")):
    keep = np.ones(len(df), bool)
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        keep &= df[c].between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)).to_numpy()
    return df[keep]


def to_xy(frames, fit_on):
    """Scale Time and Amount with a RobustScaler fitted on the training data only."""
    sc = RobustScaler().fit(fit_on[["Time", "Amount"]].to_numpy())
    out = []
    for d in frames:
        x = d[FEATURES].to_numpy("float32").copy()
        x[:, [0, 29]] = sc.transform(d[["Time", "Amount"]].to_numpy())
        out.append((x, d["Class"].to_numpy("float32")))
    return out
