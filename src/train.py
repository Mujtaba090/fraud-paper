"""Train one configuration with one seed:  python src/train.py <config> <seed>

protocol_a  paper-style: balance + IQR on ALL data, then split (leaks copies into the test set)
baseline    same model and preprocessing, applied only to the training part (Protocol B)
no_iqr      baseline + outliers kept
ratio10     no_iqr   + 10% fraud in training instead of 50%
improved    ratio10  + trainable feature tokenizer + early stopping on validation AUPRC
"""
import json, sys, time
from pathlib import Path
import numpy as np
import keras
from sklearn.metrics import average_precision_score
import data, model

N = 100_000
CFG = {
    "protocol_a": dict(iqr=True,  fraud=0.5, tok=False, monitor="val_loss"),
    "baseline":   dict(iqr=True,  fraud=0.5, tok=False, monitor="val_loss"),
    "no_iqr":     dict(iqr=False, fraud=0.5, tok=False, monitor="val_loss"),
    "ratio10":    dict(iqr=False, fraud=0.1, tok=False, monitor="val_loss"),
    "improved":   dict(iqr=False, fraud=0.1, tok=True,  monitor="val_auprc"),
}


class ValAUPRC(keras.callbacks.Callback):
    def __init__(self, x, y):
        super().__init__()
        self.x, self.y = x, y

    def on_epoch_end(self, epoch, logs=None):
        logs["val_auprc"] = float(average_precision_score(self.y, self.model.predict(self.x, batch_size=4096, verbose=0)[:, 0]))


def main(name, seed, epochs=15):
    c = CFG[name]
    keras.utils.set_random_seed(seed)
    df = data.load()
    nf = int(N * c["fraud"])
    if name == "protocol_a":
        pool = data.iqr_filter(data.resample(df, N - nf, nf, seed))
        tr, va, te = data.split_70_15_15(pool, seed)
    else:
        tr0, va, te = data.split_70_15_15(df)          # 1. split first
        tr = data.resample(tr0, N - nf, nf, seed)      # 2. resample the training part only
        if c["iqr"]:
            tr = data.iqr_filter(tr)
    (xt, yt), (xv, yv), (xe, ye) = data.to_xy([tr, va, te], fit_on=tr)
    m = model.build_model(tokenizer=c["tok"])
    t = time.time()
    h = m.fit(xt[..., None], yt, validation_data=(xv[..., None], yv), batch_size=256, epochs=epochs, verbose=2,
              callbacks=[ValAUPRC(xv[..., None], yv),
                         keras.callbacks.EarlyStopping(c["monitor"], patience=4, restore_best_weights=True,
                                                       mode="max" if "auprc" in c["monitor"] else "min")])
    sec = time.time() - t
    pv = m.predict(xv[..., None], batch_size=4096, verbose=0)[:, 0]
    pe = m.predict(xe[..., None], batch_size=4096, verbose=0)[:, 0]
    out = Path("results/runs"); out.mkdir(parents=True, exist_ok=True); Path("models").mkdir(exist_ok=True); tag = f"{name}_s{seed}"
    np.savez_compressed(out / f"{tag}.npz", yv=yv, pv=pv, yt=ye, pt=pe)
    m.save(f"models/{tag}.keras")
    uniq = tr[tr.Class == 1].drop_duplicates()
    seen = set(map(tuple, uniq[data.FEATURES].to_numpy()))
    ft = te[te.Class == 1][data.FEATURES].to_numpy()
    info = dict(config=name, seed=seed, settings=c, seconds=round(sec, 1), epochs_run=len(h.history["loss"]),
                train_rows=len(tr), train_fraud_rows=int(yt.sum()), train_distinct_frauds=len(uniq),
                val_rows=len(va), test_rows=len(te), test_frauds=int(ye.sum()),
                test_frauds_also_in_train=sum(tuple(r) in seen for r in ft),
                trainable_weights=int(sum(np.prod(w.shape) for w in m.trainable_weights)),
                history={k: [float(v) for v in vs] for k, vs in h.history.items()})
    (out / f"{tag}.json").write_text(json.dumps(info, indent=1))
    print(tag, "done", round(sec), "s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *(int(a) for a in sys.argv[3:4]))
