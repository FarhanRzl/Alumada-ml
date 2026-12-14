
"""Reproduksi PERSIS split notebook 06 (train 24 / val 8 / test 8 dari partisi
05b) untuk dua config, supaya angka "lanjut ke 06" tidak ditebak.

Beda dengan lovo_banding.py yang menahan 1 lokasi penuh (4 klip, 1 per kelas)
sebagai val. Di sini val = 8 klip (2 per kelas), sesuai yang benar-benar
dipakai notebook 06 setelah 05b.
"""
import sys, os, json, csv
sys.path.insert(0, "/home/farharzl/Alumada/Machine Learning Project/action-recognition")
import numpy as np, pandas as pd
from mpstick import features as F
from mpstick.dataset import SequenceConfig, build_sequences, samples_from_features, split_clips
from mpstick.lstm import TrainConfig, train_model, predict_by_clip

D = os.path.expanduser("~/.hermes/cache/scratch/uji02/full")
MAN = os.path.expanduser("~/.hermes/cache/scratch/uji01b/out_batch/metadata/clips_manifest.csv")
OUT = "/home/farharzl/.hermes/cache/scratch/split06"
os.makedirs(OUT, exist_ok=True)

labels, subj = {}, {}
for r in csv.DictReader(open(MAN)):
    k = r["clip"].replace(".mp4", "")
    labels[k] = r["label"]; subj[k] = r["location"]
rows = pd.read_csv(D + "/pose_all.csv").to_dict("records")
feats = [F.build_clip_features(F.load_clip(n, i, rows, None, fps=30.0))
         for i, n in enumerate(sorted(labels), 1)]
smp = samples_from_features(feats, mode="body", labels=labels, subjects=subj)
sc = SequenceConfig(seq_len=48, stride=8, mode="body",
                    val_frac=0.25, test_frac=0.25, seed=42)
split = split_clips(smp, sc)
print("split klip:", {k: len(v) for k, v in split.items()})
tr = build_sequences(split["train"], sc)
va = build_sequences(split["val"], sc)
te = build_sequences(split["test"], sc)
print("window:", len(tr), len(va), len(te))

CFGS = {
    "06_apa_adanya": dict(hidden=96, layers=2, dropout=0.3, bidirectional=True,
                          lr=3e-3, epochs=60, patience=12, seed=42),
    "06_diperbaiki": dict(hidden=32, layers=1, dropout=0.5, bidirectional=False,
                          lr=2e-3, epochs=60, patience=12, seed=42),
}
for tag, kw in CFGS.items():
    tc = TrainConfig(device="cpu", **kw)
    m, res = train_model(tr, va, 4, tc)
    by = predict_by_clip(m, te, "cpu")
    benar = sum(1 for v in by.values() if v["y_true"] >= 0 and v["pred"] == v["y_true"])
    tot = sum(1 for v in by.values() if v["y_true"] >= 0)
    h = res.history
    print(f"\n{tag}: best_epoch={res.best_epoch}/{len(h)} "
          f"params={res.n_params} acc_clip={benar}/{tot}={benar/tot:.3f}")
    for e in h[:3] + h[-2:]:
        print("   ep%-2d train %.3f/%.3f val %.3f/%s" % (
            e["epoch"], e["train_loss"], e["train_acc"],
            e.get("val_loss", float("nan")), round(e.get("val_acc", 0), 3)))
    json.dump({"cfg": kw, "best_epoch": res.best_epoch, "n_ep": len(h),
               "acc_clip": benar/tot, "params": res.n_params,
               "history": h,
               "per_klip": {c: [v["pred"], v["y_true"]] for c, v in by.items()}},
              open(os.path.join(OUT, tag + ".json"), "w"), indent=1)
