
"""Ablasi lanjutan: isolasi penyebab.

Sudah terukur (LOVO 10 fold, acc_clip, peluang 0.250):
  A_baseline  hidden96 bi + val-location early stop  -> 0.600
  B_kecil     hidden32 causal + val-location         -> 0.550   (config beda)
  P_full      hidden32 causal TANPA val, 40 epoch    -> 0.825   (config SAMA dgn B)
  -> selisih B vs P_full = efek jalur early stopping, bukan kapasitas.

Uji sekarang:
  E_96_noval  : hidden96 bi TANPA val  -> apakah 0.825 ikut naik karena kapasitas?
  P_novis0    : body dgn kolom body_vis DINOLKAN -> apakah vis menyumbang?
  P_mirror    : body + cermin horizontal (data 2x) -> apakah augmentasi menolong?

Catatan: kolom vis dinolkan (bukan dibuang) supaya dimensi tetap 85 dan kontrak
`build_sequences(mode="body")` tidak dilanggar.
"""
import sys, os, json, csv, time, dataclasses
sys.path.insert(0, "/home/farharzl/Alumada/Machine Learning Project/action-recognition")
import numpy as np, pandas as pd
from mpstick import features as F
from mpstick.dataset import SequenceConfig, build_sequences, samples_from_features
from mpstick.lstm import TrainConfig, train_model, predict_by_clip
from mpstick.schema import FEATURE_SETS

OUT = "/home/farharzl/.hermes/cache/scratch/lovo_ablation"
os.makedirs(OUT, exist_ok=True)
D = os.path.expanduser("~/.hermes/cache/scratch/uji02/full")
MAN = os.path.expanduser("~/.hermes/cache/scratch/uji01b/out_batch/metadata/clips_manifest.csv")

labels, subj = {}, {}
for r in csv.DictReader(open(MAN)):
    k = r["clip"].replace(".mp4", "")
    labels[k] = r["label"]; subj[k] = r["location"]

rows = pd.read_csv(D + "/pose_all.csv").to_dict("records")
feats = [F.build_clip_features(F.load_clip(n, i, rows, None, fps=30.0))
         for i, n in enumerate(sorted(labels), 1)]
lokasi = sorted({subj[c] for c in labels})
BASE = samples_from_features(feats, mode="body", labels=labels, subjects=subj)

_f0 = feats[0]
SL, i = {}, 0
for b in FEATURE_SETS["body"]:
    w = _f0.blocks[b].shape[1]; SL[b] = (i, i + w); i += w

CFG_KECIL = TrainConfig(hidden=32, dropout=0.5, bidirectional=False,
                        epochs=40, patience=8, device="cpu")
CFG_BESAR = TrainConfig(hidden=96, dropout=0.3, bidirectional=True,
                        epochs=40, patience=8, device="cpu")

def mirror(s):
    X = s.X.copy()
    for blk in ("body_xy", "body_dxy"):
        a, z = SL[blk]; X[:, a:z:2] *= -1.0
    return dataclasses.replace(s, X=X, clip=s.clip + "_mir")

def zero_vis(s):
    X = s.X.copy(); a, z = SL["body_vis"]; X[:, a:z] = 0.0
    return dataclasses.replace(s, X=X)

def run(tag, cfg, transform=None, use_mirror=False):
    p = os.path.join(OUT, tag + ".json")
    got = json.load(open(p)) if os.path.exists(p) else {}
    pool = []
    for s in BASE:
        if transform: s = transform(s)
        pool.append(s)
        if use_mirror: pool.append(mirror(s))
    for hold in lokasi:
        if hold in got: continue
        tr_s = [s for s in pool if subj.get(s.clip.replace("_mir","")) != hold]
        te_s = [s for s in pool if subj.get(s.clip.replace("_mir","")) == hold]
        sc = SequenceConfig(seq_len=48, stride=8, mode="body")
        tr = build_sequences(tr_s, sc); te = build_sequences(te_s, sc)
        t0 = time.time()
        m, res = train_model(tr, None, 4, cfg)
        by = predict_by_clip(m, te, "cpu")
        benar = sum(1 for v in by.values() if v["y_true"]>=0 and v["pred"]==v["y_true"])
        tot = sum(1 for v in by.values() if v["y_true"]>=0)
        got[hold] = dict(acc_clip=(benar/tot if tot else None),
                         best_epoch=res.best_epoch, ep_done=len(res.history),
                         detik=round(time.time()-t0,1),
                         preds={c:[v["pred"],v["y_true"]] for c,v in by.items()})
        json.dump(got, open(p,"w"), indent=1)
        print(f"{tag} {hold}: {got[hold]['acc_clip']} ep{res.best_epoch}/{len(res.history)} {got[hold]['detik']}s", flush=True)
    a = np.array([v["acc_clip"] for v in got.values() if v["acc_clip"] is not None], float)
    print(f"== {tag}: mean={a.mean():.4f} sd={a.std():.4f} lift={a.mean()/0.25:.2f}x", flush=True)
    return a.mean()

if __name__ == "__main__":
    which = sys.argv[1:] or ["E_96_noval", "P_novis0", "P_mirror"]
    JADWAL = {
        "E_96_noval": (CFG_BESAR, None, False),
        "P_novis0":   (CFG_KECIL, zero_vis, False),
        "P_mirror":   (CFG_KECIL, None, True),
    }
    for t in which: run(t, *JADWAL[t])
