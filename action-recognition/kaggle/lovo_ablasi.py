
"""Ablasi: apa yang benar-benar menaikkan acc_clip pada LOVO 40 klip?

Semua varian memakai config kecil (hidden=32, causal, dropout .5) supaya
10 fold x 4 varian selesai di CPU. Metrik: acc_clip (satu video -> satu
prediksi), peluang tebak 0.250.

Varian:
  P_full      : body 85 kolom apa adanya (jalur mpstick)
  P_novis     : body tanpa blok body_vis
  P_mirror    : body 85 + cermin horizontal (data 2x)
  P_novis_mir : keduanya
"""
import sys, os, json, csv, time, dataclasses
sys.path.insert(0, "/home/farharzl/Alumada/Machine Learning Project/action-recognition")
import numpy as np, pandas as pd
from mpstick import features as F
from mpstick.dataset import SequenceConfig, build_sequences, samples_from_features
from mpstick.lstm import TrainConfig, train_model, predict_by_clip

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
BLK = BASE[0].extra.get("block_slices") or {}
DIM = BASE[0].X.shape[1]
print("samples", len(BASE), "dim", DIM)

# blok dari ClipFeatures untuk mendapat irisan kolom
_f0 = feats[0]
print("blocks tersedia:", sorted(_f0.blocks))

def col_index():
    """Bangun irisan kolom mengikuti urutan FEATURE_SETS['body']."""
    from mpstick.schema import FEATURE_SETS
    out, i = {}, 0
    for b in FEATURE_SETS["body"]:
        w = _f0.blocks[b].shape[1]
        out[b] = (i, i + w); i += w
    return out

SL = col_index()
print("irisan:", SL, "total", SL["body_angles"][1], "vs", DIM)

def mirror(sample):
    X = sample.X.copy()
    for blk in ("body_xy", "body_dxy"):
        a, z = SL[blk]
        X[:, a:z:2] *= -1.0        # kolom genap = x
    return dataclasses.replace(sample, X=X, clip=sample.clip + "_mir")

CFG = TrainConfig(hidden=32, dropout=0.5, bidirectional=False,
                  epochs=40, patience=8, device="cpu")

def zero_blocks(samples, blocks):
    """Nol-kan blok fitur TANPA membuang kolom.

    Membuang kolom melanggar kontrak `build_sequences(mode="body")` yang
    menuntut 85 kolom (ValueError: data punya 72). Untuk ablasi "apakah blok
    ini menyumbang", nol-kan lebih tepat: dimensi tetap, model tetap bisa
    memakai kolom itu kalau ada informasi lain di dalamnya.
    """
    out = []
    for s in samples:
        X = s.X.copy()
        for b in blocks:
            a, z = SL[b]; X[:, a:z] = 0.0
        out.append(dataclasses.replace(s, X=X))
    return out

def run(tag, use_mirror, drop_blocks):
    p = os.path.join(OUT, tag + ".json")
    got = json.load(open(p)) if os.path.exists(p) else {}
    pool = BASE + [mirror(s) for s in BASE] if use_mirror else list(BASE)
    if drop_blocks:
        pool = zero_blocks(pool, drop_blocks)
    for hold in lokasi:
        if hold in got:
            continue
        tr_s = [s for s in pool if subj.get(s.clip.replace("_mir", "")) != hold]
        te_s = [s for s in pool if subj.get(s.clip.replace("_mir", "")) == hold]
        sc = SequenceConfig(seq_len=48, stride=8, mode="body")
        tr = build_sequences(tr_s, sc); te = build_sequences(te_s, sc)
        t0 = time.time()
        m, res = train_model(tr, None, 4, CFG)
        by = predict_by_clip(m, te, "cpu")
        benar = sum(1 for v in by.values() if v["y_true"] >= 0 and v["pred"] == v["y_true"])
        tot = sum(1 for v in by.values() if v["y_true"] >= 0)
        got[hold] = dict(acc_clip=(benar / tot if tot else None),
                         best_epoch=res.best_epoch, ep_done=len(res.history),
                         detik=round(time.time() - t0, 1),
                         preds={c: [v["pred"], v["y_true"]] for c, v in by.items()})
        json.dump(got, open(p, "w"), indent=1)
        print(f"{tag} {hold}: {got[hold]['acc_clip']} ep{res.best_epoch}/{len(res.history)} {got[hold]['detik']}s", flush=True)
    a = np.array([v["acc_clip"] for v in got.values() if v["acc_clip"] is not None], float)
    print(f"== {tag}: mean={a.mean():.4f} sd={a.std():.4f} lift={a.mean()/0.25:.2f}x", flush=True)
    return a.mean()

if __name__ == "__main__":
    # P_novis (buang kolom) DIBATALKAN: melanggar kontrak 85 kolom.
    # Penggantinya P_novis0 (nol-kan) ada di lovo_ablasi2.py dan sudah diukur.
    run("P_full", False, None)
    run("P_mirror", True, None)
