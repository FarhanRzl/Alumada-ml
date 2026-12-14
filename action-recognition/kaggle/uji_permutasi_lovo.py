
"""Kontrol kejujuran untuk LOVO P_full (acc_clip 0.825).

Dua pertanyaan:
  1. Apakah label mengikuti URUTAN klip dalam tiap lokasi? (confound posisi)
     -> kalau ya, klip seri1 selalu direkam pertama; kelas berkorelasi dengan
        urutan rekam, bukan hanya gerakan.
  2. Apakah 0.825 bertahan saat label DIACAK? (uji permutasi)
     -> kalau label acak juga tinggi, angka itu artefak split, bukan gerakan.

Uji permutasi mempertahankan struktur: 4 klip per lokasi, tiap lokasi tetap
punya satu dari tiap kelas (acak dalam lokasi), sehingga baseline posisi
tetap 0.25 dan tidak bisa dipakai sebagai jalan pintas.
"""
import sys, os, json, csv, time, random
sys.path.insert(0, "/home/farharzl/Alumada/Machine Learning Project/action-recognition")
import numpy as np, pandas as pd
from mpstick import features as F
from mpstick.dataset import SequenceConfig, build_sequences, samples_from_features
from mpstick.lstm import TrainConfig, train_model, predict_by_clip

D = os.path.expanduser("~/.hermes/cache/scratch/uji02/full")
MAN = os.path.expanduser("~/.hermes/cache/scratch/uji01b/out_batch/metadata/clips_manifest.csv")
OUT = "/home/farharzl/.hermes/cache/scratch/uji_permutasi"
os.makedirs(OUT, exist_ok=True)

labels, subj = {}, {}
for r in csv.DictReader(open(MAN)):
    k = r["clip"].replace(".mp4", "")
    labels[k] = r["label"]; subj[k] = r["location"]

rows = pd.read_csv(D + "/pose_all.csv").to_dict("records")
feats = [F.build_clip_features(F.load_clip(n, i, rows, None, fps=30.0))
         for i, n in enumerate(sorted(labels), 1)]
lokasi = sorted({subj[c] for c in labels})

# --- (1) confound posisi: apakah label = urutan rekam di tiap lokasi? ---
per_lok = {}
for c, l in labels.items():
    per_lok.setdefault(subj[c], []).append((int(labels[c][-1]), c))
urutan_sama = all([x[0] for x in sorted(v)] == [1, 2, 3, 4] for v in per_lok.values())
print("label mengikuti urutan seri di SEMUA lokasi:", urutan_sama)
for k in sorted(per_lok):
    print("  ", k, [(s, c) for s, c in sorted(per_lok[k])])

CFG = TrainConfig(hidden=32, dropout=0.5, bidirectional=False,
                  epochs=40, patience=8, device="cpu")

def lofo_means(lab):
    """LOVO dengan label `lab`; kembalikan acc_clip per lokasi."""
    smp = samples_from_features(feats, mode="body", labels=lab, subjects=subj)
    out = {}
    for hold in lokasi:
        tr_s = [s for s in smp if subj.get(s.clip) != hold]
        te_s = [s for s in smp if subj.get(s.clip) == hold]
        sc = SequenceConfig(seq_len=48, stride=8, mode="body")
        tr = build_sequences(tr_s, sc); te = build_sequences(te_s, sc)
        m, res = train_model(tr, None, 4, CFG)
        by = predict_by_clip(m, te, "cpu")
        benar = sum(1 for v in by.values() if v["y_true"]>=0 and v["pred"]==v["y_true"])
        tot = sum(1 for v in by.values() if v["y_true"]>=0)
        out[hold] = benar/tot if tot else None
    return out

if __name__ == "__main__":
    # label acak DALAM tiap lokasi: setiap lokasi tetap punya 4 kelas berbeda,
    # jadi baseline posisi tetap 1/4 dan struktur split tidak berubah.
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    hasil = {}
    for seed in range(N):
        rng = random.Random(1000 + seed)
        lab = {}
        for lok, items in per_lok.items():
            kl = [c for _, c in items]
            nil = rng.sample(["seri1", "seri2", "seri3", "seri4"], len(kl))
            for c, l in zip(kl, nil):
                lab[c] = l
        t0 = time.time()
        acc = lofo_means(lab)
        m = sum(acc.values()) / len(acc)
        hasil[seed] = dict(acc=acc, mean=m)
        json.dump(hasil, open(os.path.join(OUT, "perm.json"), "w"), indent=1)
        print(f"seed {seed}: mean={m:.3f} ({time.time()-t0:.0f}s)", flush=True)
    a = [v["mean"] for v in hasil.values()]
    print(f"\nnull: {np.mean(a):.3f} +- {np.std(a):.3f}  (asli 0.825)")
