
"""LOVO 10-fold: banding konfigurasi training pada data 40 klip yang SUDAH ada.

Metrik utama acc_clip (satu video -> satu prediksi), bukan acc_window.
Val internal = satu lokasi dari train, supaya early stopping sungguhan
(bukan train loss, yang membuat best_epoch=1 menang secara palsu).
"""
import sys, os, json, csv, time
sys.path.insert(0, "/home/farharzl/Alumada/Machine Learning Project/action-recognition")
import numpy as np, pandas as pd
from mpstick import features as F
from mpstick.dataset import SequenceConfig, build_sequences, samples_from_features
from mpstick.lstm import TrainConfig, train_model, evaluate, predict_by_clip

OUT = "/home/farharzl/.hermes/cache/scratch/lovo_10fold"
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
smp = samples_from_features(feats, mode="body", labels=labels, subjects=subj)
names = sorted(set(labels.values()))
lokasi = sorted({subj[c] for c in labels})

VARIAN = {
    "A_baseline_96_bi":   dict(hidden=96, dropout=0.3, bidirectional=True),
    "B_kecil_32_causal":  dict(hidden=32, dropout=0.5, bidirectional=False),
    "C_kecil_stride24":   dict(hidden=32, dropout=0.5, bidirectional=False, _stride=24),
    "D_sedang_48_causal": dict(hidden=48, dropout=0.4, bidirectional=False),
}

def run_variant(tag, vcfg, epochs=40, patience=8):
    path = os.path.join(OUT, tag + ".json")
    got = json.load(open(path)) if os.path.exists(path) else {}
    stride = vcfg.pop("_stride", 8) if "_stride" in vcfg else 8
    for hold in lokasi:
        if hold in got:
            continue
        tr_s = [s for s in smp if subj.get(s.clip) != hold]
        te_s = [s for s in smp if subj.get(s.clip) == hold]
        # val internal: satu lokasi lain dari train, diambil bergilind
        val_hold = [l for l in lokasi if l != hold][0]
        tr2 = [s for s in tr_s if subj.get(s.clip) != val_hold]
        va_s = [s for s in tr_s if subj.get(s.clip) == val_hold]
        cfg = SequenceConfig(seq_len=48, stride=stride, mode="body")
        tr = build_sequences(tr2, cfg); va = build_sequences(va_s, cfg)
        te = build_sequences(te_s, cfg)
        tc = TrainConfig(epochs=epochs, patience=patience, device="cpu", **vcfg)
        t0 = time.time()
        m, res = train_model(tr, va, 4, tc)
        by = predict_by_clip(m, te, "cpu")
        benar = sum(1 for v in by.values() if v["y_true"] >= 0 and v["pred"] == v["y_true"])
        tot = sum(1 for v in by.values() if v["y_true"] >= 0)
        got[hold] = dict(acc_clip=benar / tot if tot else None,
                         n_clip=tot, best_epoch=res.best_epoch,
                         ep_done=len(res.history),
                         val_acc=(res.history[-1].get("val_acc") if res.history else None),
                         detik=round(time.time() - t0, 1),
                         per_klip={c: [v["pred"], v["y_true"]] for c, v in by.items()})
        json.dump(got, open(path, "w"), indent=1)
        print(f"{tag} {hold}: acc_clip={got[hold]['acc_clip']} "
              f"best_ep={res.best_epoch}/{len(res.history)} {got[hold]['detik']}s", flush=True)
    a = [v["acc_clip"] for v in got.values() if v["acc_clip"] is not None]
    print(f"== {tag}: acc_clip mean={np.mean(a):.3f} std={np.std(a):.3f} "
          f"(peluang 0.250, lift {np.mean(a)/0.25:.2f}x)", flush=True)
    return np.mean(a)

if __name__ == "__main__":
    which = sys.argv[1:] or list(VARIAN)
    for tag in which:
        run_variant(tag, dict(VARIAN[tag]))
