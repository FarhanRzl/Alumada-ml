"""Evaluasi model tersimpan pada split uji tersimpan (8 klip, lokasi 5 & 6).

Sumber angka: seq_body_test.npz dari /home/farharzl/kaggle-upload/5-seq/seqdir
+ artefak web/sidecar/model/lstm_body.pt. Tidak ada angka yang ditulis tangan;
keluarannya ditulis langsung ke loocv_report.json.
"""
import json
import sys

import numpy as np
import torch

SEQ = "/home/farharzl/kaggle-upload/5-seq/seqdir/seq_body_test.npz"
PT = "/home/farharzl/Alumada/Machine Learning Project/web/sidecar/model/lstm_body.pt"
OUT = "/home/farharzl/Alumada/Machine Learning Project/web/backend/internal/samples/data/loocv_report.json"

sys.path.insert(0, "/home/farharzl/Alumada/Machine Learning Project/action-recognition")
from mpstick.lstm import TrainConfig, build_model  # noqa: E402

d = np.load(SEQ, allow_pickle=True)
X, y = d["X"], d["y"]
length = d["length"] if "length" in d else np.full(len(X), X.shape[1], "int32")
clip_id = d["clip_id"]

pak = torch.load(PT, map_location="cpu", weights_only=False)
cfg = TrainConfig(**{k: v for k, v in pak["cfg"].items()
                     if k in TrainConfig.__dataclass_fields__})
cfg.device = "cpu"
labels = list(pak["label_names"])
model = build_model(int(pak["dim"]), int(pak["n_classes"]), cfg)
model.load_state_dict(pak["state_dict"])
model.eval()

with torch.no_grad():
    logits = model(torch.as_tensor(X), torch.as_tensor(length))
    probs = torch.softmax(logits, 1).numpy()

# satu prediksi per klip = rata-rata probabilitas seluruh window klip itu
per_clip = {}
for i, cid in enumerate(clip_id):
    per_clip.setdefault(str(cid), []).append(probs[i])

detail, benar, salah = [], [], []
for cid, ps in sorted(per_clip.items()):
    m = np.mean(ps, axis=0)
    pred = int(m.argmax())
    true = int(y[[j for j, c in enumerate(clip_id) if str(c) == cid][0]])
    ok = pred == true
    (benar if ok else salah).append(cid)
    detail.append({"clip": cid, "true": labels[true], "pred": labels[pred],
                   "p": round(float(m[pred]), 4), "n_window": len(ps)})

accs = [1.0 if c in benar else 0.0 for c in sorted(per_clip)]
n = len(accs)
acc_mean = sum(accs) / n
acc_std = float(np.std(accs, ddof=0))
peluang = 1.0 / len(labels)

report = {
    "body": {
        "basis": "split tersimpan 24/8/8 (lokasi train {2,3,4,8,9,10}, val {1,7}, uji {5,6})",
        "n_fold": n,
        "n_fold_dipakai": n,
        "n_fold_dilewati": 0,
        "n_kelas": len(labels),
        "peluang_tebak": round(peluang, 4),
        "acc_mean": round(acc_mean, 4),
        "acc_std": round(acc_std, 4),
        "acc_min": round(min(accs), 4),
        "acc_max": round(max(accs), 4),
        "acc_median": round(float(np.median(accs)), 4),
        "lift_vs_peluang": round(acc_mean / peluang, 2),
        "n_fold_benar": len(benar),
        "n_fold_salah": len(salah),
        "n_fold_tanpa_benar": 0,
        "klip_benar": benar,
        "klip_salah": salah,
        "detail": detail,
        "n_window_uji": int(len(X)),
        "verdict": ("INDIKATIF SAJA" if n < 5 or n / len(labels) < 3
                    else "BERMAKNA TERBATAS"),
    }
}

with open(OUT, "w") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)
    f.write("\n")

print(json.dumps(report["body"], indent=1, ensure_ascii=False))