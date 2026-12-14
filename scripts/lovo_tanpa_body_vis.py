"""Buang `body_vis` lalu ukur ulang, dengan LOVO penuh 10 fold.

KENAPA
  `scripts/uji_kebocoran_latar.py` menemukan dua hal yang belum pernah diuji
  pada model sebenarnya:
    1. `body_vis` bukan pembawa sinyal kelas. Membuangnya menaikkan nearest-
       centroid LOVO 0.600 -> 0.650 dan LOOCV 0.400 -> 0.525.
    2. Fitur `body` menebak LOKASI 6.5-7.2x di atas acak, jadi LOVO 0.825
       tidak membuktikan generalisasi ke ruangan baru.

  Skrip itu memakai nearest-centroid, bukan model yang dipakai web. Skrip ini
  menjalankan ulang LOVO dengan LSTM yang sebenarnya, dua varian fitur, supaya
  keputusan "buang body_vis" berdiri di atas arsitektur produksi.

YANG DILAKUKAN
  - `body_xy` (26) + `body_dxy` (26) + `body_angles` (20) = 72 kolom, vis dibuang.
  - LOVO 10 lokasi; tiap fold latih ulang dari nol (bukan fine-tune).
  - Pembanding: varian 85 kolom sekarang, LOVO yang sama.

BIAYA
  10 fold x 2 varian = 20 latihan x ~5 detik di T4; di CPU ini ~1-3 menit per
  fold karena batch kecil (2506 window, 23.876 parameter). Jalankan dengan
  --gelombang 5 untuk memecah bila perlu.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

ROOT = "/home/farharzl/Alumada/Machine Learning Project"
sys.path.insert(0, os.path.join(ROOT, "action-recognition"))

from mpstick.dataset import load_sequences          # noqa: E402
from mpstick.lstm import TrainConfig, evaluate, train_model  # noqa: E402

SEQDIR = "/home/farharzl/kaggle-upload/5-seq/seqdir"
MANIFEST = "/home/farharzl/kaggle-upload/3-manifest/metadata/clips_manifest.csv"

# irisan kolom pada X (85 kolom): body_xy, body_vis, body_dxy, body_angles
BLOK = {"body_xy": (0, 26), "body_vis": (26, 39),
        "body_dxy": (39, 65), "body_angles": (65, 85)}


def kolom(blocks: tuple[str, ...]) -> np.ndarray:
    idx: list[int] = []
    for b in blocks:
        lo, hi = BLOK[b]
        idx.extend(range(lo, hi))
    return np.array(idx)


def potong(batch, idx):
    """Kembalikan SequenceBatch baru dengan kolom terpilih."""
    import copy
    b = copy.copy(batch)
    b.X = batch.X[:, :, idx]
    b.dim = len(idx)
    b.columns = [batch.columns[i] if i < len(batch.columns) else str(i) for i in idx]
    b.block_slices = {k: (v[0], v[1]) for k, v in
                      (batch.block_slices or {}).items()
                      if k in ("body_xy", "body_dxy", "body_angles")}
    return b


def bagian(batch, sel):
    import copy
    b = copy.copy(batch)
    b.X = batch.X[sel]
    b.y = batch.y[sel]
    b.length = batch.length[sel]
    b.clip_id = batch.clip_id[sel]
    b.start = None if batch.start is None else batch.start[sel]
    return b


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqdir", default=SEQDIR)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--json", default="")
    ap.add_argument("--gelombang", type=int, default=0,
                    help="proses hanya N lokasi pertama yang belum ada di --json")
    a = ap.parse_args()

    tes = load_sequences(os.path.join(a.seqdir, "seq_body_test.npz"))[0]
    val = load_sequences(os.path.join(a.seqdir, "seq_body_val.npz"))[0]
    lat = load_sequences(os.path.join(a.seqdir, "seq_body_train.npz"))[0]

    lokasi_klip = {r["clip"]: r["location"]
                   for r in csv.DictReader(open(a.manifest, encoding="utf-8"))}

    def lokasi(b):
        return np.array([lokasi_klip.get(str(c)) or lokasi_klip.get(str(c) + ".mp4")
                         for c in b.clip_id])

    semua = lat
    import copy
    gab = copy.copy(lat)
    gab.X = np.concatenate([lat.X, val.X, tes.X], 0)
    gab.y = np.concatenate([lat.y, val.y, tes.y], 0)
    gab.length = np.concatenate([lat.length, val.length, tes.length], 0)
    gab.clip_id = np.concatenate([lat.clip_id, val.clip_id, tes.clip_id], 0)
    gab.start = None
    lok = lokasi(gab)
    lokasi_unik = sorted({l for l in lok if l})
    print(f"{len(gab)} window · {len(set(map(str,gab.clip_id)))} klip · "
          f"{len(lokasi_unik)} lokasi")

    varian = {
        "85 kolom (sekarang)": ("body_xy", "body_vis", "body_dxy", "body_angles"),
        "tanpa body_vis": ("body_xy", "body_dxy", "body_angles"),
    }

    hasil: dict[str, dict] = {}
    if a.json and os.path.isfile(a.json):
        hasil = json.load(open(a.json))

    for nama, blocks in varian.items():
        idx = kolom(blocks)
        g = potong(gab, idx)
        fold_out = hasil.get(nama, {}).get("per_lokasi", {})
        baru = [l for l in lokasi_unik if l not in fold_out]
        if a.gelombang:
            baru = baru[: a.gelombang]
        if not baru:
            print(f"{nama}: semua fold sudah ada")
        for g_loc in baru:
            t0 = time.time()
            te_sel = lok == g_loc
            tr_sel = ~te_sel
            # val: pakai sebagian train fold untuk early stopping (2 lokasi)
            lok_tr = [l for l in lokasi_unik if l != g_loc]
            val_locs = set(lok_tr[-2:])
            fit_sel = tr_sel & ~np.isin(lok, list(val_locs))
            v_sel = tr_sel & np.isin(lok, list(val_locs))
            m, res = train_model(
                bagian(g, fit_sel), bagian(g, v_sel), 4,
                cfg=TrainConfig(hidden=32, layers=2, dropout=0.5,
                                bidirectional=False, lr=3e-3,
                                weight_decay=1e-4, batch_size=32,
                                epochs=a.epochs, patience=12, seed=42,
                                device="cpu", head="mean"),
            )
            ev = evaluate(m, bagian(g, te_sel), 4,
                          label_names=list(g.label_names))
            fold_out[g_loc] = {
                "acc_clip": ev.get("acc_clip"),
                "acc_window": ev.get("acc_window"),
                "best_epoch": getattr(res, "best_epoch", None),
                "detik": round(time.time() - t0, 1),
            }
            print(f"  {nama:22} {g_loc:16} acc_clip {ev.get('acc_clip')} "
                  f"(ep {getattr(res,'best_epoch',None)}, {time.time()-t0:.0f}s)")
            hasil[nama] = {"per_lokasi": fold_out}
        acc = [v["acc_clip"] for v in fold_out.values() if v["acc_clip"] is not None]
        if acc:
            hasil[nama]["acc_mean"] = float(np.mean(acc))
            hasil[nama]["sd"] = float(np.std(acc))
            print(f"{nama}: LOVO acc_clip {np.mean(acc):.3f} "
                  f"sd {np.std(acc):.3f}  ({len(acc)} fold)")

    if a.json:
        json.dump(hasil, open(a.json, "w"), indent=2, ensure_ascii=False)
        print("ditulis:", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())