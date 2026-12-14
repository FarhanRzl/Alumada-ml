#!/usr/bin/env python
"""Stage 9 — validasi model terhadap penilaian manusia (rubrik).

PERTANYAAN YANG DIJAWAB
  Apakah prediksi AI sejalan dengan penilaian asesor manusia?

KONTRAK RUBRIK (rubrik.csv)
  Setiap baris = satu penilaian asesor atas satu klip:

      clip,label_asesor,skor_asesor,catatan
      series_01,penangkis,4,"fase sikap - tangkapan - selesai terlihat"

  - label_asesor : kelas menurut asesor; WAJIB salah satu dari label data
                   (mis. penangkis / pemukul). Baris dengan label lain
                   dibuang dan jumlahnya dilaporkan.
  - skor_asesor  : 1..5. 5 = gerakan sesuai kriteria penuh; 1 = tidak sesuai.
                   Skor di luar 1..5 dibuang dan dilaporkan.
  - catatan      : bebas; disimpan apa adanya di laporan.

  Rubrik adalah DOKUMEN RESMI dari asesor, bukan hasil AI. Skrip ini TIDAK
  membuat rubrik; ia menguji model TERHADAP rubrik. Tanpa rubrik, Stage 9
  tidak bisa dijalankan dan itu dilaporkan apa adanya.

TIGA UJI (semua bisa gagal):

  1. SEPAKAT LABEL  — akurasi model vs label asesor per klip (bukan window).
  2. KOHREN SKOR    — korelasi (Spearman) antara confidence model dan skor
                      asesor. Model yang benar harus lebih yakin pada klip
                      yang asesor nilai tinggi.
  3. DISTRIBUSI     — kalau model memprediksi satu kelas untuk SEMUA klip,
                      akurasi tinggi bisa jadi bias kelas, bukan pemahaman.

MODEL
  Dilatih dengan LOOCV: setiap klip dinilai oleh model yang TIDAK pernah
  melihatnya. Prediksi in-sample pada data training TIDAK boleh dipakai —
  kecocokan tinggi di situ hanya mengukur hafalan.

PEMAKAIAN:
  python stage9_human_validation.py \
      --csvs pose_*.csv --labels '{"series_01":"penangkis",...}' \
      --rubrik rubrik.csv --out out/stage9 [--epochs 60]

KELUARAN: human_validation.json + human_validation.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE),
          os.path.join(os.path.dirname(HERE), "action-recognition")):
    if p not in sys.path:
        sys.path.insert(0, p)

from mpstick import features as F  # noqa: E402
from mpstick.dataset import (SequenceConfig, build_sequences,  # noqa: E402
                             samples_from_features, loocv_folds)
from mpstick.lstm import (TrainConfig, train_model,  # noqa: E402
                          predict_proba, predict_by_clip, pick_device)


def fps_of(df: pd.DataFrame) -> float:
    t = pd.to_numeric(df["t"], errors="coerce").to_numpy(float)
    dt = np.diff(t[np.isfinite(t)])
    med = float(np.median(dt)) if dt.size else 0.0
    return 1.0 / med if med > 0 else 30.0


def load_rubrik(path: str, label_data: dict) -> tuple[pd.DataFrame, dict]:
    """Baca rubrik asesor; buang baris tak sah dan laporkan alasannya."""
    r = pd.read_csv(path)
    need = {"clip", "label_asesor", "skor_asesor"}
    hilang = need - set(r.columns)
    if hilang:
        raise SystemExit(f"rubrik wajib punya kolom {sorted(need)}; "
                         f"yang ada: {list(r.columns)}")
    r["clip"] = r["clip"].astype(str).str.replace(r"\.mp4$", "", regex=True)
    buang: dict = {}

    tak_dikenal = ~r["clip"].isin(label_data)
    buang["clip_tak_dikenal"] = r.loc[tak_dikenal, "clip"].tolist()
    r = r[~tak_dikenal]

    label_sah = set(label_data.values())
    salah_label = ~r["label_asesor"].isin(label_sah)
    buang["label_tak_dikenal"] = r.loc[salah_label, "label_asesor"].tolist()
    r = r[~salah_label]

    skor = pd.to_numeric(r["skor_asesor"], errors="coerce")
    buang["skor_tak_sah"] = r.loc[~skor.between(1, 5), "skor_asesor"].tolist()
    r = r[skor.between(1, 5)].copy()
    r["skor_asesor"] = r["skor_asesor"].astype(int)

    dup = r["clip"][r["clip"].duplicated()].tolist()
    buang["klip_duplikat"] = dup
    r = r.drop_duplicates("clip", keep="first")

    return r, buang


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    a = np.asarray(x, float)
    b = np.asarray(y, float)
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    sa, sb = ra.std(), rb.std()
    if sa == 0 or sb == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--labels", required=True, help="JSON {klip: label}")
    ap.add_argument("--rubrik", required=True, help="CSV rubrik asesor")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq-len", type=int, default=48)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    labels = json.loads(args.labels)

    rubrik, dibuang = load_rubrik(args.rubrik, labels)
    print(f"rubrik: {len(rubrik)} baris sah "
          f"(dibuang: { {k: v for k, v in dibuang.items() if v} or 'tidak ada' })")
    if len(rubrik) == 0:
        raise SystemExit("tidak ada baris rubrik yang sah — Stage 9 berhenti")
    if len(rubrik) < 3:
        print("PERINGATAN: kurang dari 3 penilaian — korelasi skor tidak "
              "bisa dihitung dan hasilnya hanya indikatif")

    # --- muat fitur -------------------------------------------------------- #
    # `F.load_clip` mengembalikan ClipFrames (belum ada blok fitur);
    # `build_clip_features` yang menghasilkan blok. Memakai load_clip saja
    # membuat samples_from_features gagal pada atribut `blocks`.
    feats = []
    for path in args.csvs:
        df = pd.read_csv(path)
        df["clip"] = df["clip"].astype(str)
        for clip, g in df.groupby("clip", sort=True):
            g = g.sort_values("frame")
            cf = F.load_clip(clip, 0, g.to_dict("records"), None, fps_of(g))
            feats.append(F.build_clip_features(cf))
    samples = samples_from_features(feats, mode="body", labels=labels)
    all_names = sorted({s.label_name for s in samples if s.label_name})
    n_classes = len(all_names)
    cfg0 = SequenceConfig(seq_len=args.seq_len, stride=args.stride, mode="body")
    device = pick_device(args.device)
    print(f"model: {n_classes} kelas {all_names} | device {device}")

    # --- LOOCV: prediksi out-of-sample per klip ---------------------------- #
    prediksi = {}
    for held in loocv_folds(samples, cfg0):
        if held not in rubrik["clip"].values:
            continue  # klip tanpa penilaian asesor tidak perlu model
        cfg = SequenceConfig(seq_len=args.seq_len, stride=args.stride,
                             mode="body", loocv_holdout=held)
        tr_s = [s for s in samples if s.clip != held]
        te_s = [s for s in samples if s.clip == held]
        tr = build_sequences(tr_s, cfg)
        te = build_sequences(te_s, cfg)
        if len({int(y) for y in tr.y if y >= 0}) < 2:
            prediksi[held] = {"status": "DILEWATI",
                              "alasan": "train satu kelas"}
            continue
        if args.epochs:
            TrainConfig.epochs = args.epochs
        model, res = train_model(tr, None, n_classes, TrainConfig(device=device))
        pc = predict_by_clip(model, te, res.device)
        p = pc[held]
        prediksi[held] = {
            "status": "OK",
            "pred_label": all_names[p["pred"]],
            "conf": round(float(p["probs"][p["pred"]]), 4),
            "probs": {all_names[i]: round(v, 4)
                      for i, v in enumerate(p["probs"])},
        }

    # --- tiga uji ---------------------------------------------------------- #
    baris = []
    for _, r in rubrik.iterrows():
        c = r["clip"]
        p = prediksi.get(c, {})
        if p.get("status") != "OK":
            baris.append({"klip": c, "label_asesor": r["label_asesor"],
                          "skor_asesor": int(r["skor_asesor"]),
                          "pred_model": None, "benar": None,
                          "conf_model": None})
            continue
        baris.append({
            "klip": c,
            "label_asesor": r["label_asesor"],
            "skor_asesor": int(r["skor_asesor"]),
            "pred_model": p["pred_label"],
            "benar": p["pred_label"] == r["label_asesor"],
            "conf_model": p["conf"],
            "probs": p["probs"],
            "catatan_asesor": str(r.get("catatan", "")),
        })
    d = pd.DataFrame(baris)
    d.to_csv(os.path.join(args.out, "human_validation.csv"), index=False)

    sah = d[d["benar"].notna()]
    n_ok = len(sah)
    n_benar = int(sah["benar"].sum()) if n_ok else 0
    acc = n_benar / n_ok if n_ok else None

    koh = sah[sah["conf_model"].notna()]
    rho = spearman(koh["conf_model"].tolist(),
                   koh["skor_asesor"].tolist()) if len(koh) >= 3 else None

    # distribusi prediksi (uji bias kelas)
    dist: dict = {}
    for p in sah["pred_model"]:
        dist[str(p)] = dist.get(str(p), 0) + 1
    bias_kelas = None
    if n_ok and len(dist) == 1:
        bias_kelas = {
            "status": "WASPADA",
            "detail": f"semua klip diprediksi '{next(iter(dist))}'",
            "implikasi": ("akurasi bisa bias kelas; cek proporsi kelas "
                          "rubrik vs prediksi sebelum menyimpulkan"),
        }

    # verdict
    catatan = []
    if n_ok < 5:
        catatan.append(f"hanya {n_ok} klip dinilai — hasil INDIKATIF")
    if rho is None:
        catatan.append("korelasi confidence-skor tidak bisa dihitung "
                       "(butuh >=3 penilaian dan variasi pada kedua sisi)")
    if bias_kelas:
        catatan.append("prediksi tidak beragam — kemungkinan bias kelas")

    laporan = {
        "rubrik": {"path": args.rubrik, "n_baris_sah": int(len(rubrik)),
                   "dibuang": dibuang},
        "model": {"n_kelas": n_classes, "label_names": all_names,
                  "device": device, "prediksi_out_of_sample": True,
                  "protokol": "LOOCV — setiap klip dinilai model yang tidak "
                              "pernah melihatnya"},
        "uji_sepakat_label": {
            "n_diuji": n_ok, "n_benar": n_benar, "acc": acc,
            "catatan": "per KLIP, bukan per window",
        },
        "uji_kohren_skor": {
            "n": int(len(koh)), "spearman_rho": rho,
            "catatan": ("model yang benar harus lebih yakin pada klip yang "
                        "asesor nilai tinggi; rho rendah/negatif = confidence "
                        "model tidak bermakna bagi asesor"),
        },
        "uji_distribusi": {
            "prediksi_per_kelas": dist, "bias_kelas": bias_kelas,
        },
        "verdict": ("BELUM DAPAT DINILAI" if n_ok < 5 else
                    ("SEJALAN" if (acc or 0) >= 0.8 and (rho is None or rho >= 0.4)
                     else "PERLU TINJAUAN")),
        "catatan": catatan,
        "peringatan": [
            "Rubrik adalah dokumen asesor; skrip ini tidak membuat rubrik.",
            "Kecocokan tinggi dengan sampel kecil tetap bukan bukti final — "
            "verdict hanya berlaku untuk klip yang dinilai.",
            "Model diuji pada penilaian gerakan BUKAN performa atletik; "
            "rubrik harus mengukur kriteria gerakan, bukan hasil pertandingan.",
        ],
    }
    with open(os.path.join(args.out, "human_validation.json"), "w") as f:
        json.dump(laporan, f, indent=2, ensure_ascii=False)

    print("\n== prediksi vs asesor ==")
    print(d[["klip", "label_asesor", "skor_asesor", "pred_model", "benar",
             "conf_model"]].to_string(index=False))
    print(f"\nsepakat label: {n_benar}/{n_ok} = {acc}")
    print(f"korelasi confidence-skor (spearman): {rho}")
    print(f"bias kelas: {bias_kelas}")
    print(f"verdict: {laporan['verdict']}")
    for c in catatan:
        print("  -", c)
    print(f"\nditulis: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
