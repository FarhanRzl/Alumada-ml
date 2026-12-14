#!/usr/bin/env python
"""Stage 8 — eksperimen LSTM: RAW vs flag-aware masking, split per klip/subjek.

Pertanyaan yang dijawab (dengan kontrol, bukan klaim):
  Apakah masking berbasis quality flag mengubah hasil LSTM dibanding RAW?

DESAIN (pegang empat aturan ini, jangan dilonggarkan):

  1. DUA varian fitur, pipeline identik lainnya:
       - RAW       : semua landmark dipakai apa pun flagnya.
       - FLAG-MASK : landmark yang flag-nya `anomali`/`vis_rendah` visibility-
                     nya di-nol-kan SEBELUM fitur dibangun. Koordinat tidak
                     disentuh. Ini varian B2-mask, bukan imputasi — imputasi
                     B2 sudah dibuktikan artefak di Stage 7.
  2. SPLIT PER KLIP atau PER SUBJEK. Tidak ada pembagian frame acak. LOOCV
     (tahan satu klip) dan LOVO (tahan satu subjek) tersedia; dengan 12 klip
     LOOCV memberi 12 angka, bukan satu.
  3. SEED DIKUNCI. Kedua varian memakai split, urutan klip, dan inisialisasi
     bobot yang sama. Perbedaan hasil hanya bisa berasal dari fitur.
  4. VERDICT, BUKAN ANGKA. Dengan jumlah klip kecil, akurasi tinggi pada satu
     split tidak bermakna. Laporan memakai verdict `mpstick.evaluate` +
     LOOCV mean±std.

CATATAN JUJUR yang tidak boleh hilang dari laporan:
  - Masking mengubah DATA, bukan membuktikan akurasi naik. Kalau hasilnya
    lebih baik, itu indikasi untuk investigasi lanjut, bukan kesimpulan final.
  - vis_rendah sempurna memprediksi sudut-NaN tapi itu tautologis (ambang
    sama). Non-sirkularnya hanya flag `anomali`.

Pemakaian:
  python stage8_lstm_experiment.py \
      --csvs pose_series_*.csv --flags quality_flags.csv --out out/stage8_lstm \
      [--labels '{"series_01":"penangkis",...}'] \
      [--subjects '{"series_01":"drill_01",...}'] \
      [--mode body] [--seq-len 48] [--stride 8] [--epochs 60] [--device auto]

Tanpa --labels, skrip tetap jalan tapi training dilewati: audit fitur saja
(dimensi, NaN, jumlah sekuens) dan laporan menyatakan training tidak dijalankan.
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

from mpstick.schema import BODY_POINTS  # noqa: E402
from mpstick import features as F  # noqa: E402
from mpstick.dataset import (SequenceConfig, split_clips, build_sequences,  # noqa: E402
                             samples_from_features, split_report,
                             assert_no_clip_leak, loocv_folds)

IDX = {n: i for i, n in enumerate(BODY_POINTS)}
FLAG_COLS = ("flag_anomali", "flag_vis_rendah")


# --------------------------------------------------------------------------- #
def fps_of(df: pd.DataFrame) -> float:
    t = pd.to_numeric(df["t"], errors="coerce").to_numpy(float)
    dt = np.diff(t[np.isfinite(t)])
    med = float(np.median(dt)) if dt.size else 0.0
    return 1.0 / med if med > 0 else 30.0


def load_flags_map(flags_path: str) -> dict[str, dict[str, set[int]]]:
    """klip -> landmark -> himpunan frame yang DIFLAG (union kedua flag)."""
    fl = pd.read_csv(flags_path)
    fl["klip"] = fl["klip"].astype(str)
    m: dict[str, dict[str, set[int]]] = {}
    sel = fl[(fl["flag_anomali"] == 1) | (fl["flag_vis_rendah"] == 1)]
    for (clip, lm), g in sel.groupby(["klip", "landmark"]):
        m.setdefault(clip, {}).setdefault(str(lm), set()).update(
            int(f) for f in pd.to_numeric(g["frame"], errors="coerce").dropna())
    return m


def make_clip_features(csvs: list[str], mask_map: dict | None,
                       fps_override: float | None = None):
    """Bangun ClipFeatures per klip. mask_map=None berarti RAW."""
    out = []
    for path in csvs:
        df = pd.read_csv(path)
        df["clip"] = df["clip"].astype(str)
        for clip, g in df.groupby("clip", sort=True):
            g = g.sort_values("frame")
            rows = g.to_dict("records")
            fps = fps_override or fps_of(g)
            cf = F.load_clip(clip, 0, rows, None, fps)
            if mask_map:
                lm_flags = mask_map.get(clip, {})
                T = cf.T
                for lm, frames in lm_flags.items():
                    i = IDX.get(lm)
                    if i is None:
                        continue
                    fr = np.fromiter((f for f in frames if f < T),
                                     dtype=int)
                    if fr.size:
                        cf.body_vis[fr, i] = 0.0
            feats = F.build_clip_features(cf)
            out.append(feats)
    return out


def fold_report(name: str, holdout: str, tr, te, n_classes,
                label_names: list[str] | None = None) -> dict:
    """Latih satu fold; kalau torch tidak ada, kembalikan status jelas.

    `label_names` WAJIB daftar lengkap kelas (bukan `te.label_names`): batch
    test di LOOCV sering hanya berisi satu klip, jadi label_names-nya cuma satu
    nama sementara indeks kelas bisa 0 atau 1. `evaluate` mengindeks daftar itu
    dengan indeks kelas dan akan IndexError kalau daftarnya lebih pendek.
    """
    try:
        from mpstick.lstm import TrainConfig, train_model, evaluate
    except Exception as exc:  # torch tidak terpasang
        return {"fold": name, "holdout": holdout, "status": "DILEWATI",
                "alasan": f"torch tidak tersedia: {exc}"}
    if tr is None or len(tr) == 0:
        return {"fold": name, "holdout": holdout, "status": "DILEWATI",
                "alasan": "train kosong"}
    if te is None or len(te) == 0:
        return {"fold": name, "holdout": holdout, "status": "DILEWATI",
                "alasan": "test kosong"}
    kelas_train = sorted({int(y) for y in tr.y if y >= 0})
    if len(kelas_train) < 2:
        return {"fold": name, "holdout": holdout, "status": "DILEWATI",
                "alasan": "train hanya satu kelas"}
    cfg = TrainConfig()
    model, res = train_model(tr, None, n_classes, cfg)
    ev = evaluate(model, te, n_classes, label_names or te.label_names, res.device)
    acc = ev.get("acc_window")
    return {"fold": name, "holdout": holdout, "status": "OK",
            "acc_window": acc, "device": res.device,
            "n_train": len(tr), "n_test": len(te),
            "verdict": ev.get("verdict")}


def run_variant(name: str, feats, labels: dict, subjects: dict | None,
                seq_len: int, stride: int, out_dir: str) -> dict:
    """Split per klip (LOOCV) + satu split 8/2/2 stratified, per varian."""
    cfg0 = SequenceConfig(seq_len=seq_len, stride=stride, mode="body")
    samples = samples_from_features(feats, mode="body",
                                    labels=labels, subjects=subjects or None)
    entry: dict = {"varian": name, "n_klip": len(samples),
                   "klip": [s.clip for s in samples]}
    # Label bisa datang sebagai `label_name` (string, mis. "penangkis") atau
    # `label` (int). Memeriksa `label` saja salah: `samples_from_features`
    # sengaja mengisi `label=int` HANYA kalau labelnya numerik, jadi label
    # string membuat `label` tetap None dan semua klip tampak tanpa label.
    punya_label = any(s.label is not None or s.label_name is not None
                      for s in samples)
    if not punya_label:
        entry["status"] = "TANPA_LABEL"
        entry["catatan"] = ("tidak ada label — audit fitur saja, training "
                            "dilewati. Beri --labels untuk menjalankan.")
        # audit fitur tetap dijalankan
        dims = {s.clip: (s.T, int(s.X.shape[1])) for s in samples}
        entry["dimensi"] = dims
        entry["nan_total"] = int(sum(int(np.sum(~np.isfinite(s.X))) for s in samples))
        return entry

    # --- audit fitur ------------------------------------------------------ #
    dims = {s.clip: (s.T, int(s.X.shape[1])) for s in samples}
    entry["dimensi"] = dims
    entry["nan_total"] = int(sum(int(np.sum(~np.isfinite(s.X))) for s in samples))
    if entry["nan_total"]:
        entry["status"] = "FAIL"
        entry["alasan"] = "ada NaN di matriks fitur; periksa build_clip_features"
        return entry

    # --- LOOCV ------------------------------------------------------------ #
    n_classes = len({s.label_name for s in samples if s.label_name})
    # urutan label_names HARUS sama dengan bagaimana build_sequences menomori
    # kelas: sorted(set(label_name yang ada)) — lihat build_sequences.
    all_names = sorted({s.label_name for s in samples if s.label_name})
    folds_out = []
    for held in loocv_folds(samples, cfg0):
        cfg = SequenceConfig(seq_len=seq_len, stride=stride, mode="body",
                             loocv_holdout=held)
        split = split_clips(samples, cfg, labels=labels)
        tr = build_sequences(split["train"], cfg) if split["train"] else None
        te = build_sequences(split["val"], cfg) if split["val"] else None
        if tr is not None and te is not None:
            assert_no_clip_leak(tr, te, "loocv")
        folds_out.append(fold_report("loocv", held, tr, te, n_classes, all_names))
    entry["loocv"] = folds_out
    acc = [f["acc_window"] for f in folds_out if f.get("acc_window") is not None]
    if acc:
        a = np.asarray(acc, float)
        entry["loocv_ringkas"] = {
            "n_fold": len(acc),
            "mean": round(float(a.mean()), 4),
            "std": round(float(a.std()), 4),
            "min": round(float(a.min()), 4),
            "max": round(float(a.max()), 4),
        }
        if len(acc) < 5:
            entry["loocv_ringkas"]["verdict"] = \
                f"INDIKATIF SAJA: hanya {len(acc)} fold"
        elif a.mean() >= 0.90 and a.std() <= 0.10:
            entry["loocv_ringkas"]["verdict"] = "LAYAK: konsisten tinggi"
        elif a.mean() >= 0.90:
            entry["loocv_ringkas"]["verdict"] = \
                f"TIDAK KONSISTEN: mean {a.mean():.2f} std {a.std():.2f}"
        else:
            entry["loocv_ringkas"]["verdict"] = \
                f"TIDAK BERMAKNA SEBAGAI SERTIFIKASI: mean {a.mean():.2f}"

    # --- LOVO kalau subjek tersedia ---------------------------------------- #
    if subjects:
        subj_set = sorted({subjects.get(s.clip, "?") for s in samples})
        if len(subj_set) >= 2:
            lovo_out = []
            for subj in subj_set:
                tr_s = [s for s in samples if subjects.get(s.clip) != subj]
                te_s = [s for s in samples if subjects.get(s.clip) == subj]
                cfg = SequenceConfig(seq_len=seq_len, stride=stride, mode="body")
                tr = build_sequences(tr_s, cfg) if tr_s else None
                te = build_sequences(te_s, cfg) if te_s else None
                lovo_out.append(fold_report("lovo", subj, tr, te, n_classes))
            entry["lovo"] = lovo_out
            acc2 = [f["acc_window"] for f in lovo_out
                    if f.get("acc_window") is not None]
            if acc2:
                a2 = np.asarray(acc2, float)
                entry["lovo_ringkas"] = {
                    "n_fold": len(acc2), "mean": round(float(a2.mean()), 4),
                    "std": round(float(a2.std()), 4)}

    entry["status"] = "OK"
    return entry


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--flags", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default=None,
                    help="JSON {klip: label}; tanpa ini training dilewati")
    ap.add_argument("--subjects", default=None, help="JSON {klip: subjek/video}")
    ap.add_argument("--seq-len", type=int, default=48)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=None,
                    help="override TrainConfig.epochs")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    labels = json.loads(args.labels) if args.labels else None
    subjects = json.loads(args.subjects) if args.subjects else None
    if args.epochs:
        from mpstick.lstm import TrainConfig  # noqa: F401
        TrainConfig.epochs = args.epochs

    mask_map = load_flags_map(args.flags)
    n_flagged = sum(len(v) for m in mask_map.values() for v in m.values())
    print(f"flag dimuat: {len(mask_map)} klip, {n_flagged} (klip,landmark) terflag")

    print("fitur RAW ...")
    feats_raw = make_clip_features(args.csvs, None)
    print("fitur FLAG-MASK ...")
    feats_mask = make_clip_features(args.csvs, mask_map)

    hasil = {}
    for nama, feats in (("RAW", feats_raw), ("FLAG_MASK", feats_mask)):
        print(f"=== varian {nama} ===")
        hasil[nama] = run_variant(nama, feats, labels or {}, subjects,
                                  args.seq_len, args.stride, args.out)

    # --- perbandingan ------------------------------------------------------ #
    cmp_rows = []
    a, b = hasil.get("RAW", {}), hasil.get("FLAG_MASK", {})
    if "loocv_ringkas" in a and "loocv_ringkas" in b:
        cmp_rows.append({
            "metrik": "loocv_mean", "RAW": a["loocv_ringkas"]["mean"],
            "FLAG_MASK": b["loocv_ringkas"]["mean"],
            "delta": round(b["loocv_ringkas"]["mean"] - a["loocv_ringkas"]["mean"], 4),
        })
        cmp_rows.append({
            "metrik": "loocv_std", "RAW": a["loocv_ringkas"]["std"],
            "FLAG_MASK": b["loocv_ringkas"]["std"],
            "delta": round(b["loocv_ringkas"]["std"] - a["loocv_ringkas"]["std"], 4),
        })
    cmp = pd.DataFrame(cmp_rows)

    laporan = {
        "config": {"seq_len": args.seq_len, "stride": args.stride,
                   "mode": "body", "device": args.device,
                   "split": "LOOCV per klip + LOVO per subjek bila ada"},
        "flag_mapping": {c: {lm: len(fr) for lm, fr in m.items()}
                         for c, m in mask_map.items()},
        "hasil": hasil,
        "perbandingan": cmp_rows,
        "peringatan": [
            "Hasil lebih baik pada FLAG_MASK = indikasi, bukan bukti akurasi "
            "naik; klaim final butuh LOOCV penuh 12 klip dan validasi manual.",
            "vis_rendah sempurna memprediksi sudut-NaN tetapi tautologis "
            "(ambang sama 0.5). Kontribusi non-sirkular hanya flag anomali.",
            "Split frame acak dilarang — split hanya per klip/subjek.",
        ],
    }
    with open(os.path.join(args.out, "lstm_experiment.json"), "w") as f:
        json.dump(laporan, f, indent=2, ensure_ascii=False)
    if len(cmp):
        print("\n== perbandingan RAW vs FLAG_MASK ==")
        print(cmp.to_string(index=False))
    for nama, r in hasil.items():
        print(f"\n{nama}: status={r.get('status')} "
              f"nan={r.get('nan_total', '?')}")
        if "loocv_ringkas" in r:
            print("  loocv:", r["loocv_ringkas"])
        elif "catatan" in r:
            print("  catatan:", r["catatan"])
        if "lovo_ringkas" in r:
            print("  lovo:", r["lovo_ringkas"])
    print(f"\nditulis: {os.path.join(args.out, 'lstm_experiment.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
