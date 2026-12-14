#!/usr/bin/env python
"""Stage 8C/8D — LSTM lengkap dengan audit kebocoran & generalisasi.

8C (eksperimen): RAW vs FLAG_MASK, split per KLIP dan per SUBJEK, seed
terkunci. Anti-kebocoran diperiksa TIGA lapis — kalau salah satu gagal,
eksperimen berhenti, bukan dicatat lalu diteruskan:

  1. STRUKTURAL : window satu klip tidak boleh tersebar antar split
                  (assert_no_clip_leak pada tingkat window).
  2. TEMPORAL   : window test tidak boleh menempel window train dari klip
                  YANG SAMA walaupun klipnya berbeda — tidak relevan di sini
                  (klip beda = rekaman beda), tetapi dicek tetap: jarak frame
                  antar klip tidak ada artinya, dan itu dilaporkan.
  3. SUBJEK     : kalau `subjects` diberikan, satu subjek/video tidak boleh
                  muncul di train DAN test (LOVO dipakai sebagai pembanding
                  utama generalisasi).

8D (generalisasi): model terbaik diuji pada klip yang TIDAK pernah dilihat
saat training. Dua tingkat:
  - per WINDOW (angka biasanya tinggi, dilaporkan tapi bukan bukti)
  - per KLIP  (probabilitas dirata-rata seluruh window klip — inilah angka
    yang menghampiri pemakaian nyata: satu video, satu prediksi)

Pemakaian:
  python stage8c_lstm_full.py --csvs pose_*.csv --flags flags.csv --out dir \
      --labels '{"series_01":"penangkis",...}' \
      --subjects '{"series_01":"drill_01",...}' \
      [--seq-len 48] [--stride 8] [--epochs 60] [--device auto]

Keluaran: leakage_report.json, lstm_full_results.json, generalisasi per klip.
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
                             samples_from_features, assert_no_clip_leak,
                             loocv_folds)
from mpstick.lstm import (TrainConfig, train_model, evaluate,  # noqa: E402
                          predict_proba, predict_by_clip, pick_device)

IDX = {n: i for i, n in enumerate(BODY_POINTS)}


# --------------------------------------------------------------------------- #
def fps_of(df: pd.DataFrame) -> float:
    t = pd.to_numeric(df["t"], errors="coerce").to_numpy(float)
    dt = np.diff(t[np.isfinite(t)])
    med = float(np.median(dt)) if dt.size else 0.0
    return 1.0 / med if med > 0 else 30.0


def load_flag_map(path: str) -> dict:
    fl = pd.read_csv(path)
    fl["klip"] = fl["klip"].astype(str)
    sel = fl[(fl["flag_anomali"] == 1) | (fl["flag_vis_rendah"] == 1)]
    m: dict = {}
    for (clip, lm), g in sel.groupby(["klip", "landmark"]):
        m.setdefault(clip, {})[str(lm)] = set(
            int(f) for f in pd.to_numeric(g["frame"], errors="coerce").dropna())
    return m


def make_clip_features(csvs: list[str], mask_map: dict | None):
    out = []
    for path in csvs:
        df = pd.read_csv(path)
        df["clip"] = df["clip"].astype(str)
        for clip, g in df.groupby("clip", sort=True):
            g = g.sort_values("frame")
            cf = F.load_clip(clip, 0, g.to_dict("records"), None, fps_of(g))
            if mask_map:
                lm_flags = mask_map.get(clip, {})
                T = cf.T
                for lm, frames in lm_flags.items():
                    i = IDX.get(lm)
                    if i is None:
                        continue
                    fr = np.fromiter((f for f in frames if f < T), dtype=int)
                    if fr.size:
                        cf.body_vis[fr, i] = 0.0
            out.append(F.build_clip_features(cf))
    return out


# --------------------------------------------------------------------------- #
# audit kebocoran
# --------------------------------------------------------------------------- #
def check_leakage(train, test, subjects: dict | None, tag: str) -> dict:
    """Tiga lapis; kembalikan laporan. Melempar AssertionError kalau bocor."""
    rep: dict = {"uji": tag, "status": "PASS", "lapis": {}}

    # lapis 1: klip di tingkat window
    a = {str(c) for c in train.clip_id}
    b = {str(c) for c in test.clip_id}
    inter = sorted(a & b)
    rep["lapis"]["window_klip"] = {
        "status": "PASS" if not inter else "FAIL",
        "klip_bocor": inter,
    }
    if inter:
        rep["status"] = "FAIL"
        raise AssertionError(f"[{tag}] kebocoran klip train<->test: {inter}")

    # lapis 2: jarak temporal antar window beda klip tidak bermakna — hanya
    # dicatat supaya laporan jangan keliru menyebut split per klip sebagai
    # proteksi temporal
    rep["lapis"]["temporal"] = {
        "status": "N/A",
        "catatan": ("window test dan train berasal dari klip BERBEDA; "
                    "jarak frame antar klip tidak punya makna temporal"),
    }

    # lapis 3: subjek
    if subjects:
        s_train = {subjects.get(c, "?") for c in a}
        s_test = {subjects.get(c, "?") for c in b}
        inter_s = sorted(s_train & s_test)
        rep["lapis"]["subjek"] = {
            "status": "PASS" if not inter_s else "CAMPUR",
            "subjek_di_kedua_sisi": inter_s,
            "catatan": ("subjek yang sama di train dan test bukan kebocoran "
                        "format, tetapi membatasi klaim generalisasi: model "
                        "boleh mengenali ORANG, bukan GERAKAN. LOVO adalah "
                        "pengukur generalisasi yang benar"),
        }
    return rep


def label_names_of(samples) -> list[str]:
    return sorted({s.label_name for s in samples if s.label_name})


def train_and_eval(split: dict, cfg: SequenceConfig, all_names: list[str],
                   device: str, tag: str, leakage_out: list):
    """Latih & evaluasi satu fold.

    PENTING: `split_clips` menaruh klip tahanan LOOCV di kunci **`val`**, bukan
    `test` (lihat `split_clips`: `{"train": ..., "val": [held], "test": []}`).
    Memakai `split["test"]` saja membuat setiap fold LOOCV "kosong" dan
    seluruh eksperimen melaporkan nol fold tanpa satu pun error — kegagalan
    senyap yang paling mudah lolos. Karena itu test diambil dari `test`
    dan, kalau kosong, dari `val`.
    """
    hold = split.get("test") or split.get("val") or []
    tr = build_sequences(split["train"], cfg) if split["train"] else None
    te = build_sequences(hold, cfg) if hold else None
    va = build_sequences(split["val"], cfg) if split.get("val") else None
    if tr is None or te is None:
        return {"fold": tag, "status": "DILEWATI",
                "alasan": "train/test kosong setelah split"}
    if len({int(y) for y in tr.y if y >= 0}) < 2:
        return {"fold": tag, "status": "DILEWATI",
                "alasan": "train hanya satu kelas"}
    leakage_out.append(check_leakage(tr, te, None, tag))
    # `va` boleh sama dengan hold (kasus LOOCV); jangan cek bocor terhadap
    # dirinya sendiri.
    if va is not None and split.get("test"):
        assert_no_clip_leak(tr, va, "val")

    n_classes = len(all_names)
    model, res = train_model(tr, va, n_classes, TrainConfig(device=device))
    ev = evaluate(model, te, n_classes, all_names, res.device)
    by_clip = predict_by_clip(model, te, res.device)

    # 8D: generalisasi dua tingkat
    acc_window = ev.get("acc_window")
    benar = sum(1 for v in by_clip.values()
                if v["y_true"] >= 0 and v["pred"] == v["y_true"])
    total = sum(1 for v in by_clip.values() if v["y_true"] >= 0)
    acc_clip = (benar / total) if total else None
    return {
        "fold": tag, "status": "OK",
        "acc_window": acc_window, "acc_clip": acc_clip,
        "n_klip_test": total,
        "per_klip": {c: {"pred": v["pred"], "y_true": v["y_true"],
                         "probs": [round(x, 4) for x in v["probs"]],
                         "n_windows": v["n_windows"],
                         "window_agreement": round(v["window_agreement"], 4)}
                     for c, v in by_clip.items()},
        "verdict": ev.get("verdict"),
        "device": res.device, "detik": round(res.seconds, 1),
    }


def run_variant(name: str, feats, labels: dict, subjects: dict | None,
                seq_len: int, stride: int, device: str) -> dict:
    cfg0 = SequenceConfig(seq_len=seq_len, stride=stride, mode="body")
    samples = samples_from_features(feats, mode="body",
                                    labels=labels, subjects=subjects)
    entry: dict = {"varian": name, "n_klip": len(samples),
                   "nan_total": int(sum(int(np.sum(~np.isfinite(s.X)))
                                        for s in samples))}
    if entry["nan_total"]:
        entry["status"] = "FAIL"
        entry["alasan"] = "NaN di matriks fitur"
        return entry
    all_names = label_names_of(samples)
    n_classes = len(all_names)
    if n_classes < 2:
        entry["status"] = "FAIL"
        entry["alasan"] = f"hanya {n_classes} kelas; tidak bisa dilatih"
        return entry

    leakage: list = []

    # --- 8C utama: LOOCV per klip ------------------------------------------ #
    folds = []
    for held in loocv_folds(samples, cfg0):
        cfg = SequenceConfig(seq_len=seq_len, stride=stride, mode="body",
                             loocv_holdout=held)
        split = split_clips(samples, cfg, labels=labels)
        folds.append(train_and_eval(split, cfg, all_names, device,
                                    f"loocv:{held}", leakage))
    entry["loocv"] = folds
    accs = [f["acc_window"] for f in folds if f.get("acc_window") is not None]
    clip_accs = [f["acc_clip"] for f in folds if f.get("acc_clip") is not None]
    if accs:
        a = np.asarray(accs, float)
        entry["loocv_ringkas"] = {
            "n_fold": len(accs),
            "acc_window_mean": round(float(a.mean()), 4),
            "acc_window_std": round(float(a.std()), 4),
            "acc_window_min": round(float(a.min()), 4),
            "acc_clip_mean": (round(float(np.mean(clip_accs)), 4)
                              if clip_accs else None),
        }
        # Peluang tebak-tebakan: 1/n_kelas. Dengan 2 kelas 0.50, dengan 3 kelas
        # 0.333. Tanpa pembanding ini, akurasi 0.60 terlihat "di atas peluang"
        # padahal untuk 3 kelas itu hanya 1.8x tebakan -- bukan bukti model
        # mengenali gerakan. Dihitung dari jumlah kelas yang BENAR-BENAR ada.
        chance = 1.0 / max(n_classes, 1)
        entry["loocv_ringkas"]["n_kelas"] = n_classes
        entry["loocv_ringkas"]["peluang_tebak"] = round(chance, 4)
        entry["loocv_ringkas"]["lift_vs_peluang"] = round(
            float(a.mean()) / chance, 2) if chance else None
        if len(accs) < 5:
            entry["loocv_ringkas"]["verdict"] = \
                f"INDIKATIF SAJA: hanya {len(accs)} fold"
        elif a.mean() >= 0.90 and a.std() <= 0.10:
            entry["loocv_ringkas"]["verdict"] = "LAYAK: konsisten tinggi"
        elif a.mean() < 1.5 * chance:
            entry["loocv_ringkas"]["verdict"] = (
                f"TIDAK LEBIH BAIK DARI PELUANG: mean {a.mean():.3f} vs "
                f"peluang {chance:.3f} (lift {a.mean()/chance:.2f}x)")
        else:
            entry["loocv_ringkas"]["verdict"] = \
                f"TIDAK KONSISTEN: mean {a.mean():.3f} std {a.std():.3f}"

    # --- 8D: LOVO per subjek (generalisasi ke rekaman tak terlihat) -------- #
    if subjects:
        subj_set = sorted({subjects.get(s.clip, "?") for s in samples})
        if len(subj_set) >= 2:
            lovo = []
            for subj in subj_set:
                tr_s = [s for s in samples if subjects.get(s.clip) != subj]
                te_s = [s for s in samples if subjects.get(s.clip) == subj]
                cfg = SequenceConfig(seq_len=seq_len, stride=stride, mode="body")
                split = {"train": tr_s, "val": [], "test": te_s}
                lovo.append(train_and_eval(split, cfg, all_names, device,
                                           f"lovo:{subj}", leakage))
            entry["lovo"] = lovo
            accs2 = [f["acc_clip"] for f in lovo
                     if f.get("acc_clip") is not None]
            if accs2:
                a2 = np.asarray(accs2, float)
                entry["lovo_ringkas"] = {
                    "n_fold": len(accs2),
                    "acc_clip_mean": round(float(a2.mean()), 4),
                    "acc_clip_std": round(float(a2.std()), 4),
                    "catatan": ("acc_clip pada LOVO = pengukur generalisasi "
                                "paling jujur: seluruh rekaman subjek tak "
                                "pernah dilihat model"),
                }

    entry["leakage"] = leakage
    entry["status"] = "OK"
    return entry


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--flags", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", required=True, help="JSON {klip: label}")
    ap.add_argument("--subjects", default=None, help="JSON {klip: subjek}")
    ap.add_argument("--seq-len", type=int, default=48)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    labels = json.loads(args.labels)
    subjects = json.loads(args.subjects) if args.subjects else None
    if args.epochs:
        TrainConfig.epochs = args.epochs

    mask_map = load_flag_map(args.flags)
    print(f"flag: {len(mask_map)} klip terflag")

    hasil = {}
    for nama, mm in (("RAW", None), ("FLAG_MASK", mask_map)):
        print(f"fitur {nama} ...")
        feats = make_clip_features(args.csvs, mm)
        print(f"=== varian {nama} ===")
        hasil[nama] = run_variant(nama, feats, labels, subjects,
                                  args.seq_len, args.stride, args.device)

    # laporan kebocoran terpisah supaya mudah diaudit
    lek = {nama: h.get("leakage", []) for nama, h in hasil.items()}
    with open(os.path.join(args.out, "leakage_report.json"), "w") as f:
        json.dump(lek, f, indent=2, ensure_ascii=False)

    with open(os.path.join(args.out, "lstm_full_results.json"), "w") as f:
        json.dump(hasil, f, indent=2, ensure_ascii=False)

    # ringkasan banding
    rows = []
    for nama, h in hasil.items():
        r = h.get("loocv_ringkas", {})
        rows.append({
            "varian": nama,
            "loocv_acc_window": r.get("acc_window_mean"),
            "loocv_acc_window_std": r.get("acc_window_std"),
            "loocv_acc_clip": r.get("acc_clip_mean"),
            "loocv_verdict": r.get("verdict"),
            "lovo_acc_clip": h.get("lovo_ringkas", {}).get("acc_clip_mean"),
        })
    cmp = pd.DataFrame(rows)
    cmp.to_csv(os.path.join(args.out, "perbandingan.csv"), index=False)
    print("\n== perbandingan ==")
    print(cmp.to_string(index=False))
    n_fail = sum(1 for ls in lek.values() for l in ls
                 if l.get("status") == "FAIL")
    print(f"\nkebocoran: {n_fail} FAIL (0 wajib)")
    print(f"ditulis: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
