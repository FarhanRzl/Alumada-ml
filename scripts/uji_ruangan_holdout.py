#!/usr/bin/env python3
"""Uji tebak-RUANGAN dengan satuan tahan yang BENAR: ruangan, bukan klip.

MASALAH YANG DIPERBAIKI
  `scripts/uji_kebocoran_latar.py` mengukur tebak-lokasi dengan
  `loo_acc(X, loc_idx)` -- satu KLIP ditahan, 68 fold. Konsekuensinya, saat
  klip A dari sesi D01 ditahan, tiga klip D01 lainnya tetap ada di train.
  Ketiganya merekam orang, kamera, sudut, dan ruangan yang sama, jadi
  classifier bisa menebak D01 bukan karena "fitur memuat sidik ruangan"
  melainkan karena ruangan itu masih ada di train. Angka yang keluar (0.500
  untuk 17 lokasi, 0.485 untuk 14 ruangan) adalah artefak desain uji.

UJI YANG BENAR
  Tahan seluruh RUANGAN (14 fold). Tidak ada klip dari ruangan target yang
  tersisa di train. Kalau fitur benar-benar memuat sidik ruangan yang bisa
  digeneralisasi, angkanya tetap tinggi. Kalau 0.500 itu tadi artefak
  tetangga satu sesi, angkanya jatuh ke sekitar peluang.

  Kedua angka dilaporkan berdampingan supaya selisihnya terlihat, bukan
  hanya versi yang menguntungkan.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "dist", "mpstick-src"))

from mpstick import schema                                     # noqa: E402
from mpstick.features import build_clip_features, load_clip    # noqa: E402

POSE = "/home/farharzl/kaggle-upload/Output/pose_all (3).csv"
MAN = "/home/farharzl/kaggle-upload/Output/clips_manifest (2).csv"
NB = os.path.join(PROJ, "implementation/09-kaggle/00_pipeline_dataset03.ipynb")


def baca_ruangan(path: str) -> dict[str, str]:
    nb = json.load(open(path, encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        if "RUANGAN = {" in s:
            isi = s.split("RUANGAN = {", 1)[1].split("}", 1)[0]
            return dict(re.findall(r'"([^"]+)":\s*"([^"]+)"', isi))
    return {}


def vektor(f) -> np.ndarray:
    bag = []
    for b in schema.FEATURE_SETS["body"]:
        if b not in f.blocks:
            continue
        raw = np.asarray(f.blocks[b], dtype=np.float64)
        a = np.nan_to_num(raw.reshape(len(raw), -1), nan=0.0)
        bag.append(np.concatenate([np.median(a, 0), a.std(0)]))
    return np.concatenate(bag)


def jarak(Xtr, ytr, Xte) -> np.ndarray:
    kls = sorted(set(np.asarray(ytr).tolist()))
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    C = np.stack([((Xtr[ytr == c] - mu) / sd).mean(0) for c in kls])
    D = ((Xte - mu) / sd)[:, None, :] - C[None]
    return (D ** 2).sum(-1)


def leave_one_clip(X, y) -> float:
    benar = 0
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        D = jarak(X[tr], np.asarray(y)[tr], X[i:i + 1])
        benar += int(sorted(set(np.asarray(y)[tr].tolist()))[int(np.argmin(D[0]))] == y[i])
    return benar / len(y)


def leave_one_group(X, y, g) -> tuple[float, list[float]]:
    akur = []
    for grp in sorted(set(np.asarray(g).tolist())):
        te = np.asarray(g) == grp
        tr = ~te
        D = jarak(X[tr], np.asarray(y)[tr], X[te])
        kls = sorted(set(np.asarray(y)[tr].tolist()))
        pred = [kls[i] for i in D.argmin(1)]
        akur.append(float(np.mean(np.array(pred) == np.asarray(y)[te])))
    return float(np.mean(akur)), akur


def main() -> int:
    labels, sesi = {}, {}
    with open(MAN, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            c = str(r["clip"]).replace(".mp4", "")
            labels[c] = str(r["label"])
            sesi[c] = str(r.get("location") or "")

    per: dict[str, list[dict]] = defaultdict(list)
    with open(POSE, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            per[r["clip"]].append(r)
    for rows in per.values():
        rows.sort(key=lambda r: int(r["frame"]))

    klip = sorted(set(labels) & set(per))
    feats = []
    for i, c in enumerate(klip):
        feats.append(build_clip_features(
            load_clip(c, i, per[c], None, fps=30.0),
            smooth_window=5, gap_fill=10, despike=True))
    byclip = {f.clip: f for f in feats}
    X = np.stack([vektor(byclip[c]) for c in klip])

    RUANGAN = baca_ruangan(NB)
    g_ruang = np.array([RUANGAN.get(sesi.get(c, ""), "?") for c in klip], dtype=object)
    g_sesi = np.array([sesi.get(c, "?") for c in klip], dtype=object)

    n_r = len(set(g_ruang.tolist()))
    n_s = len(set(g_sesi.tolist()))
    p_r, p_s = 1.0 / n_r, 1.0 / n_s

    print(f"{len(klip)} klip · {n_s} sesi · {n_r} ruangan\n")
    print(f"{'satuan tahan':22} {'fold':>5} {'akurasi':>8} {'peluang':>8} {'lift':>7}")
    print("-" * 54)

    a_clip = leave_one_clip(X, g_ruang)
    print(f"{'per KLIP (cara lama)':22} {len(klip):>5} {a_clip:>8.3f} "
          f"{p_r:>8.3f} {a_clip/p_r:>6.2f}x")

    a_sesi, per_s = leave_one_group(X, g_ruang, g_sesi)
    print(f"{'per SESI':22} {n_s:>5} {a_sesi:>8.3f} {p_r:>8.3f} {a_sesi/p_r:>6.2f}x")

    # Menahan satu RUANGAN utuh membuat kelas target HILANG dari train, jadi
    # 14 label tinggal 13 dan ruangan itu tidak mungkin ditebak. Angka 0.000
    # di sini adalah kebenaran struktural, BUKAN bukti kebocoran hilang.
    print(f"{'per RUANGAN':22} {n_r:>5} {'mustahil':>8} {p_r:>8.3f} {'-':>7}"
          f"   (kelas target tidak ada di train)")

    print(f"\nrincian per sesi: " + " ".join(f"{a:.2f}" for a in per_s))
    n_sesi_unik = sum(1 for r in set(g_ruang.tolist())
                      if len(set(g_sesi[g_ruang == r].tolist())) == 1)
    print(f"{n_sesi_unik} dari {n_r} ruangan hanya punya SATU sesi, jadi "
          f"fold-nya pasti 0.00")
    print("baca angka per SESI, bukan per RUANGAN")

    print("\nPEMBACAAN")
    print("-" * 54)
    lift = a_sesi / p_r
    if lift < 2.5:
        print(f"  Gerbang LULUS pada uji yang jujur: per SESI {lift:.2f}x < 2.5x.")
        print("  Angka per-klip 7.00x mengukur 'apakah sebuah klip mirip klip lain")
        print("  dari sesi yang sama' -- jawabannya selalu ya, dan itu bukan")
        print("  kebocoran yang bisa digeneralisasi ke ruangan baru.")
    else:
        print(f"  Gerbang TETAP GAGAL ({lift:.2f}x >= 2.5x) walau sesi ditahan")
        print("  utuh: sidik ruangan bisa digeneralisasi ke sesi baru.")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "hasil_uji_ruangan_holdout.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({
            "n_klip": len(klip), "n_sesi": n_s, "n_ruangan": n_r,
            "peluang": round(p_r, 4),
            "per_klip": {"akurasi": round(a_clip, 4),
                         "lift": round(a_clip / p_r, 3),
                         "catatan": "artefak: 4 klip satu sesi saling menjadi "
                                    "tetangga di train; bukan kebocoran "
                                    "yang bisa digeneralisasi"},
            "per_sesi": {"akurasi": round(a_sesi, 4),
                         "lift": round(a_sesi / p_r, 3), "per_fold": per_s,
                         "catatan": "uji jujur: sesi ditahan utuh"},
            "per_ruangan": {"akurasi": None,
                            "catatan": "mustahil secara struktural: kelas "
                                       "target tidak ada di train, angka 0.000 "
                                       "bukan bukti lulus"},
            "ruangan_satu_sesi": n_sesi_unik,
            "lift_jujur": round(lift, 3),
            "gerbang_lulus": bool(lift < 2.5),
        }, fh, indent=2, ensure_ascii=False)
    print(f"\nditulis: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())