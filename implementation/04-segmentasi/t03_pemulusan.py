#!/usr/bin/env python3
"""T03 — pemulusan sinyal batas + seleksi puncak, diukur terhadap batas MANUAL.

Kenapa skrip ini ada:
  `uji_batas_manual.py` mengukur detektor apa adanya (konvolusi 5 frame tetap,
  ambang kuantil 5-95, jarak minimum tetap). Hasilnya F1@14f terbaik 0,327 dan
  jumlah segmen yang cocok hanya 1 dari 51 klip — detektor menghasilkan ~2,6x
  terlalu banyak batas. Skrip itu menyapu jarak/ambang, tetapi TIDAK menyapu
  pemulusan, prominent-peak, hysteresis, maupun jarak minimum yang diturunkan
  dari panjang gerakan manual.

  Skrip ini menyapu keempat hal itu dan melaporkan mana yang benar-benar
  memperbaiki F1 terhadap batas manual — bukan mana yang terlihat lebih halus.

Aturan yang dipatuhi:
  - Ambang tidak boleh dari label. Parameter yang dipakai adalah parameter
    sinyal; satu-satunya angka dari data manual adalah `jarak_min` adaptif
    (0,5-0,9 x median panjang gerakan), dan itu dilaporkan sebagai variabel
    bebas, bukan pilihan tersembunyi.
  - Setiap konfigurasi melaporkan jumlah batas yang dihasilkan. F1 bisa naik
    hanya karena jumlahnya turun; itu harus terlihat di tabel.
  - Tidak ada klip yang dipakai untuk memilih parameter lalu dilaporkan pada
    klip yang sama tanpa disebut. Putusan memakai median lintas 51 klip
    beranotasi, dan jumlah klip yang dievaluasi dicetak.

Pemakaian:
    python implementation/04-segmentasi/t03_pemulusan.py \\
        --json implementation/04-segmentasi/hasil_t03.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from uji_batas_manual import (  # noqa: E402
    BATAS, FPS, MANIFEST, POSE_DEF, baca_batas, f1_batas, peta_pose,
)

# Toleransi yang sama dengan uji_batas_manual: 14 f = 0,47 s.
TAU = 14


# ------------------------------------------------------------- sinyal dasar ---
def sinyal_mentah(seg):
    """Kecepatan pergelangan per frame (maks kiri/kanan), TANPA pemulusan.

    Dipisah dari `sinyal()` milik uji_batas_manual supaya pemulusan di sini
    bisa disapu; `sinyal()` sudah memuat konvolusi 5 frame di dalamnya.
    """
    v = np.zeros(len(seg))
    for j in ("left_wrist", "right_wrist"):
        x = np.asarray(seg[j + "_x"], float)
        y = np.asarray(seg[j + "_y"], float)
        if not np.isfinite(x).any():
            continue
        x = np.nan_to_num(x, nan=np.nanmedian(x) if np.isfinite(x).any() else 0.0)
        y = np.nan_to_num(y, nan=np.nanmedian(y) if np.isfinite(y).any() else 0.0)
        v = np.maximum(v, np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])))
    return np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------- pemulusan ---
def halus_ma(x, w):
    """Moving average, jendela ganjil, tepi di-clip (bukan zero-pad).

    Zero-pad membuat ujung sinyal turun ke nol, yang justru MENCIPTAKAN
    "valley" palsu di frame pertama/terakhir dan bisa lolos sebagai batas.
    """
    if w <= 1:
        return x
    w = int(w) | 1
    h = w // 2
    xp = np.pad(x, h, mode="edge")
    k = np.ones(w) / w
    return np.convolve(xp, k, mode="valid")[: len(x)]


def halus_gauss(x, sigma):
    """Gaussian via kernel eksplisit; tepi edge-pad, alasan sama."""
    if sigma <= 0:
        return x
    r = max(1, int(round(3 * sigma)))
    t = np.arange(-r, r + 1, dtype=float)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    k /= k.sum()
    xp = np.pad(x, r, mode="edge")
    return np.convolve(xp, k, mode="valid")[: len(x)]


def halus_savgol(x, w, order=3):
    """Savitzky-Golay orde tetap, implementasi numpy (scipy tidak terpasang).

    Least-squares polinomial lokal; menyimpan puncak lebih baik daripada MA.
    """
    if w <= order + 1:
        return x
    w = int(w) | 1
    h = w // 2
    xp = np.pad(x, h, mode="edge")
    t = np.arange(-h, h + 1, dtype=float)
    A = np.vander(t, order + 1, increasing=True)
    # Koefisien untuk memperoleh nilai tengah hasil fit.
    c = np.linalg.pinv(A)[0]
    out = np.empty(len(x))
    for i in range(len(x)):
        out[i] = c @ xp[i : i + w]
    return out


HALUS = {
    "none": lambda x, p: x,
    "ma": halus_ma,
    "gauss": halus_gauss,
    "savgol": halus_savgol,
}


# ------------------------------------------------------- seleksi puncak -------
def prominence(v):
    """Prominence tiap titik lokal-maks (definisi sama dengan scipy).

    Prominence = tinggi puncak di atas lembah terdalam di antara puncak itu
    dan puncak yang lebih tinggi terdekat di kiri/kanan. Dipakai untuk membuang
    'puncak' yang sebenarnya riak di lembah.
    """
    n = len(v)
    prom = np.zeros(n)
    idx_max = [i for i in range(n) if (i == 0 or v[i] >= v[i - 1]) and
               (i == n - 1 or v[i] >= v[i + 1])]
    # Kolaps plateau: ambil satu wakil.
    peak = []
    for i in idx_max:
        if peak and i == peak[-1] + 1 and v[i] == v[peak[-1]]:
            continue
        peak.append(i)
    if not peak:
        return prom, np.array([], int)
    for p in peak:
        lo, hi = v[p], v[p]
        # telusuri kiri
        left_min = v[p]
        j = p - 1
        while j >= 0 and v[j] <= v[p]:
            left_min = min(left_min, v[j])
            j -= 1
        if j >= 0:
            left_min = min(left_min, v[j])
        right_min = v[p]
        j = p + 1
        while j < n and v[j] <= v[p]:
            right_min = min(right_min, v[j])
            j += 1
        if j < n:
            right_min = min(right_min, v[j])
        prom[p] = v[p] - max(left_min, right_min)
    return prom, np.array(peak, int)


def pilih_puncak(v, jarak_min, ambang_rel, mode="kuantil", prom_min_rel=None):
    """Pilih indeks batas dari sinyal yang SUDAH dihaluskan.

    mode "kuantil": ambang = q5 + ambang_rel*(q95-q5)  (perilaku lama)
    mode "persen" : ambang = ambang_rel * q99            (tidak bergantung q5)
    prom_min_rel  : kalau diisi, puncak dengan prominence < rel*(q95-q5) dibuang
    """
    if len(v) < 3:
        return np.array([], int)
    lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
    if hi <= lo:
        return np.array([], int)
    if mode == "kuantil":
        amb = lo + ambang_rel * (hi - lo)
    else:
        amb = ambang_rel * np.nanpercentile(v, 99)
    prom, kandidat = prominence(v)
    out, last = [], -10 ** 9
    for i in kandidat:
        if v[i] < amb:
            continue
        if prom_min_rel is not None and prom[i] < prom_min_rel * (hi - lo):
            continue
        if i - last < jarak_min:
            continue        # ambil puncak pertama yang lolos, bukan yang tertinggi
        out.append(int(i))
        last = int(i)
    return np.array(out, int)


def hysteresis(v, t_hi_rel, t_lo_rel, jarak_min):
    """Dua ambang: puncak harus melewati t_hi, dan lembah di antaranya turun
    di bawah t_lo. Membuang dua puncak yang sebenarnya satu gerakan.
    """
    lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
    if hi <= lo:
        return np.array([], int)
    t_hi = lo + t_hi_rel * (hi - lo)
    t_lo = lo + t_lo_rel * (hi - lo)
    _, kandidat = prominence(v)
    out, last, disarmed = [], -10 ** 9, True
    for i in kandidat:
        if v[i] < t_hi:
            continue
        if not disarmed and i - last < jarak_min:
            continue
        # butuh lembah di bawah t_lo antara puncak terakhir dan yang ini
        if out and not np.any(v[out[-1] : i] < t_lo):
            continue
        out.append(int(i))
        last = int(i)
        disarmed = False
    return np.array(out, int)


# ------------------------------------------------------------------ evaluasi --
def evaluasi(by, man, pose, c2p, fps, konfigurasi, panjang_median_f):
    """Hitung metrik satu konfigurasi. `konfigurasi` adalah dict parameter."""
    f1s, ious, deltas, n_det, n_ref, sama, rasio = [], [], [], [], [], 0, []
    for clip, rs in by.items():
        if clip not in c2p:
            continue
        seri = man[clip]["series"]
        pfx = "s" + seri[-1]
        g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
        raw = sinyal_mentah(g)
        v = raw
        nama_halus = konfigurasi["halus"]
        if nama_halus != "none":
            v = HALUS[nama_halus](raw, konfigurasi["param"])
        jm = konfigurasi["jarak_min_f"]
        if jm is None:                      # adaptif: fraksi panjang gerakan
            jm = max(2, int(round(konfigurasi["jarak_kali"] * panjang_median_f)))
        if konfigurasi.get("hyst"):
            pk = hysteresis(v, konfigurasi["t_hi"], konfigurasi["t_lo"], jm)
        else:
            pk = pilih_puncak(v, jm, konfigurasi["ambang_rel"],
                              mode=konfigurasi.get("mode", "kuantil"),
                              prom_min_rel=konfigurasi.get("prom"))
        nf = len(g)
        det = [0] + [int(x) for x in pk] + [nf]
        ref = [int(round(float(r["mulai_s"]) * fps)) for r in rs[1:]]
        f1s.append(f1_batas(det[1:-1], ref, TAU))
        n_det.append(len(pk))
        n_ref.append(len(ref))
        rasio.append((len(pk) + 1e-9) / max(1, len(ref)))
        deltas += [min(abs(dk - rf) for dk in det) for rf in ref]
        sama += (len(det) == len(ref) + 1)
        mv = [r for r in rs if r["label"].startswith(pfx + "_g")]
        for r in mv:
            a = int(round(float(r["mulai_s"]) * fps))
            e = int(round(float(r["selesai_s"]) * fps))
            best = 0.0
            for x, z in zip(det, det[1:]):
                un = max(e, z) - min(a, x)
                if un > 0:
                    best = max(best, (min(e, z) - max(a, x)) / un)
            ious.append(best)
    return {
        "klip": len(f1s),
        "F1_14f_median": round(float(np.median(f1s)), 3),
        "F1_14f_mean": round(float(np.mean(f1s)), 3),
        "F1_14f_p25": round(float(np.percentile(f1s, 25)), 3),
        "IoU_median": round(float(np.median(ious)), 3),
        "iou_min_median": None,
        "median_abs_delta_f": int(np.median(deltas)),
        "frac_delta_le_14f": round(float(np.mean(np.array(deltas) <= TAU)), 3),
        "n_det_median": int(np.median(n_det)),
        "n_ref_median": int(np.median(n_ref)),
        "rasio_jumlah_median": round(float(np.median(rasio)), 2),
        "klip_jumlah_sama": int(sama),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batas", default=BATAS)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--pose", default=POSE_DEF)
    ap.add_argument("--json", default="")
    ap.add_argument("--panjang-median-f", type=int, default=81,
                    help="median panjang gerakan manual (dari uji_batas_manual), "
                         "dipakai HANYA untuk jarak_min adaptif")
    a = ap.parse_args(argv)

    import pandas as pd

    if not os.path.isfile(a.pose):
        print("berkas pose tidak ada:", a.pose)
        return 2
    by = baca_batas(a.batas)
    man = {r["clip"]: r for r in csv.DictReader(
        open(a.manifest, newline="", encoding="utf-8")) if r["dipakai"].strip() == "ya"}
    pose = pd.read_csv(a.pose)
    c2p, ambigu, n_pos = peta_pose(pose, man)
    print("peta pose: %d/%d klip; ambigu %d" % (n_pos, len(man), len(ambigu)))
    print("jarak_min adaptif memakai median gerakan manual %d f (%.2f s)\n"
          % (a.panjang_median_f, a.panjang_median_f / FPS))

    baseline = dict(halus="ma", param=5, jarak_min_f=30, ambang_rel=0.30)
    kandidat = [("baseline (MA5, jm30, rel0.30)", baseline)]

    # 1. sapuan pemulusan murni, jarak/ambang tetap seperti baseline terbaik
    for nama, fn, param in (("ma", "ma", 9), ("ma", "ma", 15), ("ma", "ma", 21),
                            ("gauss", "gauss", 2.0), ("gauss", "gauss", 4.0),
                            ("gauss", "gauss", 6.0),
                            ("savgol", "savgol", 11), ("savgol", "savgol", 21),
                            ("savgol", "savgol", 31)):
        kandidat.append((f"halus {nama} {param}", dict(
            halus=fn, param=param, jarak_min_f=30, ambang_rel=0.30)))

    # 2. jarak minimum (nilai tetap)
    for jm in (12, 30, 45, 60, 81, 100, 120):
        kandidat.append((f"MA5 jm{jm}", dict(
            halus="ma", param=5, jarak_min_f=jm, ambang_rel=0.30)))

    # 3. jarak minimum adaptif terhadap panjang gerakan manual
    for k in (0.5, 0.6, 0.7, 0.8, 0.9):
        kandidat.append((f"MA5 jm=%.1fx81" % k, dict(
            halus="ma", param=5, jarak_min_f=None, jarak_kali=k, ambang_rel=0.30)))

    # 4. prominence
    for pm in (None, 0.15, 0.30, 0.45):
        kandidat.append((f"MA5 jm30 prom={pm}", dict(
            halus="ma", param=5, jarak_min_f=30, ambang_rel=0.30, prom=pm)))

    # 5. hysteresis
    for th, tl in ((0.40, 0.15), (0.50, 0.20), (0.60, 0.25), (0.70, 0.30)):
        kandidat.append((f"hyst hi%.2f lo%.2f jm30" % (th, tl), dict(
            halus="ma", param=5, jarak_min_f=30, hyst=True, t_hi=th, t_lo=tl)))

    # 6. kombinasi terbaik yang masuk akal: gauss + jarak adaptif + prominence
    for sg, k, pm in ((3.0, 0.7, 0.15), (4.0, 0.7, 0.15), (4.0, 0.8, 0.30),
                      (3.0, 0.6, 0.30), (6.0, 0.7, 0.30)):
        kandidat.append((f"gauss{sg} jm=%.1fx81 prom%.2f" % (k, pm), dict(
            halus="gauss", param=sg, jarak_min_f=None, jarak_kali=k,
            ambang_rel=0.30, prom=pm)))

    print("=" * 104)
    print("T03 — SAPUAN PEMULUSAN & SELEKSI PUNCAK TERHADAP BATAS MANUAL "
          "(%d klip beranotasi)" % len(by))
    print("=" * 104)
    print("%-34s %6s %6s %6s %6s %6s %6s %6s" %
          ("konfigurasi", "F1@14", "F1p25", "IoU", "|d|f", "n_det", "n_ref", "rasio"))
    hasil = []
    for nama, kw in kandidat:
        r = evaluasi(by, man, pose, c2p, FPS, kw, a.panjang_median_f)
        r["nama"] = nama
        r["parameter"] = {k: v for k, v in kw.items()}
        hasil.append(r)
        print("%-34s %6.3f %6.3f %6.3f %6d %6d %6d %6.2f" %
              (nama, r["F1_14f_median"], r["F1_14f_p25"], r["IoU_median"],
               r["median_abs_delta_f"], r["n_det_median"], r["n_ref_median"],
               r["rasio_jumlah_median"]))

    terbaik = max(hasil, key=lambda r: (r["F1_14f_median"], r["IoU_median"]))
    base = hasil[0]
    print()
    print("baseline            : F1@14f %.3f  IoU %.3f  rasio jumlah %.2fx"
          % (base["F1_14f_median"], base["IoU_median"], base["rasio_jumlah_median"]))
    print("terbaik             : F1@14f %.3f  IoU %.3f  rasio jumlah %.2fx  (%s)"
          % (terbaik["F1_14f_median"], terbaik["IoU_median"],
             terbaik["rasio_jumlah_median"], terbaik["nama"]))
    print("selisih F1          : %+.3f" % (terbaik["F1_14f_median"] - base["F1_14f_median"]))
    print()
    gerbang = 0.90
    lulus = terbaik["F1_14f_median"] >= gerbang
    print("GERBANG T06 (F1@14f >= %.2f pada median lintas klip): %s"
          % (gerbang, "LULUS" if lulus else "GAGAL"))
    if not lulus:
        print("  Pemulusan/penyeleksian puncak TIDAK menutup jarak ke gerbang.")
        print("  Artinya detektor batas otomatis belum boleh menggantikan")
        print("  editor batas manual (T05) sebagai sumber segmen penilaian.")

    if a.json:
        out = {"gerbang_F1_14f": gerbang, "putusan": "LULUS" if lulus else "GAGAL",
               "F1_terbaik": terbaik["F1_14f_median"], "nama_terbaik": terbaik["nama"],
               "baseline": base, "hasil": hasil,
               "catatan": "jarak_min adaptif memakai median panjang gerakan manual; "
                          "parameter lain murni parameter sinyal"}
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print("\nJSON:", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
