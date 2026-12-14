"""Uji STABILITAS segmentasi, bukan kebenarannya.

Kenapa hanya stabilitas: mengukur kebenaran butuh label batas gerakan, dan label
itu belum ada. Yang bisa diukur hari ini adalah apakah segmentasi **liar** —
berubah drastis saat parameter digeser 20%. Segmentasi yang batasnya berpindah
detik demi detik karena satu konstanta digeser tidak bisa dipakai menilai apa pun,
dan itu bisa diketahui tanpa satu pun label.

Yang TIDAK dibuktikan skrip ini:
  - bahwa batas yang dihasilkan benar
  - bahwa jumlah 4 segmen sesuai SOP
  - bahwa alpha/beta/gamma yang dipakai adalah yang terbaik
Semua itu butuh label batas dan/atau rubrik.

METODE
  M_t = alpha * V_body + beta * V_stick + gamma * V_angle
  Batas dipilih dengan DP: minimalkan sum M_t di titik batas, dengan syarat
  setiap segmen >= durasi minimum. Valleys = jeda gerak, jadi batas jatuh di jeda.

  Karena blok tongkat BELUM ADA, V_stick = 0 untuk seluruh klip. Akibatnya
  menggeser beta TIDAK mengubah apa pun. Itu dilaporkan sebagai temuan, bukan
  disembunyikan: separuh formula rancangan (§6.1) belum bisa diuji.

Pemakaian:
    python implementation/04-segmentasi/uji_stabilitas.py
    python implementation/04-segmentasi/uji_stabilitas.py --clip series_01 --json out.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

POSEY = "/home/farharzl/kaggle-upload/2-pose/pose_all.csv"
JOINTS = ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
          "right_knee", "left_ankle", "right_ankle")
N_SEGMEN = 4


def siapkan(g):
    """Kembalikan (V_body, V_angle, t, dt) ternormalisasi torso."""
    import numpy as np
    g = g.sort_values("frame")
    P = np.stack([np.stack([g[j + "_x"].values, g[j + "_y"].values], 1)
                  for j in JOINTS], 1).astype("float64")
    hip = (P[:, JOINTS.index("left_hip")] + P[:, JOINTS.index("right_hip")]) / 2
    sh = (P[:, JOINTS.index("left_shoulder")] + P[:, JOINTS.index("right_shoulder")]) / 2
    torso = np.linalg.norm(sh - hip, axis=1)
    med = np.nanmedian(torso)
    torso = np.where(np.isfinite(torso) & (torso > 1e-3), torso, med)
    Q = (P - hip[:, None, :]) / torso[:, None, None]
    t = g["t"].values.astype("float64")
    dt = float(np.median(np.diff(t)))

    # V_body: kecepatan seluruh landmark
    d = np.diff(Q, axis=0) / dt
    mag = np.linalg.norm(d, axis=2)
    n_ok = np.sum(np.isfinite(mag), axis=1)
    vb = np.concatenate([[0.0], np.where(n_ok > 0,
                                         np.nansum(mag, axis=1) / np.maximum(n_ok, 1), 0.0)])

    # V_angle: laju perubahan sudut siku + lutut (3 landmark), dalam derajat/detik
    pairs = (("left_shoulder", "left_elbow", "left_wrist"),
             ("right_shoulder", "right_elbow", "right_wrist"),
             ("left_hip", "left_knee", "left_ankle"),
             ("right_hip", "right_knee", "right_ankle"))

    def sudut(a, b, c):
        ia, ib, ic = JOINTS.index(a), JOINTS.index(b), JOINTS.index(c)
        va = Q[:, ia] - Q[:, ib]
        vc = Q[:, ic] - Q[:, ib]
        na, nc = np.linalg.norm(va, axis=1), np.linalg.norm(vc, axis=1)
        ok = (na > 1e-6) & (nc > 1e-6)
        cos = np.full(len(Q), np.nan)
        cos[ok] = np.clip(np.sum(va[ok] * vc[ok], axis=1) / (na[ok] * nc[ok]), -1, 1)
        return np.degrees(np.arccos(cos))

    A = np.stack([sudut(*p) for p in pairs], 1)
    dA = np.abs(np.diff(A, axis=0)) / dt
    n_ok = np.sum(np.isfinite(dA), axis=1)
    with np.errstate(invalid="ignore"):
        va = np.concatenate([[0.0], np.where(
            n_ok > 0, np.nansum(dA, axis=1) / np.maximum(n_ok, 1), 0.0)])
    va = np.nan_to_num(va, nan=0.0)
    return vb, va, t, dt


def halus(x, w):
    import numpy as np
    if w <= 1:
        return x
    return np.convolve(x, np.ones(w) / w, mode="same")


def segmenasi(vb, va, dt, alpha=1.0, beta=1.0, gamma=1.0,
              smooth_s=0.25, min_dur_s=None):
    """Kembalikan daftar (start_idx, end_idx) untuk N_SEGMEN=4 segmen.

    V_stick tidak ada -> beta tidak berpengaruh; nilainya tetap diterima supaya
    pemanggil bisa menguji sensitivitas tanpa mengubah tanda tangan fungsi.
    """
    import numpy as np
    n = len(vb)
    w = max(1, int(round(smooth_s / dt)))
    M = alpha * halus(vb, w) + gamma * halus(va, w)
    # beta * V_stick: V_stick = 0 (modul belum ada), jadi kontribusinya nol.
    if min_dur_s is None:
        min_dur_s = 0.12 * (n * dt) / N_SEGMEN      # 12% dari porsi rata-rata
    L = max(2, int(round(min_dur_s / dt)))

    # DP: pilih N_SEGMEN-1 titik batas b1<...<b3, tiap segmen >= L,
    # biaya = jumlah M[t] di titik batas (valley = biaya kecil).
    K = N_SEGMEN
    INF = float("inf")
    # cost[k][j] = biaya minimum membagi 0..j menjadi k segmen
    cost = np.full((K + 1, n + 1), INF)
    prev = np.full((K + 1, n + 1), -1, dtype="int32")
    cost[0, 0] = 0.0
    for k in range(1, K + 1):
        for j in range(L * k, n + 1):
            best, arg = INF, -1
            # titik batas terakhir untuk segmen k ada di i, segmen k = [i, j)
            lo = L * (k - 1)
            for i in range(lo, j - L + 1):
                if cost[k - 1, i] == INF:
                    continue
                c = cost[k - 1, i] + (M[i] if i > 0 else 0.0)
                if c < best:
                    best, arg = c, i
            cost[k, j] = best
            prev[k, j] = arg
    if cost[K, n] == INF:
        return None
    batas, j = [], n
    for k in range(K, 0, -1):
        i = int(prev[k, j])
        batas.append((i, j))
        j = i
    batas.reverse()
    return batas


def iou_segmen(a, b):
    """IoU rata-rata segmen ke-k vs ke-k, dan galat batas absolut (detik)."""
    import numpy as np
    if a is None or b is None or len(a) != len(b):
        return None, None
    ious = []
    for (a0, a1), (b0, b1) in zip(a, b):
        inter = max(0, min(a1, b1) - max(a0, b0))
        uni = max(a1, b1) - min(a0, b0)
        ious.append(inter / uni if uni > 0 else 0.0)
    return float(np.mean(ious)), float(np.min(ious))


def bandingkan_batas(a, b, dt):
    """Galat absolut tiap batas INTERNAL (3 batas untuk 4 segmen), dalam detik.

    `a`/`b` adalah list (start_idx, end_idx). Batas internal = end_idx segmen
    1..K-1; end_idx segmen terakhir selalu == n, jadi tidak dihitung sebagai batas.
    """
    if a is None or b is None or len(a) != len(b):
        return None
    ea = [e for (_s, e) in a[:-1]]
    eb = [e for (_s, e) in b[:-1]]
    return [abs(int(x) - int(y)) * dt for x, y in zip(ea, eb)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default=POSEY)
    ap.add_argument("--clip", default="series_01")
    ap.add_argument("--json")
    ap.add_argument("--n-klip", type=int, default=8,
                    help="berapa klip diuji (default 8 = seluruh klip test split)")
    a = ap.parse_args(argv)
    try:
        import pandas as pd
        import numpy as np
    except ImportError:
        print("butuh pandas + numpy. Jalankan dengan venv proyek.")
        return 2
    if not os.path.isfile(a.pose):
        print("berkas pose tidak ada:", a.pose)
        return 2

    df = pd.read_csv(a.pose, usecols=["clip", "frame", "t"] +
                     [f"{j}_{c}" for j in JOINTS for c in ("x", "y")])
    klip = sorted(df["clip"].unique())[: a.n_klip]

    # Parameter yang digeser 20%. beta sengaja disertakan walau tidak berpengaruh,
    # supaya temuannya muncul sebagai angka (0 perubahan), bukan dihilangkan.
    varian = {
        "alpha -20%": dict(alpha=0.8),
        "alpha +20%": dict(alpha=1.2),
        "gamma -20%": dict(gamma=0.8),
        "gamma +20%": dict(gamma=1.2),
        "beta  -20%": dict(beta=0.8),
        "beta  +20%": dict(beta=1.2),
        "smooth 0.20s": dict(smooth_s=0.20),
        "smooth 0.30s": dict(smooth_s=0.30),
        "min_dur -20%": dict(min_dur_kali=0.8),
        "min_dur +20%": dict(min_dur_kali=1.2),
    }

    print("=" * 78)
    print("UJI STABILITAS SEGMENTASI — 4 segmen, DP pada valley intensitas")
    print("=" * 78)
    print("Catatan: ini BUKAN uji kebenaran. Tidak ada label batas; skrip tidak")
    print("bisa membuktikan batas mana yang benar. Yang diukur: apakah batas")
    print("berpindah saat parameter digeser 20%.")
    print()

    hasil = {}
    for clip in klip:
        g = df[df["clip"] == clip]
        vb, va, t, dt = siapkan(g)
        dur = float(t[-1] - t[0])
        dasar = segmenasi(vb, va, dt)
        if dasar is None:
            print(f"{clip}: gagal segmentasi (klip terlalu pendek?)")
            continue
        baris = {"durasi_detik": round(dur, 2), "n_frame": int(len(vb)),
                 "varian": {}}
        for nama, kw in varian.items():
            kw = dict(kw)
            md = kw.pop("min_dur_kali", None)
            min_dur = None
            if md is not None:
                min_dur = md * 0.12 * dur / N_SEGMEN
            s = segmenasi(vb, va, dt, min_dur_s=min_dur, **kw)
            miou, min_iou = iou_segmen(dasar, s)
            gb = bandingkan_batas(dasar, s, dt) if s else None
            baris["varian"][nama] = {
                "iou_mean": None if miou is None else round(miou, 3),
                "iou_min": None if min_iou is None else round(min_iou, 3),
                "galat_batas_maks_detik": None if not gb else round(max(gb), 3),
            }
        hasil[clip] = baris

        ious = [v["iou_mean"] for v in baris["varian"].values() if v["iou_mean"] is not None]
        worst = min(baris["varian"].items(), key=lambda kv: (kv[1]["iou_mean"] or 9))
        print(f"{clip:<12} dur {dur:6.1f}s  IoU min {min(ious):.3f}  "
              f"median {np.median(ious):.3f}  "
              f"varian terburuk: {worst[0]} ({worst[1]['iou_mean']})")

    print()
    semua_iou = [v["iou_mean"] for h in hasil.values() for v in h["varian"].values()
                 if v["iou_mean"] is not None]
    beta_iou = [v["iou_mean"] for h in hasil.values() for k, v in h["varian"].items()
                if k.startswith("beta") and v["iou_mean"] is not None]
    if semua_iou:
        print(f"IoU seluruh varian    : median {np.median(semua_iou):.3f}  "
              f"min {min(semua_iou):.3f}  max {max(semua_iou):.3f}")
    if beta_iou:
        print(f"Varian beta (V_stick=0): IoU {min(beta_iou):.3f} — bila 1.000, "
              "menggeser beta memang tidak berpengaruh.")
        print("  Ini BUKAN tanda segmentasi stabil; ini tanda separuh formula")
        print("  §6.1 belum bisa diuji karena modul tongkat belum ada.")
    print()
    print("Gerbang G4 (usulan): median IoU antar-parameter >= 0.7 DAN")
    print("  jumlah segmen selalu 4. Bila salah satu tidak terpenuhi,")
    print("  segmentasi belum layak dipakai menilai.")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(hasil, f, indent=2, ensure_ascii=False)
        print(f"\nJSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())