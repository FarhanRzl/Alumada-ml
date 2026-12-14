#!/usr/bin/env python3
"""Uji penentu: apakah data BARU berisi gerakan yang SAMA dengan data LAMA?

Data lama  : annotasi/exp/stage7_final/pose_series_01..04.csv
             (dipotong 01b dari 1 video 144.13s, 720x1280, 30 fps, rot 0)
             label: series_01=penangkis, 02=pemukul, 03=penangkis, 04=pemukul
Data baru  : drillds/pose/<folder>__<seri>.npz (28 klip, 478x850, 25-30 fps)

Kalau gerakannya sama, tiap klip baru harus punya pasangan lama dengan
kemiripan JELAS lebih tinggi dari klip lama lain. Kalau tidak ada, data baru
adalah gerakan berbeda dan pemetaan label lama TIDAK boleh dipakai.

Fitur: histogram 8 sudut sendi (invarian skala/posisi/pencahayaan) + vektor
statistik sudut per sendi. Dua metode supaya kesimpulan tidak bergantung
satu ukuran.
"""
from __future__ import annotations
import csv, itertools, json
from pathlib import Path

import numpy as np

OLD_DIR = Path("/home/farharzl/Alumada/Machine Learning Project/annotasi/exp/stage7_final")
NEW_DIR = Path("/home/farharzl/.hermes/cache/scratch/drillds/pose")

# nama landmark di CSV lama -> indeks MediaPipe
IDX = {"nose": 0, "left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13,
       "right_elbow": 14, "left_wrist": 15, "right_wrist": 16, "left_hip": 23,
       "right_hip": 24, "left_knee": 25, "right_knee": 26, "left_ankle": 27,
       "right_ankle": 28}
BODY = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
TRI = [(11, 13, 15), (12, 14, 16), (23, 11, 13), (24, 12, 14),
       (11, 23, 25), (12, 24, 26), (23, 25, 27), (24, 26, 28)]
TRI_NAMED = [("elbow_L", 11, 13, 15), ("elbow_R", 12, 14, 16),
             ("shoulder_L", 23, 11, 13), ("shoulder_R", 24, 12, 14),
             ("hip_L", 11, 23, 25), ("hip_R", 12, 24, 26),
             ("knee_L", 23, 25, 27), ("knee_R", 24, 26, 28)]


def angles_from_xy(xy, vis=None, vis_min=0.5):
    """xy (T,33,2) -> sudut 8 sendi ternormalisasi 0..1, NaN untuk frame NaN."""
    hp = (xy[:, 23] + xy[:, 24]) / 2
    sh = (xy[:, 11] + xy[:, 12]) / 2
    sc = float(np.nanmedian(np.linalg.norm(sh - hp, axis=1)))
    r = (xy - hp[:, None, :]) / sc
    out = []
    for a, b, c in TRI:
        v1, v2 = r[:, b] - r[:, a], r[:, c] - r[:, a]
        n1 = np.linalg.norm(v1, axis=1); n2 = np.linalg.norm(v2, axis=1)
        cs = np.clip((v1 * v2).sum(1) / np.maximum(n1 * n2, 1e-9), -1, 1)
        ang = np.degrees(np.arccos(cs)) / 180.0
        if vis is not None:
            ok = (vis[:, a] >= vis_min) & (vis[:, b] >= vis_min) & (vis[:, c] >= vis_min)
            ang = np.where(ok, ang, np.nan)
        out.append(ang)
    return np.stack(out, 1)


def load_old():
    out = {}
    for p in sorted(OLD_DIR.glob("pose_series_*.csv")):
        rows = list(csv.DictReader(open(p)))
        T = len(rows)
        xy = np.full((T, 33, 2), np.nan)
        vis = np.zeros((T, 33))
        for i, r in enumerate(rows):
            for name, j in IDX.items():
                try:
                    xy[i, j, 0] = float(r[f"{name}_x"])
                    xy[i, j, 1] = float(r[f"{name}_y"])
                    vis[i, j] = float(r[f"{name}_v"])
                except (KeyError, ValueError):
                    pass
        fps_est = 30.0
        t = [float(r["t"]) for r in rows[:2000]]
        if len(t) > 2:
            dt = np.diff(np.array(t))
            dt = dt[dt > 0]
            if len(dt):
                fps_est = float(1.0 / np.median(dt))
        out[p.stem.replace("pose_", "")] = dict(
            ang=angles_from_xy(xy, vis), vis=vis, xy=xy, T=T, fps=fps_est)
    return out


def load_new():
    out = {}
    for p in sorted(NEW_DIR.glob("*.npz")):
        z = np.load(p, allow_pickle=True)
        meta = json.loads(str(z["meta"][0]))
        out[p.stem] = dict(ang=angles_from_xy(z["xy"].astype(np.float64),
                                             z["vis"].astype(np.float64)),
                           vis=z["vis"], xy=z["xy"], T=len(z["xy"]),
                           fps=meta["fps"])
    return out


def hists(ang, nb=15):
    H = []
    for j in range(ang.shape[1]):
        a = ang[:, j]
        a = a[np.isfinite(a)]
        if len(a) < 30:
            H.append(np.zeros(nb))
            continue
        h, _ = np.histogram(a, bins=nb, range=(0, 1))
        H.append(h / max(h.sum(), 1))
    return np.concatenate(H)


def stats(ang):
    s = []
    for j in range(ang.shape[1]):
        a = ang[:, j]
        a = a[np.isfinite(a)]
        if len(a) < 30:
            s += [0.0, 0.0, 0.0]
            continue
        s += [float(np.mean(a)), float(np.std(a)), float(np.percentile(a, 90) - np.percentile(a, 10))]
    return np.array(s)


def main():
    old = load_old(); new = load_new()
    print(f"data lama: {len(old)} klip ({sum(v['T'] for v in old.values())} frame)")
    for k, v in old.items():
        print(f"   {k}: T={v['T']:5d} fps_terukur={v['fps']:.3f} "
              f"sudut-terpakai={np.isfinite(v['ang']).sum()/max(v['ang'].size,1):.3f}")
    print(f"data baru: {len(new)} klip ({sum(v['T'] for v in new.values())} frame)")
    fp = sorted({round(v['fps'], 2) for v in new.values()})
    print(f"   fps baru: {fp}")

    OH = {k: hists(v["ang"]) for k, v in old.items()}
    NH = {k: hists(v["ang"]) for k, v in new.items()}
    OS = {k: stats(v["ang"]) for k, v in old.items()}
    NS = {k: stats(v["ang"]) for k, v in new.items()}

    print("\n=== kemiripan silang: tiap klip BARU vs 4 klip LAMA ===")
    print(f"  {'klip baru':10s} " + " ".join(f"{k:>12s}" for k in sorted(old)) + "   terbaik   seri")
    best_hist, best_stat = {}, {}
    for nk in sorted(NH):
        rh = [float(np.corrcoef(OH[ok], NH[nk])[0, 1]) for ok in sorted(old)]
        # statistik: jarak ternormalisasi (kecil = mirip)
        rs = [float(np.linalg.norm(OS[ok] - NS[nk]) / np.sqrt(len(NS[nk]))) for ok in sorted(old)]
        ok_sorted = sorted(old)
        bh = ok_sorted[int(np.argmax(rh))]
        # simetri: bandingkan juga mana yang terbaik untuk klip lama itu
        best_hist[nk] = bh
        line = " ".join(f"{x:12.3f}" for x in rh)
        seri = nk.split("__")[1]
        print(f"  {nk:10s} {line}   {bh:>8s}   seri{seri}")
        best_stat[nk] = ok_sorted[int(np.argmin(rs))]

    print("\n=== apakah 'terbaik' mengikuti nomor seri? ===")
    # hipotesis data lama: series_01=seri1, 02=seri2, 03=seri3, 04=seri4
    agree_h = sum(1 for nk, bh in best_hist.items()
                  if bh == f"series_0{nk.split('__')[1]}")
    agree_s = sum(1 for nk, bs in best_stat.items()
                  if bs == f"series_0{nk.split('__')[1]}")
    n = len(best_hist)
    print(f"  histogram sudut : {agree_h}/{n} klip baru cocok dengan series_0<seri>")
    print(f"  statistik sudut : {agree_s}/{n} klip baru cocok dengan series_0<seri>")
    print(f"  peluang acak    = {n/4:.1f}/{n} (24 acak) -> {1/4:.2%}")

    # matriks kesepakatan penuh
    print("\n=== matriks: berapa klip baru yang paling mirip tiap series lama ===")
    from collections import Counter
    ch = Counter(best_hist.values()); cs = Counter(best_stat.values())
    for k in sorted(old):
        print(f"  {k}: histogram {ch.get(k,0):2d}/28   statistik {cs.get(k,0):2d}/28")

    # uji paritas: series_01&03 (penangkis) vs 02&04 (pemukul)
    print("\n=== uji hipotesis label lama (seri ganjil=penangkis, genap=pemukul) ===")
    for nk in sorted(NH):
        s = int(nk.split("__")[1])
        want = "penangkis" if s % 2 == 1 else "pemukul"
        got_bh = best_hist[nk]
        got_lab = "penangkis" if got_bh in ("series_01", "series_03") else "pemukul"
        mark = "OK" if got_lab == want else "BEDA"
    hit = 0
    for nk in sorted(NH):
        s = int(nk.split("__")[1])
        want = "penangkis" if s % 2 == 1 else "pemukul"
        got = best_hist[nk]
        gl = "penangkis" if got in ("series_01", "series_03") else "pemukul"
        hit += gl == want
    print(f"  histogram: {hit}/28 = {hit/28:.3f} (peluang 0.500)")
    hit2 = 0
    for nk in sorted(NH):
        s = int(nk.split("__")[1])
        want = "penangkis" if s % 2 == 1 else "pemukul"
        got = best_stat[nk]
        gl = "penangkis" if got in ("series_01", "series_03") else "pemukul"
        hit2 += gl == want
    print(f"  statistik: {hit2}/28 = {hit2/28:.3f} (peluang 0.500)")

    json.dump({"best_hist": best_hist, "best_stat": best_stat,
               "agree_hist": agree_h, "agree_stat": agree_s},
              open("/home/farharzl/.hermes/cache/scratch/drillds/cross_old_new.json", "w"), indent=1)


if __name__ == "__main__":
    main()
