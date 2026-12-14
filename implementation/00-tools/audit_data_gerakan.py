"""Ukur berapa banyak siklus gerak dalam setiap klip pose CSV.

Dipakai untuk menjawab satu pertanyaan yang menentukan bentuk rubrik:
**apakah data 40 klip berisi rangkaian empat gerakan, atau drill berulang 20-30x?**

Jawaban yang terukur (29 Nov 2026, 40 klip): median 23 puncak per klip, 40/40
klip punya >= 4 puncak, durasi 16.0-66.8 s. Itu drill berulang, bukan rangkaian
empat gerakan. Lihat docs/AUDIT-RANCANGAN-PENILAIAN.md §2.1.

BATAS METODE INI — jangan dibaca sebagai deteksi batas gerakan:
  - Puncak kecepatan = satu ulangan gerakan, BUKAN "satu gerakan berbeda".
    Drill 20x gerakan yang sama menghasilkan 20 puncak.
  - Beberapa gerakan tidak punya puncak kecepatan (gerakan lambat/kontinu).
  - Ambang puncak adaptif terhadap klip itu sendiri, jadi dua klip dengan tempo
    berbeda tidak dibandingkan secara absolut.
  Yang bisa disimpulkan: jumlah ulangan per klip, dan apakah 4 lebih masuk akal
  daripada 20+. Yang TIDAK bisa: segmen mana milik gerakan ke berapa.

Pemakaian:
    python implementation/00-tools/audit_data_gerakan.py
    python implementation/00-tools/audit_data_gerakan.py --json hasil.json
    python implementation/00-tools/audit_data_gerakan.py --pose lain.csv --manifest lain.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys

DEFAULT_POSE = "/home/farharzl/kaggle-upload/2-pose/pose_all.csv"
DEFAULT_MANIFEST = "/home/farharzl/kaggle-upload/3-manifest/metadata/clips_manifest.csv"

JOINTS = ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
          "right_knee", "left_ankle", "right_ankle")


def _smooth(x, w):
    import numpy as np
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


def _puncak(s, dt, min_gap_s=0.35):
    """Puncak lokal di atas ambang adaptif, jarak minimum min_gap_s."""
    import numpy as np
    md = max(2, int(round(min_gap_s / dt)))
    thr = 0.5 * np.percentile(s, 95)
    pk = []
    for i in range(1, len(s) - 1):
        if s[i] >= s[i - 1] and s[i] > s[i + 1] and s[i] > thr:
            if pk and i - pk[-1] < md:
                if s[i] > s[pk[-1]]:
                    pk[-1] = i
            else:
                pk.append(i)
    return pk


def ukur_clip(g):
    import numpy as np
    g = g.sort_values("frame")
    P = np.stack([np.stack([g[j + "_x"].values, g[j + "_y"].values], 1)
                  for j in JOINTS], 1).astype("float64")
    ih = (JOINTS.index("left_hip"), JOINTS.index("right_hip"))
    ish = (JOINTS.index("left_shoulder"), JOINTS.index("right_shoulder"))
    hip = (P[:, ih[0]] + P[:, ih[1]]) / 2
    sh = (P[:, ish[0]] + P[:, ish[1]]) / 2
    torso = np.linalg.norm(sh - hip, axis=1)
    med = np.nanmedian(torso)
    torso = np.where(np.isfinite(torso) & (torso > 1e-3), torso, med)
    Q = (P - hip[:, None, :]) / torso[:, None, None]

    t = g["t"].values.astype("float64")
    dt = float(np.median(np.diff(t)))
    V = np.diff(Q, axis=0) / dt
    # nanmean pada baris yang seluruhnya NaN memunculkan RuntimeWarning yang
    # tidak informatif; hitung manual dengan pembagi yang dijaga.
    mag = np.linalg.norm(V, axis=2)
    n_ok = np.sum(np.isfinite(mag), axis=1)
    with np.errstate(invalid="ignore"):
        rata = np.where(n_ok > 0, np.nansum(mag, axis=1) / np.maximum(n_ok, 1), 0.0)
    sp = np.concatenate([[0.0], rata])
    s = _smooth(np.nan_to_num(sp), max(3, int(round(0.25 / dt))))
    pk = _puncak(s, dt)
    dur = float(t[-1] - t[0])
    return {
        "durasi_detik": round(dur, 2),
        "fps_efektif": round(1.0 / dt, 2),
        "frame": int(len(g)),
        "torso_px": round(float(np.nanmedian(torso)), 1),
        "n_puncak": len(pk),
        "puncak_per_menit": round(len(pk) / max(dur, 1e-6) * 60.0, 1),
        "puncak_per_detik": round(len(pk) / max(dur, 1e-6), 2),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default=DEFAULT_POSE)
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--json", help="tulis hasil lengkap ke berkas ini")
    a = ap.parse_args(argv)

    try:
        import pandas as pd
    except ImportError:
        print("pandas tidak ada. Jalankan dengan venv proyek:")
        print("  source .venv/bin/activate && python implementation/00-tools/audit_data_gerakan.py")
        return 2
    for p in (a.pose, a.manifest):
        if not os.path.isfile(p):
            print("berkas tidak ada:", p)
            return 2

    df = pd.read_csv(a.pose)
    man = pd.read_csv(a.manifest)
    man["clip"] = man["clip"].astype(str).str.replace(r"\.mp4$", "", regex=True)
    lab = dict(zip(man["clip"], man["label"]))
    loc = dict(zip(man["clip"], man["location"]))
    hilang = sorted(set(df["clip"]) - set(lab))
    if hilang:
        print(f"PERINGATAN: {len(hilang)} klip di pose tidak ada di manifest: {hilang[:5]}")

    rows = []
    for clip, g in df.groupby("clip", sort=True):
        r = ukur_clip(g)
        r["clip"] = clip
        r["label"] = lab.get(clip, "?")
        r["lokasi"] = loc.get(clip, "?")
        rows.append(r)

    print("=" * 78)
    print("AUDIT JUMLAH SIKLUS GERAK PER KLIP")
    print("=" * 78)
    print(f"berkas pose     : {a.pose}")
    print(f"berkas manifest : {a.manifest}")
    print(f"klip            : {len(rows)}")
    print()

    hdr = ("%-12s %8s %8s %8s %9s %9s" %
           ("label", "n", "dur_med", "dur_range", "puncak_med", "puncak_range"))
    print(hdr)
    print("-" * len(hdr))
    import statistics as st
    per = {}
    for r in rows:
        per.setdefault(r["label"], []).append(r)
    for lab_ in sorted(per):
        v = per[lab_]
        d = [x["durasi_detik"] for x in v]
        p = [x["n_puncak"] for x in v]
        print("%-12s %8d %8.1f %4.1f-%-4.1f %9.1f %4d-%-4d" %
              (lab_, len(v), st.median(d), min(d), max(d),
               st.median(p), min(p), max(p)))
    print()

    semua = [x["n_puncak"] for x in rows]
    n4 = sum(1 for x in semua if x >= 4)
    print(f"klip dengan >= 4 puncak : {n4}/{len(rows)}")
    print(f"klip dengan >= 10 puncak: {sum(1 for x in semua if x >= 10)}/{len(rows)}")
    print(f"median puncak semua klip: {st.median(semua):.1f}")
    print()
    if st.median(semua) > 8:
        print("VERDICT: data ini REKAMAN BERULANG, bukan rangkaian empat gerakan.")
        print("  Jangan memaksakan 4 segmen. Lihat docs/AUDIT-RANCANGAN-PENILAIAN.md §2.1")
        print("  opsi A (rekam ulang 4 gerakan) atau B (ubah unit ke siklus).")
    elif n4 == len(rows):
        print("VERDICT: setiap klip punya >= 4 puncak. Empat segmen MUNGKIN, tetapi")
        print("  puncak bukan batas gerakan — butuh label batas manual untuk diuji.")
    else:
        print("VERDICT: sebagian klip punya < 4 puncak. Empat segmen tidak bisa")
        print("  diasumsikan untuk klip-klip itu.")

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"pose": a.pose, "manifest": a.manifest,
                       "klip": rows,
                       "ringkas": {k: {
                           "n": len(v),
                           "durasi_median": st.median([x["durasi_detik"] for x in v]),
                           "puncak_median": st.median([x["n_puncak"] for x in v])}
                           for k, v in per.items()}}, f, indent=2, ensure_ascii=False)
        print(f"\nJSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())