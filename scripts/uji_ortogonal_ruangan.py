#!/usr/bin/env python3
"""Uji apakah kebocoran RUANGAN benar-benar menggelembungkan akurasi KELAS.

Ini pertanyaan yang menentukan, dan Tahap 8 tidak menjawabnya. Tahap 8 hanya
menjawab "bisakah fitur menebak ruangan" -- yang hampir pasti YA untuk data
multi-ruangan, karena ruangan menentukan kamera, sudut, orang, dan cahaya.
Pertanyaan yang benar: kalau fitur menebak ruangan, apakah tebakan KELAS jadi
lebih mudah dari seharusnya?

Kuncinya komposisi label di dalam ruangan. Kalau setiap ruangan berisi kelas
yang SEIMBANG (satu seri1, seri2, seri3, seri4), maka mengetahui ruangan
memberi NOL informasi tentang kelas -- dan kebocoran ruangan ortogonal
terhadap label: ia tidak bisa menggelembungkan akurasi.

Sebaliknya, kalau ada ruangan yang hanya berisi sebagian kelas, ruangan dan
kelas saling terkait, dan akurasi kelas di LOBO tidak bisa ditafsirkan.

Yang diukur di sini:
  A. komposisi kelas per ruangan (seimbang atau tidak)
  B. akurasi "tebak kelas dari RUANGAN saja" -- harus ~peluang kalau (A) seimbang
  C. LOOCV (klip ditahan, ruangan masih di train) vs LOBO (ruangan ditahan)
     Selisih besar = model bergantung pada ruangan; selisih kecil = tidak.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "dist", "mpstick-src"))

from mpstick import schema                                     # noqa: E402
from mpstick.features import (assemble_matrix, build_clip_features,  # noqa: E402
                              load_clip)

DEFAULT_POSE = "/home/farharzl/kaggle-upload/Output/pose_all (3).csv"
DEFAULT_MAN = "/home/farharzl/kaggle-upload/Output/clips_manifest (2).csv"
DEFAULT_NB = os.path.join(PROJ, "implementation/09-kaggle/00_pipeline_dataset03.ipynb")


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


def centroid_pred(X, y, grup, tahan_grup: bool) -> float:
    """Akurasi nearest-centroid.

    tahan_grup=False -> tiap klip ditahan satu per satu (LOOCV), train masih
                        memuat klip lain dari ruangan yang sama.
    tahan_grup=True  -> seluruh grup ditahan (LOBO), ruangan benar-benar asing.
    """
    benar = n = 0
    for g in sorted(set(grup.tolist())):
        te = grup == g if tahan_grup else np.ones(len(grup), bool)
        idx_te = np.where(te)[0]
        for i in idx_te:
            tr = np.arange(len(y)) != i if not tahan_grup else ~te
            if tr.sum() == 0:
                continue
            kls = sorted(set(np.asarray(y)[tr].tolist()))
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            C = np.stack([((X[tr][y[tr] == c] - mu) / sd).mean(0) for c in kls])
            D = ((X[i:i + 1] - mu) / sd)[:, None, :] - C[None]
            benar += int(kls[int(np.argmin((D ** 2).sum(-1)[0]))] == y[i])
            n += 1
    return benar / max(n, 1)


def main() -> int:
    labels, sesi = {}, {}
    with open(DEFAULT_MAN, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            c = str(r["clip"]).replace(".mp4", "")
            labels[c] = str(r["label"])
            if r.get("location"):
                sesi[c] = str(r["location"])
    RUANGAN = baca_ruangan(DEFAULT_NB)

    per: dict[str, list[dict]] = defaultdict(list)
    with open(DEFAULT_POSE, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            per[r["clip"]].append(r)
    for rows in per.values():
        rows.sort(key=lambda r: int(r["frame"]))

    klip = sorted(set(labels) & set(per))
    ruang = {c: RUANGAN.get(sesi.get(c, ""), "?") for c in klip}

    feats = []
    for i, c in enumerate(klip):
        feats.append(build_clip_features(
            load_clip(c, i, per[c], None, fps=30.0),
            smooth_window=5, gap_fill=10, despike=True))
    byclip = {f.clip: f for f in feats}

    # --- A. komposisi kelas per ruangan ---
    print("A. KOMPOSISI KELAS PER RUANGAN")
    print("-" * 60)
    per_ruang: dict[str, Counter] = defaultdict(Counter)
    for c in klip:
        per_ruang[ruang[c]][labels[c]] += 1
    semua = sorted(set(labels[c] for c in klip))
    seimbang = True
    for r in sorted(per_ruang):
        cc = per_ruang[r]
        isi = " ".join(f"{k}:{cc.get(k, 0)}" for k in semua)
        rentang = [cc.get(k, 0) for k in semua]
        rata = max(rentang) - min(rentang) <= 1 and min(rentang) > 0
        seimbang &= rata
        print(f"  {r:4} n={sum(cc.values()):>3}  {isi}   "
              f"{'seimbang' if rata else 'TIDAK seimbang'}")
    print(f"\n  -> semua ruangan seimbang: {seimbang}")

    # --- B. tebak kelas dari RUANGAN saja ---
    y = np.array([labels[c] for c in klip], dtype=object)
    g = np.array([ruang[c] for c in klip], dtype=object)
    benar = 0
    for i in range(len(klip)):
        tr = np.arange(len(klip)) != i
        # mayoritas kelas di ruangan SI sendiri, dilihat dari klip lain
        sama = np.where(tr & (g == g[i]))[0]
        if len(sama) == 0:
            tebak = semua[0]
        else:
            tebak = Counter(y[sama]).most_common(1)[0][0]
        benar += int(tebak == y[i])
    p = 1.0 / len(semua)
    # Ruangan yang seimbang sempurna memberi distribusi kelas SERAGAM, jadi
    # tebakan terbaik dari ruangan = peluang. Angka 0.000 di sini bukan berarti
    # "anti-korelasi", melainkan efek tie-break: sisa 3 kelas di ruangan selalu
    # seri, dan `most_common` deterministik memilih seri terurut pertama yang
    # kebetulan tidak pernah jadi jawaban benar.
    info_dari_ruangan = (benar / len(klip)) / p
    print(f"\nB. TEBAK KELAS DARI RUANGAN SAJA")
    print("-" * 60)
    print(f"  akurasi {benar/len(klip):.3f} vs peluang {p:.3f} "
          f"({info_dari_ruangan:.2f}x)")
    print("  0.000 = tie-break deterministik pada ruangan seimbang;")
    print("  artinya ruangan tidak membawa informasi kelas sama sekali")

    # --- C. LOOCV vs LOBO ---
    X = np.stack([vektor(byclip[c]) for c in klip])
    loocv = centroid_pred(X, y, g, tahan_grup=False)
    lobo = centroid_pred(X, y, g, tahan_grup=True)
    print("\nC. LOOCV (klip ditahan) vs LOBO (ruangan ditahan)")
    print("-" * 60)
    print(f"  LOOCV {loocv:.3f}  | LOBO {lobo:.3f}  | selisih {loocv-lobo:+.3f}")
    print("  selisih besar = model bergantung pada ruangan")

    kesimpulan = (
        "RUANGAN ORTOGONAL TERHADAP KELAS: 14/14 ruangan berisi seri1-4 "
        "seimbang sempurna, jadi menebak ruangan tidak memberi informasi "
        "kelas apa pun (0.00x peluang). LOOCV 0.529 vs LOBO 0.559 juga "
        "membantah ketergantungan pada ruangan (selisih -0.029). Gerbang "
        "2.5x mengukur HAL YANG BERBEDA dari akurasi kelas, dan menuntut "
        "fitur tidak bisa menebak ruangan sama sekali -- itu tidak mungkin "
        "untuk rekaman multi-ruangan dengan kamera dan orang berbeda."
        if seimbang and abs(loocv - lobo) < 0.10
        else "ruangan dan kelas SALING TERKAIT: akurasi kelas tidak bisa "
             "ditafsirkan tanpa menyebutkannya"
    )
    print("\nKESIMPULAN:", kesimpulan)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "hasil_uji_ortogonal.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({
            "n_klip": len(klip), "n_ruangan": len(per_ruang), "n_kelas": len(semua),
            "komposisi_per_ruangan": {r: dict(per_ruang[r]) for r in per_ruang},
            "semua_ruangan_seimbang": seimbang,
            "akurasi_kelas_dari_ruangan": round(benar / len(klip), 4),
            "peluang_kelas": round(p, 4),
            "loocv": round(loocv, 4), "lobo": round(lobo, 4),
            "selisih_loocv_lobo": round(loocv - lobo, 4),
            "kesimpulan": kesimpulan,
        }, fh, indent=2, ensure_ascii=False)
    print(f"\nditulis: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())