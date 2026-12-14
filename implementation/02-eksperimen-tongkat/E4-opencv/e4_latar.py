#!/usr/bin/env python3
"""E4 — apakah `scripts/latar_cluster.py` bisa dipakai sebagai pra-proses deteksi?

`latar_cluster.py` TIDAK mendeteksi tongkat dan tidak dirancang untuk itu: ia
memisahkan rekaman menurut kemiripan LATAR (median frame). Jadi pertanyaannya
bukan "bisa deteksi?", tapi **apakah pengetahuan latar bisa dipakai sebagai
pra-proses** — dan itu diuji di sini, bukan diasumsikan.

Pra-proses yang diuji: bentuk median frame per klip (= definisi latar di
`latar_cluster.py`), lalu piksel yang mirip latar dihapus sebelum dark-stick
dijalankan. Logikanya: tongkat bergerak, latar tidak, jadi komponen gelap yang
tersisa seharusnya tongkat saja. Kalau benar, recall naik dan sudutnya lebih
stabil; kalau tidak, hasilnya sama atau lebih buruk dan pra-proses ini tidak
layak dipakai.

Keluaran: hasil/E4_latar_praproses.json
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "annotasi"))
import stick_dark   # noqa: E402

HASIL = os.path.join(HERE, "hasil")
VIDEO = os.path.join(ROOT, "annotasi", "dataset03", "video")
N_BG = 24      # sama dengan N_FRAME di latar_cluster.py
TOLERANSI_BG = 22   # selisih intensitas yang masih dianggap "latar"
STRIDE = 15
MAKS_FRAME = 40


def median_latar(path):
    """Median frame per klip — definisi latar yang dipakai latar_cluster.py."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n <= 0:
        cap.release(); return None
    sampel = []
    for i in range(N_BG):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (i + 0.5) / N_BG))
        ok, f = cap.read()
        if ok:
            sampel.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not sampel:
        return None
    h = min(s.shape[0] for s in sampel); w = min(s.shape[1] for s in sampel)
    return np.median(np.stack([s[:h, :w] for s in sampel]), axis=0).astype(np.uint8)


def pose_wrist(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return n


def jalankan(klip_path, pr):
    bg = median_latar(klip_path)
    if bg is None:
        return []
    cap = cv2.VideoCapture(klip_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out, proses = [], 0
    idx = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if idx % STRIDE == 0:
            if proses >= MAKS_FRAME:
                break
            proses += 1
            npose, orang = pr.baca(img)
            if not orang:
                idx += 1; continue
            lw, rw = orang[0]
            px, py, _ = lw if lw[2] >= rw[2] else rw
            if not (40 < px < img.shape[1] - 40 and 40 < py < img.shape[0] - 40):
                idx += 1; continue
            d0 = stick_dark.deteksi_frame(img, px, py)
            # pra-proses: ganti piksel yang mirip latar dengan putih
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            h = min(bg.shape[0], g.shape[0]); w = min(bg.shape[1], g.shape[1])
            beda = cv2.absdiff(g[:h, :w], bg[:h, :w])
            sama = (beda <= TOLERANSI_BG)
            bersih = img.copy()
            bersih[:h, :w][sama] = 255
            d1 = stick_dark.deteksi_frame(bersih, px, py)
            out.append({
                "frame": idx,
                "asli_ok": int(d0 is not None),
                "asli_sudut": None if d0 is None else round(d0["angle_deg"], 2),
                "pra_ok": int(d1 is not None),
                "pra_sudut": None if d1 is None else round(d1["angle_deg"], 2),
            })
        idx += 1
    cap.release()
    return out


def main():
    from e4_harness import PoseReader  # noqa: E402
    os.makedirs(HASIL, exist_ok=True)
    klip = []
    for dp, _, fs in os.walk(VIDEO):
        for f in fs:
            if f.lower().endswith(".mp4"):
                klip.append(os.path.join(dp, f))
    klip = sorted(klip)[:12]   # 12 klip cukup: tiap klip ~40 frame
    pr = PoseReader()
    semua = []
    per_klip_raw = {}
    for p in klip:
        r = jalankan(p, pr)
        per_klip_raw[os.path.relpath(p, ROOT)] = r
        semua.extend(r)
        print(f"  {os.path.basename(os.path.dirname(p))[:18]:20s} "
              f"{os.path.basename(p)[:30]:32s} n={len(r)}")

    def agg(baris):
        ok = [b for b in baris if b["asli_ok"]]
        pra = [b for b in baris if b["pra_ok"]]
        delta = []
        for b in baris:
            if b["asli_sudut"] is not None and b["pra_sudut"] is not None:
                d = abs(b["asli_sudut"] - b["pra_sudut"]) % 180
                delta.append(min(d, 180 - d))
        return {
            "n": len(baris),
            "recall_asli": round(len(ok) / max(len(baris), 1), 4),
            "recall_praproses": round(len(pra) / max(len(baris), 1), 4),
            "selisih_recall": round((len(pra) - len(ok)) / max(len(baris), 1), 4),
            "median_beda_sudut_deg": round(float(np.median(delta)), 2) if delta else None,
            "p90_beda_sudut_deg": round(float(np.percentile(delta, 90)), 2) if delta else None,
        }

    doc = {
        "pertanyaan": "apakah latar (median frame, definisi latar_cluster.py) "
                      "berguna sebagai pra-proses deteksi tongkat",
        "parameter": {"n_frame_latar": N_BG, "toleransi_intensitas": TOLERANSI_BG,
                      "stride": STRIDE, "maks_frame_per_klip": MAKS_FRAME,
                      "n_klip": len(klip)},
        "keseluruhan": agg(semua),
        "per_klip": {k: agg(v) for k, v in per_klip_raw.items()},
        "catatan": [
            "latar_cluster.py sendiri mengelompokkan rekaman menurut ruangan; itu "
            "tetap berguna untuk split LOVO, terpisah dari hasil ini.",
            "Penggantian piksel mirip latar dengan 255 menghapus tongkat yang "
            "kebetulan berhenti di posisi sama dengan median (tongkat relatif diam "
            "di satu klip) — ini risiko nyata dan terlihat sebagai recall turun.",
        ],
    }
    with open(os.path.join(HASIL, "E4_latar_praproses.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)

    k = doc["keseluruhan"]
    print(f"\nklip={len(klip)} frame={k['n']}")
    print(f"recall asli       : {k['recall_asli']}")
    print(f"recall pra-proses : {k['recall_praproses']}  (selisih {k['selisih_recall']:+.4f})")
    print(f"beda sudut median : {k['median_beda_sudut_deg']} deg")


if __name__ == "__main__":
    main()
