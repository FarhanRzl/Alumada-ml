#!/usr/bin/env python3
"""Uji PARITAS: sidecar (video -> pose -> fitur -> LSTM) vs prediksi latih.

`lstm_body.json` menyimpan `pred_name` per klip yang dihitung dari FITUR POSE
YANG TERSIMPAN (pose_all.csv -> seq_body_*.npz). Sidecar menghitung ulang dari
VIDEO: decode -> MediaPipe -> fitur -> window. Kalau kedua jalur menghasilkan
label yang sama untuk berkas yang sama, fitur sidecar setara dengan fitur
latih. Kalau berbeda, ada divergensi di pose/fitur/window yang tidak akan
terlihat dari akurasi mana pun.

Yang dibandingkan adalah label DOMINAN segmen sidecar vs `pred_name` latih,
karena evaluasi latih juga diagregasi per segmen (satu klip = satu gerakan).

Pemakaian:
    ../../.venv/bin/python uji_paritas.py --n 8
    ../../.venv/bin/python uji_paritas.py --semua       # 48 klip test, ~10 menit
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))        # web/sidecar
WEB = os.path.dirname(HERE)
ROOT = os.path.dirname(WEB)
MODEL = os.path.join(HERE, "model", "lstm_body.pt")
OUT = os.path.expanduser("~/.hermes/cache/scratch/uji_pipeline/out")
CLIPS = os.path.join(os.path.expanduser("~/.hermes/cache/scratch/uji_pipeline"),
                     "output_batch", "clips")
EVAL = os.path.join(OUT, "model", "lstm_body.json")


def pilih(n: int, semua: bool) -> list[str]:
    meta = json.load(open(EVAL))
    kandidat = []
    for bagian in ("eval_val", "eval_test"):
        ppc = meta[bagian]["pred_per_clip"]
        for klip, d in sorted(ppc.items()):
            p = os.path.join(CLIPS, f"{klip}.mp4")
            if os.path.isfile(p):
                kandidat.append((bagian, klip, d["pred_name"], d["y_true_name"], p))
    if semua:
        return kandidat
    # Ambil yang benar DAN yang salah: hanya menguji yang benar akan lulus
    # karena kebetulan, dan hanya menguji yang salah tidak menunjukkan paritas.
    benar = [k for k in kandidat if k[2] == k[3]]
    salah = [k for k in kandidat if k[2] != k[3]]
    n_setengah = max(1, n // 2)
    return benar[:n_setengah] + salah[:n - n_setengah]


def jalankan(p: str, python: str) -> dict:
    t0 = time.time()
    r = subprocess.run([python, os.path.join(HERE, "analyze.py"),
                        "--video", p, "--model", MODEL],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return {"error": (r.stderr or r.stdout).strip()[-500:]}
    d = json.loads(r.stdout)
    d["_detik"] = round(time.time() - t0, 1)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--semua", action="store_true")
    ap.add_argument("--json", default="")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    kandidat = pilih(max(2, a.n), a.semua)
    print(f"{len(kandidat)} klip; membandingkan label DOMINAN sidecar vs prediksi latih")
    print(f"{'klip':14} {'bagian':6} {'latih':8} {'sidecar':9} {'cocok':6} {'win':4} {'seg':4} {'s':5}")

    baris, gagal = [], 0
    for bagian, klip, pred_latih, y_true, p in kandidat:
        d = jalankan(p, a.python)
        if "error" in d:
            gagal += 1
            print(f"{klip:14} {bagian:6} GAGAL {d['error'][:90]}")
            baris.append({"klip": klip, "error": d["error"]})
            continue
        dom = d["dominant"]["label"]
        cocok = dom == pred_latih
        print(f"{klip:14} {bagian:6} {pred_latih:8} {dom:9} "
              f"{'ya' if cocok else 'TIDAK':6} {d['n_windows']:4} "
              f"{len(d['segments']):4} {d['_detik']:5.1f}")
        baris.append({
            "klip": klip, "bagian": bagian, "y_true": y_true,
            "pred_latih": pred_latih, "pred_sidecar": dom, "cocok": cocok,
            "n_windows": d["n_windows"], "n_segmen": len(d["segments"]),
            "seq_len": d["seq_len"], "stride": d["stride"],
            "frame_agreement": d["frame_agreement"],
            "frames": d["frames"], "frames_with_pose": d["frames_with_pose"],
            "detik": d["_detik"],
        })
    if a.json:
        json.dump(baris, open(a.json, "w"), indent=1)

    ok = [b for b in baris if b.get("cocok")]
    n = len([b for b in baris if "error" not in b])
    print()
    if n == 0:
        print("SEMUA klip gagal diproses")
        return 1
    print(f"paritas label: {len(ok)}/{n} = {len(ok)/n:.0%}")
    geo = {(b.get("seq_len"), b.get("stride")) for b in baris if "error" not in b}
    print(f"geometri window: {sorted(geo)}")
    # Akurasi sidecar pada klip yang diuji, dibandingkan label EMAS anotator.
    emas = [b for b in baris if b.get("pred_sidecar") and b["pred_sidecar"] == b["y_true"]]
    print(f"sidecar vs label emas: {len(emas)}/{n} = {len(emas)/n:.0%}")
    if gagal:
        print(f"{gagal} klip gagal diproses")
    return 1 if gagal else 0


if __name__ == "__main__":
    sys.exit(main())