#!/usr/bin/env python3
"""Ukur akurasi SERI pada VIDEO UTUH (bukan klip terpotong).

Kenapa terpisah dari `kalibrasi_gerakan.py`: angka 24/24 di sana dihitung dari
KLIP yang sudah dipotong tepat pada batas gerakan. Pengguna web mengunggah
VIDEO UTUH yang berisi persiapan, gerakan, transisi, dan penutupan. Kalau model
memberi label gerakan pada bagian persiapan (yang tidak masuk 16 kelas), label
itu ikut masuk agregat seri dan bisa membalik seri dominan. Selisih antara
kedua jalur itu HARUS diukur, bukan diasumsikan nol.

Hasil ditulis bertahap (satu baris JSON per video) supaya proses yang mati di
tengah jalan tidak menghapus pengukuran yang sudah selesai.

Pemakaian:
    ../../.venv/bin/python uji_video_utuh.py --semua
    ../../.venv/bin/python uji_video_utuh.py --n 8
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.dirname(HERE)
ROOT = os.path.dirname(WEB)
MODEL = os.path.join(HERE, "model", "lstm_body.pt")
CONFIG = os.path.join(ROOT, "segment_out", "v2", "videos_config.json")


def seri_of(label: str) -> str:
    if len(label) >= 4 and label[0] == "s" and label[1] in "1234" and label[2:4] == "_g":
        return "seri" + label[1]
    return ""


def videos(n: int, semua: bool) -> list[dict]:
    cfg = json.load(open(CONFIG))
    out = []
    for v in cfg["videos"]:
        if not os.path.isfile(v["path"]):
            continue
        nama_seri = v["name"].rsplit("_seri", 1)[-1]
        if nama_seri not in ("1", "2", "3", "4"):
            continue
        out.append({**v, "seri": "seri" + nama_seri})
    out.sort(key=lambda v: v["name"])
    if semua:
        return out
    # Sebar merata: satu per seri, berulang.
    per = defaultdict(list)
    for v in out:
        per[v["seri"]].append(v)
    hasil = []
    k = max(1, n // 4)
    for s in sorted(per):
        hasil.extend(per[s][:k])
    return hasil


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--semua", action="store_true")
    ap.add_argument("--jsonl", default=os.path.expanduser(
        "~/.hermes/cache/scratch/video_utuh.jsonl"))
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    daftar = videos(a.n, a.semua)
    sudah = set()
    if os.path.isfile(a.jsonl):
        for baris in open(a.jsonl):
            try:
                d = json.loads(baris)
                if "error" not in d:
                    sudah.add(d["video"])
            except Exception:
                pass
    sisa = [v for v in daftar if v["name"] not in sudah]
    print(f"{len(daftar)} video utuh, {len(sudah)} sudah diukur, {len(sisa)} dikerjakan")
    print(f"{'video':22} {'seri':6} {'domin':7} {'share':6} {'ke':4} {'s':5}", flush=True)

    f = open(a.jsonl, "a")
    gagal = 0
    for i, v in enumerate(sisa, 1):
        t0 = time.time()
        r = subprocess.run([a.python, os.path.join(HERE, "analyze.py"),
                            "--video", v["path"], "--model", MODEL],
                           capture_output=True, text=True)
        if r.returncode != 0:
            gagal += 1
            pesan = (r.stderr or r.stdout).strip()[-400:]
            f.write(json.dumps({"video": v["name"], "error": pesan}) + "\n")
            f.flush()
            print(f"{v['name']:22} GAGAL {pesan[:70]}", flush=True)
            continue
        d = json.loads(r.stdout)
        per = defaultdict(float)
        for s in d["segments"]:
            s_ = seri_of(s["label"])
            if s_:
                per[s_] += s["end"] - s["start"]
        tot = sum(per.values())
        pred = max(per, key=per.get) if per else ""
        share = per.get(v["seri"], 0.0) / tot if tot else 0.0
        baris = {
            "video": v["name"], "seri": v["seri"], "pred": pred,
            "benar": pred == v["seri"], "share_truth": round(share, 4),
            "share_pred": round((per[pred] / tot) if tot else 0.0, 4),
            "gerakan_dominan": d["dominant"]["label"],
            "n_gerakan_anotasi": len([s for s in v["segments"] if seri_of(s["label"])]),
            "n_segmen": len(d["segments"]), "n_windows": d["n_windows"],
            "seq_len": d["seq_len"], "stride": d["stride"],
            "duration": d["duration"], "detik": round(time.time() - t0, 1),
        }
        f.write(json.dumps(baris) + "\n")
        f.flush()
        print(f"{v['name']:22} {v['seri']:6} {pred:7} {share*100:5.0f}% "
              f"{'ya' if baris['benar'] else 'TIDAK':4} {baris['detik']:5.1f}", flush=True)
    f.close()

    # Ringkasan seluruh berkas yang sudah terukur (termasuk dari sesi sebelumnya).
    semua = [json.loads(b) for b in open(a.jsonl)]
    ok = [d for d in semua if d.get("benar")]
    n = len([d for d in semua if "error" not in d])
    err = len([d for d in semua if "error" in d])
    print()
    if n == 0:
        print("belum ada video yang berhasil diukur")
        return 1
    print(f"VIDEO UTUH: seri benar {len(ok)}/{n} = {len(ok)/n:.0%}"
          f"  ({err} gagal, {len(semua)} percobaan)")
    per_seri = defaultdict(lambda: [0, 0])
    for d in semua:
        if "error" in d:
            continue
        per_seri[d["seri"]][1] += 1
        if d.get("benar"):
            per_seri[d["seri"]][0] += 1
    for s in sorted(per_seri):
        b, t = per_seri[s]
        print(f"  {s}: {b}/{t} = {b/t:.0%}")
    return 1 if gagal else 0


if __name__ == "__main__":
    raise SystemExit(main())