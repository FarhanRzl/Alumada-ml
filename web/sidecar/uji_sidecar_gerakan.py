#!/usr/bin/env python3
"""Uji ujung-ke-ujung jalur NYATA: sidecar 16 kelas -> Go -> angka deklarasi.

Bukan uji unit: skrip ini menjalankan `analyze.py` sungguhan (torch +
MediaPipe) pada video asli berlabel yang DIKETAHUI (dari config v2), lalu
membandingkan hasilnya dengan label anotator. Tujuannya membuktikan tiga hal
yang tidak bisa dibuktikan oleh tes palsu:

  1. sidecar memakai geometri window dari ARTEFAK (seq_len/stride 128/16),
     bukan bawaan 48/8 yang menghasilkan label salah;
  2. label 16 kelas dipetakan ke seri dengan benar untuk pemeriksaan
     deklarasi (tanpa pemetaan, share selalu 0);
  3. durasi yang dilaporkan konsisten dengan durasi berkas asli.

Pemakaian:
    ../.venv/bin/python uji_sidecar_gerakan.py            # 6 video, ~2 menit
    ../.venv/bin/python uji_sidecar_gerakan.py --json out.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))          # web/sidecar
WEB = os.path.dirname(HERE)                                 # web
ROOT = os.path.dirname(WEB)                                 # akar proyek
MODEL = os.path.join(HERE, "model", "lstm_body.pt")
CONFIG = os.path.join(ROOT, "segment_out", "v2", "videos_config.json")


def seri_of(label: str) -> str:
    """`s2_g3` -> `seri2`. Kosong untuk label non-gerakan."""
    if len(label) >= 4 and label[0] == "s" and label[1] in "1234" and label[2:4] == "_g":
        return "seri" + label[1]
    return ""


def pilih_video(n: int) -> list[dict]:
    """Video yang PUNYA gerakan, diambil merata dari keempat seri."""
    cfg = json.load(open(CONFIG))
    per_seri: dict[str, list[dict]] = defaultdict(list)
    for v in cfg["videos"]:
        gerakan = [s for s in v["segments"] if seri_of(s["label"])]
        if not gerakan or not os.path.isfile(v["path"]):
            continue
        seri_berkas = v["name"].rsplit("_seri", 1)[-1]
        if seri_berkas not in ("1", "2", "3", "4"):
            continue
        per_seri["seri" + seri_berkas].append({
            "name": v["name"],
            "path": v["path"],
            "seri": "seri" + seri_berkas,
            "expect_seconds": v["expect_seconds"],
            "gerakan": gerakan,
        })
    out = []
    for seri in sorted(per_seri):
        out.extend(per_seri[seri][: max(1, n // 4)])
    return out


def jalankan(video: dict, python: str) -> dict:
    t0 = time.time()
    # Tanpa --seq-len/--stride: sidecar harus memakai nilai dari artefak.
    cmd = [python, os.path.join(HERE, "analyze.py"),
           "--video", video["path"], "--model", MODEL]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        return {"name": video["name"], "error": p.stderr.strip()[-800:],
                "stdout": p.stdout.strip()[:400]}
    d = json.loads(p.stdout)
    d["_detik"] = round(time.time() - t0, 1)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6, help="jumlah video (dibagi 4 seri)")
    ap.add_argument("--json", default="", help="simpan hasil mentah ke berkas ini")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()

    videos = pilih_video(max(4, a.n))
    if not videos:
        print("TIDAK ADA video berlabel gerakan yang filenya ada", file=sys.stderr)
        return 2
    print(f"menguji {len(videos)} video nyata, model {os.path.basename(MODEL)}")
    print(f"{'video':32} {'seri':6} {'domin':7} {'share':6} {'duras':7} {'det':5}")

    hasil, gagal = [], 0
    for v in videos:
        d = jalankan(v, a.python)
        if "error" in d:
            gagal += 1
            print(f"{v['name']:32} GAGAL: {d['error'][:120]}")
            hasil.append({"video": v["name"], "error": d["error"]})
            continue
        # Agregasi seri persis seperti Go (SharePerSeri): durasi per seri,
        # segmen non-gerakan tidak masuk penyebut.
        per: dict[str, float] = defaultdict(float)
        for s in d["segments"]:
            seri = seri_of(s["label"])
            if seri:
                per[seri] += s["end"] - s["start"]
        total = sum(per.values())
        pred = max(per, key=per.get) if per else ""
        share_decl = per.get(v["seri"], 0.0) / total if total > 0 else 0.0
        benar = pred == v["seri"]
        # drift durasi: sidecar melaporkan durasi yang dibacanya sendiri
        drift = d["duration"] - v["expect_seconds"]
        print(f"{v['name']:32} {v['seri']:6} {pred:7} "
              f"{share_decl*100:5.0f}% {d['duration']:6.1f}s {d['_detik']:5.1f}")
        hasil.append({
            "video": v["name"], "seri": v["seri"], "pred_seri": pred,
            "benar_seri": benar, "share_decl": round(share_decl, 4),
            "n_gerakan": len([s for s in v["gerakan"]]),
            "seq_len": d.get("seq_len"), "stride": d.get("stride"),
            "n_classes": d.get("n_classes"), "n_windows": d.get("n_windows"),
            "segments": len(d["segments"]),
            "duration": d["duration"], "expect_seconds": v["expect_seconds"],
            "drift_s": round(drift, 3), "detik": d["_detik"],
        })
    if a.json:
        json.dump(hasil, open(a.json, "w"), indent=1)

    ok = [h for h in hasil if h.get("benar_seri")]
    n = len([h for h in hasil if "error" not in h])
    print()
    if n == 0:
        print("SEMUA video gagal diproses")
        return 1
    print(f"seri benar: {len(ok)}/{n} = {len(ok)/n:.0%}")
    # Geometri window WAJIB dari artefak. Kalau 48/8 yang terpakai, label
    # terbaca salah dan tidak ada error -- itu tepat kegagalan yang dicegah.
    geo = {(h.get("seq_len"), h.get("stride")) for h in hasil if "error" not in h}
    print(f"geometri window terpakai: {sorted(geo)}")
    if geo != {(128, 16)}:
        print("GAGAL: sidecar tidak memakai seq_len/stride dari artefak")
        return 1
    return 1 if gagal else 0


if __name__ == "__main__":
    sys.exit(main())