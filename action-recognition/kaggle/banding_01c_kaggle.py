#!/usr/bin/env python3
"""Bandingkan output A1 di notebook Kaggle dengan artefak 01c lokal.

Kenapa skrip ini ada:
  Notebook hasil unduhan dari Kaggle membawa OUTPUT eksekusi. Itu satu-satunya
  bukti bahwa konfigurasi 01c benar-benar jalan di Kaggle, dan satu-satunya cara
  memeriksa apakah berkas yang diunggah identik dengan yang dipakai lokal.
  Selisih resolusi/fps/durasi berarti dataset yang diunggah BUKAN dataset yang
  dipakai lokal — dan itu membatalkan semua angka acuan.

Pakai:
    python banding_01c_kaggle.py <notebook_unduhan.ipynb>
"""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys

LOCAL_OUT = "/home/farharzl/.hermes/cache/scratch/uji01c/out_batch"


def teks_output(nb_path: str, sel: int) -> str:
    with open(nb_path, encoding="utf-8") as fh:
        nb = json.load(fh)
    return "".join(x.get("text") or [] for x in nb["cells"][sel].get("outputs") or [])


def parse_a1(teks: str) -> dict[int, dict]:
    """Baris tabel A1 -> {nomor_urut: {nama, durasi, fps, resolusi}}."""
    hasil = {}
    for ln in teks.splitlines():
        m = re.match(r"^\s*(\d+)\s+(sesi_\S+)\s+([\d.]+)s\s+([\d.]+)\s+(\d+)x(\d+)", ln)
        if m:
            hasil[int(m.group(1))] = {
                "nama": m.group(2), "durasi": float(m.group(3)),
                "fps": float(m.group(4)),
                "resolusi": f"{m.group(5)}x{m.group(6)}"}
    return hasil


def probe(path: str) -> tuple[str, float, float]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,avg_frame_rate", "-of", "json", path],
        capture_output=True, text=True).stdout
    v = json.loads(out)["streams"][0]
    num, den = (v.get("avg_frame_rate") or "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    return f"{v['width']}x{v['height']}", fps


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    a1 = parse_a1(teks_output(sys.argv[1], 4))
    print(f"entri A1 di notebook Kaggle: {len(a1)}/40")

    mani = os.path.join(LOCAL_OUT, "metadata", "clips_manifest.csv")
    with open(mani, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    beda = []
    print(f"\n{'gs':>3}  {'kaggle':11s} {'lokal':11s} {'d fps':>7s}  nama")
    for r in rows:
        gs = int(r["global_series"])
        k = a1.get(gs)
        if not k:
            beda.append((gs, "tidak ada di A1", "", ""))
            continue
        resolusi, fps = probe(os.path.join(LOCAL_OUT, "clips", r["clip"]))
        d_fps = abs(fps - k["fps"])
        tanda = "" if (resolusi == k["resolusi"] and d_fps < 1.0) else "  <-- BEDA"
        if tanda:
            beda.append((gs, k["resolusi"], resolusi, f"fps {k['fps']:.2f} vs {fps:.2f}"))
        print(f"{gs:3d}  {k['resolusi']:11s} {resolusi:11s} {d_fps:7.2f}  {k['nama']}{tanda}")

    print(f"\nselisih: {len(beda)}")
    for b in beda:
        print("  ", b)

    # sebaran resolusi kedua sisi — ketidaksamaan di sini berarti orientasi beda
    def sebaran(nilai):
        d = {}
        for v in nilai:
            d[v] = d.get(v, 0) + 1
        return dict(sorted(d.items()))

    print("\nsebaran resolusi Kaggle:", sebaran(k["resolusi"] for k in a1.values()))
    lokal_res = [probe(os.path.join(LOCAL_OUT, "clips", r["clip"]))[0] for r in rows]
    print("sebaran resolusi lokal :", sebaran(lokal_res))
    return 0 if not beda else 1


if __name__ == "__main__":
    raise SystemExit(main())
