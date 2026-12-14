#!/usr/bin/env python3
"""Jalankan sel uji kebocoran dari notebook apa adanya, dengan data Kaggle.

Tujuannya bukan menulis ulang logika, melainkan mengeksekusi teks sel 42 persis
seperti yang akan dijalankan di Kaggle -- hanya variabel lingkungannya yang
diisi dari berkas di `~/kaggle-upload/Output`.
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "dist", "mpstick-src"))

from mpstick import schema                                     # noqa: E402
from mpstick.features import build_clip_features, load_clip    # noqa: E402

NB = os.path.join(PROJ, "implementation/09-kaggle/00_pipeline_dataset03.ipynb")
POSE = "/home/farharzl/kaggle-upload/Output/pose_all (3).csv"
MAN = "/home/farharzl/kaggle-upload/Output/clips_manifest (2).csv"
OUT = os.path.join(PROJ, "implementation/09-kaggle/_uji_sel")
os.makedirs(OUT, exist_ok=True)

nb = json.load(open(NB, encoding="utf-8"))
cell = next("".join(c["source"]) for c in nb["cells"]
            if c["cell_type"] == "code" and "Bisa RUANGAN ditebak" in "".join(c["source"]))
ruangan_src = next("".join(c["source"]) for c in nb["cells"]
                   if c["cell_type"] == "code" and "RUANGAN = {" in "".join(c["source"]))
isi = ruangan_src.split("RUANGAN = {", 1)[1].split("}", 1)[0]
RUANGAN = dict(re.findall(r'"([^"]+)":\s*"([^"]+)"', isi))

labels, SESSIONS = {}, {}
with open(MAN, newline="", encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        c = str(r["clip"]).replace(".mp4", "")
        labels[c] = str(r["label"])
        SESSIONS[c] = str(r.get("location") or "")

per: dict[str, list[dict]] = defaultdict(list)
with open(POSE, newline="", encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        per[r["clip"]].append(r)
for rows in per.values():
    rows.sort(key=lambda r: int(r["frame"]))

feats = []
for i, c in enumerate(sorted(set(labels) & set(per))):
    feats.append(build_clip_features(
        load_clip(c, i, per[c], None, fps=30.0),
        smooth_window=5, gap_fill=10, despike=True))

print("=" * 70)
print("eksekusi sel 42 notebook, tanpa perubahan teks")
print("=" * 70)
ns = {"feats": feats, "labels": labels, "SESSIONS": SESSIONS, "RUANGAN": RUANGAN,
      "np": np, "os": os, "json": json, "OUT_DIR": OUT, "schema": schema,
      "MODE": "body", "print": print}
exec(compile(cell, "<sel-42>", "exec"), ns)
print("=" * 70)
print("sel 42 selesai tanpa error")