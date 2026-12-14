#!/usr/bin/env python3
"""Kelompokkan rekaman berdasarkan LATAR, tanpa asumsi nama folder.

`latar_cluster.py` mengelompokkan per folder seri (seri1..seri4), jadi tidak bisa
menjawab pertanyaan yang menentukan LOVO: **berapa ruangan yang sebenarnya ada
di dalam satu dataset?** Kalau sesi 1 dan sesi 7 direkam di ruangan yang sama,
leave-one-session-out menghitung kebocoran latar sebagai generalisasi.

Metode: median frame per BERKAS (peraga bergerak, jadi latar = median) -> 8x8
grayscale + rata-rata HSV -> vektor -> jarak kosinus -> rata-rata per SESI.
Ambang tidak disembunyikan: seluruh matriks jarak dicetak supaya bisa diperiksa.

Pemakaian:
  python scripts/latar_sesi.py --root <folder dataset> [--json out.json]
  python scripts/latar_sesi.py --root ... --sesi-pola folder|whatsapp
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

import numpy as np

SISI = 8
N_FRAME = 16


def baca_latar(path: str) -> np.ndarray | None:
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", path], capture_output=True, text=True).stdout.strip() or 0)
    if dur <= 0:
        return None
    step = dur / (N_FRAME + 1)
    frames = []
    for i in range(N_FRAME):
        p = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{step*(i+1):.3f}", "-i", path,
             "-frames:v", "1", "-vf", f"scale={SISI}:{SISI}", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-"], capture_output=True)
        a = np.frombuffer(p.stdout, dtype="uint8")
        if a.size == SISI * SISI * 3:
            frames.append(a.reshape(SISI, SISI, 3).astype(np.float32))
    if len(frames) < 3:
        return None
    med = np.median(np.stack(frames), axis=0)
    gray = med.mean(axis=2) / 255.0
    hsv = med.reshape(-1, 3).mean(axis=0) / 255.0
    return np.concatenate([gray.flatten() - gray.mean(), hsv])


def sesi_of(rel: str, pola: str) -> str:
    parts = rel.split(os.sep)
    if pola == "folder" and len(parts) >= 3:
        return parts[-2]
    f = os.path.basename(rel)
    m = re.match(r"WhatsApp Video (\d{4}-\d\d-\d\d) at (\d\d)\.(\d\d)\.\d\d", f)
    if m:
        return "WA_%s_%s%s" % (m.group(1), m.group(2), m.group(3))
    m = re.match(r"Drill tongkat seri \d \((\d+)\)", os.path.splitext(f)[0])
    if m:
        return "D%02d" % int(m.group(1))
    return os.path.basename(os.path.dirname(os.path.abspath(rel)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--pola", default="sesi", choices=("sesi", "folder"))
    ap.add_argument("--json")
    args = ap.parse_args(argv)

    files = sorted(os.path.join(dp, f) for dp, _, fn in os.walk(args.root)
                   for f in fn if f.lower().endswith((".mp4", ".mov", ".mkv", ".m4v")))
    vecs, sesi = {}, defaultdict(list)
    for i, p in enumerate(files):
        v = baca_latar(p)
        rel = os.path.relpath(p, args.root)
        if v is not None:
            vecs[rel] = v
            sesi[sesi_of(rel, args.pola)].append(rel)
        if i % 20 == 0:
            print("baca %d/%d" % (i, len(files)), flush=True)

    keys = sorted(sesi)
    norm = {}
    for k, v in vecs.items():
        n = np.linalg.norm(v)
        norm[k] = v / n if n else v
    sim = np.eye(len(keys))
    pairs = []
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            if j <= i:
                continue
            s = float(np.median([float(norm[x] @ norm[y]) for x in sesi[a] for y in sesi[b]]))
            sim[i, j] = sim[j, i] = s
            pairs.append((s, a, b))
    pairs.sort(reverse=True)

    print("\nsesi: %d, berkas: %d" % (len(keys), len(vecs)))
    print("\n--- pola kemiripan latar per sesi (rata-rata 2 berkas sejenis) ---")
    for s, a, b in pairs:
        print("  %.2f  %-20s %s" % (s, a, b))

    # kelompok kasar: ambang dipilih setelah melihat distribusi, dan dicetak
    ambang = 0.80 if args.pola == "sesi" else 0.90
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s, a, b in pairs:
        if s >= ambang:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    groups = defaultdict(list)
    for k in keys:
        groups[find(k)].append(k)

    print("\nambang %.2f -> %d kelompok ruangan (dari %d sesi)"
          % (ambang, len(groups), len(keys)))
    for i, (g, mem) in enumerate(sorted(groups.items()), 1):
        print("  R%-2d n=%-2d %s" % (i, len(mem), " ".join(sorted(mem))))
    if len(groups) < len(keys):
        print("\nPERINGATAN: sesi dalam satu kelompok tidak boleh dipecah "
              "antar train/test. LOVO per sesi akan menghitung kebocoran latar "
              "sebagai generalisasi; pakai kelompok ruangan sebagai fold.")

    if args.json:
        json.dump({"sesi": {k: v for k, v in sesi.items()},
                   "kemiripan": pairs, "ambang": ambang,
                   "kelompok": [sorted(m) for m in groups.values()]},
                  open(args.json, "w"), indent=1)
        print("\n-> %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())