#!/usr/bin/env python3
"""Ukur onset audio per klip dan bandingkan dengan `puncak_gerak` di manifest.

Kenapa ini ada:
  Dokumen `docs/KEBUTUHAN-SEGMENTASI-PER-GERAKAN.md` mengutip angka onset audio
  (1.204 onset, IPI median 1,39 s) sebagai bukti INDEPENDEN bahwa detektor pose
  12 frame memecah satu gerakan jadi ~2,4 puncak. Kalau angka itu tidak bisa
  dijalankan ulang dari repo, ia tidak boleh dipakai di laporan.

Yang diukur:
  - onset = kenaikan log-energi RMS (hop 20 ms) di atas persentil 97
  - IPI antar-onset, rasio onset/anotasi
  - klip dengan IPI < 0,6 s (indikasi onset memecah gerakan)

Batas metode:
  Onset audio adalah KETUKAN (suara drill, aba-aba, hentakan), bukan gerakan.
  Rasio 1,27x berarti audio berbunyi lebih sering daripada gerakan bernilai
  satu. Karena itu angka ini dipakai sebagai penanda navigasi dan pembanding,
  BUKAN sebagai penentu batas.

Pemakaian:
    python scripts/uji_onset_audio.py
    python scripts/uji_onset_audio.py --json scripts/hasil_onset_audio.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(PROJ, "annotasi", "dataset03", "manifest_ds03.csv")
VIDEO = os.path.join(PROJ, "annotasi", "dataset03", "video")
SR = 8000
HOP_MS = 20


def onset(a: np.ndarray, persentil: float = 97.0, floor: float = 0.15,
          hop_ms: int = HOP_MS) -> tuple[np.ndarray, np.ndarray]:
    """Kembalikan (indeks onset dalam hop, envelope).

    `persentil`, `floor`, dan `hop_ms` HARUS dilaporkan bersama hasilnya.
    Contoh nyata pada 68 klip DS03 (anotasi 950 puncak):

      hop 20 ms, p97   -> 2.639 onset (2,78x)
      hop 50 ms, p97   -> 1.204 onset (1,27x)   <- pengukuran awal
      hop 20 ms, p99   -> 1.144 onset (1,20x)
      hop 20 ms, p99.5 ->   625 onset (0,66x)

    Selisih 2,78x vs 1,20x bukan perbedaan data, melainkan perbedaan ambang dan
    resolusi. Karena itu jumlah onset TIDAK boleh dikutip tanpa parameter.
    """
    hop = SR * hop_ms // 1000
    n = len(a) // hop
    if n < 10:
        return np.array([], int), np.array([])
    e = np.array([np.sqrt(np.mean(a[i * hop:(i + 1) * hop] ** 2)) for i in range(n)])
    le = np.log1p(100 * e)
    d = np.diff(le)
    thr = max(np.percentile(d, persentil), floor)
    idx, last = [], -99
    for i in range(len(d)):
        if d[i] > thr and i - last > 8:
            idx.append(i)
            last = i
    return np.array(idx, int), e


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--video", default=VIDEO)
    ap.add_argument("--json", default="")
    ap.add_argument("--limit", type=int, default=0, help="0 = semua klip")
    ap.add_argument("--persentil", type=float, default=97.0)
    ap.add_argument("--floor", type=float, default=0.15)
    ap.add_argument("--hop-ms", type=int, default=HOP_MS,
                    help="20 = default repo; 50 = hop yang dipakai pengukuran awal "
                         "(memberi 1.204 onset, 1,27x anotasi)")
    args = ap.parse_args(argv)

    exe = shutil.which("ffmpeg")
    if not exe:
        print("ffmpeg tidak ada")
        return 2
    rows = [r for r in csv.DictReader(open(args.manifest, newline="", encoding="utf-8"))
            if str(r["dipakai"]).strip() == "ya"]
    if args.limit:
        rows = rows[:args.limit]

    tmp = os.path.join(tempfile.mkdtemp(prefix="onset_"), "a.raw")
    hasil = []
    for r in rows:
        p = os.path.join(args.video, r["sesi"], r["file"])
        if not os.path.isfile(p):
            hasil.append({"clip": r["clip"], "error": "berkas tidak ada", "path": p})
            continue
        subprocess.run([exe, "-v", "error", "-i", p, "-map", "0:a", "-ac", "1",
                        "-ar", str(SR), "-f", "s16le", tmp, "-y"], check=False)
        if not os.path.isfile(tmp):
            hasil.append({"clip": r["clip"], "error": "audio tidak terbaca"})
            continue
        a = np.fromfile(tmp, dtype="<i2").astype(np.float32) / 32768
        idx, _ = onset(a, args.persentil, args.floor, args.hop_ms)
        hop = SR * args.hop_ms // 1000
        ipi = np.diff(idx) * hop / SR
        ipi = ipi[(ipi > 0.25) & (ipi < 4.0)]
        detik = len(a) / SR
        ann = int(r["puncak_gerak"])
        hasil.append({
            "clip": r["clip"], "label": r["label"], "detik": round(detik, 2),
            "persentil": args.persentil, "floor": args.floor, "hop_ms": args.hop_ms,
            "onset": int(len(idx)), "anotasi": ann,
            "rasio": round(len(idx) / ann, 3) if ann else None,
            "ipi_median_s": round(float(np.median(ipi)), 3) if len(ipi) else None,
            "onset_per_menit": round(len(idx) / detik * 60, 1) if detik else None,
            "anotasi_per_menit": round(ann / detik * 60, 1) if detik else None,
        })

    ok = [h for h in hasil if "onset" in h and h.get("anotasi")]
    if not ok:
        print("tidak ada klip terukur")
        return 1
    rasio = np.array([h["rasio"] for h in ok if h["rasio"] is not None])
    ipi = np.array([h["ipi_median_s"] for h in ok if h["ipi_median_s"] is not None])
    print("%d/%d klip terukur (hop %d ms, persentil %g, floor %g)"
          % (len(ok), len(rows), args.hop_ms, args.persentil, args.floor))
    print("total onset %d vs anotasi %d -> rasio %.2fx (median klip %.2fx)"
          % (sum(h["onset"] for h in ok), sum(h["anotasi"] for h in ok),
             sum(h["onset"] for h in ok) / sum(h["anotasi"] for h in ok), float(np.median(rasio))))
    print("IPI median %.2f s ; CV antar klip %.2f ; klip IPI < 0,6 s: %d"
          % (float(np.median(ipi)), float(ipi.std() / ipi.mean()), int((ipi < 0.6).sum())))
    print("onset/menit median %.1f ; anotasi/menit median %.1f"
          % (float(np.median([h["onset_per_menit"] for h in ok])),
             float(np.median([h["anotasi_per_menit"] for h in ok]))))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(hasil, fh, indent=1, ensure_ascii=False)
        print("json: %s" % args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())