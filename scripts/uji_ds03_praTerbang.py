#!/usr/bin/env python3
"""Pra-terbang dataset03: apa yang akan dilakukan 01b, tanpa menulis mp4.

Menjawab satu pertanyaan sebelum upload 600 MB ke Kaggle: **apakah 68 entri
resolve tepat satu berkas, durasinya masih sama, dan orientasinya akan
dinormalkan?** Semua pemeriksaan yang bisa gagal dicetak dengan tanda PASS/FAIL.

Dijalankan lokal dan hasilnya bisa dikutip di laporan; di Kaggle jalankan
`uji_01b_lokal.py` untuk pemeriksaan tahap potong penuh.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(PROJ, "annotasi", "dataset03", "videos_config.json")
UPLOAD = "/home/farharzl/.hermes/cache/scratch/kaggle_upload/ds03"


def probe_dur(p):
    return float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", p], capture_output=True, text=True).stdout.strip() or 0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=CFG)
    ap.add_argument("--upload", default=UPLOAD)
    args = ap.parse_args(argv)
    cfg = json.load(open(args.cfg))
    gagal = 0

    print("=" * 74)
    print("PRA-TERBANG dataset03 — %d entri" % len(cfg["videos"]))
    print("=" * 74)

    # 1. glob unik di folder unggah
    amb = []
    for v in cfg["videos"]:
        pat = v["path_glob"].replace("/kaggle/input/", args.upload + "/", 1)
        pat = pat.replace("/**/", "/", 1)
        hits = [h for h in glob.glob(pat, recursive=True) if os.path.isfile(h)]
        if len(hits) != 1:
            amb.append((v["path_glob"], len(hits)))
    print("\n1. glob unik di folder unggah : %s"
          % ("PASS (%d/%d)" % (len(cfg["videos"]) - len(amb), len(cfg["videos"]))
             if not amb else "FAIL (%d ambigu)" % len(amb)))
    gagal += len(amb)
    for p, n in amb[:5]:
        print("     ", p, "->", n)

    # 2. durasi = gerbang expect_seconds
    drift = []
    for v in cfg["videos"]:
        pat = v["path_glob"].replace("/kaggle/input/", args.upload + "/", 1).replace("/**/", "/", 1)
        hits = [h for h in glob.glob(pat) if os.path.isfile(h)]
        if len(hits) != 1:
            continue
        d = probe_dur(hits[0])
        if abs(d - v["expect_seconds"]) > 1.0:
            drift.append((v["name"], v["expect_seconds"], round(d, 2)))
    print("\n2. durasi == expect_seconds (±1 s) : %s"
          % ("PASS" if not drift else "FAIL %d" % len(drift)))
    gagal += len(drift)
    for x in drift[:5]:
        print("     ", x)

    # 3. label hanya dari CLASSES
    asing = [(v["name"], s["label"]) for v in cfg["videos"]
             for s in v["segments"] if s["label"] not in cfg["classes"]]
    print("\n3. label ⊆ classes              : %s"
          % ("PASS" if not asing else "FAIL %s" % asing[:3]))
    gagal += len(asing)

    # 4. segmen penuh & berurutan
    buruk = []
    for v in cfg["videos"]:
        segs = v["segments"]
        if len(segs) != 1:
            buruk.append((v["name"], "segmen %d" % len(segs)))
            continue
        s = segs[0]
        if abs(s["start"]) > 1e-6 or abs(s["end"] - v["expect_seconds"]) > 0.05:
            buruk.append((v["name"], "bukan 0..durasi"))
        # `end` tidak boleh melebihi durasi STREAM VIDEO: 01b membatalkan
        # seluruh pemotongan bila satu entri saja melewati.
        if s["end"] > v.get("durasi_stream", v["expect_seconds"]) + 1e-6:
            buruk.append((v["name"], "end > durasi stream"))
    print("\n4. satu segmen penuh 0..durasi   : %s"
          % ("PASS" if not buruk else "FAIL %d" % len(buruk)))
    gagal += len(buruk)

    # 5. lokasi = sesi, 4 seri per sesi
    lok = {}
    for v in cfg["videos"]:
        lok.setdefault(v["location"], set()).add(v["segments"][0]["label"])
    timpang = {k: sorted(v) for k, v in lok.items() if len(v) != len(cfg["classes"])}
    print("\n5. tiap sesi punya 4 kelas      : %s (%d sesi)"
          % ("PASS" if not timpang else "FAIL %s" % timpang, len(lok)))
    gagal += len(timpang)

    # 6. rotasi: yang != 0 harus dilaporkan (ffmpeg/01b menerapkannya)
    rot = [(v["name"], v["rot_display"]) for v in cfg["videos"] if v.get("rot_display")]
    print("\n6. berkas ber-display-matrix     : %d (diterapkan otomatis oleh ffmpeg;"
          " JANGAN ekstraksi pose langsung dari berkas mentah)" % len(rot))
    for x in rot:
        print("     ", x)

    # 7. tidak ada duplikat md5 di dalam config
    import hashlib
    h = {}
    dup = []
    for v in cfg["videos"]:
        pat = v["path_glob"].replace("/kaggle/input/", args.upload + "/", 1).replace("/**/", "/", 1)
        hits = [x for x in glob.glob(pat) if os.path.isfile(x)]
        if len(hits) != 1:
            continue
        hh = hashlib.md5(open(hits[0], "rb").read()).hexdigest()
        if hh in h:
            dup.append((v["name"], h[hh]))
        h[hh] = v["name"]
    print("\n7. tidak ada berkas kembar       : %s" % ("PASS" if not dup else "FAIL %s" % dup[:3]))
    gagal += len(dup)

    print("\n%s" % ("SEMUA PASS — aman dilanjutkan ke 01b"
                    if gagal == 0 else "%d PEMERIKSAAN GAGAL — jangan lanjut" % gagal))
    return 0 if gagal == 0 else 1


if __name__ == "__main__":
    sys.exit(main())