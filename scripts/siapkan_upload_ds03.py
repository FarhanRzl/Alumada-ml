#!/usr/bin/env python3
"""Susun folder unggah Kaggle dari config dataset03, lalu zip.

Kenapa tidak memakai folder asli: `path_glob` dataset03 berbentuk
`/kaggle/input/**/<sesi>/<nama berkas>`. Pola itu hanya cocok kalau struktur
folder SESI ikut diunggah. Banyak sesi memakai nama berkas yang sama
("WhatsApp Video 2026-11-27 at 09.31.56.mp4" ada di seri1..seri4), jadi tanpa
folder sesi glob akan mengembalikan 4 kandidat dan 01b berhenti karena ambigu.

Verifikasi di akhir: setiap entri config harus resolve TEPAT SATU berkas di
folder unggah, dan jumlahnya harus sama dengan jumlah entri.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import zipfile

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(PROJ, "annotasi", "dataset03", "videos_config.json")
TUJUAN = "/home/farharzl/.hermes/cache/scratch/kaggle_upload/ds03"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=CFG)
    ap.add_argument("--out", default=TUJUAN)
    ap.add_argument("--zip", action="store_true")
    args = ap.parse_args(argv)

    cfg = json.load(open(args.cfg))
    vids = cfg["videos"]
    if os.path.isdir(args.out):
        shutil.rmtree(args.out)
    ok = gagal = 0
    for v in vids:
        src = os.path.join(PROJ, v["path"]) if v["path"] else None
        if not src or not os.path.isfile(src):
            print("SUMBER HILANG: %s" % v.get("path"))
            gagal += 1
            continue
        dst_dir = os.path.join(args.out, v["location"])
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, os.path.basename(src))
        try:
            os.link(src, dst)          # hardlink: 0 byte tambahan
        except OSError:
            shutil.copy2(src, dst)
        ok += 1

    print("disusun: %d ok, %d gagal" % (ok, gagal))

    # --- verifikasi glob: tiap entri harus tepat 1 kandidat ----------------
    salah = 0
    for v in vids:
        pat = v["path_glob"].replace("/kaggle/input/", args.out + "/", 1)
        pat = pat.replace("**/", "", 1) if pat.startswith(args.out + "/**/") else pat
        hits = [h for h in glob.glob(pat.replace("/**", ""), recursive=True) if os.path.isfile(h)]
        if len(hits) != 1:
            salah += 1
            print("GLOB %s -> %d kandidat: %s" % (v["path_glob"], len(hits),
                                                  [os.path.basename(h) for h in hits[:4]]))
    print("glob: %d/%d entri resolve tepat 1 berkas" % (len(vids) - salah, len(vids)))

    if args.zip:
        zp = args.out.rstrip("/") + ".zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for dp, _, fn in os.walk(args.out):
                for f in fn:
                    p = os.path.join(dp, f)
                    z.write(p, os.path.relpath(p, args.out))
        print("zip: %s (%.1f MB)" % (zp, os.path.getsize(zp) / 1e6))
    return 0 if salah == 0 and gagal == 0 else 1


if __name__ == "__main__":
    sys.exit(main())