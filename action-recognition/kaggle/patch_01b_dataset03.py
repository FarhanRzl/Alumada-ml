#!/usr/bin/env python3
"""Suntikkan blok VIDEOS dataset03 (17 sesi) ke sel konfigurasi 01b.

Idempoten: blok antara penanda diganti, bukan ditumpuk. Setiap sel divalidasi
`ast.parse` sebelum file ditulis. Blok dihasilkan dari
`annotasi/dataset03/videos_config.json` (satu-satunya sumber kebenaran).

Pakai:
  python kaggle/patch_01b_dataset03.py            # tulis
  python kaggle/patch_01b_dataset03.py --check     # laporkan saja
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "01b_batch_videos.ipynb")
CFG = os.path.join(HERE, "..", "..", "annotasi", "dataset03", "videos_config.json")
BEGIN = "# ===== BEGIN BLOK dataset03 (17 sesi, 68 klip) ====="
END = "# ===== END BLOK dataset03 ====="
DATASET_NAME = "dataset03"


def buat_blok() -> str:
    cfg = json.load(open(CFG))
    baris = ["VIDEOS_03 = ["]
    for v in cfg["videos"]:
        baris.append("    {")
        # kutip GANDA, bukan %r: %r menghasilkan kutip tunggal, dan uji lokal
        # yang memetakan "/kaggle/input/" -> folder unggah jadi tidak kena.
        baris.append('        "name": "%s",' % v["name"])
        baris.append('        "path": None,')
        baris.append('        "path_glob": "%s",' % v["path_glob"])
        baris.append('        "expect_seconds": %.3f,' % v["expect_seconds"])
        baris.append('        "location": "%s",' % v["location"])
        baris.append('        "segments": [{"start": 0.0, "end": %.3f, "label": "%s"}],'
                     % (v["segments"][0]["end"], v["segments"][0]["label"]))
        baris.append("    },")
    baris.append("]")
    baris.append("CLASSES_03 = %r" % (cfg["classes"],))
    return "\n".join(baris)


def ganti_blok(src: str, blok: str) -> str:
    baru = f"{BEGIN}\n{blok}\n{END}\n"
    if BEGIN in src:
        i = src.index(BEGIN)
        j = src.index(END, i) + len(END)
        return src[:i] + baru.rstrip("\n") + src[j:]
    anchor = 'if DATASET == "dataset03"'
    if anchor in src:
        raise SystemExit("blok terpasang tapi penanda hilang — periksa notebook")
    k = src.find("VIDEOS, CLASSES =")
    if k < 0:
        raise SystemExit("jangkar 'VIDEOS, CLASSES =' tidak ditemukan")
    baris_awal = src.rfind("\n", 0, src.rfind("\n", 0, k)) + 1
    return src[:baris_awal] + baru + "\n" + src[baris_awal:]


def lewati_kalibrasi(nb: dict) -> int:
    """Bungkus loop `for v in siap:` di A2/A3/A4 dengan gerbang LEWATI_KALIBRASI.

    A2/A3/A4 men-decode frame SETIAP video hanya untuk CARD_RUNS / PAUSES /
    MARK_COLORS, dan ketiganya tidak dibaca Tahap B/C di dataset03 (batas seri
    sudah satu segmen penuh per berkas). Terukur di dataset 40 klip: 1111 s
    hangus untuk 40 video; dataset03 punya 68. Definisi fungsi tidak diubah.
    """
    kena = 0
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if "if not LEWATI_KALIBRASI:" in src:
            continue
        if not (src.startswith("# ============ A2") or
                src.startswith("# ============ A3") or
                src.startswith("# ============ A4")):
            continue
        baris = src.splitlines(keepends=True)
        idx = [k for k, ln in enumerate(baris) if re.match(r"^for \w+ in siap\b", ln)]
        if len(idx) != 1:
            continue            # pola berubah -> lewati, jangan rusak sel
        k = idx[0]
        kepala, loop = baris[:k], baris[k:]
        badan = ["    " + ln if ln.strip() else ln for ln in loop]
        gate = ("# --- gerbang kalibrasi: batas seri sudah satu segmen penuh/berkas ---\n"
                "if not LEWATI_KALIBRASI:\n")
        baru = "".join(kepala + [gate] + badan)
        ast.parse(baru)
        c["source"] = baru.splitlines(keepends=True)
        kena += 1
    # konstanta harus ada di sel konfigurasi sebelum gerbang dieksekusi
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if "KONFIGURASI" in src and "LEWATI_KALIBRASI" not in src:
            src = src.replace('MAX_AUTO_VIDEOS = 12',
                              'MAX_AUTO_VIDEOS = 12\n'
                              '# A2/A3/A4 tidak men-decode frame bila True (tanpa panel judul\n'
                              '# pada dataset03; batas sudah satu segmen penuh per berkas).\n'
                              'LEWATI_KALIBRASI = True', 1)
            ast.parse(src)
            c["source"] = src.splitlines(keepends=True)
    return kena


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    nb = json.load(open(NB, encoding="utf-8"))
    blok = buat_blok()
    ast.parse(blok)
    kena = 0
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if "KONFIGURASI" in src and "VIDEOS_01" in src:
            baru = ganti_blok(src, blok)
            # cabang pemilih dataset: tanpa ini DATASET="dataset03" jatuh ke
            # else dan notebook memakai VIDEOS_01 tanpa suara.
            if 'if DATASET == "dataset03"' not in baru:
                baru = baru.replace(
                    'if DATASET == "dataset02b":',
                    'if DATASET == "dataset03":\n'
                    '    VIDEOS, CLASSES = VIDEOS_03, CLASSES_03\n'
                    'elif DATASET == "dataset02b":', 1)
                baru = baru.replace('DATASET = "dataset01"',
                                    'DATASET = "dataset03"', 1)
            if baru != src:
                kena += 1
                ast.parse(baru)          # sel harus tetap bisa dibaca
                c["source"] = baru.splitlines(keepends=True)
    if not kena:
        print("tidak ada sel konfigurasi yang cocok (sudah terpasang?)")
        return 0
    kena += lewati_kalibrasi(nb)
    print("sel diperbarui: %d, entri VIDEOS_03: %d" % (kena, blok.count('"path_glob"')))
    if args.check:
        print("--check: tidak menulis")
        return 0
    shutil.copy2(NB, NB + ".ds03.bak")
    json.dump(nb, open(NB, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("ditulis: %s (cadangan: %s.ds03.bak)" % (NB, NB))
    return 0


if __name__ == "__main__":
    sys.exit(main())