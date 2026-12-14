#!/usr/bin/env python3
"""Jalankan server anotasi tongkat di laptop, satu klip per sesi.

Kenapa skrip ini ada: `mpstick/annotate.py` menyediakan `AnnotationSession`
dan `serve_annotation`, tetapi TIDAK punya blok `__main__` maupun fungsi
`main()`. Perintah `python -m mpstick.annotate` tertulis di notebook 03 sel 9
tapi tidak melakukan apa pun. Skrip ini yang menjembatani.

Pakai:
    python run_annotate.py                    # semua klip, mulai dari yang kosong
    python run_annotate.py --clip series_02   # satu klip saja
    python run_annotate.py --list             # status tanpa menjalankan server
    python run_annotate.py --merge            # gabung jadi annotations.csv

Alur anotasi dipaksakan oleh alat (jangan diubah):
    klik ujung A -> klik ujung B -> [Enter] simpan -> frame maju

Urutan A lalu B WAJIB konsisten di semua frame. Kalau dibalik di sebagian
frame, sudut tongkat berbeda 180 derajat dan kolom `angle_deg` menjadi sampah
untuk notebook 05.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

# Impor paket dari repo ini, bukan dari site-packages.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(os.path.dirname(HERE), "action-recognition")
if REPO not in sys.path:
    sys.path.insert(0, REPO)

CLIPS_DIR = os.path.join(HERE, "dataset01", "clips")
ANN_DIR = os.path.join(HERE, "anotasi")
OUT_CSV = os.path.join(HERE, "annotations.csv")

ANN_COLUMNS = (
    "clip", "series", "frame", "t", "stick_source",
    "a_x", "a_y", "a_conf", "b_x", "b_y", "b_conf",
    "length_px", "angle_deg", "frame_w", "frame_h",
)


def clips() -> list[dict]:
    """Daftar klip terurut numerik (series_10 setelah series_9)."""
    import re

    if not os.path.isdir(CLIPS_DIR):
        raise SystemExit(
            f"folder klip tidak ada: {CLIPS_DIR}\n"
            "Ekstrak archive.zip dari notebook 01 sehingga jadi:\n"
            f"  {CLIPS_DIR}/series_01.mp4 ..."
        )
    found = [f for f in os.listdir(CLIPS_DIR) if f.lower().endswith(".mp4")]

    def key(fn: str) -> tuple:
        m = re.search(r"(\d+)", fn)
        return (int(m.group(1)) if m else 10**6, fn)

    return [
        {
            "name": os.path.splitext(f)[0],
            "path": os.path.join(CLIPS_DIR, f),
            "series": int(key(f)[0]) if key(f)[0] != 10**6 else i + 1,
        }
        for i, f in enumerate(sorted(found, key=key))
    ]


def csv_path(klip: str) -> str:
    return os.path.join(ANN_DIR, f"{klip}_stick_annotations.csv")


def jumlah_anotasi(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path, newline="", encoding="utf-8") as f:
        return max(sum(1 for _ in csv.DictReader(f)), 0)


def tampilkan_status() -> None:
    print(f"klip   : {CLIPS_DIR}")
    print(f"output : {ANN_DIR}\n")
    total = 0
    print(f"{'klip':<14}{'anotasi':>9}  {'ukuran':>9}  berkas")
    print("-" * 68)
    for c in clips():
        p = csv_path(c["name"])
        n = jumlah_anotasi(p)
        total += n
        ukuran = f"{os.path.getsize(c['path'])/1e6:.1f} MB"
        print(f"{c['name']:<14}{n:>9}  {ukuran:>9}  {'ADA' if n else '-'}")
    print("-" * 68)
    print(f"total {total} anotasi")

    if total:
        print(f"\nGabungkan dengan:  python {os.path.basename(__file__)} --merge")
    else:
        print(f"\nBelum ada anotasi. Mulai dengan:")
        print(f"  python {os.path.basename(__file__)}")


def jalankan(klip: str | None, port: int) -> None:
    from mpstick.annotate import AnnotationSession, serve_annotation

    daftar = clips()
    if klip:
        cocok = [c for c in daftar if c["name"] == klip]
        if not cocok:
            raise SystemExit(
                f"klip '{klip}' tidak ada. Pilihan: {[c['name'] for c in daftar]}"
            )
        daftar = cocok
    else:
        # Lewati klip yang sudah punya anotasi: sesi berikutnya lanjut ke yang
        # belum tersentuh. Pakai --clip untuk memaksa masuk ke klip tertentu.
        kosong = [c for c in daftar if jumlah_anotasi(csv_path(c["name"])) == 0]
        if not kosong:
            print("Semua klip sudah punya anotasi.")
            tampilkan_status()
            return
        daftar = kosong

    os.makedirs(ANN_DIR, exist_ok=True)
    for c in daftar:
        print("=" * 68)
        print(f"Klip {c['name']} (seri {c['series']})")
        print("=" * 68)
        sesi = AnnotationSession(
            clip=c["name"],
            video_path=c["path"],
            series=c["series"],
            out_dir=ANN_DIR,
            port=port,
            host="127.0.0.1",
            max_side=1280,
            jpeg_quality=88,
        )
        try:
            serve_annotation(sesi, block=True)
        except KeyboardInterrupt:
            print("\ndihentikan. Progres sudah tersimpan per anotasi.")
            break


def gabung() -> None:
    """Gabung semua CSV per klip jadi satu annotations.csv.

    Notebook 03 sel 11 mencari berkas bernama PERSIS `annotations.csv`.
    Server menulis satu berkas per klip, jadi langkah ini wajib.
    """
    if not os.path.isdir(ANN_DIR):
        raise SystemExit(f"belum ada folder anotasi: {ANN_DIR}")

    baris: list[dict] = []
    for c in clips():
        p = csv_path(c["name"])
        if not os.path.exists(p):
            continue
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if not r.get("clip"):
                    r["clip"] = c["name"]
                baris.append(r)
        print(f"  {c['name']:<14} {jumlah_anotasi(p):>5} baris")

    if not baris:
        raise SystemExit("tidak ada anotasi untuk digabung.")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ANN_COLUMNS), extrasaction="ignore")
        w.writeheader()
        w.writerows(baris)

    per_klip: dict[str, int] = {}
    for r in baris:
        per_klip[r["clip"]] = per_klip.get(r["clip"], 0) + 1

    print(f"\n{len(baris)} anotasi -> {OUT_CSV}")
    for k, v in sorted(per_klip.items()):
        print(f"  {k:<14} {v:>5}")
    if len(per_klip) < 2:
        print(
            "\nPERINGATAN: baru satu klip punya anotasi. Notebook 03 memisahkan\n"
            "train/val PER KLIP -- dengan satu klip, tidak ada klip validasi dan\n"
            "build_dataset akan gagal. Anotasi minimal dua klip berbeda."
        )
    print(f"\nUnggah {os.path.basename(OUT_CSV)} sebagai Kaggle Dataset.")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Anotasi dua ujung tongkat untuk notebook 03.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Contoh:\n"
            "  python run_annotate.py --list\n"
            "  python run_annotate.py\n"
            "  python run_annotate.py --clip series_02 --port 8800\n"
            "  python run_annotate.py --merge\n"
        ),
    )
    ap.add_argument("--clip", help="klip yang dianotasi (default: semua yang kosong)")
    ap.add_argument("--port", type=int, default=8765, help="port HTTP (default 8765)")
    ap.add_argument("--list", action="store_true", help="tampilkan status saja")
    ap.add_argument("--merge", action="store_true", help="gabung jadi annotations.csv")
    a = ap.parse_args()

    if a.list:
        tampilkan_status()
    elif a.merge:
        gabung()
    else:
        jalankan(a.clip, a.port)


if __name__ == "__main__":
    main()
