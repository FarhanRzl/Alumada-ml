#!/usr/bin/env python3
"""Suntikkan blok VIDEOS dataset02b (10 lokasi) ke sel konfigurasi 01b.

Kenapa lewat skrip, bukan sunting `.ipynb` langsung:
  - `kaggle/build_notebooks.py` TIDAK menghasilkan 01b (hanya 02-06). Jadi tidak
    ada generator yang akan menimpa, tetapi juga tidak ada yang menjamin blok
    itu konsisten dengan skrip penghasilnya.
  - Blok VIDEOS dihasilkan `scripts/gabung_config_video.py`. Menyalinnya dengan
    tangan berarti dua sumber kebenaran; skrip ini menyuntik hasil skrip itu
    apa adanya, di antara penanda, sehingga menjalankan ulang = hasil sama.

Idempoten: blok lama di antara BEGIN/END diganti, bukan ditumpuk.
Setiap sel kode divalidasi `ast.parse` sebelum file ditulis.

Pakai:
    python kaggle/patch_01b_dataset02b.py            # tulis
    python kaggle/patch_01b_dataset02b.py --check     # hanya laporkan
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "01b_batch_videos.ipynb")
BLOK = os.path.join(HERE, "..", "..", "annotasi", "gabungan", "videos_blok.py")
BEGIN = "# ===== BEGIN BLOK dataset02b (dihasilkan scripts/gabung_config_video.py) ====="
END = "# ===== END BLOK dataset02b ====="


def baca_blok() -> str:
    """Blok dari skrip penghasil; nama daftar di sana VIDEOS_02B/CLASSES_02B."""
    path = os.path.abspath(BLOK)
    if not os.path.isfile(path):
        raise SystemExit(
            f"blok belum dibuat: {path}\n"
            "jalankan dulu:\n"
            "  python scripts/gabung_config_video.py \\\n"
            "      --config annotasi/dataset02/config/videos_config.json \\\n"
            "               annotasi/dataset02b/config/videos_config.json \\\n"
            "      --out-json annotasi/gabungan/videos_10lokasi.json \\\n"
            "      --out-py annotasi/gabungan/videos_blok.py \\\n"
            "      --min-clips 3 --path-glob")
    with open(path, encoding="utf-8") as fh:
        isi = fh.read().rstrip() + "\n"
    ast.parse(isi)                      # blok harus sah sendiri
    return isi


def ganti_blok(src: str, blok: str) -> str:
    """Ganti isi antara penanda; kalau penanda belum ada, selipkan sebelum
    baris `if DATASET ==`. Tidak menyentuh bagian lain sel."""
    baru = f"{BEGIN}\n{blok}{END}\n"
    if BEGIN in src:
        i = src.index(BEGIN)
        j = src.index(END, i) + len(END)
        return src[:i] + baru.rstrip("\n") + src[j:]
    jangkar = "\nif DATASET =="
    if jangkar not in src:
        raise SystemExit("sel konfigurasi tidak punya baris 'if DATASET ==' — "
                         "struktur notebook berubah, periksa manual")
    i = src.index(jangkar)
    return src[:i] + "\n" + baru + src[i:]


def sambungkan(src: str) -> str:
    """Tambahkan cabang dataset02b pada pemilihan VIDEOS/CLASSES.

    `DATASET` adalah satu-satunya saklar; cabang baru harus MENGALIHKAN, bukan
    menambah, supaya dua dataset tidak pernah tercampur dalam satu sesi.

    IDEMPOTEN: cek 'sudah ditambal' WAJIB lebih dulu. Kalau tidak, `str.replace`
    di bawah mencocokkan `lama` DI DALAM 'elif DATASET == "dataset02":' (karena
    "elif ..." mengandung substring "if ..."), dan tiap kali skrip dijalankan
    satu cabang dataset02b baru menempel lagi.
    """
    if 'DATASET == "dataset02b"' in src:
        return src

    lama = 'if DATASET == "dataset02":\n    VIDEOS, CLASSES = VIDEOS_02, CLASSES_02\nelse:\n    VIDEOS, CLASSES = VIDEOS_01, CLASSES_01'
    baru = ('if DATASET == "dataset02b":\n'
            '    VIDEOS, CLASSES = VIDEOS_02B, CLASSES_02B\n'
            'elif DATASET == "dataset02":\n'
            '    VIDEOS, CLASSES = VIDEOS_02, CLASSES_02\n'
            'else:\n'
            '    VIDEOS, CLASSES = VIDEOS_01, CLASSES_01')
    if src.count(lama) != 1:
        raise SystemExit(f"blok pemilihan VIDEOS tidak dikenali "
                         f"(ditemukan {src.count(lama)}x) — periksa sel 2 manual")
    return src.replace(lama, baru)


def saklar(src: str) -> str:
    """Dokumentasikan opsi dataset02b di komentar DATASET."""
    lama = ('DATASET = "dataset01"   # "dataset01" = penangkis/pemukul (4+4 klip)\n'
            '                        # "dataset02" = seri1..seri4 (28 klip, 7 lokasi)')
    baru = ('DATASET = "dataset01"   # "dataset01"  = penangkis/pemukul (4+4 klip)\n'
            '                        # "dataset02"  = seri1..seri4 (28 klip, 7 lokasi)\n'
            '                        # "dataset02b" = seri1..seri4 (40 klip, 10 lokasi)\n'
            '                        #               = 7 lokasi dataset02 + folder 6, 9, 10\n'
            '                        #               dari rekaman yang sama (videos_10lokasi.json)')
    if lama in src:
        return src.replace(lama, baru)
    return src


def auto_discover_off(src: str) -> str:
    """Matikan AUTO_DISCOVER untuk dataset02b juga.

    Kalau tidak, 01b memindai /kaggle/input dan menambahkan video yang tidak
    terdaftar dengan segments=[] — pada dataset berisi 40 berkas terdaftar,
    hasilnya entri liar tanpa label yang membuat laporan "N video terdaftar"
    menyesatkan. dataset02 sudah dimatikan untuk alasan yang sama.
    """
    lama = ('if DATASET == "dataset02":\n'
            '    AUTO_DISCOVER = False       # 28 berkas sudah terdaftar semua; jangan tambah liar\n'
            '    MAX_AUTO_VIDEOS = 0')
    baru = ('if DATASET in ("dataset02", "dataset02b"):\n'
            '    AUTO_DISCOVER = False       # semua berkas sudah terdaftar; jangan tambah liar\n'
            '    MAX_AUTO_VIDEOS = 0')
    if lama in src:
        return src.replace(lama, baru)
    return src


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="jangan tulis apa pun")
    args = ap.parse_args()

    blok = baca_blok()
    with open(NB, encoding="utf-8") as fh:
        nb = json.load(fh)

    target = None
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code" and "DATASET =" in "".join(c["source"]):
            target = i
            break
    if target is None:
        raise SystemExit("sel konfigurasi (berisi 'DATASET =') tidak ditemukan")

    src = "".join(nb["cells"][target]["source"])
    n_videos = blok.count('"name":')
    src2 = saklar(src)
    src2 = ganti_blok(src2, blok)
    src2 = sambungkan(src2)
    src2 = auto_discover_off(src2)

    ast.parse(src2)                    # gerbang: sel harus sah sebelum ditulis

    ubah = src2 != src
    print(f"sel konfigurasi : indeks {target}")
    print(f"entri blok      : {n_videos}")
    print(f"berubah         : {ubah}")
    if args.check or not ubah:
        return 0

    shutil.copy2(NB, NB + ".ds02b.bak")
    # source disimpan sebagai list baris; json.dump atas list of str aman,
    # yang merusak adalah menyunting teks JSON-nya langsung.
    nb["cells"][target]["source"] = src2.splitlines(keepends=True)

    # validasi seluruh notebook, bukan hanya sel yang diubah
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code":
            teks = "".join(c["source"])
            # Magic Jupyter ditulis di kolom 0. JANGAN pakai lstrip(): baris
            # lanjutan seperti `      % r.stderr...)` ikut terbuang dan seluruh
            # sel dilaporkan "SyntaxError: '(' was never closed" padahal sah.
            teks = "\n".join("" if ln.startswith(("%", "!")) else ln
                             for ln in teks.splitlines())
            try:
                ast.parse(teks)
            except SyntaxError as exc:
                raise SystemExit(f"sel {i} tidak sah setelah patch: {exc}") from exc

    with open(NB, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    print(f"ditulis         : {NB}  (cadangan: {os.path.basename(NB)}.ds02b.bak)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
