#!/usr/bin/env python3
"""Bangun notebook 01c dari 01b: 40 klip, 10 lokasi, kelas seri1..seri4.

Kenapa generator, bukan notebook yang disunting tangan:
  Notebook 01c adalah 01b dengan SATU hal berbeda — daftar video. Helper Tahap A
  (kalibrasi, title card, contact sheet), Tahap B (validasi + potong), dan Tahap C
  (QA, LABELS, manifest, ZIP) harus PERSIS sama. Menyalin sel-sel itu ke berkas
  kedua berarti dua salinan kode pemotongan; begitu satu diperbaiki, yang lain
  tertinggal dan hasil kedua notebook berbeda tanpa ada yang tahu mana yang benar.

  Karena itu: sel helper diambil BYTE-IDENTIK dari 01b, hanya sel konfigurasi
  yang ditulis ulang. Kalau 01b berubah, jalankan ulang skrip ini.

Kenapa 01c terpisah dari cabang `dataset02b` di 01b:
  `DATASET` adalah saklar manual. Lupa menyetelnya berarti memotong dataset yang
  salah dan tidak ada satu pun peringatan yang muncul — 01b sendiri masih default
  ke `dataset01`. 01c menghapus saklar itu: satu notebook, satu dataset, tanpa
  keadaan yang bisa salah.

Idempoten: dijalankan dua kali menghasilkan berkas identik. `--check` hanya
memeriksa.

Pakai:
    python build_01c.py [--check]
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
NB_01B = os.path.join(HERE, "01b_batch_videos.ipynb")
NB_01C = os.path.join(HERE, "01c_dataset_40klip.ipynb")
CFG_JSON = os.path.join(PROJ, "annotasi", "gabungan", "videos_10lokasi.json")

# sel konfigurasi di 01b (satu-satunya yang ditulis ulang)
IDX_CFG = 2
# sel yang diambil apa adanya dari 01b
IDX_SALIN = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]


def _fmt(o) -> str:
    """Nilai Python sebagai literal yang stabil (kunci terurut)."""
    return repr(o)


def blok_konfigurasi(videos: list[dict], classes: list[str]) -> str:
    """Teks sel konfigurasi 01c: daftar video + konstanta, tanpa saklar."""
    baris = [
        "# ============================== KONFIGURASI ==============================",
        "# 40 klip / 10 lokasi / 4 kelas (seri1..seri4).",
        "#",
        "# Notebook ini SENGAJA tidak punya saklar `DATASET`. Di 01b, lupa menyetel",
        "# `DATASET` berarti memotong dataset yang salah tanpa satu pun peringatan —",
        "# default-nya masih `dataset01`. Di sini hanya ada satu dataset, jadi tidak",
        "# ada keadaan yang bisa salah.",
        "#",
        "# Sumber daftar: annotasi/gabungan/videos_10lokasi.json (dihasilkan",
        "# scripts/gabung_config_video.py, yang menolak path kembar dan md5 kembar).",
        "# Berkas dihasilkan ulang oleh kaggle/build_01c.py; jangan sunting tangan.",
        "import os",
        "",
        "# --- daftar video --------------------------------------------------------",
        "# Tiap entri:",
        "#   name           : nama pendek, dipakai di nama klip + manifest",
        "#   path           : path PERSIS bila berkas ada di mesin ini. None = pakai",
        "#                    path_glob. Di Kaggle, `path` tidak dipakai.",
        "#   path_glob      : pola glob di /kaggle/input. Folder induk (mis.",
        "#                    'Drill tongkat 3') WAJIB ada di pola: tanpa itu sepuluh",
        "#                    berkas bernama 'Drill tongkat seri 1.mp4' saling tertukar.",
        "#   expect_seconds : durasi yang diharapkan. Gerbang: beda > 1s -> BERHENTI.",
        "#                    Ini yang mencegah lokasi 6 dan 3 tertukar tanpa ketahuan.",
        "#   segments       : satu segmen penuh per berkas; label = seri berkas itu.",
        "#",
        "# Urutan entri = urutan nomor seri GLOBAL (series_01..series_40).",
        f"CLASSES = {_fmt(classes)}",
        "",
        "VIDEOS = [",
    ]
    for v in videos:
        lok = os.path.basename(os.path.dirname(v["path"]))
        baris += [
            "    {",
            f"        # {lok} / {os.path.basename(v['path'])}",
            f"        \"name\": {_fmt(v['name'])},",
            f"        \"path\": {_fmt(v['path']) if os.path.isfile(v['path']) else None},",
            f"        \"path_glob\": {_fmt(v['path_glob'])},",
            f"        \"expect_seconds\": {v['durasi_terukur']},",
            "        \"segments\": [",
        ]
        for s in v["segments"]:
            baris.append(
                f"            {{\"start\": {s['start']}, \"end\": {s['end']}, "
                f"\"label\": {_fmt(s['label'])}}},")
        baris += ["        ],", "    },"]
    baris += [
        "]",
        "",
        "# --- penemuan otomatis ---------------------------------------------------",
        "# MATI, dan tidak bisa dinyalakan: keempat puluh berkas sudah terdaftar.",
        "# Entri liar tanpa label akan menyesatkan laporan cakupan kelas.",
        "AUTO_DISCOVER = False",
        "SEARCH_ROOTS = (\"/kaggle/input\", \"/kaggle/working\", \".\")",
        "MAX_AUTO_VIDEOS = 0",
        "",
        "# --- pemotongan ----------------------------------------------------------",
        "CUT_MODE         = \"reencode\"   # presisi; \"copy\" cepat tapi bisa meleset",
        "KEEP_AUDIO       = False        # dataset pose tidak butuh audio",
        "TARGET_FPS       = 30           # NORMALISASI WAJIB, bukan pilihan.",
        "                               # seq_len=48 adalah tetapan FRAME: fps berbeda",
        "                               # -> panjang DETIK window berbeda.",
        "MIN_CLIP_SECONDS = 1.0",
        "MAX_DRIFT_SECONDS = 0.15",
        "MAX_CUT_PASSES   = 3",
        "",
        "# --- kalibrasi -----------------------------------------------------------",
        "# LEWATI_KALIBRASI=True: A2/A3/A4 tidak men-decode frame.",
        "# Terukur di mesin lokal: A2 289.6s + A3 727.8s + A4 93.4s = 1111s untuk",
        "# 40 video — dan CARD_RUNS/PAUSES/MARK_COLORS tidak dibaca Tahap B/C.",
        "# Set False HANYA bila segmen perlu ditetapkan manual dari panel judul.",
        "LEWATI_KALIBRASI = True",
        "SCENE_THRESHOLD = 0.15",
        "PANEL_CROP      = (0.55, 0.0, 1.0, 0.18)",
        "TITLE_GAP_MIN_RATIO = 0.35",
        "TITLE_STD_FLOOR = 22.0",
        "N_STATS         = 96",
        "DENSE_FRAMES    = 30",
        "DENSE_SCALE     = 340",
        "DENSE_COLS      = 6",
        "PAUSE_THRESHOLD = 0.06",
        "PAUSE_MIN_SEC   = 0.5",
        "PAUSE_MAX_SEC   = 30.0",
        "ACTIVITY_SAMPLES = 240",
        "",
        "# --- gerbang kualitas ----------------------------------------------------",
        "MIN_COVERAGE_RATIO   = 0.50",
        "MIN_CLIPS_PER_CLASS  = 3        # ambang \"INDIKATIF SAJA\" di mpstick/lstm.py",
        "",
        "# --- output --------------------------------------------------------------",
        "OUTPUT_DIR = \"/kaggle/working/output_batch\"",
        "for _sub in (\"clips\", \"previews\", \"metadata\", \"logs\"):",
        "    os.makedirs(os.path.join(OUTPUT_DIR, _sub), exist_ok=True)",
        "",
        "print(f\"konfigurasi: {len(VIDEOS)} video terdaftar | kelas {CLASSES}\")",
        "_n = sum(len(v.get(\"segments\") or []) for v in VIDEOS)",
        "print(f\"  segmen terdaftar : {_n} -> series_01..series_{_n:02d} (nomor GLOBAL)\")",
        "print(f\"  lokasi unik      : {len({os.path.basename(os.path.dirname(v['path'] or v['path_glob'])) for v in VIDEOS})}\")",
        "print(f\"  CUT_MODE={CUT_MODE}  KEEP_AUDIO={KEEP_AUDIO}  OUTPUT_DIR={OUTPUT_DIR}\")",
    ]
    return "\n".join(baris)


MD_ATAS = """# 01c — Dataset 40 Klip / 10 Lokasi / 4 Kelas (seri1..seri4)

Notebook khusus untuk dataset tetap: **40 berkas, 10 lokasi rekam, 4 kelas
seimbang (10 klip per kelas)**. Tidak ada saklar `DATASET` — di 01b, lupa
menyetelnya berarti memotong dataset yang salah tanpa peringatan.

## Beda dengan 01b

| | 01b | 01c |
|---|---|---|
| daftar video | 3 blok + saklar `DATASET` | satu blok `VIDEOS`, 40 entri |
| risiko salah dataset | ada (default `dataset01`) | tidak ada |
| `AUTO_DISCOVER` | bisa dinyalakan | mati, tidak bisa dinyalakan |
| helper Tahap A/B/C | — | **sama persis**, diambil byte-identik dari 01b |

Helper tidak disalin tangan: `kaggle/build_01c.py` mengambil sel-sel itu apa
adanya dari `01b_batch_videos.ipynb`. Kalau 01b diperbaiki, jalankan ulang
generator dan 01c ikut terkoreksi.

## Yang harus benar sebelum percaya hasilnya

1. **Nama folder induk wajib ikut terunggah.** Sepuluh lokasi punya berkas
   bernama `Drill tongkat seri 1.mp4`. Tanpa folder `Drill tongkat N/`,
   `path_glob` tidak bisa membedakannya.
2. **`expect_seconds` adalah gerbang, bukan hiasan.** Beda > 1s menghentikan
   notebook. Itu yang mencegah lokasi 6 dan 3 tertukar tanpa ketahuan.
3. **Satu segmen penuh per berkas.** Label = seri berkas itu (`seri 1` -> `seri1`).
   Tidak ada pemotongan di tengah berkas; batas seri sudah dipisah saat rekam.

## Langkah berikutnya

`02_extract_pose_landmarks.ipynb` -> `05b_body_only_sequences.ipynb` ->
`06_train_lstm.ipynb`.

Catatan hasil lokal pada dataset ini: pipeline bersih, tetapi training
`body`-only mencapai akurasi test **0.322** (peluang tebak 0.250). Rincian di
`docs/HASIL-RANTAI-LOKAL-10LOKASI.md`. Jangan mengulang konfigurasi yang sama
dan berharap angka berbeda.
"""

MD_BAWAH = """## Langkah berikutnya

1. `02_extract_pose_landmarks.ipynb` — butuh folder `clips/` hasil notebook ini.
   Folder klip dipilih otomatis: yang jumlahnya paling banyak, dan notebook
   BERHENTI kalau ada dua kandidat dengan jumlah sama (ambigu).
2. `05b_body_only_sequences.ipynb` — butuh `pose_all.csv` + `clips_manifest.csv`.
3. `06_train_lstm.ipynb` — butuh `seq_body_{train,val,test}.npz`.

## Berkas keluaran

| berkas | isi |
|---|---|
| `output_batch/clips/series_01..40.mp4` | 40 klip, TARGET_FPS=30, tanpa audio |
| `output_batch/metadata/clips_manifest.csv` | klip -> lokasi, label, start/end, drift, sha256 |
| `output_batch/metadata/segments.csv` | segmen yang dipakai |
| `output_batch/batch_clips.zip` | seluruh `output_batch/` untuk diunggah |
"""


def patch_rotasi(src: str) -> str:
    """Tambah kolom `rot` di tabel A1 supaya orientasi tidak salah baca.

    Kenapa: output A1 di Kaggle menampilkan lokasi 3 seri 1..3 sebagai
    `1024x576` — TAMPAK landscape — padahal ketiganya punya display-matrix
    rotation=90 dan klipnya benar 576x1024 (potret); ffmpeg menerapkan
    autorotate saat memotong. Tanpa kolom ini, mudah disimpulkan "ada 3 klip
    landscape di lokasi 3", yang salah.

    Dipanggil dari main() agar tidak hilang saat generator dijalankan ulang.
    """
    LAMA_JUDUL = ('print("\\n%-4s %-20s %9s %8s %11s  %6s  %s"\n'
                  '      % ("#", "nama", "durasi", "fps", "resolusi", "segmen", "cara"))')
    BARU_JUDUL = ('print("\\n%-4s %-20s %9s %8s %11s %4s %6s  %s"\n'
                  '      % ("#", "nama", "durasi", "fps", "resolusi", "rot",\n'
                  '         "segmen", "cara"))')
    LAMA_BARIS = ('    print("%-4d %-20s %8.2fs %8.3f %11s  %6d  %s"\n'
                  '          % (i + 1, v["name"], info.duration, info.fps,\n'
                  '             "%dx%d" % (info.width, info.height),\n'
                  '             len(v.get("segments") or []), cara))')
    BARU_BARIS = ('    _rot = getattr(info, "rotation", 0) or 0\n'
                  '    _tanda = ("" if _rot == 0\n'
                  '              else "  <- POTRET (belum diputar)" if _rot in (-90, 90)\n'
                  '              else "  <- rotasi %d" % _rot)\n'
                  '    print("%-4d %-20s %8.2fs %8.3f %11s %4d  %6d  %s%s"\n'
                  '          % (i + 1, v["name"], info.duration, info.fps,\n'
                  '             "%dx%d" % (info.width, info.height), _rot,\n'
                  '             len(v.get("segments") or []), cara, _tanda))')
    LAMA_RINGKAS = 'print("\\n%d/%d video terbaca" % (len(siap), len(VIDEOS)))'
    BARU_RINGKAS = (
        'print("\\n%d/%d video terbaca" % (len(siap), len(VIDEOS)))\n'
        '_potret = [v["name"] for v in siap\n'
        '           if (getattr(INFO[v["name"]], "rotation", 0) or 0) in (-90, 90)]\n'
        'print("orientasi: %d video bertanda rotasi (potret belum diputar). "\n'
        '      "ffmpeg MENERAPKANnya saat memotong." % len(_potret))\n'
        'if _potret:\n'
        '    print("  %s" % ", ".join(_potret))')
    CATATAN = (
        "# ============ A1: resolusi path & baca properti ============\n"
        "# Kolom `rot` = display-matrix dari stream, NILAI ABSOLUT (probe() memakai\n"
        "# abs()). Resolusi yang ditampilkan adalah nilai MENTAH: 1024x576 + rot=90\n"
        "# = video POTRET yang belum diputar. ffmpeg menerapkan autorotate saat\n"
        "# memotong, jadi klipnya 576x1024.")

    for lama, baru, nama in ((LAMA_JUDUL, BARU_JUDUL, "judul tabel"),
                             (LAMA_BARIS, BARU_BARIS, "baris tabel"),
                             (LAMA_RINGKAS, BARU_RINGKAS, "ringkasan")):
        n = src.count(lama)
        if n != 1:
            raise SystemExit(f"A1: pola {nama} muncul {n}x, diharapkan 1x — "
                             "01b berubah, perbarui patch_rotasi()")
        src = src.replace(lama, baru, 1)
    return src.replace("# ============ A1: resolusi path & baca properti ============",
                       CATATAN, 1)


def lewati_kalibrasi(src: str, label: str) -> str:
    """Bungkus loop `for v in siap:` dengan gerbang LEWATI_KALIBRASI.

    Kenapa: A2/A3/A4 men-decode frame SETIAP video (frames_of) hanya untuk
    menetapkan CARD_RUNS / PAUSES / MARK_COLORS. Pada dataset ini ketiganya
    tidak dibaca Tahap B maupun C — batas seri sudah ditetapkan di sel
    konfigurasi (satu segmen penuh per berkas). Terukur di mesin ini:
    A2 289.6s + A3 727.8s + A4 93.4s = 1111s untuk 40 video, semuanya hangus.

    Definisi fungsi TIDAK diubah — hanya eksekusi loop yang digerbang, supaya
    notebook tetap bisa dipakai untuk kalibrasi bila suatu saat segmen perlu
    ditetapkan manual (set LEWATI_KALIBRASI = False).
    """
    baris = src.splitlines(keepends=True)
    idx = [k for k, ln in enumerate(baris) if re.match(r"^for \w+ in siap\b", ln)]
    if len(idx) != 1:
        raise SystemExit(f"{label}: diharapkan 1 loop 'for v in siap', "
                         f"dapat {len(idx)}")
    k = idx[0]
    kepala, loop, ekor = baris[:k], baris[k:], []
    # loop harus sampai akhir sel; kalau tidak, ada kode top-level setelahnya
    # yang akan salah indentasi — hentikan supaya tidak diam-diam rusak.
    for ln in loop:
        if ln.strip() and not ln[0].isspace() and not ln.startswith("for "):
            # baris top-level setelah loop -> bukan pola yang didukung
            if loop.index(ln) > 0:
                raise SystemExit(f"{label}: ada kode top-level setelah loop "
                                 f"({ln.rstrip()[:50]!r}) — pola berubah, "
                                 "perbarui lewati_kalibrasi()")
    badan = ["    " + ln if ln.strip() else ln for ln in loop]
    gerbang = [
        "# --- gerbang kalibrasi ----------------------------------------------------\n",
        "# Untuk dataset 40 klip ini, batas seri sudah ditetapkan di sel\n",
        "# konfigurasi (satu segmen penuh per berkas), sehingga CARD_RUNS /\n",
        "# PAUSES / MARK_COLORS tidak dibaca Tahap B maupun C.\n",
        "# Terukur: A2 289.6s + A3 727.8s + A4 93.4s = 1111s untuk 40 video.\n",
        "# Set False HANYA bila segmen perlu ditetapkan manual dari panel judul.\n",
        "if not LEWATI_KALIBRASI:\n",
    ]
    return "".join(kepala + gerbang + badan)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    with open(CFG_JSON, encoding="utf-8") as fh:
        cfg = json.load(fh)
    videos, classes = cfg["videos"], cfg["classes"]
    if len(videos) != 40:
        raise SystemExit(f"diharapkan 40 video, dapat {len(videos)}")
    if len({v['name'] for v in videos}) != len(videos):
        raise SystemExit("ada nama entri duplikat")
    if len({v['path_glob'] for v in videos}) != len(videos):
        raise SystemExit("ada path_glob duplikat — glob akan ambigu di Kaggle")
    lokasi = {os.path.basename(os.path.dirname(v["path"])) for v in videos}
    if len(lokasi) != 10:
        raise SystemExit(f"diharapkan 10 lokasi, dapat {len(lokasi)}: {sorted(lokasi)}")
    per_kelas = {c: sum(1 for v in videos
                        for s in v["segments"] if s["label"] == c) for c in classes}
    if len(set(per_kelas.values())) != 1 or min(per_kelas.values()) < 3:
        raise SystemExit(f"kelas tidak seimbang / terlalu tipis: {per_kelas}")

    with open(NB_01B, encoding="utf-8") as fh:
        nb_b = json.load(fh)

    keluaran = {
        "cells": [
            {"cell_type": "markdown", "metadata": {}, "source": MD_ATAS.splitlines(keepends=True)},
            {"cell_type": "code", "metadata": {}, "execution_count": None,
             "outputs": [], "source": blok_konfigurasi(videos, classes).splitlines(keepends=True)},
        ],
        "metadata": dict(nb_b.get("metadata") or {}),
        "nbformat": nb_b.get("nbformat", 4),
        "nbformat_minor": nb_b.get("nbformat_minor", 5),
    }
    # sel helper: diambil apa adanya, byte-identik, urutan dipertahankan
    IDX_KALIBRASI = {6: "A2", 7: "A3", 8: "A4"}
    for i in IDX_SALIN:
        c = json.loads(json.dumps(nb_b["cells"][i]))     # deep copy
        if i == 1:      # markdown "Cara pakai" 01b tidak berlaku di sini
            continue
        if i == 0:      # judul 01b diganti judul 01c (sudah jadi sel pertama)
            continue
        if i in IDX_KALIBRASI:
            c["source"] = lewati_kalibrasi(
                "".join(c["source"]), IDX_KALIBRASI[i]).splitlines(keepends=True)
        if i == 5:      # A1: tambah kolom rot (orientasi tidak boleh salah baca)
            c["source"] = patch_rotasi("".join(c["source"])).splitlines(keepends=True)
        keluaran["cells"].append(c)
    keluaran["cells"].append(
        {"cell_type": "markdown", "metadata": {},
         "source": MD_BAWAH.splitlines(keepends=True)})

    # validasi sintaks semua sel kode
    for i, c in enumerate(keluaran["cells"]):
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        bersih = "\n".join(ln for ln in src.splitlines()
                           if not ln.startswith(("%", "!")))
        try:
            ast.parse(bersih)
        except SyntaxError as exc:
            raise SystemExit(f"sel {i} tidak sah: {exc}")

    teks = json.dumps(keluaran, indent=1, ensure_ascii=False) + "\n"
    if args.check:
        ada = os.path.isfile(NB_01C)
        print(f"--check: 01c {'ADA' if ada else 'belum ada'}, "
              f"{len(keluaran['cells'])} sel, {len(teks)} byte")
        return 0
    with open(NB_01C, "w", encoding="utf-8") as fh:
        fh.write(teks)
    print(f"ditulis: {os.path.basename(NB_01C)}  "
          f"{len(keluaran['cells'])} sel, {len(teks)} byte")
    print(f"  video {len(videos)} | lokasi {len(lokasi)} | kelas {per_kelas}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
