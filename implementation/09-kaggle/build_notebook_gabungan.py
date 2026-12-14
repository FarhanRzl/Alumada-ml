#!/usr/bin/env python3
"""Bangun SATU notebook Kaggle untuk dataset03 dari sel-sel yang sudah teruji.

Kenapa dibangun dari notebook lama, bukan ditulis ulang: kode 01b/02/05b/06 di
`action-recognition/kaggle/` sudah lolos uji lokal dan membawa puluhan komentar
yang merekam kegagalan nyata (durasi stream vs container, kutip `%r`, penjaga
magnitudo 5 torso, dsb). Menulis ulang berarti menguji ulisan baru, bukan
pipeline-nya. Skrip ini MEMINDAH sel apa adanya lalu menerapkan penggantian
yang tercantum di PATCHES -- setiap penggantian wajib menyentuh tepat satu
tempat, kalau tidak skrip berhenti.

Keluaran:
  implementation/09-kaggle/00_pipeline_dataset03.ipynb
  implementation/09-kaggle/INPUT-DATASET.json     (daftar input Kaggle)
  implementation/09-kaggle/INPUT-DATASET.md

Pemakaian:
  python "implementation/09-kaggle/build_notebook_gabungan.py"
  python "implementation/09-kaggle/build_notebook_gabungan.py" --segmen seri   # 68 klip lama
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
AR = os.path.join(PROJ, "action-recognition")
KG = os.path.join(AR, "kaggle")

NB_01B = os.path.join(KG, "01b_batch_videos.ipynb")
NB_02 = os.path.join(KG, "02_extract_pose_landmarks.ipynb")
NB_05B = os.path.join(KG, "05b_body_only_sequences.ipynb")
NB_06 = os.path.join(KG, "06_train_lstm.ipynb")
CFG_DS03 = os.path.join(PROJ, "annotasi", "dataset03", "videos_config.json")
# Config segmentasi per-gerakan hasil `stage8_segment_helper.py --from-batas`.
# 68 video -> 521 segmen -> 368 gerakan berlabel `sN_gM`.
CFG_V2 = os.path.join(PROJ, "segment_out", "v2", "videos_config.json")
# Peta sesi -> kelompok ruangan (14 kelompok / 17 sesi). Disimpan di repo,
# BUKAN dibaca dari cache scratch: berkas cache terhapus saat prune dan build
# langsung mati (terjadi 3 Des 2026).
RUANGAN_JSON = os.path.join(PROJ, "annotasi", "dataset03", "ruangan.json")

OUT_NB = os.path.join(HERE, "00_pipeline_dataset03.ipynb")
OUT_INPUT_JSON = os.path.join(HERE, "INPUT-DATASET.json")
OUT_INPUT_MD = os.path.join(HERE, "INPUT-DATASET.md")

AMBANG_LATAR = 0.80

# Panjang window untuk mode `gerakan`. Angka berasal dari pengukuran, bukan
# kebiasaan: docs/HASIL-ANOTASI-BATAS-MANUAL.md §4 memberi L=128/S=16 ->
# 79.6% gerakan muat penuh pada grid (84.8% geser bebas), 61 window/klip,
# biaya 2.67x. p90 panjang gerakan 150 f, jadi L=128 masih memotong 20%;
# L=150/S=25 menaikkan cakupan ke 84.8% dengan 38 window/klip (3.12x).
SEQ_LEN_GERAKAN = 128
STRIDE_GERAKAN = 16
# Mode `seri` (68 klip) tetap memakai 48/8: itu konfigurasi yang menghasilkan
# angka LOBO-14 0.821 di docs/HASIL-UJI-LOKAL-PIPELINE-DS03.md. Mengubahnya
# membuat perbandingan lama vs baru tidak lagi setara.
SEQ_LEN_SERI = 48
STRIDE_SERI = 8


# --------------------------------------------------------------------------- #
# pembaca notebook + penggantian terverifikasi
# --------------------------------------------------------------------------- #

def muat(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def sel(nb: dict, idx: int, wajib: str) -> str:
    """Ambil sumber sel `idx`, dan pastikan ia memang sel yang dimaksud."""
    s = "".join(nb["cells"][idx]["source"])
    if wajib not in s:
        raise SystemExit(
            f"sel {idx} tidak memuat penanda {wajib!r} -- notebook sumber berubah. "
            f"Awal sel: {s.splitlines()[0][:100] if s.splitlines() else ''!r}"
        )
    return s


def ganti(s: str, lama: str, baru: str, nama: str) -> str:
    """Ganti `lama` -> `baru`, WAJIB tepat satu tempat.

    Multi-tempat berarti penggantian menyentuh kode yang tidak dimaksud, dan
    hasilnya hanya akan terlihat sebagai kegagalan jauh di belakang.
    """
    n = s.count(lama)
    if n != 1:
        raise SystemExit(f"penggantian {nama!r} menemukan {n} tempat (harus 1): {lama[:80]!r}")
    return s.replace(lama, baru, 1)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.strip("\n").splitlines(True)}


# --------------------------------------------------------------------------- #
# blok VIDEOS_03 dari config + peta ruangan dari latar_sesi.json
# --------------------------------------------------------------------------- #

def _lokasi_dari_rel(rel: str) -> str:
    return os.path.basename(os.path.dirname(str(rel))) or "tanpa_lokasi"


def blok_videos(pakai_segmen: bool) -> tuple[str, list[str], dict, dict, dict]:
    """Bangun literal VIDEOS_03 + CLASSES_03 + peta RUANGAN.

    Dua mode, dan bedanya harus terlihat di notebook (dicek di sel konfigurasi):

      pakai_segmen=False -> 68 video, 1 segmen penuh, 4 kelas `seriN`.
                            Ini jalur yang menghasilkan LOBO-14 0.821.
      pakai_segmen=True  -> 368 klip gerakan dari `segment_out/v2`, label
                            `sN_gM` (16 kelas), tiap klip = satu gerakan.

    Mode gerakan memakai `segments` per video, BUKAN satu entri per segmen:
    entri video tetap 68 supaya `expect_seconds` (gerbang durasi) masih
    membandingkan durasi BERKAS ASLI, dan potongannya berurutan di dalam satu
    berkas -- itu yang membuat tumpang tindih/urutan bisa diperiksa 01b.
    """
    if pakai_segmen:
        cfg = json.load(open(CFG_V2, encoding="utf-8"))
        videos = sorted(cfg["videos"],
                        key=lambda v: (v["location"], v["name"]))
        # `path_glob` TIDAK ada di v2 (config itu hasil stage8_segment_helper,
        # yang hanya menyimpan `path` lokal + segmen). Glob Kaggle diambil dari
        # config terkurasi `annotasi/dataset03/videos_config.json`, dicocokkan
        # lewat `name` -- nama berkas v2 dan v1 identik (`D01_seri1`, dst).
        glob = {v["name"]: v["path_glob"] for v in
                json.load(open(CFG_DS03, encoding="utf-8"))["videos"]}
        hilang_glob = sorted(v["name"] for v in videos
                             if not glob.get(v["name"]))
        if hilang_glob:
            raise SystemExit(
                f"{len(hilang_glob)} video v2 tidak punya path_glob di "
                f"{os.path.relpath(CFG_DS03, PROJ)}: {hilang_glob[:4]}. "
                f"Tanpa glob, Tahap 1 tidak bisa menemukan berkas di Kaggle.")
        for v in videos:
            v["path_glob"] = glob[v["name"]]
        # Kelas = 16 gerakan saja. `persiapan`/`transisi`/`penutupan` ada di
        # config tetapi TIDAK dipakai: rubrik menilai gerakan, dan tiga kelas
        # itu akan menambah 153 sampel yang tidak punya indikator.
        classes = sorted({s["label"] for v in videos for s in v["segments"]
                          if "_g" in s["label"]})
        if len(classes) != 16:
            raise SystemExit(f"kelas gerakan v2 = {len(classes)}, seharusnya 16: {classes}")
        if set(classes) != {"s%d_g%d" % (s, g) for s in (1, 2, 3, 4)
                            for g in (1, 2, 3, 4)}:
            raise SystemExit(f"nama kelas tidak sesuai pola sN_gM: {classes}")
    else:
        cfg = json.load(open(CFG_DS03, encoding="utf-8"))
        videos = sorted(cfg["videos"],
                        key=lambda v: (v["location"], int(v["name"].split("_seri")[-1])))
        classes = list(cfg["classes"])

    baris = []
    for v in videos:
        if pakai_segmen:
            segs = [(float(s["start"]), float(s["end"]), str(s["label"]))
                    for s in v["segments"] if "_g" in s["label"]]
        else:
            segs = [(float(s["start"]), float(s["end"]), str(s["label"]))
                    for s in v["segments"]]
        seg_txt = ", ".join(
            "{\"start\": %s, \"end\": %s, \"label\": %s}"
            % (json.dumps(a), json.dumps(b), json.dumps(lab))
            for a, b, lab in segs)
        # json.dumps, BUKAN %r: repr menghasilkan kutip tunggal, dan `path_glob`
        # harus bisa diganti lewat pencocokan literal '/kaggle/input/' pada uji
        # lokal. Versi sebelumnya memakai %r dan uji lokal gagal "tidak
        # ditemukan" untuk ke-68 video -- substitusi tidak kena, bukan pathnya
        # yang salah.
        baris.append(
            "    {\"name\": %s, \"path\": None,\n"
            "     \"path_glob\": %s,\n"
            "     \"expect_seconds\": %s, \"location\": %s,\n"
            "     \"segments\": [%s]},"
            % (json.dumps(v["name"]), json.dumps(v["path_glob"]),
               json.dumps(v["expect_seconds"]), json.dumps(v["location"]),
               seg_txt)
        )
    teks = "VIDEOS_03 = [\n" + "\n".join(baris) + "\n]\n"
    teks += "CLASSES_03 = %s\n" % json.dumps(classes)

    # peta sesi -> kelompok ruangan: dibaca dari repo, bukan cache scratch.
    #
    # Dulu skrip ini melakukan union-find pada `kemiripan` latar. Itu bergantung
    # pada berkas scratch yang hilang saat prune, sehingga build mati dengan
    # FileNotFoundError. Klaster sekarang disimpan sebagai hasil putusan
    # (`annotasi/dataset03/ruangan.json`) dengan alasan per kelompok.
    d = json.load(open(RUANGAN_JSON, encoding="utf-8"))
    sesi = sorted({v["location"] for v in videos})
    ruangan: dict[str, str] = {}
    for kode, anggota in d["grup"].items():
        for s in anggota:
            ruangan[s] = kode
    hilang = sorted(set(sesi) - set(ruangan))
    asing = sorted(set(ruangan) - set(sesi))
    if hilang or asing:
        raise SystemExit(
            f"RUANGAN tidak cocok dengan sesi dataset: belum dipetakan {hilang}, "
            f"tidak ada di data {asing}. Perbaiki {RUANGAN_JSON}.")
    # Kode grup dipertahankan apa adanya (R01..R14): nomor ulang berdasarkan
    # urutan akan bergeser setiap kali sesi ditambah, dan angka LOBO lama tidak
    # lagi bisa dibandingkan.
    ukuran_grup = {k: len(v) for k, v in d["grup"].items()}
    ringkas = {
        "n_video": len(videos),
        "n_segmen": sum(len([s for s in v["segments"] if "_g" in s["label"]])
                        if pakai_segmen else len(v["segments"]) for v in videos),
        "n_gerakan": sum(1 for v in videos for s in v["segments"] if "_g" in s["label"]),
    }
    return teks, classes, ruangan, ukuran_grup, ringkas


# --------------------------------------------------------------------------- #
# sel-sel baru (tidak ada di notebook lama)
# --------------------------------------------------------------------------- #

HEADER = """
# 00 — Pipeline dataset03 (drill tongkat) : video mentah -> clip -> pose -> LSTM

Satu notebook untuk seluruh rantai. Dijalankan di Kaggle, GPU **T4** (GPU hanya
dipakai mulai Tahap 6; Tahap 1-5 CPU).

## Input yang harus di-attach (2 dataset, tidak lebih)

| # | dataset Kaggle | isi | dipakai tahap |
|---|---|---|---|
| 1 | `mpstick-src` | paket `mpstick/` + `arn/` + `VERSI.txt` | semua tahap |
| 2 | `ds03` | 17 folder sesi, 68 berkas mp4 (571 MB) | Tahap 1 |

Tidak ada input lain. Semua hasil antara (klip, pose CSV, sequence .npz)
dihitung di notebook ini dan tinggal di `/kaggle/working`, jadi tidak perlu
mengunggah ulang di antara tahap.

## Kenapa satu notebook, padahal dulu dipisah

Pemisahan lama punya satu alasan sah: sesi Kaggle bisa mati saat idle, dan
ekstraksi pose mahal untuk diulang. Notebook ini menjawabnya dengan
**cache di `/kaggle/working`**: setiap tahap memeriksa artefaknya sendiri dan
melewati pekerjaan yang sudah ada. Kalau sesi mati di Tahap 4, mengulang dari
sel 1 tidak mengulang Tahap 1-3.

Kerugian yang harus disebut: **tanpa versioning save**, `/kaggle/working`
hilang saat sesi berakhir. Untuk menjalankan ulang tanpa video, unggah
`out/pose_all.csv` + `output_batch/metadata/clips_manifest.csv` sebagai satu
dataset, lalu set `PAKAI_POSE_CACHE = True` di sel konfigurasi.

## Angka yang dilaporkan, dan yang TIDAK

| metrik | fold | boleh dikutip? |
|---|---|---|
| LOBO (ruangan) | **14** | **ya** -- inilah klaim generalisasi |
| LOVO (sesi) | 17 | tidak sendirian -- 4 sesi berbagi satu ruangan |
| LOOCV (klip) | 68 | tidak -- mengukur hafalan klip |

Peluang tebak 4 kelas = **0.250**. Setiap akurasi dicetak bersama peluang dan
lift, sesuai aturan proyek. Uji kebocoran latar di Tahap 8 mengukur apakah
fitur menebak ruangan; kalau ya, akurasi kelas tidak boleh disebut
"mengenali gerakan" tanpa catatan itu.
"""

TAHAP1_MD = """
## Tahap 1 — Konfigurasi

`VIDEOS_03` di bawah dihasilkan dari `annotasi/dataset03/videos_config.json`
(bukan diketik tangan). Tiap entri = satu berkas = satu seri = satu segmen
penuh, dengan `expect_seconds` dari durasi **stream video** berkas itu sendiri.

`RUANGAN` memetakan sesi -> kelompok ruangan, dihasilkan dari kemiripan latar
(`scripts/latar_sesi.py`, ambang 0.80). Ini yang membuat LOBO 14 fold bisa
dihitung: D02, D04, D07 dan satu sesi WhatsApp terbukti satu ruangan
(kemiripan 0.915-0.949), jadi menahannya satu per satu sebagai "lokasi baru"
akan menghitung kebocoran sebagai generalisasi.
"""

TAHAP4_MD = """
## Tahap 4 — Potong klip (ffmpeg, 30 fps, rotasi diterapkan)

68 segmen -> `series_01..68.mp4`. Yang dijaga di sini:

* `TARGET_FPS = 30` menormalkan semua berkas. `seq_len = 48` adalah tetapan
  FRAME, jadi fps berbeda berarti panjang detik window berbeda.
* ffmpeg **menerapkan** display-matrix rotasi; PyAV/posecore mengabaikannya.
  Empat berkas dataset03 aslinya rot -90, jadi klip yang lolos ke Tahap 5
  sudah tegak. Dibuktikan di sel QA: `klip ber-rotasi` harus 0.
* `expect_seconds` dari durasi stream video, bukan container. D08 seri 1 punya
  stream 21.9949 s tetapi audio 22.2154 s; memakai container membuat `end`
  melewati durasi video dan pemotongan dibatalkan seluruhnya.
"""

TAHAP7_MD = """
## Tahap 7 — Evaluasi berkelompok: LOBO 14 fold (angka yang dikutip)

Setiap fold menahan SATU KELOMPOK RUANGAN (semua sesinya). Model dilatih pada
ruangan lain dan diuji pada ruangan yang belum pernah dilihat.

Kenapa bukan LOVO 17 sesi: D02, D04, D07 dan `WA_2026-11-27_0931` satu ruangan
(kemiripan latar 0.915-0.949). Menahan D02 saja meninggalkan D04 di train --
model masih melihat ruangan itu, jadi angkanya bukan generalisasi ruangan.

`val` **tidak** dipakai sebagai early-stopping. Terukur pada data lama: pada
10/10 fold val-loss naik monoton sejak epoch 1 (1.293 -> 2.686 di epoch 13),
sehingga early stopping berhenti di epoch 1 dan fold dinilai pada model yang
baru belajar satu epoch. Val di sini dipakai untuk MENGUKUR.
"""

TAHAP8_MD = """
## Tahap 8 — Uji kebocoran latar (gerbang, bukan pelengkap)

`docs/HASIL-UJI-KEBOCORAN-LATAR.md` mengukur pada 40 klip lama: fitur `body`
menebak **lokasi 0.650** padahal peluangnya 0.100 (6.5x), dan resolusi kamera
saja sudah 0.300. Artinya fitur memuat sidik ruangan.

Sel ini mengulang uji itu pada dataset03 memakai fitur yang benar-benar
dilatih, tanpa membaca ulang video:

1. Bisakah KELOMPOK RUANGAN ditebak dari vektor fitur? (nearest centroid,
   leave-one-clip-out). Peluang 1/14 = 0.071.
2. Berapa akurasi KELAS dari vektor yang sama? (LOOCV + LOBO ringan)

Kalau no.1 jauh di atas 0.071, akurasi kelas dari LSTM tidak boleh diklaim
sebagai "mengenali gerakan" tanpa menyebutkan bahwa ruangan ikut terbaca.
"""

TAHAP9_MD = """
## Tahap 9 — Ringkasan & artefak

Semua yang perlu diunduh dari sesi ini, plus satu tabel ringkas yang menyebut
peluang tebak di sebelah setiap akurasi.
"""


def sel_konfigurasi(blok: str, ruangan: dict, ukuran_grup: dict,
                    seq_len: int, stride: int, segmen: bool) -> str:
    peta = "\n".join("    %s: %s," % (json.dumps(k), json.dumps(v))
                     for k, v in sorted(ruangan.items()))
    grup_multi = {k: v for k, v in ukuran_grup.items() if v > 1}
    judul = "gerakan per segmen" if segmen else "satu seri per berkas"
    if segmen:
        # Dua segmen anotasi manual panjangnya tepat 1,000 s (30 f). Batas QA
        # 1,0 s menolaknya hanya karena pembulatan potong, jadi batas mode ini
        # 0,9 s -- masih menolak klip < 27 frame.
        min_clip, min_cov = 0.9, 0.0
        catatan = ("# MIN_COVERAGE_RATIO 0: cakupan per berkas pada mode gerakan memang\n"
                   "# 0.19-0.50 (hanya gerakan dipertahankan; sisanya persiapan,\n"
                   "# transisi, penutupan). Ambang 0.50 hanya mencetak peringatan, dan\n"
                   "# peringatan yang selalu muncul di 68 berkas akan diabaikan orang.")
    else:
        min_clip, min_cov = 1.0, 0.50
        catatan = "# Cakupan 0.50 berlaku: satu berkas = satu segmen penuh."
    unit = '"gerakan"' if segmen else '"seri"'
    # Substitusi token, bukan str.format: template memuat f-string dengan kurung
    # kurawal, dan `{blok}` di dalam string yang dipecah oleh `+` hanya terikat
    # ke potongan terakhir -- itu yang membuat notebook hasil build berisi
    # literal "{blok}" (bug 3 Des 2026).
    tpl = '''
# ============================== KONFIGURASI ==============================
import os

DATASET = "dataset03"
PAKAI_POSE_CACHE = False    # True: lewati Tahap 1-5, pakai pose_all.csv yang di-attach
UNIT_SEGMEN = @UNIT@  # satu sampel = gerakan (17 video x 4 seri -> 368) atau satu berkas seri

# --- daftar video + segmen: @JUDUL@ ----------------------- #
# 68 berkas sumber. Jumlah segmen per berkas BUKAN 1 pada mode gerakan:
# segmen = hasil anotasi manual (segment_out/batas.csv), 368 gerakan total.
@BLOK@

# --- kelompok RUANGAN (dari kemiripan latar, ambang 0.80) ----------------- #
# 17 sesi hanya menempati 14 ruangan; ini yang membuat LOBO 14 fold sah.
# Grup berisi >1 sesi: @GRUP@
# Sumber putusan: annotasi/dataset03/ruangan.json (bukan dihitung saat build).
RUANGAN = {
@PETA@
}

# --- panjang window (FRAME, bukan detik) ---------------------------------- #
# seq_len = batas ATAS padding; tiap sampel tetap membawa `length` aslinya,
# dan model memakai pack_padded_sequence sehingga langkah padding diabaikan.
SEQ_LEN = @SEQ@
STRIDE  = @STRIDE@

# --- direktori ------------------------------------------------------------ #
WORK       = "/kaggle/working"
OUTPUT_DIR = os.path.join(WORK, "output_batch")   # klip hasil potong
OUT_DIR    = os.path.join(WORK, "out")            # pose csv, sequence, model
for _d in (os.path.join(OUTPUT_DIR, "clips"),
           os.path.join(OUTPUT_DIR, "previews"),
           os.path.join(OUTPUT_DIR, "metadata"),
           os.path.join(OUTPUT_DIR, "logs"),
           OUT_DIR):
    os.makedirs(_d, exist_ok=True)

# --- pemotongan (nilai diwarisi dari 01b, jangan diubah tanpa mengukur) --- #
AUTO_DISCOVER    = False   # semua berkas sudah terdaftar
SEARCH_ROOTS     = ("/kaggle/input", "/kaggle/working", ".")
MAX_AUTO_VIDEOS  = 0
CUT_MODE         = "reencode"
KEEP_AUDIO       = False
TARGET_FPS       = 30      # seq_len ditetapkan dalam FRAME, bukan detik
MIN_CLIP_SECONDS = @MINCLIP@
MAX_DRIFT_SECONDS = 0.15
MAX_CUT_PASSES   = 3
@CATATAN_MODE@
MIN_COVERAGE_RATIO = @MINCOV@
MIN_CLIPS_PER_CLASS = 3

print(f"dataset   : {DATASET}")
print(f"unit      : {UNIT_SEGMEN}")
print(f"video     : {len(VIDEOS_03)} entri, {len(CLASSES_03)} kelas {CLASSES_03}")
print(f"segmen    : {sum(len(v['segments']) for v in VIDEOS_03)} -> series_01..series_{sum(len(v['segments']) for v in VIDEOS_03):02d}")
print(f"sesi      : {len(set(v['location'] for v in VIDEOS_03))}")
print(f"ruangan   : {len(set(RUANGAN.values()))} kelompok")
print(f"peluang   : {1/len(CLASSES_03):.3f} ({len(CLASSES_03)} kelas)")
print(f"OUTPUT_DIR: {OUTPUT_DIR}")
print(f"OUT_DIR   : {OUT_DIR}")

# Nama yang dipakai sel-sel yang diwarisi dari 01b/05b: mereka membaca VIDEOS dan
# CLASSES. Diikat di sini supaya sel itu tetap apa adanya -- bukan disunting
# satu per satu, yang berarti sel yang diuji berbeda dari notebook aslinya.
VIDEOS, CLASSES = VIDEOS_03, CLASSES_03
'''
    for tok, val in (("@UNIT@", unit), ("@JUDUL@", judul), ("@BLOK@", blok),
                     ("@PETA@", peta), ("@GRUP@", str(grup_multi)),
                     ("@SEQ@", str(seq_len)), ("@STRIDE@", str(stride)),
                     ("@MINCLIP@", str(min_clip)),
                     ("@CATATAN_MODE@", catatan), ("@MINCOV@", str(min_cov))):
        tpl = tpl.replace(tok, val)
    sisa = re.findall(r"@[A-Z_]+@", tpl)
    if sisa:
        raise SystemExit(f"token konfigurasi tidak tersubstitusi: {sorted(set(sisa))}")
    return tpl


SEL_VERIFIKASI_KLIP = '''
# Verifikasi Tahap 4: jumlah klip, penomoran, drift, rotasi, manifest.
# Ini gerbang yang sama dengan uji_01b_lokal.py, dijalankan di dalam notebook
# supaya kegagalan berhenti di sini -- bukan dua tahap kemudian di Tahap 6.
import csv as _csv2

print("=" * 70)
print("VERIFIKASI KLIP")
print("=" * 70)
_gagal = []
print(f"segmen direncanakan : {len(PLAN)}")
print(f"klip dipotong       : {len(CUTS)}")
print(f"klip lolos QA       : {sum(1 for q in QA if q.get('ok'))}/{len(QA)}")
if len(CUTS) != len(PLAN):
    _gagal.append(f"klip {len(CUTS)} != segmen {len(PLAN)}")

_nomor = sorted(c["global_series"] for c in CUTS)
if _nomor != list(range(1, len(CUTS) + 1)):
    _gagal.append(f"nomor seri tidak berurutan: {_nomor[:5]}..{_nomor[-3:]}")

_nama = [c["clip"] for c in CUTS]
if len(set(_nama)) != len(_nama):
    _gagal.append("nama klip duplikat")

_drift = max((abs(c["drift_seconds"]) for c in CUTS), default=0.0)
print(f"drift maksimum      : {_drift:.3f}s (batas {MAX_DRIFT_SECONDS})")
if _drift > MAX_DRIFT_SECONDS:
    _gagal.append(f"drift {_drift:.3f}s melebihi batas")

_pendek = [c["clip"] for c in CUTS if c["actual_seconds"] < MIN_CLIP_SECONDS]
if _pendek:
    _gagal.append(f"klip terlalu pendek: {_pendek}")

# Gerbang mode gerakan: tiap gerakan harus berada di SATU berkas sumber, dan
# label harus cocok dengan seri berkasnya (`s2_g3` hanya boleh dari berkas
# `..._seri2`). Tanpa ini, label tertukar lolos tanpa satu pun error.
if UNIT_SEGMEN == "gerakan":
    _lintas = []
    for _c in CUTS:
        _vseri = int(_c["video"].split("_seri")[-1])
        _lseri = int(_c["label"].split("_")[0][1:])
        if _vseri != _lseri:
            _lintas.append((_c["clip"], _c["label"], _c["video"]))
    print(f"label != seri berkas: {len(_lintas)} (harus 0)")
    if _lintas:
        _gagal.append(f"label tidak cocok seri berkas: {_lintas[:4]}")
    _lbl = {}
    for _c in CUTS:
        _lbl[_c["label"]] = _lbl.get(_c["label"], 0) + 1
    _kosong = [k for k in CLASSES_03 if _lbl.get(k, 0) == 0]
    if _kosong:
        _gagal.append(f"kelas tanpa segmen: {_kosong}")
    print(f"segmen per kelas    : min {min(_lbl.values())}, max {max(_lbl.values())}")

_clips_dir = os.path.join(OUTPUT_DIR, "clips")
_putar = []
for c in CUTS:
    _p = os.path.join(_clips_dir, c["clip"])
    if os.path.isfile(_p) and probe(_p).rotation != 0:
        _putar.append((c["clip"], probe(_p).rotation))
print(f"klip ber-rotasi     : {len(_putar)} (harus 0)")
if _putar:
    _gagal.append(f"klip masih membawa display-matrix: {_putar[:3]}")

_man = os.path.join(OUTPUT_DIR, "metadata", "clips_manifest.csv")
if not os.path.isfile(_man):
    _gagal.append("clips_manifest.csv tidak ada")
else:
    _rows = list(_csv2.DictReader(open(_man, newline="", encoding="utf-8")))
    _kol = list(_rows[0]) if _rows else []
    print(f"manifest baris      : {len(_rows)}")
    if len(_rows) != len(CUTS):
        _gagal.append(f"manifest {len(_rows)} baris != {len(CUTS)} klip")
    if "location" not in _kol:
        _gagal.append("manifest tanpa kolom `location` -> LOVO/LOBO akan salah")
    else:
        _lok = sorted({r["location"] for r in _rows})
        print(f"lokasi unik         : {len(_lok)}")
        if set(_lok) != set(RUANGAN):
            _gagal.append(f"lokasi manifest != kunci RUANGAN: "
                          f"{sorted(set(_lok) - set(RUANGAN))} / {sorted(set(RUANGAN) - set(_lok))}")
    _liar = sorted({r["label"] for r in _rows} - set(CLASSES_03))
    if _liar:
        _gagal.append(f"label di luar CLASSES_03: {_liar}")
    _per = {}
    for r in _rows:
        _per[r["label"]] = _per.get(r["label"], 0) + 1
    print(f"klip per kelas      : {_per}")

print("-" * 70)
if _gagal:
    for _x in _gagal:
        print("  -", _x)
    raise SystemExit("Tahap 4 gagal verifikasi -- jangan lanjut ke Tahap 5")
print("Tahap 4 LULUS")
'''

SEL_KONFIG_POSE = '''
# ============================== TAHAP 5: POSE ==============================
# Klip diambil dari hasil Tahap 4 (bukan dicari di /kaggle/input): di notebook
# tunggal ini klipnya baru saja dibuat, dan mencari di /kaggle/input akan
# menemukan 68 video MENTAH -- bukan klip 30 fps yang sudah tegak.
import glob as _glob

CLIPS_DIR = os.path.join(OUTPUT_DIR, "clips")
CLIPS = sorted(_glob.glob(os.path.join(CLIPS_DIR, "series_*.mp4")),
               key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]))
_n_seg = sum(len(v["segments"]) for v in VIDEOS_03)
if len(CLIPS) != _n_seg:
    raise SystemExit(
        f"klip di {CLIPS_DIR} = {len(CLIPS)}, seharusnya {_n_seg} segmen "
        f"dari {len(VIDEOS_03)} berkas. Jalankan Tahap 4 sampai LULUS."
    )

clip_specs = [{"path": c,
               "name": os.path.splitext(os.path.basename(c))[0],
               "series": i + 1} for i, c in enumerate(CLIPS)]
POSE_CSV = os.path.join(OUT_DIR, "pose_all.csv")

print(f"{len(CLIPS)} klip:")
for s in clip_specs[:4]:
    print(f"  {s['name']:16} series={s['series']}  "
          f"{os.path.getsize(s['path'])/1e6:.2f} MB")
print(f"  ... {len(clip_specs) - 4} klip lain")
print(f"POSE_CSV: {POSE_CSV}  (cache pakai: {PAKAI_POSE_CACHE})")
'''

SEL_LOBO = '''
# ==================== TAHAP 7: LOBO 14 FOLD (angka yang dikutip) ============
# Setiap fold menahan SATU KELOMPOK RUANGAN, bukan satu sesi. Dasarnya terukur:
# D02/D04/D07/WA_2026-11-27_0931 punya kemiripan latar 0.907-0.949, jadi
# menahan D02 saja meninggalkan D04 di train dan model masih melihat ruangan
# yang sama -> angkanya mengukur hafalan ruangan, bukan generalisasi.
#
# Sumber sampel = `feats` (matriks fitur penuh semua klip dari Tahap 6), BUKAN
# partisi .npz. Partisi hanya berisi sepertiga klip, jadi memakainya di sini
# akan menjalankan fold pada data yang sudah dipangkas split -- dan fold yang
# "menahan ruangan" masih punya klip ruangan itu di train.
import numpy as np
from dataclasses import replace
from mpstick.dataset import (SequenceConfig, split_clips, build_sequences,
                             assert_no_clip_leak, samples_from_features,
                             _loocv_verdict)
from mpstick.lstm import train_model, evaluate

JALANKAN_LOBO  = True
JALANKAN_LOVO  = False   # 17 fold per sesi; mahal dan tidak boleh dikutip sendiri
JALANKAN_LOOCV = False   # 68 fold; mengukur hafalan klip


def _salin(smp, f_subjek):
    """Salin sampel dengan `subject` diganti.

    Wajib disalin, bukan dimutasi: memutasi daftar yang sama akan membuat LOVO
    yang dijalankan sesudahnya memakai kunci ruangan sebagai kunci sesi, dan
    fold-nya jadi 14 "sesi" karangan.
    """
    return [replace(s, subject=f_subjek(s)) for s in smp]


_smp_dasar = samples_from_features(feats, mode=MODE, labels=labels, subjects=SESSIONS)
print(f"sampel dasar: {len(_smp_dasar)} klip, "
      f"{len({s.subject for s in _smp_dasar})} sesi, "
      f"{len({RUANGAN.get(s.subject or '', '?') for s in _smp_dasar})} ruangan")

# Cakupan window per sampel -- dihitung dari panjang segmen, bukan diasumsikan.
# Mode `gerakan`: tiap sampel = satu gerakan, jadi ini porsi gerakan yang
# benar-benar terlihat model. Muat penuh = satu gerakan masuk satu window.
_T = np.array([s.T for s in _smp_dasar], dtype=float)
_n_w = np.ceil(np.maximum(_T - cfg_m.seq_len, 0) / max(cfg_m.stride, 1)) + 1
print(f"panjang segmen (frame): min {_T.min():.0f} | median {np.median(_T):.0f} "
      f"| p90 {np.percentile(_T, 90):.0f} | max {_T.max():.0f}")
print(f"muat satu window L={cfg_m.seq_len}: {np.mean(_T <= cfg_m.seq_len):.1%} "
      f"| window/sampel median {np.median(_n_w):.1f}")

_catatan = {}
for _mode in sorted({MODE}):
    for _nama, _pakai in (("LOBO", JALANKAN_LOBO), ("LOVO", JALANKAN_LOVO),
                          ("LOOCV", JALANKAN_LOOCV)):
        if not _pakai:
            continue
        if _nama == "LOBO":
            _s = _salin(_smp_dasar, lambda s: RUANGAN.get(s.subject or "", s.subject or "?"))
            _unit, _hold = "ruangan", "lovo_holdout"
            _kunci = sorted({x.subject for x in _s})
        elif _nama == "LOVO":
            _s = _salin(_smp_dasar, lambda s: s.subject)
            _unit, _hold = "sesi", "lovo_holdout"
            _kunci = sorted({x.subject for x in _s})
        else:
            _s = _salin(_smp_dasar, lambda s: s.clip)
            _unit, _hold = "klip", "loocv_holdout"
            _kunci = sorted({x.clip for x in _s})

        _n_kls = len({s.label_name for s in _s if s.label_name})
        _peluang = 1.0 / _n_kls
        print()
        print(f"=== {_mode} [{_nama}] {len(_kunci)} fold {_unit} "
              f"(kelas={_n_kls}, peluang tebak={_peluang:.3f}) ===")
        _rows = []
        for _k in _kunci:
            _kw = {_hold: _k}
            _cfg = SequenceConfig(seq_len=cfg_m.seq_len, stride=cfg_m.stride,
                                  mode=_mode, val_frac=0.0, test_frac=0.0, seed=42, **_kw)
            _sp = split_clips(_s, _cfg)
            if not _sp["train"] or not _sp["val"]:
                print(f"  {_k:>26} dilewati: train/val kosong")
                continue
            _tr = build_sequences(_sp["train"], _cfg)
            _va = build_sequences(_sp["val"], _cfg)
            assert_no_clip_leak(_tr, _va, _nama)

            _kls_ada = sorted({int(v) for v in _tr.y if int(v) >= 0})
            if len(_kls_ada) < 2:
                print(f"  {_k:>26} dilewati: train hanya {len(_kls_ada)} kelas")
                _rows.append({"held": _k, "acc_clip": None, "dilewati": True})
                continue

            _nc = max(_kls_ada) + 1
            # `val` TIDAK diteruskan: early stopping di val-ruangan berhenti di
            # epoch 1 (terukur 10/10 fold pada data lama, val-loss naik monoton
            # 1.293 -> 2.686). Val dipakai untuk MENGUKUR lewat evaluate().
            _mdl, _res = train_model(_tr, None, _nc, TRAIN_CFG_FULL)
            _ev = evaluate(_mdl, _va, _nc, _tr.label_names, _res.device)

            _ppc = _ev.get("pred_per_clip") or {}
            _benar = [str(k2) for k2, v in _ppc.items() if v.get("benar") is True]
            _salah = [str(k2) for k2, v in _ppc.items() if v.get("benar") is False]
            _rows.append({"held": _k, "acc_clip": _ev.get("acc_clip"),
                          "acc_window": _ev.get("acc_window"),
                          "n_klip_val": len(_sp["val"]),
                          "n_benar": len(_benar), "klip_salah": _salah,
                          "best_epoch": _res.best_epoch,
                          "ep_done": len(_res.history), "dilewati": False})
            print(f"  {_k:>26} acc_clip={_ev.get('acc_clip')} "
                  f"(window {_ev.get('acc_window')}) klip={len(_sp['val'])} "
                  f"benar={len(_benar)} best_epoch={_res.best_epoch}")

        _dipakai = [r for r in _rows if r.get("acc_clip") is not None]
        if not _dipakai:
            print(f"  TIDAK ADA FOLD TERPAKAI -- {_nama} tidak bisa dilaporkan")
            continue
        _accs = np.asarray([r["acc_clip"] for r in _dipakai], dtype=float)
        _klip_dinilai = sum(r["n_klip_val"] for r in _dipakai)
        _klip_benar = sum(r["n_benar"] for r in _dipakai)
        _ringkas = {
            "unit": _unit,
            "n_fold": len(_kunci),
            "n_fold_dipakai": len(_dipakai),
            "n_fold_dilewati": len(_rows) - len(_dipakai),
            "n_kelas": _n_kls,
            "peluang_tebak": round(_peluang, 4),
            "lift_vs_peluang": round(float(_accs.mean()) / _peluang, 3),
            "acc_clip_mean": round(float(_accs.mean()), 4),
            "acc_clip_std": round(float(_accs.std(ddof=0)), 4),
            "acc_clip_min": round(float(_accs.min()), 4),
            "acc_clip_max": round(float(_accs.max()), 4),
            "acc_clip_median": round(float(np.median(_accs)), 4),
            # Akurasi di tingkat KLIP, dihitung dari jumlah klip, bukan rata-rata
            # fold: fold berisi 4 klip dan fold berisi 4 klip yang berbeda
            # jumlahnya kalau ada sesi tidak lengkap. Rata-rata fold memberi
            # bobot sama ke fold yang dinilai dari 4 klip dan 2 klip.
            "acc_klip_total": round(_klip_benar / max(_klip_dinilai, 1), 4),
            "n_klip_dinilai": _klip_dinilai,
            "n_klip_benar": _klip_benar,
            "verdict": _loocv_verdict(len(_dipakai), float(_accs.mean()),
                                      float(_accs.std(ddof=0)), _peluang),
            "per_fold": _rows,
        }
        _catatan[f"{_mode}_{_nama}"] = _ringkas
        print(f"--- RINGKASAN {_nama} {_mode} ({_unit}) ---")
        for _k2, _v in _ringkas.items():
            if _k2 == "per_fold":
                continue
            print(f"  {_k2:22}: {_v}")

if _catatan:
    _p = os.path.join(OUT_DIR, "evaluasi_berkelompok.json")
    with open(_p, "w", encoding="utf-8") as _fh:
        json.dump(_catatan, _fh, indent=2, ensure_ascii=False, default=str)
    print(f"\\nditulis: {_p}")

# --- GERBANG: apakah angka ini cukup untuk dipakai sebagai penilaian --------- #
# Ambang berbeda per mode, dan itu bukan kosmetik:
#
#   unit `gerakan` (16 kelas): peluang 0.0625. Angka acuan yang diukur
#   sebelumnya: 0.573 (k-NN 4-indeks, leave-one-sesi-out) dan 0.288
#   (drift-dihapus). Gerbang 0.375 = 1.5x baseline struktural 0.250, dan
#   berada di bawah 0.573 -- kalau LSTM tidak melewatinya, seluruh
#   pendekatan sequence kalah dari k-NN sederhana dan tidak layak dipakai.
#
#   unit `seri` (4 kelas): gerbang lama 0.375 juga (1.5x 0.250).
_GERBANG = {"gerakan": 0.375, "seri": 0.375}
print()
print("=" * 70)
print("GERBANG KELAYAKAN")
print("=" * 70)
_lulus_semua = True
for _k in sorted(_catatan):
    _r = _catatan[_k]
    _g = _GERBANG[UNIT_SEGMEN]
    _acc = _r["acc_clip_mean"]
    _cukup_fold = _r["n_fold_dipakai"] >= 5
    _lulus = _acc >= _g and _cukup_fold
    _lulus_semua &= _lulus
    _alasan = []
    if _acc < _g:
        _alasan.append(f"acc_clip {_acc:.3f} < {_g:.3f}")
    if not _cukup_fold:
        _alasan.append(f"hanya {_r['n_fold_dipakai']} fold (butuh >= 5)")
    print(f"  {_k:14} {_acc:.3f}  gerbang {_g:.3f}  "
          f"{'LULUS' if _lulus else 'GAGAL: ' + '; '.join(_alasan)}")
    # Kelayakan angka TIDAK boleh disimpulkan dari gerbang saja: uji kebocoran
    # ruangan di Tahap 8 masih bisa menggugurkannya sesudah ini.
print("=" * 70)
print("Catatan: lulus gerbang di sini BUKAN izin mengutip angka. Tahap 8 masih"
      " menguji apakah fitur menebak ruangan; kalau gagal di sana, angka kelas"
      " belum boleh disebut akurasi pengenalan gerakan.")
'''

SEL_KEBOCORAN = '''
# ============ TAHAP 8: uji kebocoran latar (dari fitur yang dilatih) ========
# Tidak membaca video dan tidak melatih LSTM: nearest-centroid pada vektor
# statis per klip. Tujuannya satu -- apakah vektor fitur menebak RUANGAN.
import numpy as np

def _vektor_klip(f):
    """Median + std sepanjang waktu, untuk SEMUA blok yang dilatih.

    Blok diambil dari `schema.FEATURE_SETS[mode]`, bukan ditulis tangan: kalau
    daftar blok berubah, vektor di sini harus berubah bersamanya -- kalau tidak
    uji kebocoran mengukur fitur yang berbeda dari yang dipakai model, dan
    hasilnya tidak menjawab pertanyaannya.
    """
    from mpstick import schema as _schema
    bag = []
    for b in _schema.FEATURE_SETS[MODE]:
        if b not in f.blocks:
            continue
        raw = np.asarray(f.blocks[b], dtype=np.float64)
        a = np.nan_to_num(raw.reshape(len(raw), -1), nan=0.0)
        bag.append(np.concatenate([np.median(a, 0), a.std(0)]))
    return np.concatenate(bag) if bag else np.zeros(0)


def _loo_centroid(X, y):
    kls = sorted(set(np.asarray(y).tolist()))
    benar = 0
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        mu = X[tr].mean(0)
        sd = X[tr].std(0) + 1e-6
        C = np.stack([((X[tr][y[tr] == c] - mu) / sd).mean(0) for c in kls])
        D = ((X[i:i + 1] - mu) / sd)[:, None, :] - C[None]
        benar += int(kls[int(np.argmin((D ** 2).sum(-1)[0]))] == y[i])
    return benar / len(y)


def _lovo_centroid(X, y, unit):
    akur = []
    for g in sorted(set(np.asarray(unit).tolist())):
        te = np.asarray(unit) == g
        tr = ~te
        kls = sorted(set(np.asarray(y)[tr].tolist()))
        mu = X[tr].mean(0)
        sd = X[tr].std(0) + 1e-6
        C = np.stack([((X[tr][y[tr] == c] - mu) / sd).mean(0) for c in kls])
        D = ((X[te] - mu) / sd)[:, None, :] - C[None]
        pred = [kls[i] for i in np.argmin((D ** 2).sum(-1), axis=1)]
        akur.append(float(np.mean(np.asarray(pred) == np.asarray(y)[te])))
    return float(np.mean(akur)), akur


_f = {f.clip: f for f in feats}
_klip = sorted(_f)
_X = np.stack([_vektor_klip(_f[c]) for c in _klip])
_y = np.array([labels[c] for c in _klip], dtype=object)
_ruang = np.array([RUANGAN.get(SESSIONS.get(c, ""), "?") for c in _klip], dtype=object)

print(f"klip {len(_klip)} | vektor {_X.shape[1]} dim | "
      f"kelas {len(set(_y))} | ruangan {len(set(_ruang))}")

_p_ruang = 1.0 / len(set(_ruang))
print()
print("A. Bisa RUANGAN ditebak dari fitur ini?")
# Satuan tahan harus SESI, bukan KLIP. Menahan satu klip menyisakan 3 klip
# lain dari sesi yang sama di train, dan ketiganya merekam orang, kamera,
# sudut, serta ruangan yang sama -- classifier lalu "mengenali" ruangan dari
# tetangganya sendiri. Angka per-klip mengukur kemiripan dalam satu sesi, bukan
# sidik ruangan yang bisa digeneralisasi.
_sesi_arr = np.array([SESSIONS.get(c, "?") for c in _klip], dtype=object)
_acc_klip = _loo_centroid(_X, _ruang)
_acc_sesi, _per_sesi = _lovo_centroid(_X, _ruang, _sesi_arr)
print(f"   per KLIP  (cara lama) {_acc_klip:.3f} -> {_acc_klip/_p_ruang:.1f}x"
      f"   [artefak: sesi sama di train]")
print(f"   per SESI  (jujur)     {_acc_sesi:.3f} -> {_acc_sesi/_p_ruang:.1f}x"
      f"   <- angka yang dibaca")
print(f"   peluang {_p_ruang:.3f} atas {len(set(_ruang))} ruangan")

_acc_ruang = _acc_sesi
if _acc_ruang >= 2.5 * _p_ruang:
    print("   VERDICT: fitur MEMUAT sidik ruangan yang bisa digeneralisasi ke")
    print("   sesi baru. Akurasi kelas dari LSTM tidak boleh diklaim 'mengenali")
    print("   gerakan' tanpa menyebutkan ini.")
else:
    print("   VERDICT: LULUS gerbang 2.5x. Fitur tidak menebak ruangan di atas")
    print("   ambang begitu satu sesi ditahan utuh. Angka per-klip yang tinggi")
    print("   hanyalah kemiripan antar-klip dalam sesi yang sama.")

print()
print("B. Akurasi KELAS dari vektor yang sama (pembanding, bukan LSTM)")
_loocv = _loo_centroid(_X, _y)
_lovo, _per = _lovo_centroid(_X, _y, _ruang)
_p_kelas = 1.0 / len(set(_y))
print(f"   LOOCV {_loocv:.3f} | LOBO-ruangan {_lovo:.3f} +- {np.std(_per):.3f} "
      f"| peluang {_p_kelas:.3f} | lift {_lovo/_p_kelas:.2f}x")

# Uji permutasi: label diacak DI DALAM tiap ruangan, sebaran kelas terjaga.
_rng = np.random.default_rng(42)
_null = []
for _ in range(200):
    _yp = _y.copy()
    for _g in sorted(set(_ruang.tolist())):
        _idx = np.where(_ruang == _g)[0]
        _yp[_idx] = _rng.permutation(_yp[_idx])
    _null.append(_lovo_centroid(_X, _yp, _ruang)[0])
_null = np.array(_null)
_z = (_lovo - _null.mean()) / (_null.std() + 1e-9)
print(f"   null {_null.mean():.3f} +- {_null.std():.3f} | asli {_lovo:.3f} | z = {_z:.1f}")
print("   z > 3: sinyal kelas di atas label acak, bukan kebetulan split.")

_kebocoran = {
    "n_klip": len(_klip), "vektor_dim": int(_X.shape[1]),
    "ruangan": {"n": int(len(set(_ruang))), "peluang": round(_p_ruang, 4),
                "akurasi_per_klip": round(float(_acc_klip), 4),
                "lift_per_klip": round(float(_acc_klip / _p_ruang), 3),
                "akurasi": round(float(_acc_ruang), 4),
                "lift": round(float(_acc_ruang / _p_ruang), 3),
                "satuan_tahan": "per SESI",
                "catatan": "per-klip menyisakan 3 klip sesi sama di train; "
                           "hanya angka per-sesi yang sah untuk gerbang"},
    "kelas": {"peluang": round(_p_kelas, 4), "loocv": round(float(_loocv), 4),
              "lobo": round(float(_lovo), 4), "lobo_sd": round(float(np.std(_per)), 4),
              "lift": round(float(_lovo / _p_kelas), 3),
              "null_mean": round(float(_null.mean()), 4),
              "null_std": round(float(_null.std()), 4), "z": round(float(_z), 2)},
}
with open(os.path.join(OUT_DIR, "uji_kebocoran_latar.json"), "w", encoding="utf-8") as _fh:
    json.dump(_kebocoran, _fh, indent=2, ensure_ascii=False)
print(f"\\nditulis: {os.path.join(OUT_DIR, 'uji_kebocoran_latar.json')}")
'''

SEL_RINGKASAN = '''
# ======================= TAHAP 9: ringkasan & artefak ======================
import shutil

print("=" * 78)
print("RINGKASAN — SEMUA AKURASI DISERTAI PELUANG TEBAK")
print("=" * 78)
print(f"dataset          : {DATASET}")
print(f"klip             : {len(VIDEOS_03)} | sesi {len(set(v['location'] for v in VIDEOS_03))} "
      f"| ruangan {len(set(RUANGAN.values()))}")
print(f"kelas            : {CLASSES_03} -> peluang {1/len(CLASSES_03):.3f}")
print()

if _catatan:
    print(f"{'evaluasi':16} {'unit':8} {'fold':>5} {'akurasi':>9} {'sd':>6} {'lift':>6}  verdict")
    print("-" * 92)
    for _k, _r in sorted(_catatan.items()):
        print(f"{_k:16} {_r['unit']:8} {_r['n_fold']:>5} {_r['acc_clip_mean']:>9.3f} "
              f"{_r['acc_clip_std']:>6.3f} {_r['lift_vs_peluang']:>5.2f}x  {_r['verdict'][:34]}")
    print()

if "results" in dir() and results:
    for _m, _r in results.items():
        _ev = _r.get("eval_test") or {}
        print(f"split-holdout {_m:6} acc_clip={_ev.get('acc_clip')} "
              f"peluang={1/max(_r.get('n_classes',1),1):.3f} | {_ev.get('verdict', '-')[:60]}")

if "kebocoran" in dir():
    pass
try:
    _kb = json.load(open(os.path.join(OUT_DIR, "uji_kebocoran_latar.json"), encoding="utf-8"))
    print()
    _ru = _kb["ruangan"]
    print(f"kebocoran latar  : ruangan ditebak {_ru['akurasi']:.3f} "
          f"vs peluang {_ru['peluang']:.3f} ({_ru['lift']:.1f}x) per SESI")
    if "akurasi_per_klip" in _ru:
        print(f"                   (per klip {_ru['akurasi_per_klip']:.3f} = "
              f"{_ru['lift_per_klip']:.1f}x -- artefak, jangan dikutip)")
    print(f"kelas (centroid) : LOBO {_kb['kelas']['lobo']:.3f} vs peluang "
          f"{_kb['kelas']['peluang']:.3f} (lift {_kb['kelas']['lift']:.2f}x), "
          f"z terhadap label acak {_kb['kelas']['z']}")
except Exception as _e:
    print("uji kebocoran belum dijalankan:", _e)

print()
print("=" * 78)
print("ARTEFAK")
print("=" * 78)
for _p in (os.path.join(OUTPUT_DIR, "metadata", "clips_manifest.csv"),
           os.path.join(OUT_DIR, "pose_all.csv"),
           os.path.join(OUT_DIR, "evaluasi_berkelompok.json"),
           os.path.join(OUT_DIR, "uji_kebocoran_latar.json"),
           os.path.join(OUT_DIR, "lstm_report.json")):
    if os.path.isfile(_p):
        print(f"  {os.path.getsize(_p)/1e6:8.2f} MB  {_p}")
for _p in sorted(_glob.glob(os.path.join(OUT_DIR, "seq_body_*.npz"))):
    print(f"  {os.path.getsize(_p)/1e6:8.2f} MB  {_p}")
for _p in sorted(_glob.glob(os.path.join(OUT_DIR, "model", "lstm_*.pt"))):
    print(f"  {os.path.getsize(_p)/1e6:8.2f} MB  {_p}")

_paket = shutil.make_archive(os.path.join(WORK, "hasil_dataset03"), "zip", OUT_DIR)
print()
print(f"bundel: {_paket} ({os.path.getsize(_paket)/1e6:.1f} MB)")
print("unduh berkas ini dari panel Output sesi; isinya pose_all.csv, sequence,")
print("model, dan semua laporan JSON.")
'''


# --------------------------------------------------------------------------- #
# susun notebook
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Bangun notebook pipeline dataset03")
    ap.add_argument("--segmen", choices=("seri", "gerakan"), default="gerakan",
                    help="unit sampel: `seri` = 68 klip/4 kelas (jalur lama, "
                         "LOBO-14 0.821), `gerakan` = 368 segmen/16 kelas (default)")
    a = ap.parse_args(argv)
    pakai_segmen = a.segmen == "gerakan"

    nb01b, nb02 = muat(NB_01B), muat(NB_02)
    nb05b, nb06 = muat(NB_05B), muat(NB_06)

    blok, classes, ruangan, ukuran_grup, ringkas = blok_videos(pakai_segmen)
    if len(classes) not in (4, 16):
        raise SystemExit(f"jumlah kelas {len(classes)} tidak dikenal")
    seq_len = SEQ_LEN_GERAKAN if pakai_segmen else SEQ_LEN_SERI
    stride = STRIDE_GERAKAN if pakai_segmen else STRIDE_SERI

    # --- 01b: helper ffmpeg, A1, B1, B2, QA, manifest -------------------- #
    helper = sel(nb01b, 3, "def cut_two_pass")
    # `frames_of` menulis ke OUTPUT_DIR/logs; pakai folder itu apa adanya.
    a1 = sel(nb01b, 5, "def resolve_path")
    b1 = sel(nb01b, 10, "# ============ B1:")
    b1 = ganti(b1,
               '    return os.path.basename(os.path.dirname(os.path.abspath(path))) or "tanpa_lokasi"',
               '    # Entri VIDEOS_03 membawa `location` eksplisit; folder induk hanya\n'
               '    # dipakai kalau field itu kosong (dataset01/02). Di sini keduanya\n'
               '    # sama, tetapi eksplisit lebih tahan terhadap susunan folder unggahan\n'
               '    # yang berubah.\n'
               '    return os.path.basename(os.path.dirname(os.path.abspath(path))) or "tanpa_lokasi"',
               "dokumentasi lokasi_of")
    b1 = ganti(b1, '                     "location": lokasi_of(v["path"]),',
               '                     "location": v.get("location") or lokasi_of(v["path"]),',
               "location eksplisit")
    b2 = sel(nb01b, 11, "# ============ B2:")
    c1 = sel(nb01b, 13, "# ============ C1:")
    c2 = sel(nb01b, 14, "# ============ C2:")
    c3 = sel(nb01b, 15, "# ============ C3:")

    # --- 02: pip, config pose, ekstraksi --------------------------------- #
    d02_pip = sel(nb02, 3, 'subprocess.run')
    d02_cfg = sel(nb02, 5, "POSE_CFG = PoseConfig")
    # ROI dimatikan: bbox tubuh memotong tongkat (lihat patch_02_roi.py).
    d02_probe = sel(nb02, 7, "extract_clip_pose")
    d02_all = sel(nb02, 9, "write_pose_csv")
    d02_sum = sel(nb02, 11, "Validasi koordinat")

    # --- 05b: pose -> feats -> split -> sequence ------------------------- #
    d05_input = '''
# ============================== INPUT: POSE + MANIFEST ======================
# Keduanya baru saja ditulis notebook ini, jadi tidak ada pencarian glob:
# glob akan mempertimbangkan pose_all.csv dari sesi LAIN yang ter-attach.
import glob, os

# MODE diambil dari notebook 05b sel INPUT. Baris ini WAJIB ada: sel-sel
# sesudahnya (assemble_matrix, SequenceConfig, LOBO) membaca MODE, dan
# menghapusnya membuat rantai mati di Tahap 6 dengan NameError.
MODE      = "body"          # konstanta, bukan hasil percabangan
POSE_CSV = os.path.join(OUT_DIR, "pose_all.csv")
MANIFEST = os.path.join(OUTPUT_DIR, "metadata", "clips_manifest.csv")

for _p in (POSE_CSV, MANIFEST):
    if not os.path.isfile(_p):
        raise SystemExit(
            f"\\n{_p} TIDAK ADA.\\n\\nNotebook ini membangun kedua berkas itu di "
            f"Tahap 4-5. Jalankan sel Tahap 1-5 sampai LULUS.\\n\\n"
            f"Kalau sesi baru dan video tidak mau diekstrak ulang: unggah "
            f"pose_all.csv + clips_manifest.csv sebagai satu dataset, lalu set "
            f"PAKAI_POSE_CACHE = True di sel konfigurasi (dan salin berkasnya ke "
            f"{os.path.dirname(POSE_CSV)})."
        )

print("MODE      : body")
print("pose_all  :", POSE_CSV, f"{os.path.getsize(POSE_CSV)/1e6:.2f} MB")
print("manifest  :", MANIFEST)
'''
    d05_diag = sel(nb05b, 6, "batas koordinat")
    d05_label = sel(nb05b, 8, "# ============================== LABEL & LOKASI")
    # Subjek untuk SPLIT = kelompok ruangan, bukan sesi.
    #
    # Kalau subjek = sesi, split_locations bisa menaruh D02 di train dan D04 di
    # test -- satu ruangan, dua "lokasi" -- dan akurasi holdout mengukur hafalan
    # ruangan tanpa gejalanya kelihatan. `SESSIONS` tetap disimpan karena LOVO
    # membutuhkannya; mencampur keduanya di satu variabel membuat dua bentuk
    # evaluasi memakai kunci yang sama.
    d05_label = ganti(
        d05_label,
        "# --- PENJAGA 0: label wajib ada --------------------------------------------",
        "# --- SUBJEK SPLIT = KELOMPOK RUANGAN -------------------------------------- #\n"
        "# Sesi (folder/rekaman) disimpan terpisah: LOVO memakainya, split tidak.\n"
        "SESSIONS = dict(SUBJECTS)\n"
        "SUBJECTS = {c: RUANGAN.get(s, s) for c, s in SESSIONS.items()}\n"
        "_n_ruang = len(set(SUBJECTS.values())) if SUBJECTS else 0\n"
        "print(f\"subjek split: {_n_ruang} kelompok ruangan \"\n"
        "      f\"(dari {len(set(SESSIONS.values()))} sesi)\")\n"
        "if _n_ruang != len(set(RUANGAN.values())):\n"
        "    raise SystemExit(\n"
        "        f\"ruangan pada manifest ({_n_ruang}) != RUANGAN di konfigurasi \"\n"
        "        f\"({len(set(RUANGAN.values()))}) -- manifest berasal dari potongan \"\n"
        "        f\"lain. Jalankan ulang Tahap 4.\"\n"
        "    )\n\n"
        "# --- PENJAGA 0: label wajib ada --------------------------------------------",
        "subjek split per ruangan")
    d05_feat = sel(nb05b, 10, "load_clip")
    d05_matriks = sel(nb05b, 12, "assemble_matrix")
    d05_split = sel(nb05b, 14, "SEQ_CFG = SequenceConfig")
    # Panjang window dari sel konfigurasi (SEQ_LEN/STRIDE), bukan 48/8 hardcode:
    # pada mode gerakan 48 f hanya memuat 1.4% gerakan utuh (median 81 f).
    d05_split = ganti(d05_split,
                      "    seq_len=48,        # ~1.6 detik @30fps\n"
                      "    stride=8,          # tumpang tindih 5/6",
                      "    seq_len=SEQ_LEN,   # batas atas padding; `length` = panjang asli\n"
                      "    stride=STRIDE,",
                      "seq_len/stride dari konfigurasi")
    # Split holdout memakai SUBJECTS yang sudah dipetakan ke KELOMPOK RUANGAN di
    # sel sebelumnya (lihat blok SUBJEK SPLIT). Tanpa itu D02 bisa di train dan
    # D04 di test -- satu ruangan, dua "lokasi" -- dan akurasi holdout mengukur
    # hafalan ruangan tanpa gejalanya kelihatan.
    d05_split = ganti(d05_split,
                      '    _cara = "per LOKASI (ruangan di test tidak pernah dilihat model)"',
                      '    _cara = "per RUANGAN (kelompok sesi; ruangan di test tidak pernah dilihat)"',
                      "label cara split")
    d05_simpan = sel(nb05b, 16, "# Simpan KETIGA partisi")

    # --- 06: muat sequence, latih, bandingkan ---------------------------- #
    d06_smoke = sel(nb06, 9, "TrainConfig")
    d06_banding = sel(nb06, 11, "rebuild_clip_samples")
    # Partisi sudah tersimpan (batches_split), jadi cabang ini tidak dipakai --
    # tetapi kalau dipakai, 48/8 akan membangun ulang split dengan window yang
    # berbeda dari Tahap 6. Disamakan dengan konfigurasi.
    d06_banding = ganti(d06_banding,
                        "    cfg_m = SequenceConfig(seq_len=48, stride=8, mode=mode,\n"
                        "                           val_frac=0.25, test_frac=0.25, seed=42)",
                        "    cfg_m = SequenceConfig(seq_len=SEQ_LEN, stride=STRIDE, mode=mode,\n"
                        "                           val_frac=0.25, test_frac=0.25, seed=42)",
                        "cfg_m memakai SEQ_LEN/STRIDE")
    # Rebuild dipakai untuk LOBO/LOVO Tahap 7 -> subjek & label HARUS ikut,
    # kalau tidak `subject` kosong dan lovo_holdout menolak.
    d06_banding = ganti(d06_banding, "    smp = rebuild_clip_samples(batch)",
                        "    smp = rebuild_clip_samples(batch, label_name_of=labels,\n"
                        "                              subject_of=SUBJECTS)",
                        "rebuild dengan label+subjek")
    d06_kurva = sel(nb06, 13, "matplotlib")
    d06_verdict = sel(nb06, 17, "for mode, r in results.items()")
    d06_laporan = sel(nb06, 19, "report_path")

    # --- 06: paket model, bukan state_dict polos ------------------------- #
    # `torch.save(model.state_dict(), pt)` menghasilkan OrderedDict tanpa `dim`,
    # `n_classes`, `cfg`, maupun `label_names`. Konsumen web/sidecar/analyze.py
    # memanggil build_model(pak["dim"], pak["n_classes"], cfg) lalu
    # load_state_dict(pak["state_dict"]) -- jadi state_dict polos mati di
    # KeyError: 'dim'. Model 0.10 MB itu ada tetapi tidak bisa dimuat siapa pun.
    #
    # Bobot tidak bisa menebak arsitektur: build_model() default-nya hidden=96
    # bidirectional=True (364.420 param), sedangkan run ini hidden=32 causal
    # (23.876 param). Tanpa `cfg` di dalam paket, muat ulang akan membangun
    # model yang bentuknya salah lalu gagal di load_state_dict.
    d06_banding = ganti(
        d06_banding,
        "    torch.save(model_m.state_dict(), pt)",
        '    _label_names = [str(x) for x in\n'
        '                    (entri.get("eval_train", {}).get("label_names") or [])]\n'
        '    _paket = {\n'
        '        # Arsitektur -- dibaca build_model() SEBELUM bobot dimuat.\n'
        '        "cfg": dict(TRAIN_CFG_FULL.__dict__),\n'
        '        "dim": int(entri["dim"]),\n'
        '        "n_classes": int(entri["n_classes"]),\n'
        '        "label_names": _label_names,\n'
        '        # Panjang/stride wajib: inferensi memotong video dengan nilai yang\n'
        '        # SAMA seperti saat latih, kalau tidak distribusi window bergeser.\n'
        '        "seq_len": int(SEQ_CFG.seq_len),\n'
        '        "stride": int(SEQ_CFG.stride),\n'
        '        "mode": str(mode),\n'
        '        "blocks": list(_schema.FEATURE_SETS[mode]),\n'
        '        "block_slices": {k: list(v) for k, v in mx["block_slices"].items()},\n'
        '        "best_epoch": entri.get("train", {}).get("best_epoch"),\n'
        '        "state_dict": model_m.state_dict(),\n'
        '    }\n'
        '    torch.save(_paket, pt)',
        "simpan paket model, bukan state_dict polos")

    # Uji muat ulang DI TEMPAT. Kalau paket tidak lengkap, gagal di sini -- bukan
    # nanti di sidecar setelah sesi Kaggle ditutup, saat bobot tidak bisa dibuat
    # ulang tanpa mengulang ~65 menit ekstraksi pose.
    d06_banding = ganti(
        d06_banding,
        "table = comparison_table(results)",
        '# --- uji paket: bangun model dari isi .pt lalu muat bobotnya ------- #\n'
        'from mpstick.lstm import build_model as _build_model\n'
        'for _mode, _a in artefak.items():\n'
        '    _p = torch.load(_a["pt"], map_location="cpu", weights_only=False)\n'
        '    for _k in ("cfg", "dim", "n_classes", "label_names",\n'
        '               "seq_len", "stride", "state_dict"):\n'
        '        assert _k in _p, f"{_mode}: paket .pt tidak punya kunci {_k!r}"\n'
        '    _c = TrainConfig(**{k: v for k, v in _p["cfg"].items()\n'
        '                        if k in TrainConfig.__dataclass_fields__})\n'
        '    _m = _build_model(_p["dim"], _p["n_classes"], _c)\n'
        '    _miss, _unexp = _m.load_state_dict(_p["state_dict"], strict=False)\n'
        '    assert not _miss and not _unexp, (\n'
        '        f"{_mode}: paket tidak cocok dengan build_model "\n'
        '        f"(missing={_miss}, unexpected={_unexp})")\n'
        '    _m.eval()\n'
        '    print(f"  uji muat {_mode:6} OK  hidden={_c.hidden} layers={_c.layers} "\n'
        '          f"bidirectional={_c.bidirectional} dim={_p[\'dim\']} "\n'
        '          f"kelas={_p[\'n_classes\']} label={_p[\'label_names\']}")\n'
        '\n'
        'table = comparison_table(results)',
        "uji muat ulang paket model")

    # `_schema` diimpor di dalam sel simpan supaya tidak bergantung urutan sel.
    d06_banding = ganti(
        d06_banding,
        "ARTEFAK_DIR = os.path.join(OUT_DIR, \"model\")",
        "from mpstick import schema as _schema\n"
        "\n"
        "ARTEFAK_DIR = os.path.join(OUT_DIR, \"model\")",
        "impor schema di sel simpan")

    # --- 06: pemuat sequence dari npz yang baru ditulis ------------------ #
    d06_muat = '''
# Muat sequence yang baru ditulis Tahap 6. Tidak ada pencarian di /kaggle/input:
# di notebook tunggal ini urutan berkas korpus sudah pasti, dan glob akan bisa
# mengambil seq_*.npz dari sesi lain yang kebetulan ter-attach.
from mpstick.dataset import load_sequences

PARTISI = ("train", "val", "test")
batches = {}
batches_split = {}
for _mode in ("body",):
    _bagian = {}
    for _p in PARTISI:
        _f = os.path.join(OUT_DIR, f"seq_{_mode}_{_p}.npz")
        if os.path.isfile(_f):
            _bagian[_p], _ = load_sequences(_f)
    if not _bagian:
        raise SystemExit(f"seq_{_mode}_*.npz tidak ada di {OUT_DIR} -- Tahap 6 gagal")
    batches_split[_mode] = _bagian
    batches[_mode] = _bagian["train"]
    _b = _bagian["train"]
    print(f"{_mode:6} {len(_b):5d} window train  L={_b.seq_len}  D={_b.dim}  "
          f"klip={len(set(str(c) for c in _b.clip_id))}")

for _p, _b in batches_split["body"].items():
    print(f"  {_p:5} {len(_b):5d} window, {len({str(c) for c in _b.clip_id}):3d} klip, "
          f"kelas {sorted(set(_b.y.tolist()))}")

# `train_per_mode` dipakai sel latih-smoke yang diwarisi dari notebook 06. Di
# notebook aslinya ia dibangun dari berkas `single_paths` (bentuk lama); di sini
# bentuknya selalu partisi, jadi nama itu WAJIB ada atau sel latih mati dengan
# NameError sebelum satu epoch pun jalan.
train_per_mode = {m: bagian["train"] for m, bagian in batches_split.items()
                  if "train" in bagian}
'''
    d06_seqcfg = '''
# `cfg_m` dipakai Tahap 7 untuk membentuk fold dengan panjang/stride yang sama
# persis dengan yang dipakai saat split. Ditulis eksplisit, bukan diambil dari
# variabel sel lain, supaya fold tidak diam-diam memakai nilai default.
cfg_m = SEQ_CFG
'''
    d06_banding = d06_seqcfg + "\n" + d06_banding

    # --- sel konfigurasi -------------------------------------------------- #
    konfig = sel_konfigurasi(blok, ruangan, ukuran_grup, seq_len, stride, pakai_segmen)

    cells = [
        md(HEADER),
        md("## Tahap 0 — Setup paket & dependensi"),
        code(sel(nb06, 2, "def _cari_paket")),
        code("import subprocess, sys\n"
             "# mediapipe dipasang di sini, bukan di level paket: kalau dipasang lebih\n"
             "# awal dan versinya bentrok dengan numpy bawaan Kaggle, kernel harus restart.\n"
             "subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-q\",\n"
             "                \"mediapipe>=0.10.9\", \"opencv-python-headless\"], check=False)\n"
             "try:\n"
             "    import torch\n"
             "    print(f\"torch {torch.__version__} | cuda: {torch.cuda.is_available()}\")\n"
             "    if torch.cuda.is_available():\n"
             "        print(\"GPU:\", torch.cuda.get_device_name(0))\n"
             "except ImportError:\n"
             "    subprocess.run([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", \"torch\"], check=True)\n"
             "    import torch; print(\"torch dipasang:\", torch.__version__)\n"
             "print(\"mediapipe terpasang\")"),

        md(TAHAP1_MD),
        code(konfig),

        md("## Tahap 2 — Helper ffmpeg"),
        code(helper),

        md("## Tahap 3 — Resolusi path & properti video (gerbang durasi)"),
        code(a1),

        md(TAHAP4_MD),
        code(b1),
        code(b2),
        code(c1),
        # Urutan wajib: C2 menghitung LABELS_OUT dari CUTS, C3 menulis manifest
        # dan memakai LABELS_OUT, verifikasi membaca manifest hasil C3.
        code(c2),
        code(c3),
        code(SEL_VERIFIKASI_KLIP),

        md(f"## Tahap 5 — Ekstraksi pose {ringkas['n_segmen']} klip"),
        code(d02_pip),
        code(SEL_KONFIG_POSE),
        code(d02_cfg),
        code(d02_probe),
        code(d02_all),
        code(d02_sum),

        md("## Tahap 6 — Fitur body -> sequence per klip (split per LOKASI)"),
        code(d05_input),
        code(d05_diag),
        code(d05_label),
        code(d05_feat),
        code(d05_matriks),
        code(d05_split),
        code(d05_simpan),

        md("## Tahap 6b — Muat sequence & bandingkan mode"),
        code(d06_muat),
        code(d06_smoke),
        code(d06_banding),
        code(d06_kurva),
        code(d06_verdict),
        code(d06_laporan),

        md(TAHAP7_MD),
        code(SEL_LOBO),

        md(TAHAP8_MD),
        code(SEL_KEBOCORAN),

        md(TAHAP9_MD),
        code(SEL_RINGKASAN),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "kaggle": {"accelerator": "gpu", "dataSources": [],
                       "isInternetEnabled": True, "language": "python",
                       "sourceType": "notebook"},
            "title": "pipeline_dataset03",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(OUT_NB, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, indent=1, ensure_ascii=False)
        fh.write("\n")

    # --- input dataset ---------------------------------------------------- #
    _cfg3 = json.load(open(CFG_DS03))
    n_klip = sum(len(v["segments"]) for v in _cfg3["videos"])
    n_sesi = len({v["location"] for v in _cfg3["videos"]})
    n_berkas = len(_cfg3["videos"])
    # Detik video yang benar-benar diekstrak: pada mode gerakan hanya durasi
    # segmen, bukan 41 menit penuh. Angka ini yang menentukan biaya Tahap 5
    # (mediapipe 2.1x durasi video, terukur).
    _detik_semua = sum(float(v["expect_seconds"]) for v in _cfg3["videos"])
    if pakai_segmen:
        _v2 = json.load(open(CFG_V2, encoding="utf-8"))
        _detik_segmen = sum(s["end"] - s["start"] for v in _v2["videos"]
                            for s in v["segments"] if "_g" in s["label"])
    else:
        _detik_segmen = _detik_semua
    inputs = {
        "notebook": os.path.relpath(OUT_NB, PROJ),
        "unit_segmen": a.segmen,
        "seq_len": seq_len,
        "stride": stride,
        "n_berkas": n_berkas,
        "n_sampel": ringkas["n_segmen"],
        "n_kelas": len(classes),
        "detik_video_semua": round(_detik_semua, 1),
        "detik_video_dipakai": round(_detik_segmen, 1),
        "dataset_kaggle": [
            {
                "nama": "mpstick-src",
                "slug_saran": "mpstick-src",
                "sumber_lokal": "dist/mpstick-src.zip",
                "bangun_dengan": "python action-recognition/kaggle/siapkan_paket_kode.py && "
                                 "cd dist && zip -r mpstick-src.zip mpstick-src/",
                "isi": ["mpstick/", "arn/", "pyproject.toml", "VERSI.txt"],
                "ukuran_mb": 0.12,
                "visibility": "Private",
                "dipakai_tahap": "0-9",
                "mount": "/kaggle/input/mpstick-src",
                "wajib": True,
            },
            {
                "nama": "ds03",
                "slug_saran": "drill-tongkat-ds03",
                "sumber_lokal": "~/.hermes/cache/scratch/kaggle_upload/ds03.zip",
                "bangun_dengan": "python scripts/siapkan_upload_ds03.py --zip",
                "isi": [f"{n_sesi} folder sesi / {n_klip} berkas mp4"],
                # Ukuran nyata `du -h ds03.zip`, bukan tebakan dari ukuran
                # folder: 571 MB sebelumnya adalah angka isi folder, zip-nya
                # 545 MB.
                "ukuran_mb": 545.0,
                "visibility": "Private",
                "dipakai_tahap": "3-4",
                "mount": "/kaggle/input/ds03",
                "wajib": True,
            },
        ],
        "input_per_tahap": {
            "0": "mpstick-src -> mpstick, arn, schema",
            "1": f"ds03 (hanya literal path_glob) -> daftar {n_berkas} berkas + RUANGAN",
            "3": f"ds03 -> {n_berkas} mp4, dibaca properti (durasi/rotasi/fps)",
            "4": f"ds03 -> potong {ringkas['n_segmen']} klip + manifest",
            "5": "(tanpa input Kaggle) clips/*.mp4 -> pose_all.csv",
            "6": "(tanpa input Kaggle) pose_all.csv + clips_manifest.csv -> seq_body_*.npz",
            "6b-7": "(tanpa input Kaggle) seq_body_*.npz -> model + evaluasi_berkelompok.json",
            "8-9": "(tanpa input Kaggle) feats di memori -> uji_kebocoran_latar.json + bundel",
        },
        "uji_lokal": {
            "skrip": "implementation/09-kaggle/uji_lokal_pipeline.py",
            "laporan": "docs/HASIL-UJI-LOKAL-PIPELINE-DS03.md",
            "klip": ringkas["n_segmen"], "sesi": n_sesi,
            "ruangan": len(set(ruangan.values())),
            "total_detik": round(_detik_segmen, 1),
        },
        "tidak_perlu": [
            "pose_all.csv (dihitung Tahap 5 di notebook ini)",
            "clips_manifest.csv (dihitung Tahap 4)",
            "seq_*.npz (dihitung Tahap 6)",
        ],
        "catatan": [
            "Dua dataset saja. Semua hasil antara tinggal di /kaggle/working.",
            "path_glob video menunjuk /kaggle/input/**/<sesi>/<berkas>; folder sesi "
            "WAJIB ikut di zip, kalau tidak glob mengembalikan 4 kandidat per berkas "
            "WhatsApp dan notebook berhenti dengan 'glob ambigu'.",
            "Internet harus aktif: mediapipe mengunduh pose_landmarker_full.task (~9 MB).",
        ],
    }
    with open(OUT_INPUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(inputs, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    md_lines = [
        "# Input dataset untuk `09-kaggle/00_pipeline_dataset03.ipynb`",
        "",
        "Notebook itu butuh **dua** dataset Kaggle. Tidak ada yang lain: seluruh",
        "hasil antara (klip, pose, sequence, model) dihitung di dalam notebook dan",
        "tinggal di `/kaggle/working`, jadi tidak perlu diunggah ulang antar tahap.",
        "",
        "| # | dataset | sumber lokal | ukuran | tahap | mount |",
        "|---|---|---|---|---|---|",
    ]
    for d in inputs["dataset_kaggle"]:
        md_lines.append(f"| {inputs['dataset_kaggle'].index(d) + 1} | `{d['nama']}` "
                        f"| `{d['sumber_lokal']}` | {d['ukuran_mb']} MB "
                        f"| {d['dipakai_tahap']} | `{d['mount']}` |")
    md_lines += [
        "",
        "Input per tahap — yang **dibaca** masing-masing sel, bukan yang dibutuhkan",
        "folder:",
        "",
        "| tahap | input dari Kaggle | dibaca jadi |",
        "|---|---|---|",
    ] + [f"| {k} | {v.split(' -> ')[0]} | {v.split(' -> ')[-1]} |"
         for k, v in inputs["input_per_tahap"].items()] + [
        "",
        "## 1. Dataset kode (`mpstick-src`)",
        "",
        "```bash",
        'cd "/home/farharzl/Alumada/Machine Learning Project"',
        "python action-recognition/kaggle/siapkan_paket_kode.py",
        "cd dist && zip -r mpstick-src.zip mpstick-src/",
        "```",
        "",
        "Unggah `dist/mpstick-src.zip` di **kaggle.com/datasets -> New Dataset**.",
        "Kalau isi paket berubah, unggah ULANG: Kaggle memakai versi lama dan hasil",
        "tidak bisa dibandingkan (`VERSI.txt` mencetak sidik isi di sel Tahap 0).",
        "",
        "## 2. Dataset video (`ds03`, 571 MB)",
        "",
        "```bash",
        "python scripts/siapkan_upload_ds03.py --zip",
        "```",
        "",
        "Zip sudah berbentuk `<sesi>/<berkas>.mp4` untuk 17 sesi. **Folder sesi wajib",
        "ikut**: nama berkas WhatsApp berulang di 4 seri, dan `path_glob` di notebook",
        "memakai `<sesi>/<berkas>` supaya tiap entri menunjuk tepat satu berkas.",
        "Zip tanpa folder sesi membuat glob mengembalikan 4 kandidat dan notebook",
        "berhenti dengan `glob ambigu`.",
        "",
        "## 3. Setelah kedua dataset ter-attach",
        "",
        "Panel kanan notebook -> **Add Input** -> pilih kedua dataset ->",
        "**Settings** -> Accelerator **GPU T4 x2** (GPU baru dipakai mulai Tahap 6).",
        "Internet **On** (mediapipe mengunduh model pose ~9 MB).",
        "",
        "## Yang TIDAK perlu diunggah",
        "",
    ] + [f"- {x}" for x in inputs["tidak_perlu"]] + [
        "",
        "Itu semua dihitung notebook ini. Mengunggahnya justru berbahaya: Tahap 6",
        "memakai glob, dan pose_all.csv dari sesi lain akan terpilih sebagai sumber",
        "label yang berbeda dari klip yang sedang diproses.",
        "",
        "## Biaya waktu (terukur di mesin lokal, Kaggle lebih lambat ~1.5x)",
        "",
        "| tahap | terukur |",
        "|---|---|",
        f"| 0-4 potong {inputs['n_sampel']} segmen ({inputs['n_berkas']} berkas) | 4 menit |",
        f"| 5 ekstraksi pose ({inputs['detik_video_dipakai']:.0f} s video) "
        f"| {inputs['detik_video_dipakai']/60*2.1:.0f} menit (CPU lokal) |",
        "| 6 fitur + sequence | 3 detik |",
        "| 6b latih smoke + holdout | 30 detik |",
        "| 7 LOBO 14 fold | 21 menit (CPU lokal) |",
        "| 8 uji kebocoran (200 permutasi) | 1 detik |",
        "",
        "Tahap 5 didominasi mediapipe (CPU-only, tidak memakai GPU); laju terukur",
        "**2.1x durasi video**. Mode `gerakan` hanya mengekstrak durasi segmen, jadi",
        f"**{inputs['detik_video_dipakai']:.0f} s** dari {inputs['detik_video_semua']:.0f} s total.",
        "",
        "## Hasil uji lokal",
        "",
        "Rantai ini sudah dijalankan end-to-end 68 klip di mesin lokal; angka dan",
        "gerbangnya ada di `docs/HASIL-UJI-LOKAL-PIPELINE-DS03.md`. Ringkasnya:",
        "LOBO-14 `acc_clip` **0.821 +- 0.199** (lift 3.29x), tetapi uji kebocoran",
        "latar **GAGAL gerbang** — fitur masih menebak ruangan **0.515 vs 0.071**",
        "(7.2x). Selama itu belum turun, angka LOBO belum boleh disebut akurasi",
        "pengenalan gerakan.",
    ]
    with open(OUT_INPUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines))

    # --- laporan ---------------------------------------------------------- #
    n_code = sum(1 for c in cells if c["cell_type"] == "code")
    n_md = sum(1 for c in cells if c["cell_type"] == "markdown")
    print(f"notebook : {OUT_NB}")
    print(f"  {len(cells)} sel ({n_code} kode, {n_md} markdown), "
          f"{os.path.getsize(OUT_NB)/1024:.0f} KB")
    print(f"input    : {OUT_INPUT_MD}")
    print(f"json     : {OUT_INPUT_JSON}")
    print(f"68 video -> 17 sesi -> {len(set(ruangan.values()))} ruangan "
          f"(grup >1 sesi: {[v for v in ukuran_grup.values() if v > 1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())