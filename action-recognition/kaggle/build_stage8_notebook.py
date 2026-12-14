"""Bangun notebook Kaggle 08 (Stage 8) dari kode Python.

Alasan memakai generator, bukan menyunting .ipynb langsung: setiap sel di sini
adalah string Python yang benar-benar bisa diparse. Menulis JSON notebook
dengan tangan pernah menghasilkan escape `\\` yang merusak berkas (JSON invalid,
baru ketahuan saat Kaggle menolak mengunggah).

Jalankan: python action-recognition/kaggle/build_stage8_notebook.py
"""

from __future__ import annotations

import ast
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def md(text):
    return {"cell_type": "markdown", "metadata": {},
            "source": text.strip("\n").splitlines(True)}


def code(text):
    text = text.strip("\n")
    ast.parse(text)          # gagal di sini, bukan di Kaggle
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(True)}


# Pemanggil skrip. Sengaja `subprocess` dan bukan magic `!python`: magic tidak
# bisa diparse sebagai Python, sehingga kesalahan argumen lolos verifikasi dan
# baru muncul saat Kaggle menjalankan sel. subprocess juga mengembalikan exit
# code yang bisa diperiksa.
RUN_HELPER = r'''
def run(*args):
    """Jalankan skrip kit dan HENTIKAN sel kalau gagal.

    Tanpa `check=True`, skrip yang gagal hanya mencetak traceback di dalam
    output-nya sementara sel tetap lanjut, dan langkah berikutnya membaca
    berkas yang tidak pernah ditulis — kegagalan muncul jauh dari penyebabnya.
    """
    cmd = [sys.executable] + [str(a) for a in args]
    print("$", " ".join(os.path.basename(c) if i == 1 else c
                        for i, c in enumerate(cmd)))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.stdout:
        print(r.stdout[-4000:])
    if r.returncode != 0:
        print(r.stderr[-4000:])
        raise RuntimeError(f"skrip gagal (exit {r.returncode})")
    return r
'''


MD_INTRO = """
# Stage 8 — Validasi Dataset & Kesiapan Training (12 klip)

Melanjutkan konfigurasi beku Stage 7 (`FROZEN_CONFIG.json`: VIDEO + full,
koordinat RAW, flag = metadata). Enam langkah sesuai rencana:

| langkah | sel | yang diuji |
|---|---|---|
| ekstraksi 12 klip | 2 | konfigurasi beku yang sama, semua frame |
| konsistensi | 4 | pose_rate, visibility, flag per klip & per segmen |
| audit flag | 4 | flag tetap metadata (PASS/FAIL keras) |
| audit dataset | 4 | label, kelas, LOOCV/LOVO, keseimbangan sekuens |
| validasi anatomis | 6 | montase kasus campuran s03 left_elbow |
| LSTM RAW vs FLAG-MASK | 5, 7 | split per klip/subjek, seed terkunci |

Batasan yang tidak boleh hilang dari laporan:
- akurasi lebih baik pada FLAG_MASK = **indikasi**, bukan bukti final
- validasi anatomis manual belum final sebelum mata manusia memeriksa montase
- `vis_rendah` prediktor sempurna tetapi tautologis; non-sirkular hanya `anomali`
"""

MD_LIMITS = """
## 8. Baca verdict, jangan baca angka

Sumber kebenaran Stage 8:

1. `validasi/consistency_per_clip.csv` + `consistency_per_segment.csv` —
   klip yang menyimpang dilaporkan per klip, tidak dirata-ratakan.
2. `validasi/flag_audit.json` — semua uji harus PASS. FAIL = flag menyentuh
   koordinat; pipeline berhenti.
3. `validasi/dataset_audit.json` — `n_fold_layak`, `sekuens_per_kelas`,
   `lovo`. Split hanya per klip/subjek; split frame acak dilarang.
4. `lstm/lstm_experiment.json` → `perbandingan`, `loocv_ringkas`, verdict.
   Dengan kurang dari 5 fold, angka apa pun hanya INDIKATIF.

Yang tetap TIDAK boleh diklaim walau angkanya bagus:
- "akurasi naik karena quality flag" — butuh LOOCV penuh 12 klip, kontrol
  plasebo, dan validasi manual
- "validasi anatomis selesai" — montase s03 left_elbow menunggu pemeriksaan mata
"""

CELLS = [md(MD_INTRO)]

CELLS.append(code(r'''
# ============================== 1. SETUP ==============================
import glob, json, os, subprocess, sys

WORK = "/kaggle/working"
KIT = None
for pat in ("/kaggle/input/*/stage8_kit", "/kaggle/input/stage8_kit"):
    hits = sorted(glob.glob(pat))
    if hits:
        KIT = hits[0]
        break
assert KIT, ("dataset 'stage8_kit' tidak ditemukan — unggah isi ZIP ini "
             "sebagai Kaggle Dataset")

for p in (KIT, os.path.join(KIT, "pose-core"),
          os.path.join(KIT, "action-recognition")):
    if p not in sys.path:
        sys.path.insert(0, p)

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "mediapipe", "av"], check=False)

import numpy as np
import pandas as pd

print("kit:", KIT)
try:
    import torch
    print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
except Exception as exc:
    print("torch tidak tersedia:", exc)

frozen = json.load(open(os.path.join(KIT, "stage7", "FROZEN_CONFIG.json")))
print("config_sha256:", frozen["config_sha256"])
print("pose:", frozen["pose"])

# Gerbang: config_sha256 adalah hash dari DICT pose+fitur (bukan hash file),
# dihitung dengan json.dumps(sort_keys=True). Dihitung ulang di sini supaya
# konfigurasi yang berubah isi tapi menyimpan hash lama tetap tertangkap.
import hashlib as _h
EXPECT = "2da6d04e407037adc03e7625d4fdaedbbd483e88f5aab73d9a190a62e7660c0b"
_cfg_only = {k: frozen[k] for k in ("stage", "pose", "fitur", "tujuan",
                                    "keputusan_terukur", "batasan")}
_recalc = _h.sha256(json.dumps(_cfg_only, sort_keys=True).encode()).hexdigest()
if _recalc != frozen["config_sha256"]:
    print("  tercatat:", frozen["config_sha256"])
    print("  dihitung:", _recalc)
    raise RuntimeError("konfigurasi beku tidak konsisten dengan hash tercatat")
if frozen["config_sha256"] != EXPECT:
    raise RuntimeError(
        "config_sha256 berbeda dari konfigurasi beku resmi "
        f"({EXPECT}). Konfigurasi tersentuh — hentikan.")
print("gerbang konfigurasi: PASS (hash dicocokkan ulang)")
print("lib saat itu:", frozen.get("lib"))
'''))

CELLS.append(code(r'''
# ============================== 2. EKSTRAKSI 12 KLIP ==================
import time
from posecore.pose import PoseConfig, extract_clip_pose, write_pose_csv

OUT = os.path.join(WORK, "stage8")
os.makedirs(OUT, exist_ok=True)
SCRIPTS_GUARD = os.path.join(KIT, "scripts")

p = frozen["pose"]
CFG = PoseConfig(
    stride=p["stride"], max_frames=p["max_frames"], max_side=p["max_side"],
    model_variant=p["model_variant"], running_mode=p["running_mode"],
    camera=p["camera"], roi_enabled=p["roi_enabled"],
    min_detection_confidence=p["min_detection_confidence"],
    min_tracking_confidence=p["min_tracking_confidence"],
    smooth_landmarks=p["smooth_landmarks"],
)

CLIP_DIR = None
for pat in ("/kaggle/input/*/output_batch/clips", "/kaggle/input/*/clips",
            "/kaggle/working/output_batch/clips"):
    hits = sorted(glob.glob(pat))
    if hits:
        CLIP_DIR = hits[0]
        break
assert CLIP_DIR, ("folder clips tidak ditemukan — jalankan notebook 01b "
                  "dulu, atau pasang dataset klip")
clips = sorted(glob.glob(os.path.join(CLIP_DIR, "series_*.mp4")))
print(f"{len(clips)} klip dari {CLIP_DIR}")

# --- preflight orientasi -------------------------------------------------
# Klip hasil 01b harus TIDAK membawa display-matrix: 01b memotong lewat ffmpeg
# yang menerapkan rotasi secara otomatis. Kalau display-matrix masih ada di
# sini, klip itu belum dinormalkan -> posecore/PyAV akan mengembalikan frame
# apa adanya dan koordinat landmark TERTRANSPOS tanpa error.
import json as _j2
_guard = os.path.join(SCRIPTS_GUARD, "stage8_guard_orientation.py")
_gjson = os.path.join(OUT, "orientasi_input.json")
subprocess.run([sys.executable, _guard, "--dir", CLIP_DIR, "--json", _gjson],
               check=True)
_g = _j2.load(open(_gjson))
_bad_rot = [r for r in _g["videos"] if r.get("rot_display", 0) != 0]
print(f"\norientasi: {_g['n']} klip, display-matrix tersisa {len(_bad_rot)}, "
      f"rusak {_g['rusak']}")
if _bad_rot:
    for r in _bad_rot:
        print(f"  [{r['rot_display']}] {r['file']} {r['stored']} -> {r['display']}")
    raise RuntimeError(
        "klip masih membawa display-matrix — potong ulang lewat 01b. "
        "Ekstraksi pose dari file ber-rotasi menghasilkan koordinat "
        "TERTRANSPOS (senyap).")
print("preflight orientasi: PASS")

# Jumlah klip TIDAK dikunci 12. dataset02 punya 28 klip (7 lokasi x 4 seri) dan
# assert 12 membuat notebook ini berhenti sebelum satu pun diperiksa. Yang
# benar-benar dibutuhkan: cukup klip untuk LOOCV (>= 5 fold) dan cukup LOKASI
# untuk LOVO (>= 2) -- masing-masing dilaporkan terpisah oleh sel audit.
if len(clips) < 4:
    raise SystemExit(
        f"hanya {len(clips)} klip di {CLIP_DIR}. Notebook ini butuh minimal 4: "
        f"dengan kurang dari itu tidak ada split yang bisa dievaluasi. "
        f"Jalankan 01b dulu, atau pasang dataset klip lewat Add Input."
    )
print(f"{len(clips)} klip akan diekstrak (LOOCV {len(clips)} fold); "
      f"LOVO butuh >= 2 LOKASI dan lokasinya datang dari manifest.")

manifest = {"config": p, "klip": {}}
csvs = []
for cp in clips:
    name = os.path.splitext(os.path.basename(cp))[0]
    dst = os.path.join(OUT, f"pose_{name}.csv")
    csvs.append(dst)
    if os.path.exists(dst):
        print(f"{name}: sudah ada, dilewati")
        continue
    t0 = time.time()
    rows, res = extract_clip_pose(cp, CFG, clip_name=name)
    write_pose_csv(rows, dst)
    manifest["klip"][name] = {"n_frame": len(rows),
                             "pose_rate": round(float(res.pose_rate), 4),
                             "csv": dst}
    print(f"{name}: {len(rows)} frame, pose_rate {res.pose_rate:.4f}, "
          f"{time.time() - t0:.0f}s")

with open(os.path.join(OUT, "extract_manifest.json"), "w") as fh:
    json.dump(manifest, fh, indent=2)
print(f"\n{len(csvs)} CSV siap di {OUT}")
'''))

CELLS.append(code(r'''
# ============================== 3. STAGE 3 + 5 (flag penuh) ===========
SCRIPTS = os.path.join(KIT, "scripts")
sys.path.insert(0, SCRIPTS)
CSVS = [str(c) for c in csvs]
''' + RUN_HELPER + r'''
T_OUT = os.path.join(OUT, "temporal")
P_OUT = os.path.join(OUT, "pixel")
F_OUT = os.path.join(OUT, "flags")
os.makedirs(P_OUT, exist_ok=True)

run(os.path.join(SCRIPTS, "stage3_temporal.py"), *CSVS,
    "--out", T_OUT, "--no-plots")
run(os.path.join(SCRIPTS, "stage3_validate_frames.py"), "--csvs", *CSVS,
    "--clips-dir", CLIP_DIR, "--candidates", os.path.join(T_OUT, "spike_analysis.csv"),
    "--out", P_OUT, "--no-flow")
run(os.path.join(SCRIPTS, "stage5_quality_flags.py"), "--csvs", *CSVS,
    "--spikes", os.path.join(T_OUT, "spike_analysis.csv"),
    "--pixel", os.path.join(P_OUT, "candidate_pixel_validation.csv"),
    "--out", F_OUT)

FLAGS_CSV = os.path.join(F_OUT, "quality_flags.csv")
fl = pd.read_csv(FLAGS_CSV)
print("flag:", len(fl), "baris")
print(fl["quality_flag"].value_counts().to_dict())
'''))

CELLS.append(code(r'''
# ============================== 4. VALIDASI + AUDIT ===================
MANIFEST = None
for pat in ("/kaggle/input/*/output_batch/metadata/clips_manifest.csv",
            "/kaggle/working/output_batch/metadata/clips_manifest.csv"):
    hits = sorted(glob.glob(pat))
    if hits:
        MANIFEST = hits[0]
        break
print("manifest:", MANIFEST)

V_OUT = os.path.join(OUT, "validasi")
run(os.path.join(SCRIPTS, "stage8_validate_12clips.py"), "--csvs", *CSVS,
    "--flags", FLAGS_CSV,
    "--manifest", MANIFEST if MANIFEST else "none", "--out", V_OUT)

fa = json.load(open(os.path.join(V_OUT, "flag_audit.json")))
print("\n== audit flag ==")
for k, v in fa["uji"].items():
    print(f"  {k}: {v['status']}")
print("  boolean:", fa["hitung_boolean"])

da = json.load(open(os.path.join(V_OUT, "dataset_audit.json")))
print("\n== audit dataset ==")
print("  klip:", da["n_klip"], "| total sekuens:", da["total_sekuens"],
      "| LOOCV layak:", da["n_fold_layak"], "| subjek:", da["n_subjek"])
print("  distribusi kelas (klip):", da["distribusi_kelas_klip"])
print("  sekuens per kelas:", da["sekuens_per_kelas"])
print("  LOVO:", [(f["subjek_ditahan"], f["layak"]) for f in da["lovo"]])
if da["klip_tanpa_label"]:
    print("  KLIP TANPA LABEL:", da["klip_tanpa_label"])
'''))

CELLS.append(code(r'''
# ============================== 5. VALIDASI ANATOMIS MANUAL ===========
# Prioritas: kasus CAMPURAN s03 left_elbow (f240 & f250 di luar tubuh,
# f225/230/260/266 masih di dalam). Montase disiapkan untuk diperiksa MATA,
# bukan dinyatakan selesai oleh skrip.
M_OUT = os.path.join(OUT, "montase")
run(os.path.join(SCRIPTS, "stage6_manual_montage.py"), "--flags", FLAGS_CSV,
    "--clips-dir", CLIP_DIR, "--csvs", *CSVS, "--out", M_OUT, "--per-kelas", 4)

import glob as _g
shots = sorted(_g.glob(os.path.join(M_OUT, "*.png")))
print(f"\n{len(shots)} montase siap diperiksa:")
for s in shots:
    print("  ", s)
print("\nSTATUS: BELUM DIVALIDASI. Montase harus diperiksa manusia sebelum "
      "klaim anatomis apa pun.")
'''))

CELLS.append(code(r'''
# ============================== 6. LABEL & SUBJEK =====================
labels, subjects = {}, {}
if MANIFEST:
    m = pd.read_csv(MANIFEST)
    # Kolom LOKASI adalah `location`, BUKAN `video`. Di dataset02 satu entri
    # video = satu BERKAS per seri, jadi `video` unik per klip: memakainya
    # sebagai subjek membuat LOVO berubah jadi LOOCV dan angka "generalisasi
    # lintas lokasi" yang dicetak sebenarnya mengukur hafalan ruangan.
    ada_lokasi = "location" in m.columns
    for _, r in m.iterrows():
        c = str(r["clip"]).replace(".mp4", "")
        labels[c] = str(r["label"])
        if ada_lokasi and pd.notna(r.get("location")):
            subjects[c] = str(r["location"])
    print(f"label dari manifest 01b: {len(labels)} klip, "
          f"{len(set(subjects.values()))} lokasi")
    if not ada_lokasi:
        print("PERINGATAN: manifest tidak punya kolom `location` -> subjek kosong. "
              "LOVO (leave-one-lokasi-out) tidak akan jalan, dan evaluasi hanya "
              "LOOCV per klip. Potong ulang klip lewat 01b versi sekarang.")
else:
    # Fallback hanya untuk alur lama tanpa 01b. Label 4 klip ini TIDAK berlaku
    # untuk dataset02 (28 klip, 4 seri): mengisinya dengan tebakan akan
    # menghasilkan label tertukar tanpa satu pun error.
    labels = {"series_01": "penangkis", "series_02": "pemukul",
              "series_03": "penangkis", "series_04": "pemukul"}
    subjects = {c: "drill_01" for c in labels}
    print("PERINGATAN: manifest tidak ada; label HANYA untuk 4 klip lokal "
          "(skema 2 kelas). Untuk dataset02 ini SALAH -- jangan dipakai.")

print("labels:", labels)
if subjects:
    print("subjects (lokasi):", subjects)
else:
    print("subjects: (kosong -- LOVO tidak bisa dijalankan)")
'''))

CELLS.append(code(r'''
# ============================== 7. 8B BEDAH FITUR =====================
# Yang diuji: masking mengubah APA. Koordinat harus tetap (0 sel berubah).
B_OUT = os.path.join(OUT, "features")
run(os.path.join(SCRIPTS, "stage8b_feature_diff.py"), "--csvs", *CSVS,
    "--flags", FLAGS_CSV, "--out", B_OUT)

fd = json.load(open(os.path.join(B_OUT, "feature_diff.json")))
print("\n== 8B ringkas ==")
print(" ", fd["ringkas"])
n_xy = fd["ringkas"]["total_xy_sel_berubah"]
if n_xy > 0:
    print("  BERHENTI: koordinat berubah karena masking —", n_xy, "sel.")
    print("  Periksa landmark skala ter-flag; normalisasi bergeser.")
    raise RuntimeError("8B gagal: koordinat tidak stabil")
for r in fd["risiko"]:
    print(f"  [{r['tingkat']}] {r['temuan']}")
print("  koordinat stabil: PASS")
'''))

CELLS.append(code(r'''
# ============================== 8. 8C LSTM + 8D GENERALISASI ==========
# Split per klip (LOOCV 12 fold) + per subjek (LOVO). 0 kebocoran wajib.
L_OUT = os.path.join(OUT, "lstm")
LAB = json.dumps(labels)
SUB = json.dumps(subjects)
run(os.path.join(SCRIPTS, "stage8c_lstm_full.py"), "--csvs", *CSVS,
    "--flags", FLAGS_CSV, "--out", L_OUT,
    "--labels", LAB, "--subjects", SUB)

res = json.load(open(os.path.join(L_OUT, "lstm_full_results.json")))
lek = json.load(open(os.path.join(L_OUT, "leakage_report.json")))
n_fail = sum(1 for ls in lek.values() for l in ls if l.get("status") == "FAIL")
print(f"\nkebocoran FAIL: {n_fail} (wajib 0)")
if n_fail:
    raise RuntimeError("kebocoran terdeteksi — hasil training tidak sah")

for nama, h in res.items():
    r = h.get("loocv_ringkas", {})
    print(f"\n{nama}: status={h.get('status')} nan={h.get('nan_total')}")
    print(f"  LOOCV acc_window {r.get('acc_window_mean')} "
          f"+-{r.get('acc_window_std')} | acc_clip {r.get('acc_clip_mean')}")
    print(f"  verdict: {r.get('verdict')}")
    print(f"  LOVO acc_clip: {h.get('lovo_ringkas', {}).get('acc_clip_mean')}")
'''))

CELLS.append(md(MD_LIMITS))

CELLS.append(code(r'''
# ============================== 9. PAKET HASIL ========================
import re
import shutil

zip_path = shutil.make_archive(os.path.join(WORK, "stage8_hasil"), "zip", OUT)
print("hasil dibungkus:", zip_path)

# determinisme lintas mesin: bandingkan 4 klip lokal vs hasil Kaggle
LOCAL = sorted(glob.glob("/kaggle/input/*/pose_csv_lokal/pose_series_0*.csv"))
if not LOCAL:
    print("pose_csv_lokal tidak terpasang — cek lintas mesin dilewati")
else:
    from stage8_validate_12clips import load_pose
    # `series_0` hanya cocok series_01..09 dan MEMBUANG series_10..28 tanpa
    # peringatan; perbandingannya lalu diam-diam hanya atas sebagian klip.
    # Cocokkan pola series_NN, dan pakai HANYA klip yang juga ada di baseline
    # lokal supaya pembandingnya sepadan.
    _nama_lokal = {os.path.basename(x).replace("pose_", "").replace(".csv", "")
                   for x in LOCAL}
    _pakai = [c for c in csvs
              if re.fullmatch(r"series_\d+", os.path.basename(c).replace("pose_", "")
                              .replace(".csv", ""))
              and os.path.basename(c).replace("pose_", "").replace(".csv", "") in _nama_lokal]
    if not _pakai:
        print("tidak ada klip yang cocok dengan baseline lokal — cek lintas mesin dilewati")
    else:
        baru = load_pose(_pakai)
        lama = load_pose(LOCAL)
        gab = baru.merge(lama, on=["clip", "frame"], suffixes=("_baru", "_lama"))
        if gab.empty:
            print("tidak ada baris (clip, frame) yang beririsan — cek dilewati")
        else:
            dmax = 0.0
            for lm in ("left_wrist", "right_wrist", "left_elbow", "right_elbow",
                       "left_shoulder", "right_shoulder"):
                dx = (pd.to_numeric(gab[f"{lm}_x_baru"], errors="coerce")
                      - pd.to_numeric(gab[f"{lm}_x_lama"], errors="coerce"))
                dy = (pd.to_numeric(gab[f"{lm}_y_baru"], errors="coerce")
                      - pd.to_numeric(gab[f"{lm}_y_lama"], errors="coerce"))
                d = np.hypot(dx.to_numpy(float), dy.to_numpy(float))
                if np.isfinite(d).any():
                    dmax = max(dmax, float(np.nanmax(d)))
            print(f"selisih maks lokal-vs-Kaggle ({len(_pakai)} klip): {dmax:.4f} px")
            print("determinisme lintas mesin:",
                  "OK" if dmax < 0.01 else "PERIKSA — beda versi library?")
'''))

NB = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "kaggle": {"accelerator": "none", "dataSources": [],
                   "isInternetEnabled": True, "language": "python",
                   "sourceType": "notebook"},
        "title": "stage8-validasi-klip",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def main():
    path = os.path.join(HERE, "08_validate_and_lstm.ipynb")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(NB, f, indent=1, ensure_ascii=False)
        f.write("\n")
    # verifikasi: berkas bisa dibaca kembali & tiap sel code parse
    with open(path, encoding="utf-8") as f:
        back = json.load(f)
    for i, c in enumerate(back["cells"]):
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
    print(f"ditulis {path}: {len(back['cells'])} sel, semua sel code valid")


if __name__ == "__main__":
    main()
