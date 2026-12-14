"""Jalankan sel-sel notebook 05b APA ADANYA terhadap fixture 28 klip sintetis.

Tujuan: membuktikan jalur dataset02 (manifest -> LABELS/SUBJECTS -> split per
LOKASI -> simpan) benar-benar berjalan, bukan hanya lolos ast.parse.

Yang diganti HANYA nilai lingkungan (path pose, path manifest, dir out) -- kode
sel tidak ditulis ulang. Kalau selnya diubah, yang diuji adalah tulisannya,
bukan notebooknya.

Fixture: 28 klip = 7 lokasi x 4 seri, diturunkan dari 4 klip pose nyata dengan
derau kecil supaya tiap klip tidak identik byte-per-byte.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np

PROJ = "/home/farharzl/Alumada/Machine Learning Project"
AR = os.path.join(PROJ, "action-recognition")
WORK = "/home/farharzl/.hermes/cache/scratch/uji05b"
sys.path.insert(0, AR)

NB = os.path.join(AR, "kaggle", "05b_body_only_sequences.ipynb")
POSE_SRC = os.path.join(PROJ, "annotasi", "pose_final", "pose_all.csv")

OUT_DIR = os.path.join(WORK, "out")
shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(os.path.join(OUT_DIR, "output_batch", "metadata"), exist_ok=True)

# --------------------------------------------------------------------------- #
# fixture
# --------------------------------------------------------------------------- #
import csv

with open(POSE_SRC, newline="", encoding="utf-8") as fh:
    rd = csv.DictReader(fh)
    FIELDS = rd.fieldnames
    asli = list(rd)

per_clip = {}
for r in asli:
    per_clip.setdefault(r["clip"], []).append(r)

# ambil 120 frame pertama tiap klip asal supaya ringan tapi cukup untuk seq_len 48
sumber = {k: v[:120] for k, v in sorted(per_clip.items())}
assert len(sumber) == 4, f"harus 4 klip sumber, dapat {len(sumber)}"

rng = np.random.default_rng(0)
rows_out, manifest = [], []
n = 0
for lok in range(1, 8):
    for seri in range(1, 5):
        n += 1
        clip = f"series_{n:02d}"
        src = sumber[f"series_{seri:02d}"]
        geser = float(rng.normal(0, 3.0))          # subjek bergeser sedikit
        for r in src:
            baris = dict(r)
            baris["clip"] = clip
            baris["series"] = str(seri)
            for k in list(FIELDS):
                if k.endswith("_x") or k.endswith("_y"):
                    try:
                        baris[k] = f"{float(r[k]) + geser:.3f}"
                    except (TypeError, ValueError):
                        pass
            rows_out.append(baris)
        manifest.append({"clip": clip, "global_series": n,
                         "location": f"Drill tongkat {lok}",
                         "video": f"sesi_{n:02d}_Drill_tongkat_seri_{seri}",
                         "video_series": seri, "label": f"seri{seri}"})

POSE_CSV = os.path.join(OUT_DIR, "pose_all.csv")
with open(POSE_CSV, "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=FIELDS)
    wr.writeheader()
    wr.writerows(rows_out)

MANIFEST = os.path.join(OUT_DIR, "output_batch", "metadata", "clips_manifest.csv")
with open(MANIFEST, "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=["clip", "global_series", "location", "video",
                                        "video_series", "label"])
    wr.writeheader()
    wr.writerows(manifest)

print(f"fixture: {n} klip, {len(rows_out)} baris pose, "
      f"{len({m['location'] for m in manifest})} lokasi")

# --------------------------------------------------------------------------- #
# jalankan sel notebook apa adanya
# --------------------------------------------------------------------------- #
GANTI = {
    'OUT_DIR   = "/kaggle/working/out"': f'OUT_DIR   = "{OUT_DIR}"',
    'POSE_CSV  = os.path.join(OUT_DIR, "pose_all.csv")':
        f'POSE_CSV  = "{POSE_CSV}"',
    '    hits = glob.glob("/kaggle/input/**/pose_all.csv", recursive=True)':
        '    hits = []',
    'MANIFEST = os.path.join(os.path.dirname(POSE_CSV), "..", "output_batch",':
        'MANIFEST = os.path.join("__LEWATI__", "..", "output_batch",',
}
# MANIFEST: cari langsung dari berkas fixture, jalur pencarian glob dinonaktifkan
GANTI['                 "/kaggle/working/**/clips_manifest.csv"):'] = \
    f'                 "{WORK}/**/clips_manifest.csv"):'


def patch(src: str, nomor: int) -> str:
    out = src
    for a, b in GANTI.items():
        out = out.replace(a, b)
    return out


nb = json.load(open(NB))
KODE = [(i, "".join(c["source"])) for i, c in enumerate(nb["cells"])
        if c["cell_type"] == "code"]

g = {"__name__": "__main__", "display": lambda *a, **k: [print(x) for x in a]}
gagal = []
for i, src in KODE:
    # Sel 2 = setup paket: sudah punya mpstick di sys.path, cukup dijalankan
    # dengan path kandidat yang tidak ada -> paket ditemukan lewat sys.path.
    s = patch(src, i)
    if "display(" in s:
        pass
    print(f"\n{'=' * 30} sel {i} {'=' * 30}")
    try:
        exec(compile(s, f"<sel {i}>", "exec"), g)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        gagal.append((i, f"{type(exc).__name__}: {exc}"))
        break

print("\n" + "=" * 70)
if gagal:
    print("GAGAL di sel", gagal)
    sys.exit(1)

# --------------------------------------------------------------------------- #
# periksa artefak
# --------------------------------------------------------------------------- #
cek = []
def c(nama, ok, bukti=""):
    cek.append((nama, ok, bukti))
    print(f"  [{'OK ' if ok else 'GAGAL'}] {nama:58s} {bukti}")

print("HASIL")
files = sorted(os.listdir(OUT_DIR))
for part in ("train", "val", "test"):
    p = os.path.join(OUT_DIR, f"seq_body_{part}.npz")
    c(f"seq_body_{part}.npz ditulis", os.path.exists(p),
      f"{os.path.getsize(p)/1e3:.0f} KB" if os.path.exists(p) else "hilang")

meta_p = os.path.join(OUT_DIR, "seq_body_train.meta.json")
meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
c("meta membawa subjects", bool(meta.get("subjects")),
  f"{len(meta.get('subjects', {}))} entri")
c("meta mencatat unit split", "LOKASI" in str(meta.get("unit_split", "")),
  str(meta.get("unit_split")))

# Tidak boleh ada lokasi yang muncul di dua partisi. Ini inti perbaikannya.
lok = {}
for part in ("train", "val", "test"):
    lok[part] = set(json.load(open(os.path.join(
        OUT_DIR, f"seq_body_{part}.meta.json")))["subjects"][c2]
        for c2 in json.load(open(os.path.join(
            OUT_DIR, f"seq_body_{part}.meta.json")))["clips"])
tumpang = set()
for a in ("train", "val", "test"):
    for b in ("train", "val", "test"):
        if a < b:
            tumpang |= lok[a] & lok[b]
c("0 lokasi tumpang-tindih antar partisi", not tumpang, str(sorted(tumpang)))
c("total lokasi train+val+test = 7",
  len(lok["train"] | lok["val"] | lok["test"]) == 7,
  f"{len(lok['train'])}/{len(lok['val'])}/{len(lok['test'])}")

# Label dari manifest, bukan hardcode 12 klip.
labels = meta.get("labels", {})
c("28 label dari manifest", len(labels) == 28, f"{len(labels)}")
c("4 kelas seri1..seri4", sorted(set(labels.values())) ==
  ["seri1", "seri2", "seri3", "seri4"], str(sorted(set(labels.values()))))

bad = [x for x in cek if not x[1]]
print(f"\n{len(cek)-len(bad)}/{len(cek)} cek lulus")
if bad:
    sys.exit(1)
print("SEMUA LULUS")
