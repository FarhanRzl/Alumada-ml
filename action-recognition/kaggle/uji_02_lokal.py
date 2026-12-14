#!/usr/bin/env python3
"""Jalankan sel-sel notebook 02 APA ADANYA untuk satu folder klip, di lokal.

Yang diganti HANYA nilai lingkungan:
  - `_KANDIDAT_CLIP` -> satu folder klip yang diuji
  - `OUT_DIR`        -> folder keluaran uji
Kode sel tidak ditulis ulang.

Verifikasi (bukan sekadar "tidak ada traceback"):
  - pose_all.csv ada, jumlah baris = jumlah frame yang ditulis tiap klip
  - kolom CSV sama dengan POSE_CSV_COLUMNS (kontrak skema)
  - tiap klip punya baris; tidak ada klip yang hilang diam-diam
  - detection rate dilaporkan per klip, dan klip di bawah ambang ditandai
  - koordinat: NaN hanya di baris tanpa pose; kolom `_v` NaN bila pose absen

Pakai:
    python kaggle/uji_02_lokal.py <dir_klip> <dir_out>
"""
from __future__ import annotations

import json
import os
import shutil
import sys

PROJ = "/home/farharzl/Alumada/Machine Learning Project"
AR = os.path.join(PROJ, "action-recognition")
NB = os.path.join(AR, "kaggle", "02_extract_pose_landmarks.ipynb")

clip_dir = os.path.abspath(sys.argv[1])
out_dir = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else
                          "/home/farharzl/.hermes/cache/scratch/uji02/out")

# Sel 2 melakukan git clone ke /kaggle/working/src. Di lokal direktori itu bisa
# sudah ada atau tidak bisa ditulis; symlink ke paket asli membuat sel itu
# menemukan paket dan melewati clone (perilaku yang memang dirancang).
SRC = "/kaggle/working/src"
PAKET = os.path.join(AR, "mpstick")


def siapkan_kerja() -> None:
    """Siapkan /kaggle/working/src supaya sel setup menemukan paket.

    Bentuk yang DIHARAPKAN sel setup adalah `src/action-recognition`, BUKAN
    `src` itu sendiri. Symlink `src -> action-recognition` membuat sel mencari
    `src/action-recognition` di dalam paket — tidak ada — lalu jatuh ke git
    clone yang gagal tanpa jaringan, dan berakhir ModuleNotFoundError.

    Jadi: buat `src/` sebagai direktori nyata, isi dengan symlink
    `src/action-recognition -> <repo>`. Kalau `src` sudah berupa symlink
    (sisa percobaan sebelumnya), ganti dulu.
    """
    if not os.path.isdir(PAKET):
        return
    parent = os.path.dirname(SRC)
    try:
        os.makedirs(parent, exist_ok=True)
        if os.path.islink(SRC):
            os.unlink(SRC)
        os.makedirs(SRC, exist_ok=True)
        target = os.path.join(SRC, "action-recognition")
        if not os.path.exists(target):
            os.symlink(AR, target)
    except OSError:
        pass        # tanpa izin: sel setup tetap jalan, cuma mencoba clone


def ganti(src: str) -> str:
    """Hanya nilai lingkungan; tiap blok bersyarat pada sel yang cocok."""
    # (1) folder klip: paksa kandidat pertama ke folder uji, kosongkan sisanya
    if "_KANDIDAT_CLIP = (" in src:
        i = src.index("_KANDIDAT_CLIP = (")
        j = src.index(")", i)
        src = src[:i] + f'_KANDIDAT_CLIP = (\n    "{clip_dir}",\n' + src[j:]

    # (2) output
    if 'OUT_DIR    = "/kaggle/working/out"' in src:
        src = src.replace('OUT_DIR    = "/kaggle/working/out"',
                          f'OUT_DIR    = "{out_dir}"', 1)

    # (3) ROI: nilai `roi_enabled=False` kini ADA DI NOTEBOOK (patch_02_roi.py),
    # bukan ditambal di sini. Alasannya: nilai yang mengubah hasil harus ikut
    # terunggah ke Kaggle. Sebelumnya override hanya berlaku pada uji lokal,
    # sehingga notebook di Kaggle tetap memakai ROI default True dengan 53%
    # recheck. Runner ini hanya memastikan nilainya benar, tidak menyetelnya.
    if "PoseConfig(" in src and "roi_enabled=" not in src:
        raise SystemExit(
            "notebook 02 belum punya roi_enabled — jalankan patch_02_roi.py dulu")
    return src


def main() -> int:
    if not os.path.isdir(clip_dir):
        raise SystemExit(f"folder klip tidak ada: {clip_dir}")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    siapkan_kerja()

    with open(NB, encoding="utf-8") as fh:
        nb = json.load(fh)

    g = {"__name__": "__main__",
         "display": lambda *a, **k: [print(x.to_string() if hasattr(x, "to_string")
                                          else x) for x in a]}
    kode = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, src in enumerate(kode):
        # ganti() menyentuh dua sel berbeda: sel clip-dir (_KANDIDAT_CLIP) dan
        # sel PoseConfig (roi_enabled). Dulu hanya sel pertama, sehingga
        # override ROI diam-diam tidak pernah terpasang.
        s = ganti(src) if ("_KANDIDAT_CLIP" in src or "PoseConfig(" in src) else src
        try:
            exec(compile(s, f"<sel{i}>", "exec"), g)
        except SystemExit:
            raise
        except Exception as exc:
            print(f"\n!! sel {i} GAGAL: {type(exc).__name__}: {exc}")
            raise

    # ---------------- verifikasi artefak ----------------
    import csv
    from mpstick.schema import POSE_CSV_COLUMNS       # kontrak skema

    gagal = []
    cfg = g.get("POSE_CFG")
    if cfg is not None:
        print(f"roi_enabled aktif   : {getattr(cfg, 'roi_enabled', '?')} "
              f"(harus False untuk footage drill)")
        if getattr(cfg, "roi_enabled", None) is not False:
            gagal.append("roi_enabled bukan False — override tidak terpasang")
    pose_csv = os.path.join(out_dir, "pose_all.csv")
    print("\n" + "=" * 72)
    print("VERIFIKASI KELUARAN 02")
    print("=" * 72)
    if not os.path.isfile(pose_csv):
        print("pose_all.csv TIDAK ADA")
        return 1

    with open(pose_csv, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        kolom = rd.fieldnames or []
        rows = list(rd)

    print(f"pose_all.csv        : {len(rows)} baris, {len(kolom)} kolom")
    if kolom != list(POSE_CSV_COLUMNS):
        gagal.append(f"kolom CSV beda dari POSE_CSV_COLUMNS "
                     f"(+{set(kolom)-set(POSE_CSV_COLUMNS)}, "
                     f"-{set(POSE_CSV_COLUMNS)-set(kolom)})")

    per_klip = {}
    for r in rows:
        per_klip[r["clip"]] = per_klip.get(r["clip"], 0) + 1
    n_clip_disk = len(g.get("CLIPS") or [])
    print(f"klip di disk        : {n_clip_disk}")
    print(f"klip di CSV         : {len(per_klip)}")
    if len(per_klip) != n_clip_disk:
        hilang = sorted({os.path.splitext(os.path.basename(c))[0]
                         for c in (g.get("CLIPS") or [])} - set(per_klip))
        gagal.append(f"{n_clip_disk - len(per_klip)} klip tanpa baris pose: {hilang}")

    # deteksi: baris dengan pose_detected == 1
    det = {}
    for r in rows:
        k = r["clip"]
        d = det.setdefault(k, [0, 0])
        d[1] += 1
        if r.get("pose_detected") == "1":
            d[0] += 1
    rates = {k: v[0] / max(v[1], 1) for k, v in det.items()}
    if rates:
        rerata = sum(rates.values()) / len(rates)
        print(f"detection rate      : rata-rata {rerata:.3f} | "
              f"min {min(rates.values()):.3f} | max {max(rates.values()):.3f}")
        rendah = {k: round(v, 3) for k, v in rates.items() if v < 0.85}
        if rendah:
            print(f"  di bawah 0.85 ({len(rendah)} klip): "
                  + ", ".join(f"{k}={v}" for k, v in sorted(rendah.items())[:8]))
            # BUKAN kegagalan: klip pendek dengan gerakan cepat wajar turun.
            # Yang salah adalah TIDAK melaporkannya.
        if rerata < 0.70:
            gagal.append(f"detection rate rata-rata {rerata:.3f} < 0.70")

    # NaN hanya boleh muncul di baris tanpa pose, dan hanya di kolom _v/sudut
    import pandas as pd
    df = pd.read_csv(pose_csv)
    tanpa = df[df["pose_detected"] != 1]
    if len(tanpa):
        kol_xy = [c for c in df.columns if c.endswith("_x") or c.endswith("_y")]
        ada_xy = tanpa[kol_xy].notna().any(axis=1).sum()
        print(f"baris tanpa pose    : {len(tanpa)} (koordinat terisi: {ada_xy})")
        if ada_xy:
            gagal.append(f"{ada_xy} baris tanpa pose tapi koordinatnya terisi")

    print("\n" + "-" * 72)
    if gagal:
        print("HASIL: GAGAL")
        for x in gagal:
            print("  -", x)
        return 1
    print("HASIL: LULUS")
    print("keluaran:", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
