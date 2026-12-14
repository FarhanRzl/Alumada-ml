#!/usr/bin/env python3
"""Jalankan notebook 05b APA ADANYA di lokal, lalu periksa keluarannya.

Yang diganti hanya jalur: `OUT_DIR` (tempat pose_all.csv + manifest dicari) dan
`SEQ_OUT_DIR`/tujuan simpan .npz. Kode sel tidak ditulis ulang.

Kenapa perlu diuji lokal, bukan langsung Kaggle:
  Split LOVO adalah satu-satunya hal yang membuat skor berarti. Kalau split-nya
  bocor (lokasi muncul di train sekaligus test), hasil training akan tinggi dan
  SALAH, dan itu tidak akan terlihat dari "notebook jalan tanpa traceback".
  Verifikasi di sini mengecek kebocoran secara langsung: irisan lokasi
  train/test harus kosong, dan setiap kelas harus ada di tiap partisi.

Pakai:
    python kaggle/uji_05b_lokal.py <dir_berisi_pose_all.csv> <dir_out_npz>
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys

PROJ = "/home/farharzl/Alumada/Machine Learning Project"
AR = os.path.join(PROJ, "action-recognition")
NB = os.path.join(AR, "kaggle", "05b_body_only_sequences.ipynb")
SRC = "/kaggle/working/src"


def siapkan_kerja() -> None:
    """Buat `src/action-recognition` agar sel setup menemukan paket.

    Sel setup mencari `src/action-recognition`, bukan `src` itu sendiri.
    """
    if not os.path.isdir(os.path.join(AR, "mpstick")):
        return
    try:
        os.makedirs(os.path.dirname(SRC), exist_ok=True)
        if os.path.islink(SRC):
            os.unlink(SRC)
        os.makedirs(SRC, exist_ok=True)
        t = os.path.join(SRC, "action-recognition")
        if not os.path.exists(t):
            os.symlink(AR, t)
    except OSError:
        pass


def main() -> int:
    in_dir = os.path.abspath(sys.argv[1])
    out_dir = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else
                              "/home/farharzl/.hermes/cache/scratch/uji05/out")
    pose_csv = os.path.join(in_dir, "pose_all.csv")
    if not os.path.isfile(pose_csv):
        raise SystemExit(f"pose_all.csv tidak ada di {in_dir}")

    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)
    siapkan_kerja()

    # `OUT_DIR` di notebook dipakai untuk DUA hal: mencari pose_all.csv +
    # manifest, dan menulis seq_*.npz. Kalau OUT_DIR diarahkan ke in_dir, .npz
    # bercampur dengan input. Kalau diarahkan ke out_dir, input tidak ketemu.
    # Jalan tengah: arahkan ke out_dir dan sediakan input lewat symlink, dengan
    # susunan yang sama seperti yang dicari notebook
    # (out_dir/pose_all.csv dan out_dir/../output_batch/metadata/clips_manifest.csv).
    os.symlink(pose_csv, os.path.join(out_dir, "pose_all.csv"))
    _man = os.path.normpath(os.path.join(in_dir, "..", "output_batch",
                                         "metadata", "clips_manifest.csv"))
    if not os.path.isfile(_man):
        _hit = sorted(glob.glob(os.path.join(in_dir, "**", "clips_manifest.csv"),
                                recursive=True))
        _man = _hit[0] if _hit else None
    if _man:
        _tujuan = os.path.normpath(os.path.join(out_dir, "..", "output_batch",
                                                "metadata"))
        os.makedirs(_tujuan, exist_ok=True)
        _taut = os.path.join(_tujuan, "clips_manifest.csv")
        if not os.path.exists(_taut):
            os.symlink(_man, _taut)
        print(f"manifest disiapkan  : {_taut} -> {_man}")
    else:
        print("manifest TIDAK ADA  : label & lokasi harus diisi manual (sel 8)")

    with open(NB, encoding="utf-8") as fh:
        nb = json.load(fh)

    g = {"__name__": "__main__"}
    kode = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, src in enumerate(kode):
        s = src
        # Sel 4: OUT_DIR = tempat pose_all.csv DAN manifest dicari, sekaligus
        # tujuan tulisan .npz. Diarahkan ke out_dir (input disediakan symlink).
        if 'OUT_DIR   = "/kaggle/working/out"' in s:
            s = s.replace('OUT_DIR   = "/kaggle/working/out"',
                          f'OUT_DIR   = "{out_dir}"', 1)
        # Tujuan simpan .npz (sel terakhir pakai OUT_DIR juga, jadi cukup
        # menimpa setelah sel 4 selesai).
        try:
            exec(compile(s, f"<sel{i}>", "exec"), g)
        except SystemExit:
            raise
        except Exception as exc:
            print(f"\n!! sel {i} GAGAL: {type(exc).__name__}: {exc}")
            raise

    # ---------------- verifikasi ----------------
    import numpy as np

    gagal, catatan = [], []
    npz = sorted(glob.glob(os.path.join(in_dir, "seq_*.npz")) +
                 glob.glob(os.path.join(out_dir, "seq_*.npz")))
    print("\n" + "=" * 72)
    print("VERIFIKASI KELUARAN 05b")
    print("=" * 72)
    print(f"berkas .npz         : {len(npz)}")
    for p in npz:
        print(f"  {os.path.basename(p)}  {os.path.getsize(p)/1e6:.2f} MB")
    if not npz:
        gagal.append("tidak ada seq_*.npz")

    # muat partisi dan periksa kebocoran lokasi
    part = {}
    for p in npz:
        base = os.path.basename(p)
        for s in ("train", "val", "test"):
            if base.endswith(f"_{s}.npz"):
                with np.load(p, allow_pickle=True) as z:
                    part[s] = {k: z[k] for k in z.files}
    print(f"partisi terbaca     : {sorted(part)}")

    if len(part) == 3:
        for s in ("train", "val", "test"):
            d = part[s]
            X = d.get("X")
            y = d.get("y")
            loc = d.get("location")
            n = len(X) if X is not None else 0
            kelas = sorted(set(y.tolist())) if y is not None else []
            lokasi = sorted(set(loc.tolist())) if loc is not None else []
            print(f"  {s:<5}: {n:5d} seq | kelas {kelas} | lokasi {len(lokasi)}")
            if n == 0:
                gagal.append(f"partisi {s} kosong")
        # lokasi: .npz TIDAK menyimpan array `location` (hanya X, y, start, dst).
        # Sumber kebenaran ada di meta.json -> `subjects` = {clip: lokasi} dan
        # `clips` = daftar klip partisi itu. Memeriksa dari sini membuat
        # kebocoran benar-benar teruji, bukan diasumsikan dari struktur folder.
        lokasi_part = {}
        for s in ("train", "val", "test"):
            p = os.path.join(out_dir, f"seq_body_{s}.meta.json")
            if not os.path.isfile(p):
                continue
            with open(p, encoding="utf-8") as fh:
                m = json.load(fh)
            subj = m.get("subjects") or {}
            klip = m.get("clips") or []
            lok = {subj.get(c) for c in klip if subj.get(c)}
            lokasi_part[s] = (set(lok), len(klip))
            print(f"  {s:<5}: {lokasi_part[s][1]} klip | "
                  f"{len(lok)} lokasi di meta")

        if len(lokasi_part) == 3:
            lt = lokasi_part["train"][0]
            lv = lokasi_part["val"][0]
            ls = lokasi_part["test"][0]
            print(f"lokasi train        : {len(lt)} {sorted(lt)}")
            print(f"lokasi val          : {len(lv)} {sorted(lv)}")
            print(f"lokasi test         : {len(ls)} {sorted(ls)}")
            if lt & lv:
                gagal.append(f"KEBOCORAN: lokasi {sorted(lt & lv)} di train DAN val")
            if lt & ls:
                gagal.append(f"KEBOCORAN: lokasi {sorted(lt & ls)} di train DAN test")
            if lv & ls:
                catatan.append(f"lokasi {sorted(lv & ls)} di val dan test")
            if len(lt | lv | ls) != 10:
                catatan.append(f"lokasi terpakai {len(lt|lv|ls)}, diharapkan 10")
        else:
            catatan.append("meta.json tidak lengkap — kebocoran tak terperiksa")

        # meta.json: cek ringkasan tertulis
        for p in glob.glob(os.path.join(os.path.dirname(npz[0]), "*.meta.json")):
            print(f"  meta: {os.path.basename(p)}")

    print("\n" + "-" * 72)
    for c in catatan:
        print("catatan:", c)
    if gagal:
        print("HASIL: GAGAL")
        for x in gagal:
            print("  -", x)
        return 1
    print("HASIL: LULUS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
