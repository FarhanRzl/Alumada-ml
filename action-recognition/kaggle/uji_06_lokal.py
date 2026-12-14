#!/usr/bin/env python3
"""Jalankan notebook 06 APA ADANYA di lokal pada .npz hasil 05b.

Yang diganti hanya `OUT_DIR`/`SEQ_DIR`. Kode sel tidak ditulis ulang.

Kenapa perlu diuji lokal sebelum Kaggle:
  Notebook 06 memilih MODE training dari isi folder. Dengan partisi tersimpan
  (seq_body_*.npz) ia seharusnya melatih mode `body` saja, memakai split yang
  sudah dihitung 05b, dan TIDAK mengulang split. Dua hal itu tidak terlihat dari
  "selesai tanpa traceback":
    (1) kalau split diulang, val/test jadi 1 klip/kelas dan skornya Kosong
        artinya (perilaku lama yang sudah didokumentasikan di 05b);
    (2) kalau mode yang dilatih bukan yang tersedia, akurasinya milik jalur lain.
  Runner ini menegaskan keduanya dari keluaran nyata.

Pakai:
    python kaggle/uji_06_lokal.py <dir_npz> [dir_out]
"""
from __future__ import annotations

import json
import os
import sys

PROJ = "/home/farharzl/Alumada/Machine Learning Project"
AR = os.path.join(PROJ, "action-recognition")
NB = os.path.join(AR, "kaggle", "06_train_lstm.ipynb")
SRC = "/kaggle/working/src"


def siapkan_kerja() -> None:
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
    seq_dir = os.path.abspath(sys.argv[1])
    if not any(f.startswith("seq_") and f.endswith(".npz")
               for f in os.listdir(seq_dir)):
        raise SystemExit(f"tidak ada seq_*.npz di {seq_dir}")
    siapkan_kerja()

    with open(NB, encoding="utf-8") as fh:
        nb = json.load(fh)

    g = {"__name__": "__main__"}
    # Notebook memanggil `display(...)` di beberapa sel (hasil IPython). Di luar
    # IPython itu NameError dan menghentikan rantai setelah training selesai —
    # padahal modelnya sudah tersimpan. Shim ini hanya mencetak, seperti IPython
    # menampilkan repr.
    def _display(*a, **k):
        for x in a:
            print(x.to_string() if hasattr(x, "to_string") else x)
        if not a and "display" in str(k):
            pass
    if "display" not in g:
        g["display"] = _display
    kode = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for i, src in enumerate(kode):
        s = src
        # Sel 4: OUT_DIR tempat .npz dibaca/ditulis
        if 'OUT_DIR = "/kaggle/working/out"' in s:
            s = s.replace('OUT_DIR = "/kaggle/working/out"',
                          f'OUT_DIR = "{seq_dir}"', 1)
        try:
            exec(compile(s, f"<sel{i}>", "exec"), g)
        except SystemExit:
            raise
        except Exception as exc:
            print(f"\n!! sel {i} GAGAL: {type(exc).__name__}: {exc}")
            raise

    # ---------------- verifikasi ----------------
    gagal, catatan = [], []
    print("\n" + "=" * 72)
    print("VERIFIKASI KELUARAN 06")
    print("=" * 72)

    # (1) mode yang benar-benar dilatih
    train_per_mode = g.get("train_per_mode") or {}
    batches_split = g.get("batches_split") or {}
    print(f"mode partisi tersimpan : {sorted(batches_split)}")
    if "body" not in batches_split:
        gagal.append("mode body tidak terbaca dari .npz yang diberikan")
    if len(batches_split) != 1:
        catatan.append(f"lebih dari satu mode tersimpan: {sorted(batches_split)}")

    # (2) split TIDAK diulang
    results = g.get("results") or {}
    for mode, r in results.items():
        if r.get("status") != "OK":
            gagal.append(f"{mode}: status {r.get('status')} — {r.get('reason')}")
            continue
        rep = r.get("split_report") or r.get("rep") or {}
        cara = (rep.get("counts_mode") or "")
        print(f"{mode:6} split          : {cara}")
        if "DIHITUNG ULANG" in cara:
            gagal.append(f"{mode}: split DIULANG — val/test tidak sah")
        # evaluasi
        for part in ("eval_test", "eval_val", "eval_train"):
            ev = r.get(part)
            if not ev:
                continue
            print(f"{mode:6} {part:14} n={ev.get('n'):<6} "
                  f"acc_window={ev.get('acc_window')} "
                  f"acc_clip={ev.get('acc_clip')}")

    # (3) akurasi harus di atas peluang tebak 0.25
    for mode, r in results.items():
        ev = r.get("eval_test") or {}
        acc = ev.get("acc_window")
        if acc is None:
            catatan.append(f"{mode}: acc_window test tidak tersedia")
        else:
            print(f"{mode:6} acc test        : {acc:.3f} "
                  f"(peluang tebak 4 kelas = 0.25)")
            if acc < 0.25:
                gagal.append(f"{mode}: acc test {acc:.3f} di bawah peluang tebak")

    # (4) artefak model tertulis
    out_files = []
    for d in (seq_dir, "/kaggle/working/out"):
        if os.path.isdir(d):
            out_files += [os.path.join(d, f) for f in os.listdir(d)
                          if f.endswith((".pt", ".json", ".png"))]
    for f in sorted(set(out_files)):
        print(f"artefak: {os.path.basename(f)}  {os.path.getsize(f)/1e3:.1f} KB")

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
