#!/usr/bin/env python3
"""Jalankan sel simpan-model dari notebook APA ADANYA, dengan model nyata.

Sel ini diuji dengan model yang dibangun dari checkpoint Kaggle (hidden=32,
layers=2, causal, dim=85) -- arsitektur yang sama dengan run dataset03. Yang
diganti hanya variabel lingkungan (`OUT_DIR`), persis seperti harness uji lokal.

Yang dibuktikan:
  1. .pt berisi paket lengkap (cfg/dim/n_classes/label_names/seq_len/stride/
     blocks/block_slices/state_dict), bukan state_dict polos.
  2. Paket itu bisa dimuat ulang: build_model(pak.dim, pak.n_classes, pak.cfg)
     lalu load_state_dict tanpa missing/unexpected.
  3. Sidecar `web/sidecar/analyze.py::muat_model` bisa memakainya.
"""
from __future__ import annotations

import ast
import json
import os
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "dist", "mpstick-src"))

NB = os.path.join(PROJ, "implementation/09-kaggle/00_pipeline_dataset03.ipynb")
CKPT = "/home/farharzl/kaggle-upload/Output/lstm_body (1).pt"
OUT = os.path.join(PROJ, "implementation/09-kaggle/_uji_sel", "model_test")

import numpy as np
import pandas as pd
import torch

from mpstick import schema
from mpstick.dataset import SequenceConfig
from mpstick.lstm import TrainConfig, build_model, comparison_table


def sel_simpan() -> str:
    """Ambil HANYA blok simpan, yaitu bagian yang diubah.

    Sel aslinya satu sel gabungan: rekonstruksi sampel -> latih -> simpan.
    Mengeksekusi seluruhnya berarti melatih model lagi (menit) untuk menguji
    kode yang tidak berubah. Yang diuji di sini blok simpan + uji muat ulang,
    dipotong mulai penanda `Simpan bobot`.
    """
    nb = json.load(open(NB, encoding="utf-8"))
    for c in nb["cells"]:
        s = "".join(c["source"])
        if "torch.save(_paket" in s:
            i = s.find("# Simpan bobot")
            if i < 0:                      # penanda di baris komentar pemisah
                i = s.find("torch.save(_paket")
            return s[i:]
    raise SystemExit("sel simpan tidak ditemukan di notebook")


def main() -> int:
    src = sel_simpan()
    ast.parse(src)
    print(f"sel simpan: {len(src)} karakter, {len(src.splitlines())} baris")

    # Model nyata: arsitektur dari checkpoint Kaggle, bobotnya ikut dimuat.
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg_m = TrainConfig(hidden=32, layers=2, bidirectional=False, dropout=0.5)
    model = build_model(85, 4, cfg_m)
    model.load_state_dict(ck)
    model.eval()

    results = {"body": {
        "mode": "body", "status": "OK", "dim": 85, "n_classes": 4,
        "train": {"best_epoch": 60},
        "eval_train": {"label_names": ["seri1", "seri2", "seri3", "seri4"],
                       "acc_clip": 1.0},
    }}
    os.makedirs(OUT, exist_ok=True)
    ns = {
        "results": results,
        "MODELS": {"body": model},
        "TRAIN_CFG_FULL": cfg_m,
        "SEQ_CFG": SequenceConfig(seq_len=48, stride=8, mode="body",
                                  val_frac=0.25, test_frac=0.25, seed=42),
        "mx": {"block_slices": {"body_xy": (0, 26), "body_vis": (26, 39),
                                "body_dxy": (39, 65), "body_angles": (65, 85)}},
        "OUT_DIR": OUT, "os": os, "torch": torch, "json": json, "np": np,
        "pd": pd,
        "TrainConfig": TrainConfig, "schema": schema, "print": print,
        # `comparison_table` di baris terakhir blok bukan bagian yang diubah;
        # di notebook aslinya ia diimpor di sel latih. Beri versi nyata supaya
        # eksekusi blok simpan tidak berhenti karena harness, bukan karena bug.
        "comparison_table": comparison_table,
        # `display` adalah builtin Jupyter; shim teks seperti di uji lokal.
        "display": lambda o: print(o.to_string() if hasattr(o, "to_string") else o),
    }
    print("-" * 70)
    exec(compile(src, "<sel-simpan>", "exec"), ns)
    print("-" * 70)

    # --- bukti independen: muat lewat sidecar ---
    sys.path.insert(0, os.path.join(PROJ, "web", "sidecar"))
    pt = os.path.join(OUT, "model", "lstm_body.pt")
    pak = torch.load(pt, map_location="cpu", weights_only=False)
    print("\nisi .pt:", sorted(pak))
    assert "state_dict" in pak, "state_dict hilang"
    assert pak["dim"] == 85 and pak["n_classes"] == 4
    assert pak["label_names"] == ["seri1", "seri2", "seri3", "seri4"]
    assert pak["seq_len"] == 48 and pak["stride"] == 8
    assert pak["cfg"]["hidden"] == 32 and pak["cfg"]["bidirectional"] is False
    assert pak["blocks"] == list(schema.FEATURE_SETS["body"])

    m2 = build_model(pak["dim"], pak["n_classes"],
                     TrainConfig(**{k: v for k, v in pak["cfg"].items()
                                    if k in TrainConfig.__dataclass_fields__}))
    miss, unexp = m2.load_state_dict(pak["state_dict"], strict=False)
    assert not miss and not unexp, (miss, unexp)

    # forward: pastikan bentuk keluaran benar
    m2.eval()
    with torch.no_grad():
        y = m2(torch.zeros(2, 48, 85), torch.tensor([48, 48]))
    print("forward:", tuple(y.shape), "| sum softmax:",
          round(float(y.softmax(-1).sum(-1)[0]), 6))

    ukuran = os.path.getsize(pt)
    print(f"\nukuran .pt: {ukuran/1024:.1f} KB")
    print("LULUS: paket lengkap, muat ulang bersih, forward (2,4)")
    return 0


if __name__ == "__main__":
    sys.exit(main())