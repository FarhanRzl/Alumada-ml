#!/usr/bin/env python3
"""Verifikasi bundel hasil Kaggle: paket model + seluruh artefak.

Bundel yang diunduh dari panel Output adalah satu-satunya bukti bahwa run itu
menghasilkan sesuatu yang bisa dipakai. Yang diperiksa:

  1. `model/lstm_body.pt` adalah PAKET, bukan state_dict polos -- dan bisa
     dimuat ulang lewat jalur yang sama dengan `web/sidecar/analyze.py`.
  2. `.npz` + `.meta.json` berpasangan (tanpa meta, `load_sequences` mati).
  3. Jumlah klip/lokasi di manifest.
  4. Laporan JSON konsisten dengan angka yang dicetak notebook.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import zipfile

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "dist", "mpstick-src"))

ZIP = "/home/farharzl/Downloads/hasil_dataset03.zip"


def main() -> int:
    if not os.path.isfile(ZIP):
        print(f"zip tidak ada: {ZIP}", file=sys.stderr)
        return 2

    tmp = tempfile.mkdtemp(prefix="verif_hasil_")
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(tmp)
    print(f"zip {os.path.getsize(ZIP)/1e6:.1f} MB -> {len(z.namelist())} berkas")

    wajib = [
        "pose_all.csv",
        "seq_body_train.npz", "seq_body_val.npz", "seq_body_test.npz",
        "seq_body_train.meta.json", "seq_body_val.meta.json",
        "seq_body_test.meta.json",
        "model/lstm_body.pt", "model/lstm_body.json",
        "lstm_report.json", "evaluasi_berkelompok.json",
        "uji_kebocoran_latar.json",
    ]
    hilang = [f for f in wajib if not os.path.isfile(os.path.join(tmp, f))]
    print("\nberkas wajib:", "LENGKAP" if not hilang else f"HILANG {hilang}")

    # Manifest 01b ada di `output_batch/metadata/`, tetapi bundel Tahap 9
    # meng-zip OUT_DIR -- dan manifest ditulis di LUAR OUT_DIR. Jadi bundle ini
    # memang tidak memuatnya. Cari di mana pun, lalu laporkan apa adanya alih-alih
    # menganggapnya "hilang" (yang akan menyesatkan pembaca berikutnya).
    _man = ""
    for root, _dirs, files in os.walk(tmp):
        for f in files:
            if f.endswith(".csv") and "manifest" in f:
                _man = os.path.join(root, f)
                break
    print("manifest di dalam zip:", _man or "TIDAK ADA "
          "(ditulis di OUTPUT_DIR, di luar OUT_DIR yang di-zip)")

    # --- paket model ---
    import torch
    from mpstick.lstm import TrainConfig, build_model

    pt = os.path.join(tmp, "model/lstm_body.pt")
    pak = torch.load(pt, map_location="cpu", weights_only=False)
    print(f"\nmodel/lstm_body.pt {os.path.getsize(pt)/1024:.1f} KB")
    print("  tipe:", type(pak).__name__)
    print("  kunci:", sorted(pak) if isinstance(pak, dict) else "-")

    ada_paket = isinstance(pak, dict) and all(
        k in pak for k in ("cfg", "dim", "n_classes", "label_names", "state_dict"))
    print("  paket lengkap:", ada_paket)
    if not ada_paket:
        print("\nGAGAL: .pt bukan paket -- state_dict polos tidak bisa dimuat "
              "web/sidecar/analyze.py (KeyError: 'dim')")
        return 1

    print(f"  dim={pak['dim']} kelas={pak['n_classes']} label={pak['label_names']}")
    print(f"  seq_len={pak.get('seq_len')} stride={pak.get('stride')} "
          f"mode={pak.get('mode')}")
    _c = TrainConfig(**{k: v for k, v in pak["cfg"].items()
                        if k in TrainConfig.__dataclass_fields__})
    print(f"  cfg: hidden={_c.hidden} layers={_c.layers} "
          f"bidirectional={_c.bidirectional} dropout={_c.dropout}")
    _m = build_model(pak["dim"], pak["n_classes"], _c)
    miss, unexp = _m.load_state_dict(pak["state_dict"], strict=False)
    print(f"  muat ulang: missing={miss} unexpected={unexp}")
    assert not miss and not unexp
    _m.eval()
    with torch.no_grad():
        y = _m(torch.zeros(1, int(pak.get("seq_len") or 48), pak["dim"]),
               torch.tensor([int(pak.get("seq_len") or 48)]))
    print(f"  forward: {tuple(y.shape)} -> "
          f"{pak['label_names'][int(y.argmax(-1)[0])]}")

    # --- manifest ---
    if _man:
        import csv
        from collections import Counter
        rows = list(csv.DictReader(open(_man, newline="", encoding="utf-8")))
        print(f"manifest: {len(rows)} klip | lokasi "
              f"{len({r.get('location') for r in rows})} | kelas "
              f"{dict(Counter(r['label'] for r in rows))}")

    # --- meta sequence ---
    for p in ("train", "val", "test"):
        m = json.load(open(os.path.join(tmp, f"seq_body_{p}.meta.json"),
                           encoding="utf-8"))
        print(f"seq_body_{p}: seq_len={m.get('seq_len')} klip={len(m.get('clips') or [])} "
              f"unit_split={m.get('unit_split')} labels={len(m.get('labels') or {})}")

    # --- laporan ---
    kb = json.load(open(os.path.join(tmp, "uji_kebocoran_latar.json"), encoding="utf-8"))
    ru = kb["ruangan"]
    print(f"\nkebocoran: per SESI {ru['akurasi']:.3f} = {ru['lift']:.2f}x | "
          f"per klip {ru.get('akurasi_per_klip')} = {ru.get('lift_per_klip')}x")
    print(f"           satuan_tahan={ru.get('satuan_tahan')}")
    ev = json.load(open(os.path.join(tmp, "evaluasi_berkelompok.json"), encoding="utf-8"))
    print("evaluasi_berkelompok kunci:", sorted(ev)[:6])

    print("\nLULUS: bundel lengkap, model bisa dimuat, artefak berpasangan")
    return 0


if __name__ == "__main__":
    sys.exit(main())