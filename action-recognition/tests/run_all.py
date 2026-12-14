"""Jalankan semua test paket mpstick dalam satu perintah.

    python tests/run_all.py          # semua kecuali LSTM sungguhan
    python tests/run_all.py --lstm   # termasuk training LSTM (~90 detik CPU)

Kenapa ada dua tingkat: test 1-3 butuh kurang dari 5 detik dan bisa dijalankan
setiap kali file diubah. Test LSTM benar-benar melatih model, jadi lambat dan
hanya perlu dijalankan setelah menyentuh `dataset.py`/`lstm.py`/`features.py`.
"""

from __future__ import annotations

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

SUITES = [
    ("Tahap 1-5 (pose/annotate/stick/tracking/features)", "test_mpstick.py"),
    ("Tahap 6 (dataset/lstm kontrak)", "test_stage6.py"),
    ("Tahap 5-6a (pipeline sintetis 4 klip)", "test_pipeline_synthetic.py"),
    # Stratifikasi split: bug SENYAP yang hanya muncul di banyak seed. Tanpa
    # suite ini, 40% seed bisa menaruh satu kelas seluruhnya di val/test.
    ("Split per klip (stratifikasi + held-out)", "test_split_stratified.py"),
    # `t` di pose.py: bug SENYAP yang menggeser semua waktu & fps `stride` kali.
    ("Waktu pose (t nyata, bukan frame_idx/fps)", "test_pose_time.py"),
    # Lantai span: bug SENYAP yang meledakkan fitur saat bahu berimpit.
    ("Lantai lebar bahu (fitur tidak meledak)", "test_span_floor.py"),
    # LOVO + peluang tebak: `lovo_holdout` yang cocok ke clip (bukan subject)
    # tetap jalan dan terlihat sah, hanya mengukur hafalan ruangan. Peluang 0.5
    # tetap membuat skema 4 kelas salah dibaca (0.75 = 3x peluang).
    ("LOVO (tahan lokasi) + peluang tebak per kelas", "test_lovo.py"),
]
SLOW = [("Tahap 6b (LSTM dilatih sungguhan)", "test_lstm_synthetic.py")]


def main() -> int:
    with_lstm = "--lstm" in sys.argv
    suites = SUITES + (SLOW if with_lstm else [])

    failed = []
    for label, fname in suites:
        path = os.path.join(HERE, fname)
        print(f"\n{'=' * 70}\n{label}\n  {fname}\n{'=' * 70}")
        r = subprocess.run([sys.executable, path], cwd=os.path.dirname(HERE))
        if r.returncode != 0:
            failed.append(fname)

    print(f"\n{'=' * 70}")
    print(f"{len(suites) - len(failed)}/{len(suites)} suite lulus")
    if not with_lstm:
        print("(LSTM sungguhan dilewati; jalankan dengan --lstm)")
    if failed:
        print("GAGAL:", ", ".join(failed))
        return 1
    print("SEMUA LULUS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
