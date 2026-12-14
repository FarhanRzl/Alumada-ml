"""Kontrak `t` di pose.py: waktu harus waktu NYATA, bukan frame_idx/fps.

Bug yang dikunci: `t = frame_idx / fps` mengabaikan `cfg.stride`. Dengan
stride=8, frame_idx hanya menghitung 1 dari 8 frame, jadi `t` termampatkan 8x.
Itu SENYAP — CSV tetap punya kolom `t`, nilainya tetap naik monoton, dan
`ast.parse` tidak melihat apa pun. Yang rusak:

  * segmentasi berbasis waktu (zona istirahat dihitung di jam yang salah)
  * 05b menghitung fps dari diff(t)/diff(frame) -> fps 8x terlalu besar
  * fitur kecepatan di features.velocity() salah skala

Uji ini tidak butuh video: ia memeriksa kode sumber `extract_clip_pose`
menerima timestamp dari iter_frames, dan memverifikasi aritmetikanya secara
simulasi. Uji terpisah dengan video nyata ada di test_video_t.py.
"""
from __future__ import annotations

import inspect
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mpstick.pose as pose  # noqa: E402

GAGAL = []


def cek(nama: str, syarat: bool, pesan: str = ""):
    if syarat:
        print(f"  LULUS  {nama}")
    else:
        print(f"  GAGAL  {nama}  {pesan}")
        GAGAL.append(nama)


print("=" * 74)
print("KONTRAK `t` DI extract_clip_pose")
print("=" * 74)

src = inspect.getsource(pose.extract_clip_pose)

# 1. iter_frames harus di-unpack dua nilai (frame, t)
cek("iter_frames di-unpack sebagai (frame, t)",
    re.search(r"for\s+frame\s*,\s*\w+\s+in\s+iter_frames", src) is not None,
    "harus `for frame, t_frame in iter_frames(...)`")

# 2. `t` TIDAK boleh dihitung murni dari frame_idx / fps
pola_buruk = re.compile(r"^\s*t\s*=\s*frame_idx\s*/\s*fps\s*$", re.M)
cek("t bukan `frame_idx / fps` (mengabaikan stride)",
    pola_buruk.search(src) is None,
    "t = frame_idx/fps memampatkan waktu `stride` kali")

# 3. fallback harus mengalikan stride
cek("fallback t memakai stride",
    re.search(r"frame_idx\s*\*\s*max\(int\(cfg\.stride\)\s*,\s*1\)\s*/\s*fps", src)
    is not None or re.search(r"frame_idx\s*\*\s*cfg\.stride\s*/\s*fps", src) is not None,
    "fallback harus frame_idx*stride/fps, bukan frame_idx/fps")

# 4. bukti aritmetika: stride 8 pada 59fps vs 30fps
print()
print("ARITMETIKA (simulasi, tanpa video):")
for fps, stride in ((59.084, 8), (30.0, 8), (59.084, 1)):
    n_frame_diproses = 100
    # benar: waktu nyata frame ke-i yang diproses
    t_benar = n_frame_diproses * stride / fps
    # salah: frame_idx/fps
    t_salah = n_frame_diproses / fps
    rasio = t_benar / t_salah
    print(f"  {n_frame_diproses} frame diproses @{fps:.3f}fps stride={stride}: "
          f"benar {t_benar:7.3f}s | salah {t_salah:7.3f}s | rasio {rasio:.1f}x")
    cek(f"  rasio == stride ({stride})", abs(rasio - stride) < 1e-6,
        f"rasio {rasio} != {stride}")

# 5. fps dari diff(t)/diff(frame) harus sama dengan fps video
print()
print("TURUNAN fps (dipakai 05b):")
for fps, stride in ((59.084, 8), (30.0, 8), (30.0, 1)):
    # t nyata pada frame asli ke-0, stride, 2*stride, ...
    ts = [k * stride / fps for k in range(20)]
    frames = [k * stride for k in range(20)]
    import numpy as np
    dt = np.diff(ts) / np.maximum(np.diff(frames), 1)
    fps_dari = 1.0 / np.median(dt)
    print(f"  stride={stride} @{fps:.3f}fps -> fps turunan {fps_dari:.3f}")
    cek(f"  fps turunan == {fps:.3f} (stride {stride})",
        abs(fps_dari - fps) < 0.01, f"dapat {fps_dari}")

print()
print("=" * 74)
print(f"HASIL: {len(GAGAL)} gagal")
print("=" * 74)
for g in GAGAL:
    print(f"  - {g}")
raise SystemExit(1 if GAGAL else 0)
