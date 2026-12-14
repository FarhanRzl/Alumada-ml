"""Perencanaan window temporal (clip) + sampling per window.

Masalah yang dipecahkan: model aksi (VideoMAE/X-CLIP) hanya memakan klip
pendek (~1 detik, 8-16 frame). Video pengguna bisa 10 detik sampai 2 jam.
Solusi: pecah video jadi window bergerak (overlap), klasifikasi tiap window,
lalu agregasi jadi satu verdict + timeline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import io as vio


@dataclass
class WindowPlan:
    index: int
    start: float
    end: float
    times: np.ndarray          # timestamp frame yang benar-benar diambil
    frames: np.ndarray         # (T,H,W,3) uint8 RGB
    coverage: float = 1.0      # 1.0 = semua frame window terbaca dari file

    @property
    def duration(self) -> float:
        return max(self.end - self.start, 0.0)


def plan_windows(
    duration: float,
    clip_duration: float = 1.0,
    stride: float | None = None,
    max_windows: int = 32,
    coverage: float = 1.0,
) -> list[tuple[float, float]]:
    """Buat rentang [start, end] window.

    clip_duration : panjang satu window (detik) — 1.0 s cocok untuk VideoMAE@16fps
    stride        : jarak antar window; default = clip_duration * 0.5 (overlap 50%)
    max_windows   : plafon jumlah window (video panjang -> window dilebarkan)
    coverage      : <1.0 -> hanya bagian awal video yang dianalisis
    """
    if duration <= 0:
        return [(0.0, max(clip_duration, 0.001))]
    stride = stride or clip_duration * 0.5
    span = duration * max(min(coverage, 1.0), 0.01)

    if span <= clip_duration:
        return [(0.0, duration)]

    starts = []
    t = 0.0
    limit = max(span - clip_duration, 0.0)
    while t < limit - 1e-9:
        starts.append(t)
        t += stride
    starts.append(limit)  # window terakhir menempel di ujung

    if len(starts) > max_windows:
        idx = np.linspace(0, len(starts) - 1, max_windows).round().astype(int)
        starts = [starts[i] for i in sorted(set(idx.tolist()))]

    return [(s, min(s + clip_duration, duration)) for s in starts]


def build_windows(
    src: str,
    num_frames: int,
    clip_duration: float = 1.0,
    stride: float | None = None,
    max_windows: int = 32,
    coverage: float = 1.0,
    meta: vio.VideoMeta | None = None,
) -> tuple[list[WindowPlan], vio.VideoMeta]:
    """Ambil frame untuk semua window dalam SATU pass dekode.

    Satu pass penting: video 4K 20 detik bisa 1-2 GB kalau dibaca mentah.
    Kita hanya menyimpan `num_frames` per window (plus sedikit kandidat),
    lalu dibuang begitu window ditutup.
    """
    meta = meta or vio.probe(src)
    # `start_offset` = titik awal potongan absolut di dalam file (dipakai engine
    # saat user minta --start/--end). Semua range di sini tetap relatif 0.
    offset = float(getattr(meta, "start_offset", 0.0) or 0.0)
    ranges = plan_windows(
        meta.duration or 0.0,
        clip_duration=clip_duration,
        stride=stride,
        max_windows=max_windows,
        coverage=coverage,
    )

    if len(ranges) == 1:
        batch = vio.sample_frames(src, num_frames, start=ranges[0][0] + offset,
                                  end=ranges[0][1] + offset)
        plan = [WindowPlan(0, ranges[0][0], ranges[0][1], batch.times, batch.frames,
                           coverage=batch.coverage)]
        return plan, meta

    # Kandidat per window: 4x num_frames, lalu disubsample merata.
    keep_per_window = max(num_frames * 4, num_frames)
    buckets: list[list[tuple[np.ndarray, float]]] = [[] for _ in ranges]

    lo = ranges[0][0] + offset
    hi = ranges[-1][1] + offset
    stride_decode = 1
    est_frames = max(meta.fps, 1.0) * (hi - lo)
    if est_frames > 20000:  # video panjang: dekode tiap frame ke-N
        stride_decode = int(math.ceil(est_frames / 20000))

    for arr, t in vio.iter_frames(src, stride=stride_decode, start=lo, end=hi):
        t_rel = t - offset
        # window pertama yang memuat t_rel (cari linear dari awal; murah karena
        # jumlah window kecil dan frame datang berurutan)
        for i, (ws, we) in enumerate(ranges):
            if t_rel < ws:
                break
            if t_rel <= we:
                b = buckets[i]
                if len(b) < keep_per_window:
                    b.append((arr, t_rel))
                break

    plans: list[WindowPlan] = []
    for i, (ws, we) in enumerate(ranges):
        b = buckets[i]
        if len(b) < 2:
            # window kosong (akibat stride_decode besar) -> ambil langsung
            try:
                fb = vio.sample_frames(src, num_frames, start=ws + offset, end=we + offset)
                plans.append(WindowPlan(i, ws, we, np.clip(fb.times - offset, ws, we),
                                        fb.frames, coverage=fb.coverage))
            except Exception:
                continue
            continue
        idx = np.linspace(0, len(b) - 1, min(num_frames, len(b))).round().astype(int)
        sel = [b[j] for j in idx]
        frames = [s[0] for s in sel]
        times = [s[1] for s in sel]
        found = len(frames)
        while len(frames) < num_frames:  # klip lebih pendek dari num_frames
            frames.append(frames[-1].copy())
            times.append(times[-1])
        plans.append(WindowPlan(i, ws, we, np.asarray(times), np.stack(frames),
                                coverage=min(found / max(num_frames, 1), 1.0)))

    if not plans:
        fb = vio.sample_frames(src, num_frames)
        plans = [WindowPlan(0, 0.0, meta.duration, fb.times, fb.frames)]
    return plans, meta


__all__ = ["WindowPlan", "plan_windows", "build_windows"]
