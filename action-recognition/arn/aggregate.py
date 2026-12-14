"""Agregasi prediksi per-window menjadi verdict video + timeline segmen."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class WindowPrediction:
    index: int
    start: float
    end: float
    top: list[tuple[str, float]]      # (label, prob) urut menurun
    entropy_norm: float = 0.0
    frames_sampled: int = 0

    @property
    def label(self) -> str:
        return self.top[0][0] if self.top else "?"

    @property
    def prob(self) -> float:
        return float(self.top[0][1]) if self.top else 0.0

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "start_s": round(self.start, 3),
            "end_s": round(self.end, 3),
            "label": self.label,
            "prob": round(self.prob, 4),
            "top": [{"label": l, "prob": round(float(p), 4)} for l, p in self.top],
            "entropy_norm": round(self.entropy_norm, 3),
            "frames": self.frames_sampled,
        }


@dataclass
class Segment:
    start: float
    end: float
    label: str
    prob: float
    n_windows: int

    @property
    def duration(self) -> float:
        return max(self.end - self.start, 0.0)

    def as_dict(self) -> dict:
        return {
            "start_s": round(self.start, 3),
            "end_s": round(self.end, 3),
            "duration_s": round(self.duration, 3),
            "label": self.label,
            "prob": round(float(self.prob), 4),
            "windows": self.n_windows,
        }


@dataclass
class VideoVerdict:
    source: str
    duration: float
    windows: list[WindowPrediction]
    segments: list[Segment]
    global_top: list[tuple[str, float]]       # mean prob lintas window
    peak_top: list[tuple[str, float]]         # max prob per kelas
    confidence: str = "LOW"
    caution: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return self.global_top[0][0] if self.global_top else "?"

    @property
    def prob(self) -> float:
        return float(self.global_top[0][1]) if self.global_top else 0.0

    def dominant_label(self) -> tuple[str, float, float]:
        """Label dengan total durasi terpanjang di timeline."""
        if not self.segments:
            return (self.label, self.prob, self.duration)
        tot: dict[str, float] = {}
        for s in self.segments:
            tot[s.label] = tot.get(s.label, 0.0) + s.duration
        lab = max(tot, key=lambda k: tot[k])
        return (lab, tot[lab], self.duration)


def entropy_norm(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    p = p / max(p.sum(), 1e-12)
    h = -(p * np.log(p + 1e-12)).sum()
    c = len(p)
    return float(h / np.log(c)) if c > 1 else 0.0


def aggregate(
    source: str,
    duration: float,
    probs: np.ndarray,
    window_ranges: list[tuple[float, float]],
    labels: list[str],
    top_k: int = 5,
    merge_gap: float = 0.35,
    min_segment: float = 0.4,
    frames_per_window: int | None = None,
    peak_weight: float = 0.5,
) -> VideoVerdict:
    """Gabungkan prob per window.

    Argumen:
      probs          : (N, C) probabilitas per window
      window_ranges  : [(start, end)] sejajar dengan baris `probs`
      merge_gap      : celah detik maksimum untuk menggabungkan window sejenis
      min_segment    : buang segmen lebih pendek dari ini (detik)
      peak_weight    : bobot skor gabungan mean vs peak (0 = mean murni, 1 = peak)
    """
    probs = np.atleast_2d(np.asarray(probs, dtype=np.float32))
    n = probs.shape[0]

    wpreds: list[WindowPrediction] = []
    for i in range(n):
        order = np.argsort(probs[i])[::-1][:top_k]
        top = [(labels[j] if j < len(labels) else f"class_{j}", float(probs[i][j]))
               for j in order]
        s, e = window_ranges[i] if i < len(window_ranges) else (0.0, duration)
        wpreds.append(WindowPrediction(
            index=i, start=float(s), end=float(e), top=top,
            entropy_norm=entropy_norm(probs[i]),
            frames_sampled=int(frames_per_window or 0),
        ))

    mean_p = probs.mean(axis=0)
    peak_p = probs.max(axis=0)

    def _ranked(vec: np.ndarray, k: int) -> list[tuple[str, float]]:
        order = np.argsort(vec)[::-1][:k]
        return [(labels[j] if j < len(labels) else f"class_{j}", float(vec[j])) for j in order]

    combined = peak_weight * peak_p + (1.0 - peak_weight) * mean_p
    global_top = _ranked(combined, top_k)
    peak_top = _ranked(peak_p, top_k)

    segments = merge_segments(wpreds, merge_gap=merge_gap, min_segment=min_segment,
                              duration=duration)

    conf, caution = confidence_label(global_top, wpreds, segments, duration)
    return VideoVerdict(
        source=source, duration=float(duration), windows=wpreds, segments=segments,
        global_top=global_top, peak_top=peak_top, confidence=conf, caution=caution,
        extra={"aggregation": {"peak_weight": peak_weight, "mean_top1": float(mean_p.max()),
                               "peak_top1": float(peak_p.max())}},
    )


def merge_segments(preds: list[WindowPrediction], merge_gap: float = 0.35,
                   min_segment: float = 0.4, duration: float = 0.0) -> list[Segment]:
    if not preds:
        return []
    segs: list[Segment] = []
    cur = Segment(preds[0].start, preds[0].end, preds[0].label, preds[0].prob, 1)
    for p in preds[1:]:
        same = p.label == cur.label and (p.start - cur.end) <= max(merge_gap, 1e-6)
        if same:
            cur.end = max(cur.end, p.end)
            cur.prob = max(cur.prob, p.prob)
            cur.n_windows += 1
        else:
            segs.append(cur)
            cur = Segment(p.start, p.end, p.label, p.prob, 1)
    segs.append(cur)

    # Buang segmen terlalu pendek, lalu rekatkan kalau bersebelahan & sejenis.
    keep = [s for s in segs if s.duration >= min_segment] or segs
    merged: list[Segment] = []
    for s in keep:
        if merged and merged[-1].label == s.label and (s.start - merged[-1].end) <= max(merge_gap, 1e-6):
            merged[-1].end = max(merged[-1].end, s.end)
            merged[-1].prob = max(merged[-1].prob, s.prob)
            merged[-1].n_windows += s.n_windows
        else:
            merged.append(s)
    if duration > 0 and merged:
        merged[0].start = max(0.0, min(merged[0].start, duration))
        merged[-1].end = min(max(merged[-1].end, merged[-1].start), duration)
    return merged


def confidence_label(global_top, wpreds, segments, duration) -> tuple[str, str]:
    """Terjemahkan angka jadi tingkat keyakinan yang bisa dipertanggungjawabkan.

    Ambang ini eksplisit supaya tidak ada klaim berlebihan:
      HIGH   : top-1 >= 0.70, margin top1-top2 >= 0.25, konsisten di >=60% window
      MEDIUM : top-1 >= 0.40 dan label dominan konsisten di >=40% window
      LOW    : sisanya — laporkan sebagai dugaan, bukan kepastian
    """
    if not global_top:
        return "LOW", "tidak ada prediksi"
    p1 = global_top[0][1]
    p2 = global_top[1][1] if len(global_top) > 1 else 0.0
    margin = p1 - p2
    label = global_top[0][0]

    agree = sum(1 for w in wpreds if w.label == label)
    share = agree / max(len(wpreds), 1)

    if p1 >= 0.70 and margin >= 0.25 and share >= 0.6:
        return "HIGH", ""
    if p1 >= 0.40 and share >= 0.4:
        caution = ""
        if len({s.label for s in segments}) > 2:
            caution = "beberapa aksi berbeda terdeteksi; lihat timeline"
        return "MEDIUM", caution
    if p1 < 0.30:
        return "LOW", "model ragu: aksi mungkin di luar kelas yang dikenal"
    return "LOW", "prediksi tersebar antar window; verifikasi manual disarankan"


__all__ = [
    "WindowPrediction", "Segment", "VideoVerdict", "aggregate", "merge_segments",
    "entropy_norm", "confidence_label",
]
