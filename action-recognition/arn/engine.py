"""Orkestrasi: sumber video -> window -> inferensi -> verdict."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from . import io as vio
from . import windows as win
from .aggregate import VideoVerdict, aggregate
from .backends import build_classifier, pick_device
from .registry import LABEL_PRESETS, ModelSpec, get_spec


@dataclass
class PredictConfig:
    model: str = "videomae-kinetics-400"
    device: str = "auto"
    labels: list[str] | None = None
    label_preset: str | None = None
    clip: float | None = None
    stride: float | None = None
    max_windows: int = 32
    coverage: float = 1.0
    top_k: int = 5
    batch_size: int = 4
    checkpoint: str | None = None
    prompt: str | None = None
    image_size: int | None = None
    peak_weight: float = 0.5
    merge_gap: float = 0.35
    min_segment: float = 0.4
    zero_shot: bool = False
    start: float = 0.0
    end: float | None = None

    def resolved_labels(self) -> list[str] | None:
        if self.labels:
            return [l.strip() for l in self.labels if l.strip()]
        if self.label_preset:
            key = self.label_preset.lower()
            if key not in LABEL_PRESETS:
                raise KeyError(
                    f"preset '{key}' tidak ada. Pilihan: {', '.join(sorted(LABEL_PRESETS))}"
                )
            return list(LABEL_PRESETS[key])
        return None

    def resolve_spec(self) -> ModelSpec:
        spec = get_spec(self.model)
        labels = self.resolved_labels()
        # Backend milik user sendiri: label boleh ditentukan sendiri.
        user_backends = {"checkpoint", "torchscript", "linear-head", "qwen-vl"}
        if labels and spec.task == "modal" and spec.backend == "hf-video":
            if self.zero_shot:
                spec = get_spec("xclip-zeroshot")
            else:
                raise ValueError(
                    f"model '{spec.key}' punya label tetap ({spec.label_source}). "
                    f"Untuk label sendiri pakai `--zero-shot` (X-CLIP), "
                    f"`--model qwen25vl-3b --prompt ...`, atau model sendiri "
                    f"(--model custom-checkpoint/custom-head)."
                )
        if self.zero_shot and spec.task != "zeroshot" and spec.backend not in user_backends:
            spec = get_spec("xclip-zeroshot")
        if spec.backend == "checkpoint" and not self.checkpoint:
            raise ValueError("model 'custom-checkpoint' butuh --checkpoint path.pth")
        if spec.backend == "linear-head" and not self.checkpoint:
            raise ValueError("model 'custom-head' butuh --checkpoint head.npz "
                             "(hasil `arn-train --mode head`)")
        return spec


class Engine:
    """Bungkus model + parameter window supaya pemanggilan berulang murah."""

    def __init__(self, cfg: PredictConfig):
        self.cfg = cfg
        self.spec = cfg.resolve_spec()
        self.device = pick_device(cfg.device)
        self.labels = cfg.resolved_labels() or []
        self.classifier = None
        self.load_seconds: float = 0.0
        self.info: dict = {}
        # default window dari spec model; bisa ditimpa user
        self.clip = float(cfg.clip if cfg.clip else self.spec.clip)
        self.stride = cfg.stride

    # ------------------------------------------------------------------ #
    def load(self, quiet: bool = False) -> dict:
        t0 = time.time()
        self.classifier = build_classifier(
            self.spec, device=self.device, labels=self.labels or None,
            batch_size=self.cfg.batch_size, checkpoint=self.cfg.checkpoint,
            image_size=self.cfg.image_size, prompt=self.cfg.prompt,
        )
        self.labels = list(self.classifier.labels)
        self.frames_per_clip = int(self.classifier.frames)
        self.load_seconds = time.time() - t0
        self.info = dict(self.classifier.info)
        self.info.setdefault("model_key", self.spec.key)
        self.info["labels"] = len(self.labels)
        self.info["window_clip_s"] = self.clip
        self.info["window_stride_s"] = self.stride or self.clip * 0.5
        self.info["device"] = self.device
        self.info["torch_num_threads"] = _thread_count()
        self.info["load_seconds"] = round(self.load_seconds, 2)
        if not quiet:
            print(f"[arn] model dimuat: {self.spec.key} | device={self.device} | "
                  f"labels={len(self.labels)} | {self.load_seconds:.1f}s")
        return self.info

    # ------------------------------------------------------------------ #
    def predict(self, source: str, progress=None) -> tuple[VideoVerdict, vio.VideoMeta]:
        if self.classifier is None:
            self.load()

        local = vio.resolve_source(source)
        meta = vio.probe(local)
        duration = meta.duration or 0.0

        # Hormati --start/--end: analisis hanya potongan yang diminta.
        seg_start = max(self.cfg.start, 0.0)
        seg_end = self.cfg.end if self.cfg.end is not None else None
        if seg_end is not None and duration:
            seg_end = min(seg_end, duration)

        effective = (seg_end - seg_start) if seg_end else (duration - seg_start)
        if effective <= 0:
            effective = self.clip

        range_meta = _slice_meta(meta, seg_start, memory=dict(
            duration=effective, n_frames_est=int(effective * (meta.fps or 0))))
        plans, _ = win.build_windows(
            local, self.frames_per_clip,
            clip_duration=self.clip,
            stride=self.stride,
            max_windows=self.cfg.max_windows,
            coverage=self.cfg.coverage,
            meta=range_meta,
        )

        if progress:
            progress(0, len(plans), self.clip)

        # Buang window yang frame-nya gagal terbaca (file terpotong/rusak).
        # Tanpa ini, frame duplikat hasil padding bisa mengubah prediksi
        # tanpa peringatan apa pun.
        usable = [p for p in plans if p.coverage >= 0.25]
        dropped = len(plans) - len(usable)
        if not usable:
            usable = plans

        probs_rows: list[np.ndarray] = []
        t0 = time.time()
        for i, p in enumerate(usable):
            pf = self.classifier.predict_many([p.frames])
            probs_rows.append(pf[0])
            if progress:
                progress(i + 1, len(usable), self.clip)
        infer_seconds = time.time() - t0

        probs = np.stack(probs_rows) if probs_rows else np.zeros((0, len(self.labels)))
        ranges = [(p.start + seg_start, p.end + seg_start) for p in usable]

        verdict = aggregate(
            source=str(source), duration=duration if not seg_end else max(duration, seg_end),
            probs=probs, window_ranges=ranges, labels=self.labels,
            top_k=self.cfg.top_k, merge_gap=self.cfg.merge_gap,
            min_segment=self.cfg.min_segment, frames_per_window=self.frames_per_clip,
            peak_weight=self.cfg.peak_weight,
        )
        verdict.extra["inference"] = {
            "windows": len(usable),
            "windows_dropped": dropped,
            "seconds": round(infer_seconds, 2),
            "seconds_per_window": round(infer_seconds / max(len(usable), 1), 3),
            "analyzed_range_s": [round(seg_start, 3),
                                 round(seg_end if seg_end else duration, 3)],
            "frame_coverage_median": round(
                float(np.median([p.coverage for p in usable])), 3) if usable else 0.0,
        }
        # Integritas file: metadata vs frame yang benar-benar bisa didekode.
        warnings = []
        if dropped:
            warnings.append(
                f"{dropped} window dilewati karena frame gagal dibaca "
                f"(file terpotong atau codec rusak)")
        if usable and np.median([p.coverage for p in usable]) < 0.95:
            warnings.append(
                "sebagian frame window tidak terbaca; prediksi memakai frame "
                "yang tersedia saja")
        last_ts = max((float(p.times.max()) for p in usable if len(p.times)), default=0.0)
        if meta.duration and last_ts < meta.duration * 0.9 and len(usable) > 1:
            warnings.append(
                f"file hanya terbaca sampai {last_ts:.1f}s dari {meta.duration:.1f}s "
                f"yang tercatat di metadata — unduhan/encode mungkin tidak selesai")
            verdict.extra["truncated_file"] = {
                "decoded_until_s": round(last_ts, 2),
                "metadata_duration_s": round(meta.duration, 2),
            }
        if warnings:
            verdict.caution = (verdict.caution + "; " if verdict.caution else "") + \
                              "; ".join(warnings)
        if self.classifier.info.get("free_text"):
            verdict.extra["free_text"] = self.classifier.info["free_text"]
        verdict.extra["window_plan"] = {
            "clip_s": self.clip,
            "stride_s": self.stride or self.clip * 0.5,
            "max_windows": self.cfg.max_windows,
            "coverage": self.cfg.coverage,
        }
        return verdict, meta


def _thread_count() -> int:
    try:
        import torch

        return int(torch.get_num_threads())
    except Exception:
        return 0


class _SliceMeta:
    """VideoMeta semu untuk potongan waktu (dipakai perencana window)."""

    def __init__(self, base: vio.VideoMeta, **over):
        self.__dict__.update(base.__dict__)
        self.__dict__.update(over)


def _slice_meta(base: vio.VideoMeta, start: float, memory: dict | None = None):
    m = _SliceMeta(base)
    m.start_offset = start
    if memory:
        if memory.get("duration"):
            m.duration = float(memory["duration"])
        if memory.get("n_frames_est"):
            m.n_frames_est = int(memory["n_frames_est"])
    return m


__all__ = ["PredictConfig", "Engine"]
