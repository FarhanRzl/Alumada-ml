"""arn — Human Action Recognition untuk video apa pun.

Paket ini memperluas demo action recognition (EfficientNet-B0 + BiLSTM /
JHMDB 21 kelas) menjadi pipeline yang menerima format video apa pun, label
apa pun, dan durasi berapa pun.

Modul:
    io         : pembacaan video lintas-container lewat PyAV (FFmpeg)
    windows    : pemecahan video panjang menjadi window aksi bergerak
    backends   : model (VideoMAE, X-CLIP zero-shot, Qwen2.5-VL, checkpoint .pth)
    aggregate  : gabung prob per window -> verdict + timeline segmen
    render     : video anotasi + timeline ASCII + contact sheet
    engine     : orkestrasi
    registry   : daftar model + preset label
    cli        : antarmuka command line
"""

from __future__ import annotations

__version__ = "0.1.0"

from .aggregate import Segment, VideoVerdict, WindowPrediction, aggregate
from .engine import Engine, PredictConfig
from .registry import LABEL_PRESETS, REGISTRY, ModelSpec, get_spec

__all__ = [
    "__version__", "Engine", "PredictConfig", "VideoVerdict", "Segment",
    "WindowPrediction", "aggregate", "REGISTRY", "ModelSpec", "get_spec",
    "LABEL_PRESETS",
]
