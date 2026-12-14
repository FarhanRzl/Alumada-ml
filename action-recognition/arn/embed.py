"""Ekstraksi embedding video (frozen backbone) untuk melatih classifier kustom.

Dipakai oleh `arn.train` mode `head`: backbone dibekukan, hanya head linear
yang dilatih. Cocok untuk dataset kecil (puluhan-ratusan klip) di CPU.
"""

from __future__ import annotations

import numpy as np


class Embedder:
    """Ambil vektor fitur (D,) per klip dari model HF video apa pun."""

    def __init__(self, hf_id: str, device: str = "cpu", image_size: int = 224,
                 frames: int = 16, trust_remote_code: bool = False):
        import torch
        from transformers import AutoConfig, AutoModel

        self.torch = torch
        self.device = device
        self.frames = int(frames)
        cfg = AutoConfig.from_pretrained(hf_id, trust_remote_code=trust_remote_code)
        self.image_size = int(getattr(cfg, "image_size", image_size) or image_size)
        self.model = AutoModel.from_pretrained(
            hf_id, trust_remote_code=trust_remote_code
        ).eval().to(device)
        torch.set_grad_enabled(False)
        self.hf_id = hf_id
        self.dim = self._probe_dim()

    def _probe_dim(self) -> int:
        zero = np.zeros((self.frames, self.image_size, self.image_size, 3), np.uint8)
        return int(self.embed_many([zero]).shape[1])

    def embed_many(self, clips: list[np.ndarray], batch_size: int = 4) -> np.ndarray:
        from .backends import _npbchw, _resample_time

        torch = self.torch
        rows = []
        for i in range(0, len(clips), batch_size):
            chunk = clips[i:i + batch_size]
            px = torch.from_numpy(_npbchw(chunk, self.image_size, self.frames)).to(self.device)
            with torch.inference_mode():
                try:
                    out = self.model(pixel_values_videos=px)
                except TypeError:
                    out = self.model(pixel_values=px)
            hidden = getattr(out, "last_hidden_state", None)
            if hidden is None:
                pooled = getattr(out, "pooler_output", None)
                feat = pooled if pooled is not None else out[0].flatten(1)
            else:
                feat = hidden.mean(dim=1)  # mean-pool temporal
            feat = feat.float()
            feat = torch.nn.functional.normalize(feat, dim=-1)  # L2 -> cosine head
            rows.append(feat.cpu().numpy())
        return np.concatenate(rows, axis=0)


def load_clip(path, frames: int = 16, cache: dict | None = None) -> np.ndarray:
    """Baca klip dari video apa pun (delegasi ke arn.io + windows)."""
    from . import io as vio

    if cache is not None and path in cache:
        return cache[path]
    batch = vio.sample_frames(path, frames)
    if cache is not None:
        cache[path] = batch.frames
    return batch.frames


__all__ = ["Embedder", "load_clip"]
