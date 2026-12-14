"""Backend inferensi — kontrak tunggal:

    predict_many(clips) -> probs  # (N, C) float32, baris = softmax

`clips` = list np.ndarray (T,H,W,3) uint8 RGB. Setiap backend menangani
preprocessing sendiri (resize/normalize sesuai model aslinya).
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=axis, keepdims=True), 1e-12)


def _resample_time(clip: np.ndarray, target: int) -> np.ndarray:
    """Samakan jumlah frame klip ke `target` (linspace; aman untuk T>=1)."""
    t = clip.shape[0]
    if t == target:
        return clip
    if t == 1:
        return np.repeat(clip, target, axis=0)
    idx = np.linspace(0, t - 1, target).round().astype(int)
    return clip[idx]


def _resize_shorter_then_center_crop(frames: np.ndarray, size: int) -> np.ndarray:
    """Resize sisi pendek ke `size`, lalu center-crop size x size (seperti
    evaluasi Kinetics/SSv2). Implementasi PIL-free via numpy nearest+bilinear
    sederhana agar tidak menambah dependency."""
    from PIL import Image

    out = []
    for f in frames:
        img = Image.fromarray(f)
        w, h = img.size
        if w <= h:
            nw, nh = size, max(int(round(h * size / max(w, 1))), size)
        else:
            nh, nw = size, max(int(round(w * size / max(h, 1))), size)
        img = img.resize((nw, nh), Image.BICUBIC)
        left = (nw - size) // 2
        top = (nh - size) // 2
        out.append(np.asarray(img.crop((left, top, left + size, top + size))))
    return np.stack(out)


class Classifier(ABC):
    """Base class backend."""

    kind = "base"

    def __init__(self, spec, device: str = "cpu", labels: list[str] | None = None,
                 batch_size: int = 4):
        self.spec = spec
        self.device = device
        self.batch_size = max(int(batch_size), 1)
        self.labels: list[str] = list(labels or [])
        self.model = None
        self.processor = None
        self.info: dict = {}

    # ---- API wajib ----
    @abstractmethod
    def _predict_batch(self, clips: list[np.ndarray]) -> np.ndarray:
        ...

    def predict_many(self, clips: list[np.ndarray]) -> np.ndarray:
        if not clips:
            return np.zeros((0, max(len(self.labels), 1)), dtype=np.float32)
        out = []
        for i in range(0, len(clips), self.batch_size):
            out.append(self._predict_batch(clips[i:i + self.batch_size]))
        return np.concatenate(out, axis=0)

    # ---- util ----
    def _pillow_clips(self, clips, size):
        return [list(_resize_shorter_then_center_crop(c, size)) for c in clips]

    def _npbchw(self, clips, size, frames):
        arr = np.stack([_resize_shorter_then_center_crop(c, size) for c in clips])
        arr = arr.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        arr = arr[:, :frames] if frames and arr.shape[1] >= frames else arr
        return np.transpose(arr, (0, 1, 4, 2, 3))  # (N,T,3,H,W)


# --------------------------------------------------------------------------- #
# VideoMAE / classifier HF (label tetap)
# --------------------------------------------------------------------------- #


class HFVideoClassifier(Classifier):
    kind = "hf-video"

    def __init__(self, spec, device="cpu", labels=None, batch_size=4, image_size=None):
        super().__init__(spec, device, labels, batch_size)
        import torch
        from transformers import AutoConfig

        self.torch = torch
        torch.set_grad_enabled(False)

        cfg = AutoConfig.from_pretrained(spec.hf_id, trust_remote_code=spec.trust_remote_code)
        id2label = getattr(cfg, "id2label", None) or {}
        if labels:
            self.labels = list(labels)
        elif id2label:
            self.labels = [str(id2label[str(k)]) for k in sorted(id2label, key=lambda x: int(x))]
        else:
            raise ValueError(
                f"{spec.hf_id} tidak punya id2label. Pakai model zero-shot "
                f"(`--zero-shot` / `--labels`) atau berikan daftar label."
            )

        self.image_size = int(image_size or getattr(cfg, "image_size", 224) or 224)
        self.frames = int(spec.frames)
        self.model = self._load()
        self.info = {
            "backend": self.kind,
            "hf_id": spec.hf_id,
            "num_labels": len(self.labels),
            "image_size": self.image_size,
            "frames_per_clip": self.frames,
            "device": device,
        }

    def _load(self):
        from transformers import AutoImageProcessor, AutoModelForVideoClassification

        last_err = None
        for dtype_name, dtype in (("float32", None),):
            try:
                model = AutoModelForVideoClassification.from_pretrained(
                    self.spec.hf_id, trust_remote_code=self.spec.trust_remote_code
                )
                model.eval().to(self.device)
                return model
            except Exception as exc:  # pragma: no cover
                last_err = exc
        # Jalur alternatif: arsitektur image classifier per-frame tidak didukung.
        raise RuntimeError(f"gagal memuat {self.spec.hf_id}: {last_err}")

    def preprocess(self, clips: list[np.ndarray]) -> np.ndarray:
        """Coba processor resmi; kalau gagal pakai preprocessing manual."""
        if self.processor is None:
            for cls_name in ("AutoVideoProcessor", "AutoImageProcessor"):
                try:
                    import transformers

                    cls = getattr(transformers, cls_name, None)
                    if cls is None:
                        continue
                    proc = cls.from_pretrained(
                        self.spec.hf_id, trust_remote_code=self.spec.trust_remote_code
                    )
                    clip = _resample_time(clips[0], self.frames)
                    proc(list(clip), return_tensors="pt")
                    self.processor = proc
                    self.info["preprocess"] = f"{cls_name} resmi"
                    break
                except Exception:
                    continue
            if self.processor is None:
                self.info["preprocess"] = "manual (resize+crop+normalize ImageNet)"

        if self.processor is not None:
            try:
                batch = [list(_resample_time(c, self.frames)) for c in clips]
                enc = self.processor(batch, return_tensors="pt")
                key = "pixel_values_videos" if "pixel_values_videos" in enc else "pixel_values"
                return enc[key]
            except Exception:
                self.processor = None
                self.info["preprocess"] = "manual (fallback setelah processor gagal)"

        return self.torch.from_numpy(self._npbchw(clips, self.image_size, self.frames))

    def _predict_batch(self, clips):
        torch = self.torch
        px = self.preprocess(clips).to(self.device)
        with torch.inference_mode():
            logits = self.model(pixel_values_videos=px).logits
        return softmax(logits.float().cpu().numpy())


# --------------------------------------------------------------------------- #
# X-CLIP zero-shot (label = teks bebas)
# --------------------------------------------------------------------------- #


class XCLIPZeroShot(Classifier):
    kind = "xclip-zeroshot"

    def __init__(self, spec, device="cpu", labels=None, batch_size=4, image_size=224):
        super().__init__(spec, device, labels, batch_size)
        if not self.labels:
            raise ValueError("X-CLIP zero-shot butuh daftar label (--labels/--label-preset)")
        import torch
        from transformers import AutoProcessor, XCLIPModel

        self.torch = torch
        torch.set_grad_enabled(False)
        self.image_size = int(image_size)
        self.frames = int(spec.frames)
        self.processor = AutoProcessor.from_pretrained(spec.hf_id)
        self.model = XCLIPModel.from_pretrained(spec.hf_id).eval().to(device)
        self.info = {
            "backend": self.kind,
            "hf_id": spec.hf_id,
            "num_labels": len(self.labels),
            "image_size": self.image_size,
            "frames_per_clip": self.frames,
            "device": device,
            "mode": "zero-shot",
        }
        self._text_cache = None

    def _text(self, batch_prompt: str | None = None):
        torch = self.torch
        prompts = [f"a video of a person {l}" if not l.startswith("a ") else l
                   for l in self.labels]
        inp = self.processor(text=prompts, return_tensors="pt", padding=True,
                             truncation=True)
        with torch.inference_mode():
            feats = self.model.get_text_features(
                input_ids=inp["input_ids"].to(self.device),
                attention_mask=inp["attention_mask"].to(self.device),
            )
        return feats / feats.norm(dim=-1, keepdim=True)

    def _predict_batch(self, clips):
        torch = self.torch
        if self._text_cache is None:
            self._text_cache = self._text()
        videos = [list(_resample_time(c, self.frames)) for c in clips]
        inp = self.processor(videos=videos, return_tensors="pt", padding=True)
        px = inp["pixel_values"].to(self.device)
        with torch.inference_mode():
            vf = self.model.get_video_features(pixel_values=px)
            vf = vf / vf.norm(dim=-1, keepdim=True)
            logits = (100.0 * vf @ self._text_cache.T).float().cpu().numpy()
        return softmax(logits)


# --------------------------------------------------------------------------- #
# Checkpoint .pth milik user (EfficientNet-B0 + BiLSTM dari notebook JHMDB)
# --------------------------------------------------------------------------- #


class CheckpointClassifier(Classifier):
    """Replika arsitektur notebook `action-recognition-demo-web.ipynb`.

    Mendukung 4 mode: baseline / center_loss / self_attention /
    self_attention_center. Metadata (class_names, model_config) dibaca dari
    checkpoint, jadi tidak perlu file label terpisah.
    """

    kind = "checkpoint"
    FEATURE_DIM = 1280

    def __init__(self, spec, device="cpu", labels=None, batch_size=1, path=None,
                 image_size=None):
        super().__init__(spec, device, labels, batch_size)
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torchvision import models

        self.torch, self.nn, self.F = torch, nn, F
        torch.set_grad_enabled(False)
        if not path or not os.path.exists(str(path)):
            raise FileNotFoundError(f"checkpoint tidak ditemukan: {path}")

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            sd = ckpt["model_state_dict"]
            class_names = ckpt.get("class_names")
            cfg = ckpt.get("model_config") or {}
            best_acc = ckpt.get("best_val_accuracy")
        else:
            sd, class_names, cfg, best_acc = ckpt, None, {}, None

        num_classes = cfg.get("num_classes") or (len(class_names) if class_names else None)
        if num_classes is None:
            key = "classifier.3.weight" if "classifier.3.weight" in sd else "classifier.weight"
            num_classes = int(sd[key].shape[0])
        if not class_names:
            class_names = [f"class_{i}" for i in range(num_classes)]

        self.labels = list(labels or class_names)
        self.mode = self._detect_mode(sd)
        self.frames = int(cfg.get("num_frames", spec.frames or 32))
        self.image_size = int(image_size or cfg.get("frame_size", 160))
        self.model = self._build(num_classes, cfg).eval().to(device)
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        bad = [k for k in missing + unexpected if "num_batches_tracked" not in k]
        if bad:
            raise RuntimeError(f"state_dict tidak cocok: {bad[:8]}")
        self.path = str(path)
        self.info = {
            "backend": self.kind,
            "checkpoint": os.path.basename(str(path)),
            "architecture": self.mode,
            "num_labels": num_classes,
            "image_size": self.image_size,
            "frames_per_clip": self.frames,
            "device": device,
            "best_val_accuracy": best_acc,
        }

    @staticmethod
    def _detect_mode(sd) -> str:
        has_attn = "self_attention.qkv.weight" in sd
        has_bn = "attention_bn.weight" in sd
        has_feat = "feature_layer.0.weight" in sd
        if has_attn and has_bn and has_feat:
            return "self_attention_center"
        if has_attn:
            return "self_attention"
        if has_feat:
            return "center_loss"
        return "baseline"

    def _build(self, num_classes, cfg):
        nn, F = self.nn, self.F
        FD = self.FEATURE_DIM
        lstm_units = int(cfg.get("lstm_units", 256))
        dropout = float(cfg.get("dropout", 0.5))
        heads = int(cfg.get("attention_heads", 8))
        mode = self.mode
        lstm_out = lstm_units * 2

        class SelfAttention(nn.Module):
            def __init__(self, embed_dim, num_heads=8, p=0.1):
                super().__init__()
                self.embed_dim = embed_dim
                self.num_heads = num_heads
                self.head_dim = embed_dim // num_heads
                self.scale = self.head_dim ** -0.5
                self.qkv = nn.Linear(embed_dim, embed_dim * 3)
                self.proj = nn.Linear(embed_dim, embed_dim)
                self.dropout = nn.Dropout(p)
                self.norm = nn.LayerNorm(embed_dim)

            def forward(self, x):
                B, T, C = x.shape
                qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
                qkv = qkv.permute(2, 0, 3, 1, 4)
                q, k, v = qkv[0], qkv[1], qkv[2]
                attn = (q @ k.transpose(-2, -1)) * self.scale
                attn = self.dropout(F.softmax(attn, dim=-1))
                out = (attn @ v).transpose(1, 2).reshape(B, T, C)
                return self.norm(x + self.proj(out)), attn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                from torchvision import models as tvm

                bb = tvm.efficientnet_b0(weights=None)
                self.feature_extractor = nn.Sequential(*list(bb.children())[:-1])
                self.lstm = nn.LSTM(FD, lstm_units, num_layers=1, batch_first=True,
                                    bidirectional=True)
                self.temporal_pool = nn.AdaptiveAvgPool1d(1)
                if mode in ("self_attention", "self_attention_center"):
                    self.self_attention = SelfAttention(lstm_out, heads, 0.1)
                if mode in ("self_attention_center",):
                    self.attention_bn = nn.BatchNorm1d(lstm_out)
                if mode in ("center_loss", "self_attention_center"):
                    self.feature_layer = nn.Sequential(
                        nn.Linear(lstm_out, 256), nn.BatchNorm1d(256),
                        nn.ReLU(inplace=True), nn.Dropout(dropout),
                    )
                    in_dim = 256
                else:
                    in_dim = lstm_out
                if mode == "baseline":
                    self.classifier = nn.Sequential(
                        nn.Dropout(dropout), nn.Linear(lstm_out, 512),
                        nn.ReLU(inplace=True), nn.Linear(512, num_classes),
                    )
                else:
                    self.classifier = nn.Linear(in_dim, num_classes)

            def forward(self, x):
                B, T, C, H, W = x.shape
                x = x.reshape(B * T, C, H, W)
                feat = self.feature_extractor(x).flatten(1).reshape(B, T, FD)
                lstm_out, _ = self.lstm(feat)
                if mode in ("self_attention", "self_attention_center"):
                    lstm_out, _ = self.self_attention(lstm_out)
                    if mode == "self_attention_center":
                        b, t, c = lstm_out.shape
                        lstm_out = self.attention_bn(lstm_out.reshape(b * t, c)).reshape(b, t, c)
                pooled = self.temporal_pool(lstm_out.transpose(1, 2)).squeeze(-1)
                if mode in ("center_loss", "self_attention_center"):
                    pooled = self.feature_layer(pooled)
                return self.classifier(pooled)

        return Net()

    def _predict_batch(self, clips):
        torch = self.torch
        px = torch.from_numpy(self._npbchw(clips, self.image_size, self.frames))
        px = px.to(self.device)
        with torch.inference_mode():
            logits = self.model(px)
        return softmax(logits.float().cpu().numpy())


# --------------------------------------------------------------------------- #
# Head linear hasil `arn-train --mode head` (.npz) di atas backbone beku
# --------------------------------------------------------------------------- #


class LinearHeadClassifier(Classifier):
    """Baca .npz {weight,bias,labels,meta} dari arn.train, embed pakai backbone."""

    kind = "linear-head"

    def __init__(self, spec, device="cpu", labels=None, batch_size=4, path=None,
                 image_size=None):
        super().__init__(spec, device, labels, batch_size)
        import json as _json

        import numpy as np_

        if not path or not os.path.exists(str(path)):
            raise FileNotFoundError(f"file head tidak ditemukan: {path}")
        z = np_.load(str(path), allow_pickle=True)
        self.weight = z["weight"].astype(np_.float32)
        self.bias = z["bias"].astype(np_.float32) if "bias" in z else np_.zeros(
            self.weight.shape[0], np_.float32)
        stored_labels = [str(x) for x in z["labels"]] if "labels" in z else []
        meta = {}
        if "meta" in z:
            try:
                meta = _json.loads(str(z["meta"]))
            except Exception:
                meta = {}
        self.labels = list(labels or stored_labels)
        if not self.labels:
            self.labels = [f"class_{i}" for i in range(self.weight.shape[0])]

        from .embed import Embedder

        self.embedder = Embedder(
            meta.get("backbone", spec.hf_id or "MCG-NJU/videomae-base"),
            device=device,
            frames=int(meta.get("frames", spec.frames)),
            image_size=int(image_size or meta.get("image_size", 224)),
        )
        self.frames = int(self.embedder.frames)
        self.image_size = int(self.embedder.image_size)
        self.info = {
            "backend": self.kind,
            "head_file": os.path.basename(str(path)),
            "backbone": meta.get("backbone", spec.hf_id),
            "num_labels": len(self.labels),
            "image_size": self.image_size,
            "frames_per_clip": self.frames,
            "device": device,
            "trained_val_accuracy": meta.get("val_accuracy"),
            "trained_on": meta.get("train_samples"),
        }

    def _predict_batch(self, clips):
        feats = self.embedder.embed_many(clips, batch_size=len(clips) or 1)
        logits = feats @ self.weight.T + self.bias
        return softmax(np.asarray(logits, dtype=np.float32))


# --------------------------------------------------------------------------- #
# TorchScript generik
# --------------------------------------------------------------------------- #


class TorchScriptClassifier(Classifier):
    kind = "torchscript"

    def __init__(self, spec, device="cpu", labels=None, batch_size=1, path=None,
                 image_size=224):
        super().__init__(spec, device, labels, batch_size)
        import torch

        self.torch = torch
        torch.set_grad_enabled(False)
        if not path:
            raise FileNotFoundError("--checkpoint wajib untuk backend torchscript")
        self.model = torch.jit.load(str(path), map_location=device).eval()
        self.image_size = int(image_size)
        self.frames = int(spec.frames)
        self.info = {"backend": self.kind, "checkpoint": os.path.basename(str(path)),
                     "image_size": self.image_size, "frames_per_clip": self.frames}

    def _predict_batch(self, clips):
        torch = self.torch
        px = torch.from_numpy(self._npbchw(clips, self.image_size, self.frames)).to(self.device)
        with torch.inference_mode():
            out = self.model(px)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        return softmax(np.asarray(logits.float().cpu()))


# --------------------------------------------------------------------------- #
# VLM generatif (Qwen2.5-VL) — heavy, butuh GPU untuk praktis
# --------------------------------------------------------------------------- #


class QwenVLClassifier(Classifier):
    kind = "qwen-vl"

    def __init__(self, spec, device="cpu", labels=None, batch_size=1, image_size=448,
                 prompt=None):
        super().__init__(spec, device, labels, batch_size)
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.torch = torch
        self.prompt = prompt
        self.image_size = int(image_size)
        self.frames = int(spec.frames)
        dtype = torch.bfloat16 if spec.dtype == "bfloat16" else torch.float32
        self.processor = AutoProcessor.from_pretrained(spec.hf_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            spec.hf_id, dtype=dtype
        ).eval().to(device)
        self.info = {"backend": self.kind, "hf_id": spec.hf_id, "device": device,
                     "mode": "generative", "frames_per_clip": self.frames}

    def _prompt_for(self, n_labels):
        if self.prompt:
            return self.prompt
        if self.labels:
            opts = "\n".join(f"- {l}" for l in self.labels)
            return (
                "You are an action recognition system. Watch the video frames and pick "
                "the single best matching action from the list below. Answer with the "
                f"label text only.\n\nActions:\n{opts}"
            )
        return ("Describe the human action happening in this video in one short "
                "sentence. Start with the action verb.")

    def _predict_batch(self, clips):
        torch = self.torch
        from PIL import Image

        out = []
        for clip in clips:
            clip = _resample_time(clip, self.frames)
            images = [Image.fromarray(f) for f in clip]
            content = [{"type": "video", "video": images, "max_pixels": self.image_size ** 2 * 4}]
            content.append({"type": "text", "text": self._prompt_for(len(self.labels))})
            msgs = [{"role": "user", "content": content}]
            text = self.processor.apply_chat_template(msgs, tokenize=False,
                                                      add_generation_prompt=True)
            inputs = self.processor(text=[text], images=images, return_tensors="pt",
                                    padding=True).to(self.device)
            with torch.inference_mode():
                gen = self.model.generate(**inputs, max_new_tokens=64, do_sample=False)
            trimmed = [g[len(i):] for i, g in zip(inputs["input_ids"], gen)]
            answer = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
            if self.labels:
                probs = np.full((1, len(self.labels)), 1e-4, dtype=np.float32)
                low = answer.lower()
                for i, lab in enumerate(self.labels):
                    if lab.lower() in low:
                        probs[0, i] = 1.0
                if probs.max() <= 1e-4:  # tidak ada label cocok -> teks bebas
                    self.info.setdefault("free_text", answer)
                    probs[0, 0] = 1.0
                out.append(softmax(probs)[0])
            else:
                self.info["free_text"] = answer
                out.append(np.array([1.0], dtype=np.float32))
        return np.stack(out)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #


def build_classifier(spec, device="cpu", labels=None, batch_size=4,
                     checkpoint=None, image_size=None, prompt=None):
    if spec.backend == "hf-video":
        return HFVideoClassifier(spec, device, labels, batch_size, image_size)
    if spec.backend == "xclip-zeroshot":
        return XCLIPZeroShot(spec, device, labels, batch_size, image_size or 224)
    if spec.backend == "checkpoint":
        return CheckpointClassifier(spec, device, labels, batch_size, checkpoint, image_size)
    if spec.backend == "linear-head" or (
        checkpoint and str(checkpoint).endswith(".npz")
    ):
        if not checkpoint:
            raise ValueError("--checkpoint head.npz wajib untuk model linear-head")
        return LinearHeadClassifier(spec, device, labels, batch_size, checkpoint,
                                    image_size)
    if spec.backend == "torchscript":
        return TorchScriptClassifier(spec, device, labels, batch_size, checkpoint, image_size or 224)
    if spec.backend == "qwen-vl":
        return QwenVLClassifier(spec, device, labels, batch_size, image_size or 448, prompt)
    raise ValueError(f"backend tidak dikenal: {spec.backend}")


def pick_device(pref: str = "auto") -> str:
    import torch

    if pref == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return pref


__all__ = [
    "Classifier", "HFVideoClassifier", "XCLIPZeroShot", "CheckpointClassifier",
    "TorchScriptClassifier", "QwenVLClassifier", "build_classifier", "pick_device",
    "softmax",
]
