"""Registry model: sumber label, arsitektur, dan parameter window.

Semua entri di sini sudah divalidasi ada di Hugging Face Hub (auth-free).
`clip` = panjang window efektif (detik) yang mendekati konfigurasi training
model; `frames` = jumlah frame per window.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ModelSpec:
    key: str
    hf_id: str
    backend: str = "hf-video"       # hf-video | xclip-zeroshot | qwen-vl | torchscript | checkpoint
    task: str = "modal"             # modal (label tetap) | zeroshot (label bebas teks)
    frames: int = 16
    clip: float = 2.0               # detik
    note: str = ""
    trust_remote_code: bool = False
    dtype: str = "float32"
    extra: dict = field(default_factory=dict)

    @property
    def label_source(self) -> str:
        return "zero-shot (teks bebas)" if self.task == "zeroshot" else "label model"


# Urutan = urutan rekomendasi (paling umum dulu).
REGISTRY: dict[str, ModelSpec] = {
    # ---- Model aksi klasik: label tetap, akurasi tinggi, cepat di CPU ----
    "videomae-kinetics-400": ModelSpec(
        key="videomae-kinetics-400",
        hf_id="MCG-NJU/videomae-base-finetuned-kinetics",
        frames=16, clip=2.0,
        note="Kinetics-400 (400 kelas aksi). Baseline pilihan #1.",
    ),
    "videomae-ssv2": ModelSpec(
        key="videomae-ssv2",
        hf_id="MCG-NJU/videomae-base-finetuned-ssv2",
        frames=16, clip=2.0,
        note="Something-Something v2: aksi halus/interaksi objek (buka/tutup/pindah).",
    ),
    "videomae-large-kinetics-400": ModelSpec(
        key="videomae-large-kinetics-400",
        hf_id="MCG-NJU/videomae-large-finetuned-kinetics",
        frames=16, clip=2.0,
        note="VideoMAE-Large Kinetics-400, akurasi lebih tinggi, 3x lambat.",
    ),
    "videomae-small-kinetics-400": ModelSpec(
        key="videomae-small-kinetics-400",
        hf_id="MCG-NJU/videomae-small-finetuned-kinetics",
        frames=16, clip=2.0,
        note="VideoMAE-Small: paling ringan, untuk CPU cepat.",
    ),
    # ---- Zero-shot: label ditentukan teks apa pun ----
    "xclip-zeroshot": ModelSpec(
        key="xclip-zeroshot",
        hf_id="microsoft/xclip-base-patch16-zero-shot",
        backend="xclip-zeroshot",
        task="zeroshot",
        frames=8, clip=1.1,
        note="Zero-shot: klasifikasi aksi apa pun dari daftar teks bebas.",
    ),
    # ---- Model generatif: fleksibel, deskriptif, paling berat ----
    "qwen25vl-3b": ModelSpec(
        key="qwen25vl-3b",
        hf_id="Qwen/Qwen2.5-VL-3B-Instruct",
        backend="qwen-vl",
        frames=8, clip=4.0,
        note="VLM: prediksi bebas + alasan bahasa natural. Butuh GPU/RAM besar.",
    ),
    "qwen25vl-7b": ModelSpec(
        key="qwen25vl-7b",
        hf_id="Qwen/Qwen2.5-VL-7B-Instruct",
        backend="qwen-vl",
        frames=8, clip=4.0,
        dtype="bfloat16",
        note="VLM 7B: kualitas lebih tinggi, ~16GB VRAM (bf16).",
    ),
    # ---- Model user sendiri ----
    "custom-checkpoint": ModelSpec(
        key="custom-checkpoint",
        hf_id="",
        backend="checkpoint",
        frames=32, clip=1.5,
        note="Checkpoint .pth sendiri (EfficientNet-B0+BiLSTM JHMDB 21 kelas).",
    ),
    "custom-head": ModelSpec(
        key="custom-head",
        hf_id="MCG-NJU/videomae-base",
        backend="linear-head",
        frames=16, clip=2.0,
        note="Head linear hasil `arn-train --mode head` (.npz) di atas backbone beku.",
    ),
    "custom-torchscript": ModelSpec(
        key="custom-torchscript",
        hf_id="",
        backend="torchscript",
        frames=32, clip=1.5,
        note="Model TorchScript (.pt/.ts) yang memakan tensor (B,T,3,H,W).",
    ),
}

# Prompt default zero-shot: 21 kelas JHMDB (biar apple-to-apple dengan demo lama)
JHMDB_LABELS = [
    "brush hair", "catch", "clap", "climb stairs", "golf", "jump",
    "kick ball", "pick", "pour", "pullup", "push", "run", "shoot ball",
    "shoot bow", "shoot gun", "sit", "stand", "swing baseball", "throw",
    "walk", "wave",
]

# Alternatif siap pakai untuk --labels
LABEL_PRESETS: dict[str, list[str]] = {
    "jhmdb21": JHMDB_LABELS,
    "fitness": [
        "squat", "push up", "pull up", "plank", "jumping jack", "sit up",
        "bench press", "deadlift", "lunges", "burpee",
    ],
    "surveillance": [
        "person walking", "person running", "person standing still",
        "two people fighting", "person falling down", "person loitering",
        "person climbing over a fence", "leaving a bag behind",
        "crowd gathering", "person entering a vehicle", "person smoking",
    ],
    "sports": [
        "playing basketball", "playing soccer", "playing tennis",
        "playing volleyball", "swimming", "boxing", "playing golf",
        "riding a bicycle", "skateboarding", "weightlifting",
    ],
    "cooking": [
        "chopping vegetables", "stirring a pot", "pouring liquid into a cup",
        "kneading dough", "frying food in a pan", "washing dishes",
        "carrying a plate", "tasting food", "opening a fridge",
    ],
}


def get_spec(name: str) -> ModelSpec:
    if name in REGISTRY:
        return REGISTRY[name]
    # Terima juga HF id langsung.
    for spec in REGISTRY.values():
        if spec.hf_id and spec.hf_id == name:
            return spec
    return ModelSpec(key=name, hf_id=name, note="HF id ad-hoc (dianggap modal classifier)")


def model_table() -> str:
    lines = [
        "| key | HF id | frames | clip (s) | label | catatan |",
        "|---|---|---|---|---|---|",
    ]
    for s in REGISTRY.values():
        lines.append(
            f"| `{s.key}` | `{s.hf_id or '-'}` | {s.frames} | {s.clip} | "
            f"{s.label_source} | {s.note} |"
        )
    return "\n".join(lines)


CAPABILITY_TABLE = """| Kemampuan | Status di paket ini | Implementasi |
|---|---|---|
| Container apa pun yang bisa di-decode ffmpeg (mp4/mkv/webm/avi/mov/ts/flv/wmv/3gp/gif) | didukung | PyAV (`arn/io.py`) |
| Codec H.264/H.265/VP8/VP9/AV1/MPEG-4/ProRes (via libav) | didukung | PyAV |
| Video VFR (variable frame rate) | didukung | timestamp per frame dari PTS |
| Rotasi/metadata 90-270 derajat | didukung | `VideoMeta.rotation` + ffmpeg autorotate |
| Stream langsung (mp4/webm/m3u8/rtsp) | didukung | PyAV buka URL |
| Halaman video (YouTube/IG/TikTok/dll) | opsional | `yt-dlp` bila terpasang |
| Video panjang (menit sampai jam) | didukung | window bergerak + plafon `--max-windows` |
| Banyak subjek / aksi berurutan | didukung | timeline per window + segmen |
| Label aksi di luar 400 kelas Kinetics | didukung | X-CLIP zero-shot (`--labels`) atau `--prompt` VLM |
| Label kustom dari data sendiri | didukung | fine-tune (`arn/train.py`) atau checkpoint sendiri |
| Deteksi beberapa aksi sekaligus | terbatas | top-k per window; multi-label butuh `--class-threshold` |
| Audio/suara sebagai sinyal | tidak | fokus visual; perlu model audio terpisah |
| Live realtime >30fps | tidak | batch/offline; realtime butuh backend GPU + streaming decode |
"""
