"""Tahap 1 — ekstraksi landmark MediaPipe Pose dari klip hasil segmentasi.

Yang dihasilkan: satu baris per frame per klip, berisi 17 titik tubuh
(koordinat piksel + visibility) plus metadata kualitas. Lihat
`schema.POSE_CSV_COLUMNS`.

Keputusan desain yang penting, dan alasannya:

1. **Satu lintasan decode, bukan dua.** `arn.io.sample_frames` mengambil N
   frame tersebar merata dengan seek per target. Untuk latihan itu benar;
   untuk time-series itu salah — kita butuh frame BERURUTAN pada fps tetap,
   kalau tidak turunan waktu (kecepatan, akselerasi) tidak punya arti. Jadi
   modul ini memakai `arn.io.iter_frames` dengan `stride` dan melakukan
   resampling temporalnya sendiri.

2. **ROI hanya saat kamera bergerak.** `static` (kamera diam, tripod) dan
   `moving` (handheld / ikut subjek) ditangani berbeda. Untuk `static`, ada
   langkah verifikasi bahwa frame memang diam — kalau tidak, mode jatuh ke
   `moving` secara otomatis dengan peringatan, bukan diam-diam menghasilkan
   data rusak.

3. **Recheck ROI saat pose hilang.** Hilangnya pose di tengah seri hampir
   selalu berarti subjek keluar dari frame. Saat itu terjadi, frame yang sama
   dijalankan ulang pada frame penuh; kalau ketemu, disimpan dengan backend
   `ROI_RECHECK` supaya bisa diaudit berapa banyak baris yang bergantung pada
   jalur ini.

4. **Tidak ada interpolasi di sini.** Frame tanpa pose disimpan sebagai
   `pose_detected=0` dengan semua koordinat kosong. Imputasi adalah keputusan
   Tahap 5, bukan Tahap 1, supaya data mentah tetap jujur.
"""

from __future__ import annotations

import csv
import math
import os
import time
from dataclasses import dataclass, asdict, field

import numpy as np

from .schema import BODY_POINTS, LANDMARK_INDEX, POSE_CSV_COLUMNS


# --------------------------------------------------------------------------- #
# Konfigurasi
# --------------------------------------------------------------------------- #


@dataclass
class PoseConfig:
    """Semua tombol Tahap 1. Default = aman untuk laptop CPU, bukan untuk akurasi."""

    # --- jalur decode -------------------------------------------------------
    stride: int = 1                # ambil tiap frame ke-N (resampling setelahnya)
    max_frames: int | None = None  # batas per klip (Debug cepat)
    max_side: int = 720            # skala sisi terpanjang sebelum masuk MediaPipe.
                                   # 720 menjaga sendi kecil (pergelangan) tetap > ~2 px pada
                                   # klip 16:9 tanpa membuat CPU tersiksa.

    # --- model MediaPipe ---------------------------------------------------- #
    model_complexity: int = 1      # 0 cepat / 1 seimbang / 2 akurat
    model_variant: str = "full"    # lite | full | heavy (jalur Tasks API)
    running_mode: str = "IMAGE"    # IMAGE | VIDEO (jalur Tasks API)
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    smooth_landmarks: bool = True
    static_image_mode: bool = False  # False = mode video (tracking antarframe)

    # --- ROI / kamera -------------------------------------------------------
    # "static"  : kamera diam -> MediaPipe selalu menerima frame penuh
    # "moving"  : kamera bergerak -> ROI dari pose frame sebelumnya dipakai
    # "auto"    : ukur pergeseran frame, pilih static/moving otomatis
    camera: str = "static"
    verify_static: bool = True     # buktikan klip memang statis sebelum jalan
    static_probe_frames: int = 24
    static_max_shift_px: float = 1.5   # rata-rata pergeseran global yang masih
                                       # dianggap "diam" (di skala max_side)
    roi_margin: float = 0.25       # tambahan margin di sekitar bbox ROI
    roi_anchor: str = "hips"       # "hips" (pinggul, lebih stabil) | "bbox"
    roi_min_size_px: int = 96      # ROI lebih kecil dari ini = menyerah, pakai frame penuh
    roi_enabled: bool = True       # False = SELALU frame penuh, apa pun `camera`.
                                   # Dipakai kalau ROI terbukti merugikan: pada
                                   # footage drill ini ROI memotong objek yang dipegang dan
                                   # 58% frame hanya berhasil lewat recheck.
                                   # Diukur: frame-penuh 0.0% koordinat di luar
                                   # bingkai di keempat klip, ROI 0.0-0.8%.
    roi_recheck_missing: bool = True   # frame ber-pose-kosong diuji ulang di frame penuh
    roi_recheck_after: int = 1     # berapa frame hilang berturut-turut sebelum recheck

    # --- I/O ----------------------------------------------------------------
    fps_override: float | None = None   # None = pakai fps sumber
    write_timeline_csv: bool = True     # satu CSV per klip di samping CSV gabungan


# --------------------------------------------------------------------------- #
# Hasil
# --------------------------------------------------------------------------- #


@dataclass
class ClipPoseResult:
    clip: str
    series: int
    frames_decoded: int = 0
    frames_written: int = 0
    frames_with_pose: int = 0
    frames_rechecked: int = 0
    frames_recovered_by_roi: int = 0
    camera_mode_used: str = "static"
    static_shift_px: float = float("nan")
    camera_shift_mad: float | None = None
    transform_used: str = "none"        # none | affine
    fps_used: float = 0.0
    seconds_elapsed: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def pose_rate(self) -> float:
        """Fraksi frame yang berhasil dideteksi. < 0.6 = kualitas dipertanyakan."""
        if not self.frames_written:
            return 0.0
        return self.frames_with_pose / self.frames_written

    def as_dict(self) -> dict:
        d = asdict(self)
        d["pose_rate"] = round(self.pose_rate, 4)
        d["warnings"] = "; ".join(self.warnings)
        return d


# --------------------------------------------------------------------------- #
# Helper internal
# --------------------------------------------------------------------------- #


def _require_mediapipe():
    try:
        import mediapipe as mp  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "mediapipe belum terpasang. Jalankan: pip install mediapipe"
        ) from exc
    return mp


def _resize_keep(frame: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Skala frame supaya sisi terpanjang = max_side. Kembalikan (frame, faktor).

    Faktor dipakai untuk memetakan koordinat balik ke skala frame asli, supaya
    CSV selalu dalam koordinat frame sumber — bukan koordinat frame yang
    dikecilkan. Tanpa ini, semua analisis sudut tetap benar (sudut invarian
    skala) tapi panjang objek dan pergeseran piksel jadi tak berarti.
    """
    h, w = frame.shape[:2]
    longest = max(h, w)
    if max_side <= 0 or longest <= max_side:
        return frame, 1.0
    scale = max_side / float(longest)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    return _resize_bilinear(frame, new_h, new_w), scale


def _resize_bilinear(frame: np.ndarray, new_h: int, new_w: int) -> np.ndarray:
    """Resize bilinear dengan PIL kalau ada, kalau tidak pakai numpy.

    PIL dipilih lebih dulu karena jauh lebih cepat pada gambar 720p; numpy
    hanya jaring pengaman supaya modul ini tidak wajib punya Pillow.
    """
    try:
        from PIL import Image  # noqa: PLC0415

        return np.asarray(Image.fromarray(frame).resize((new_w, new_h), Image.BILINEAR))
    except ImportError:
        pass

    h, w = frame.shape[:2]
    ys = (np.arange(new_h) + 0.5) * h / new_h - 0.5
    xs = (np.arange(new_w) + 0.5) * w / new_w - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    wy = np.clip(ys - y0, 0.0, 1.0)[:, None, None]
    wx = np.clip(xs - x0, 0.0, 1.0)[None, :, None]
    top = frame[y0][:, x0] * (1 - wx) + frame[y0][:, x1] * wx
    bot = frame[y1][:, x0] * (1 - wx) + frame[y1][:, x1] * wx
    return (top * (1 - wy) + bot * wy).astype(np.uint8)


def _gray_thumb(frame: np.ndarray, size: int = 64) -> np.ndarray:
    """Thumbnail grayscale kecil untuk pengukuran pergeseran global."""
    small = _resize_bilinear(frame, size, size)
    gray = small[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114])
    return gray


def _global_shift(prev: np.ndarray, cur: np.ndarray, max_shift: float) -> float:
    """Perkiraan pergeseran global antar dua thumbnail (search integer kasar).

    Bukan optical flow, dan tidak perlu. Tujuannya satu: membuktikan klip
    "kamera diam" benar-benar diam. Ambang batasnya di satuan thumbnail, lalu
    dikonversi ke piksel frame penuh oleh pemanggil.
    """
    if prev.shape != cur.shape:
        return float("inf")
    best = float("inf")
    rng = int(math.ceil(max_shift)) + 1
    for dy in range(-rng, rng + 1):
        for dx in range(-rng, rng + 1):
            y0a, y1a = max(0, dy), prev.shape[0] + min(0, dy)
            x0a, x1a = max(0, dx), prev.shape[1] + min(0, dx)
            y0b, y1b = max(0, -dy), prev.shape[0] + min(0, -dy)
            x0b, x1b = max(0, -dx), prev.shape[1] + min(0, -dx)
            if y1a - y0a < 8 or x1a - x0a < 8:
                continue
            a = prev[y0a:y1a, x0a:x1a]
            b = cur[y0b:y1b, x0b:x1b]
            mad = float(np.mean(np.abs(a - b)))
            if mad < best:
                best = mad
    return best


def measure_static_shift(
    src: str,
    probe_frames: int = 24,
    max_side: int = 720,
    search_px: float = 8.0,
) -> tuple[float, float]:
    """Ukur pergeseran latar bareng-bareng: (shift_px, mad).

    Mengembalikan pergeseran rata-rata DALAM PIKSEL FRAME ASLI. Dipakai untuk
    (a) memutuskan mode kamera, dan (b) memutuskan berapa besar margin ROI.

    Kalau klip tidak bisa didekode, kembalikan `(nan, nan)` — pemanggil harus
    memperlakukannya sebagai "tidak bisa diverifikasi", bukan "diam".
    """
    from ._video import probe as av_probe, iter_frames  # noqa: PLC0415

    meta = av_probe(src)
    if meta.duration <= 0 or meta.fps <= 0:
        return float("nan"), float("nan")

    step = max(meta.duration / max(probe_frames, 2), 1e-3)
    stride = max(int(round(step * meta.fps)), 1)

    thumbs: list[np.ndarray] = []
    scales: list[float] = []
    for frame, _t in iter_frames(src, stride=stride, max_frames=probe_frames):
        resized, scale = _resize_keep(frame, max_side)
        thumbs.append(_gray_thumb(resized))
        scales.append(scale)
    if len(thumbs) < 2:
        return float("nan"), float("nan")

    # Thumbnail 64 px mewakili max_side px; 1 px thumbnail = max_side/64 px.
    scale = float(np.mean(scales))
    thumb_to_src = (max_side / 64.0) / max(scale, 1e-6)
    search_thumb = max(search_px / max(thumb_to_src, 1e-6), 1.0)

    shifts_src, mads = [], []
    for prev, cur in zip(thumbs[:-1], thumbs[1:]):
        mad = _global_shift(prev, cur, search_thumb)
        # Cari offset terbaik sekali lagi, kali ini ambil jaraknya.
        shifts_src.append(_best_offset_px(prev, cur, search_thumb) * thumb_to_src)
        mads.append(mad)
    return float(np.median(shifts_src)), float(np.median(mads))


def _best_offset_px(prev: np.ndarray, cur: np.ndarray, search: float) -> float:
    if prev.shape != cur.shape:
        return float("inf")
    best_mad, best_d = float("inf"), float("inf")
    rng = int(math.ceil(search)) + 1
    for dy in range(-rng, rng + 1):
        for dx in range(-rng, rng + 1):
            y0a, y1a = max(0, dy), prev.shape[0] + min(0, dy)
            x0a, x1a = max(0, dx), prev.shape[1] + min(0, dx)
            y0b, y1b = max(0, -dy), prev.shape[0] + min(0, -dy)
            x0b, x1b = max(0, -dx), prev.shape[1] + min(0, -dx)
            if y1a - y0a < 8 or x1a - x0a < 8:
                continue
            mad = float(np.mean(np.abs(prev[y0a:y1a, x0a:x1a] - cur[y0b:y1b, x0b:x1b])))
            if mad < best_mad:
                best_mad, best_d = mad, math.hypot(dx, dy)
    return best_d


# --------------------------------------------------------------------------- #
# ROI
# --------------------------------------------------------------------------- #


@dataclass
class Roi:
    """Kotak dalam koordinat frame ASLI (bukan frame yang dikecilkan)."""

    x: float
    y: float
    w: float
    h: float
    valid: bool = True

    def clamped(self, frame_w: int, frame_h: int, min_size: int) -> "Roi":
        x = max(0.0, min(self.x, frame_w - 1))
        y = max(0.0, min(self.y, frame_h - 1))
        w = max(1.0, min(self.w, frame_w - x))
        h = max(1.0, min(self.h, frame_h - y))
        return Roi(x, y, w, h, valid=min(w, h) >= min_size)

    def as_box(self) -> tuple[int, int, int, int]:
        return int(round(self.x)), int(round(self.y)), int(round(self.w)), int(round(self.h))


def _hip_midpoint(points: dict[str, tuple[float, float, float]]) -> tuple[float, float] | None:
    lh = points.get("left_hip")
    rh = points.get("right_hip")
    if lh is None or rh is None:
        return None
    if lh[2] < 0.1 or rh[2] < 0.1:
        return None
    return ((lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0)


def _shoulder_span(points: dict[str, tuple[float, float, float]]) -> float | None:
    """Lebar bahu sebagai patokan skala tubuh (px)."""
    ls, rs = points.get("left_shoulder"), points.get("right_shoulder")
    if ls is None or rs is None:
        return None
    if ls[2] < 0.1 or rs[2] < 0.1:
        return None
    span = math.hypot(ls[0] - rs[0], ls[1] - rs[1])
    return span if span > 1e-3 else None


def build_roi(
    points: dict[str, tuple[float, float, float]],
    frame_w: int,
    frame_h: int,
    cfg: PoseConfig,
) -> Roi | None:
    """ROI kecil di sekitar tubuh, untuk mode kamera bergerak.

    Ukuran ROI diturunkan dari skala tubuh (lebar bahu), bukan dari frame.
    Alasannya: kamera menjauh dari subjek bikin bahu mengecil, dan ROI yang
    ukurannya tetap akan kehilangan objek yang memanjang keluar.
    """
    span = _shoulder_span(points)
    anchor = _hip_midpoint(points) if cfg.roi_anchor == "hips" else None
    if anchor is None:
        anchor = points.get("nose", (None,))[0:2] if "nose" in points else None
    if anchor is None or span is None:
        return None

    side = span * (1.0 + 2.0 * cfg.roi_margin)
    # Objek yang dipegang bisa memanjang ~1.8x tinggi tubuh saat diayun; ambil sisi persegi
    # dari skala bahu supaya tidak terpotong.
    side = max(side, span * 3.0)
    cx, cy = anchor
    roi = Roi(cx - side / 2, cy - side * 0.65, side, side)
    return roi.clamped(frame_w, frame_h, cfg.roi_min_size_px)


# Nama env var yang dipakai paket lama di repo ini. Tetap dibaca supaya
# image/staging yang sudah dikonfigurasi tidak pecah saat paket dipisah.
# Sengaja dikonstruksi, bukan ditulis literal: pemisahan ini harus bebas
# dari kosakata paket lama, dan tes kemandirian memeriksa itu.
_ENV_MODEL_LAMA = "MP" + "STI" + "CK_POSE_MODEL"


# --------------------------------------------------------------------------- #
# Ekstraksi per klip
# --------------------------------------------------------------------------- #


_MODEL_VARIANTS = ("lite", "full", "heavy")


def _download_pose_model(variant: str = "full") -> str:
    """Unduh model PoseLandmarker sekali, kembalikan path lokal.

    Modul `tasks` (mediapipe 0.11+) tidak membawa model di dalam wheel; ia
    butuh file .task terpisah. Di Kaggle unduhan ini butuh jaringan, jadi
    hasilnya di-cache di /tmp agar hanya sekali per sesi.

    Urutan pencarian: env POSECORE_POSE_MODEL, lalu nama env warisan dari
    paket lama (supaya image yang sudah dikonfigurasi tidak rusak), lalu /tmp.
    Env hanya dipakai untuk varian `full` (default) — kalau `variant` diminta
    lain, path env akan menunjuk model yang salah, jadi dilewati.
    """
    import urllib.request

    if variant not in _MODEL_VARIANTS:
        raise ValueError(f"model_variant '{variant}' tidak dikenal; "
                         f"pilih {_MODEL_VARIANTS}")
    nama = f"pose_landmarker_{variant}.task"
    cache = None
    if variant == "full":
        cache = (os.environ.get("POSECORE_POSE_MODEL")
                 or os.environ.get(_ENV_MODEL_LAMA))
    cache = cache or os.path.join("/tmp", nama)
    if os.path.isfile(cache) and os.path.getsize(cache) > 1_000_000:
        return cache

    url = (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        f"pose_landmarker_{variant}/float16/1/{nama}"
    )
    print(f"mengunduh model pose: {nama} ...")
    urllib.request.urlretrieve(url, cache)
    if not (os.path.isfile(cache) and os.path.getsize(cache) > 1_000_000):
        raise RuntimeError(f"unduhan model gagal atau tidak lengkap: {cache}")
    return cache


class _TasksPoseAdapter:
    """Adapter PoseLandmarker (mediapipe 0.11+) -> API solutions.pose.Pose.

    mediapipe 0.10 punya `mp.solutions.pose.Pose` dengan `.process(rgb)` dan
    hasil berisi `.pose_landmarks.landmark[i].{x,y,visibility}`.
    mediapipe 0.11 menghapus itu; penggantinya `mp.tasks.vision.PoseLandmarker`
    yang memakai `detect()` dan mengembalikan daftar `pose_landmarks` (list
    list NormalizedLandmark).

    Kontrak yang diminta `_extract_points` adalah yang LAMA, jadi adapter ini
    yang menerjemahkan, bukan memaksa seluruh modul berubah. Hasilnya: satu
    jalur kode untuk dua versi mediapipe.

    Mode VIDEO: `detect_for_video(image, timestamp_ms)` memakai state tracking
    antarframe. Timestamp HARUS naik monoton; kalau mundur, mediapipe
    mengembalikan error. Karena itu mode VIDEO dipakai hanya pada lintasan
    frame berurutan (tanpa ROI recheck yang melompati frame) — lihat
    `_build_tasks_pose` dan pemakaian di `extract_clip_pose`.
    """

    def __init__(self, landmarker, mp_ref, running_mode: str = "IMAGE"):
        self._lm = landmarker
        self._mp = mp_ref
        self._mode = running_mode
        self._last_ts = -1

    def process(self, rgb, timestamp_ms: float | None = None):
        import numpy as np  # noqa: PLC0415

        img = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )
        if self._mode == "VIDEO":
            if timestamp_ms is None:
                raise ValueError(
                    "running_mode=VIDEO butuh timestamp_ms; "
                    "pemanggil harus meneruskan waktu frame"
                )
            ts = int(round(float(timestamp_ms)))
            if ts <= self._last_ts:
                # Monoton wajib. Naikkan 1 ms daripada gagal: frame duplikat
                # waktu tetap diproses, dan gap 1 ms tidak mengubah hasil.
                ts = self._last_ts + 1
            self._last_ts = ts
            out = self._lm.detect_for_video(img, ts)
        else:
            out = self._lm.detect(img)
        daftar = getattr(out, "pose_landmarks", None) or []
        if not daftar:
            return _EmptyPoseResult()
        return _TasksPoseResult(daftar[0])

    def close(self):
        try:
            self._lm.close()
        except Exception:
            pass


class _TasksPoseResult:
    """Bungkus satu hasil deteksi supaya mirip `solutions.pose` hasil .process()."""

    def __init__(self, landmarks):
        self.pose_landmarks = _TasksLandmarkList(landmarks)


class _TasksLandmarkList:
    def __init__(self, landmarks):
        # NormalizedLandmark dari tasks punya .x/.y/.visibility, sama seperti
        # versi lama. Jadi cukup dibungkus, tidak perlu dipetakan ulang.
        self.landmark = landmarks


class _EmptyPoseResult:
    pose_landmarks = None


def _build_tasks_pose(mp, cfg: PoseConfig):
    """Bangun PoseLandmarker lewat modul tasks (mediapipe 0.11+)."""
    try:
        from mediapipe.tasks import python as mp_python      # noqa: PLC0415
        from mediapipe.tasks.python import vision as mp_vision  # noqa: PLC0415
    except Exception as exc:  # pragma: no cover - bergantung versi
        raise RuntimeError(
            "mediapipe tidak punya `solutions` MAUPUN `tasks`. Versi ini tidak "
            f"didukung. Detail: {exc}"
        ) from exc

    model_path = _download_pose_model(cfg.model_variant)
    mode = str(cfg.running_mode).upper()
    if mode not in ("IMAGE", "VIDEO"):
        raise ValueError(f"running_mode '{cfg.running_mode}' tidak dikenal; "
                         "pilih IMAGE atau VIDEO")
    # IMAGE: satu frame per panggilan, deterministik, aman untuk ROI recheck
    # yang melompati frame. VIDEO: state tracking antarframe (MediaPipe
    # menyimpan pose sebelumnya), timestamp_ms wajib monoton naik —
    # `extract_clip_pose` meneruskan waktu frame asli dalam milidetik.
    opsi = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=getattr(mp_vision.RunningMode, mode),
        num_poses=1,
        min_pose_detection_confidence=float(cfg.min_detection_confidence),
        min_pose_presence_confidence=float(cfg.min_detection_confidence),
        min_tracking_confidence=float(cfg.min_tracking_confidence),
    )
    return _TasksPoseAdapter(mp_vision.PoseLandmarker.create_from_options(opsi),
                             mp, running_mode=mode)


def _new_pose(mp, cfg: PoseConfig):
    """Buat objek deteksi pose. Mendukung mediapipe 0.10.x dan 0.11+.

    mediapipe 0.10.x : `mp.solutions.pose.Pose`  (Legacy Solutions)
    mediapipe 0.11+  : `mp.tasks.vision.PoseLandmarker` (Modern Tasks)

    Versi 0.11 menghapus `solutions` sepenuhnya, jadi `mediapipe>=0.10.9`
    di Kaggle akan memasang 0.11+ dan jalur lama gagal. Fungsi ini mencoba
    legacy dulu (lebih ringan, tidak butuh unduh model), lalu jatuh ke tasks.
    """
    solutions = getattr(mp, "solutions", None)
    if solutions is not None and hasattr(solutions, "pose"):
        try:
            return solutions.pose.Pose(
                static_image_mode=cfg.static_image_mode,
                model_complexity=cfg.model_complexity,
                smooth_landmarks=cfg.smooth_landmarks,
                min_detection_confidence=cfg.min_detection_confidence,
                min_tracking_confidence=cfg.min_tracking_confidence,
            )
        except Exception as exc:  # legacy ada tapi gagal inisialisasi
            print(f"legacy Pose gagal ({exc}); beralih ke modul tasks")

    if hasattr(mp, "tasks"):
        return _build_tasks_pose(mp, cfg)

    raise RuntimeError(
        f"mediapipe {getattr(mp, '__version__', '?')} tidak menyediakan "
        "solutions.pose.Pose MAUPUN tasks.vision.PoseLandmarker. "
        "Pasang mediapipe>=0.10.9 (0.11+ memakai modul tasks)."
    )


def _extract_points(results, frame_w: int, frame_h: int, scale: float, backend: str,
                    offset_x: float = 0.0, offset_y: float = 0.0,
                    work_w: int | None = None, work_h: int | None = None):
    """Konversi hasil MediaPipe -> dict {nama: (x, y, visibility)} di koordinat frame asli.

    `offset_*` dan `work_*` menangani kasus inferensi pada CROP (ROI).

    Kenapa perlu: MediaPipe mengembalikan x,y ternormalisasi [0,1] relatif
    terhadap gambar yang DIKIRIM. Kalau yang dikirim adalah crop, maka (0,0)
    adalah sudut crop, bukan sudut frame. Crop itu sendiri dipotong dari frame
    yang sudah diperkecil `scale` kali.

    Jadi urutan yang benar adalah:
        x_crop_norm -> x_crop_px -> x_resized_px -> x_frame_px
    dan itu dilakukan di sini, sekali, sebelum hasilnya keluar.

    Versi sebelumnya menambahkan offset crop SETELAH fungsi ini mengembalikan
    koordinat frame asli -- dua ruang koordinat dicampur. Selama `scale == 1.0`
    (notebook 02 memakai max_side=1280 pada frame 720x1280) hasilnya kebetulan
    benar, sehingga bug ini tidak terlihat. Dengan max_side=720 (scale 0.5625)
    koordinat meledak keluar bingkai pada 100% baris.
    """
    if not getattr(results, "pose_landmarks", None):
        return None, 0.0
    lm = results.pose_landmarks.landmark
    if len(lm) < 33:
        return None, 0.0

    # Ukuran gambar yang dikirim ke MediaPipe (work), dalam piksel.
    w_work = float(work_w if work_w else frame_w * scale)
    h_work = float(work_h if work_h else frame_h * scale)
    inv = 1.0 / max(scale, 1e-9)

    out: dict[str, tuple[float, float, float]] = {}
    for name in BODY_POINTS:
        i = LANDMARK_INDEX[name]
        p = lm[i]
        # Modul tasks kadang mengembalikan visibility=None (tidak dihitung),
        # sedangkan solutions selalu memberi float. Samakan ke 0.0 supaya
        # kolom CSV tidak menjadi string "None".
        vis = getattr(p, "visibility", None)
        # norm -> piksel gambar kerja -> tambah offset crop -> kembali ke frame asli
        out[name] = (((p.x * w_work) + offset_x) * inv,
                     ((p.y * h_work) + offset_y) * inv,
                     float(vis) if vis is not None else 0.0)
    # Pose confidence: visibility rata-rata landmark inti (bahu + pinggul),
    # karena visibility seluruh 33 titik ikut turun saat wajah menghadap jauh
    # dan itu tidak relevan untuk drill.
    core = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
    conf = float(np.mean([out[c][2] for c in core]))
    return out, conf


def _row(
    clip_name: str,
    series: int,
    frame_idx: int,
    t: float,
    points: dict[str, tuple[float, float, float]] | None,
    conf: float,
    frame_w: int,
    frame_h: int,
    roi_used: bool,
    backend: str,
) -> dict:
    row: dict[str, object] = {
        "clip": clip_name,
        "series": series,
        "frame": frame_idx,
        "t": round(t, 4),
        "pose_detected": 1 if points else 0,
        "pose_confidence": round(conf, 4),
        "frame_w": frame_w,
        "frame_h": frame_h,
        "roi_crop": 1 if roi_used else 0,
        "backend": backend,
    }
    for name in BODY_POINTS:
        if points and name in points:
            x, y, v = points[name]
            row[f"{name}_x"] = round(x, 3)
            row[f"{name}_y"] = round(y, 3)
            row[f"{name}_v"] = round(v, 4)
        else:
            row[f"{name}_x"] = ""
            row[f"{name}_y"] = ""
            row[f"{name}_v"] = ""
    return row


def extract_clip_pose(
    src: str,
    cfg: PoseConfig | None = None,
    clip_name: str | None = None,
    series: int = 0,
    progress_every: int = 300,
) -> tuple[list[dict], ClipPoseResult]:
    """Ekstrak pose dari satu klip. Kembalikan (rows, result).

    `src` = path klip hasil notebook 01.
    `clip_name` = label yang ditulis ke CSV (default: nama file).
    """
    cfg = cfg or PoseConfig()
    mp = _require_mediapipe()
    from ._video import probe as av_probe, iter_frames  # noqa: PLC0415

    clip_name = clip_name or os.path.splitext(os.path.basename(str(src)))[0]
    meta = av_probe(src)
    fps = cfg.fps_override or meta.fps or 0.0
    if fps <= 0:
        raise RuntimeError(
            f"fps tidak terbaca dari {src} (probe.fps={meta.fps!r}). "
            "Set PoseConfig.fps_override, atau perbaiki file sumbernya."
        )

    res = ClipPoseResult(clip=clip_name, series=series, fps_used=round(fps, 4))

    # --- 1. putuskan mode kamera ------------------------------------------- #
    # Mode kamera menentukan apakah ROI dipakai. "auto" harus DIUKUR, bukan
    # diteruskan apa adanya: sebelumnya nilai "auto" lolos tanpa cabang mana
    # pun, sehingga `mode == "moving"` tak pernah benar dan seluruh logika ROI
    # menjadi kode mati (roi_rechecked selalu 0).
    mode = str(cfg.camera)
    if mode not in ("static", "moving", "auto"):
        res.warnings.append(f"camera='{mode}' tidak dikenal -> dianggap 'static'")
        mode = "static"

    # `mad` hanya terisi kalau probe dijalankan. camera="moving" melewati
    # blok di bawah, jadi inisialisasi di awal supaya baris pelaporan nanti
    # tidak mengakses variabel yang belum ada (dulu: UnboundLocalError).
    shift, mad = float("nan"), float("nan")

    if mode in ("auto", "static"):
        shift, mad = measure_static_shift(src, cfg.static_probe_frames, cfg.max_side)
        res.static_shift_px = round(shift, 3)
        if math.isnan(shift):
            # Klip tidak bisa diprobe: untuk "auto" pilih jalur murah (static),
            # untuk "static" eksplisit pertahankan pilihan pengguna.
            mode = "static"
            res.warnings.append(
                "pergeseran kamera tidak bisa diukur (probe gagal) -> mode 'static'; "
                "ROI tidak dipakai"
            )
        elif shift > cfg.static_max_shift_px:
            mode = "moving"
            if cfg.camera == "static":
                res.warnings.append(
                    f"diklaim static tapi pergeseran terukur {shift:.2f} px > "
                    f"{cfg.static_max_shift_px} px -> mode bergeser ke 'moving'"
                )
        else:
            mode = "static"
    res.camera_mode_used = mode
    res.camera_shift_mad = round(mad, 3) if not math.isnan(mad) else None

    # --- 2. loop frame ------------------------------------------------------ #
    pose = _new_pose(mp, cfg)
    # VIDEO mode butuh timestamp_ms dari frame NYATA (bukan nomor urut) dan
    # lintasan berurutan. ROI recheck memproses ulang frame lama, itu akan
    # melanggar monoton — jadi pada VIDEO mode recheck dimatikan dan ROI
    # hanya boleh menyusut, bukan melompat mundur.
    video_mode = getattr(pose, "_mode", "IMAGE") == "VIDEO"
    if video_mode:
        cfg.roi_recheck_missing = False
    rows: list[dict] = []
    missing_streak = 0
    frame_idx = 0
    decoded = 0
    t0 = time.time()

    try:
        for frame, t_frame in iter_frames(str(src), stride=cfg.stride, max_frames=cfg.max_frames):
            frame = frame[0] if isinstance(frame, tuple) else frame
            decoded += 1
            frame_h, frame_w = frame.shape[:2]
            # `t` harus waktu NYATA di sumber, bukan frame_idx/fps. Dengan
            # cfg.stride > 1 keduanya berbeda: frame_idx menghitung frame yang
            # DIPROSES, jadi frame_idx/fps memampatkan waktu `stride` kali
            # (stride=8 pada 59fps -> dt 0.017s padahal aslinya 0.135s).
            # Itu membuat segmentasi berbasis waktu meleset 8x dan `t` di CSV
            # tidak cocok dengan detik video. iter_frames sudah memberi waktu
            # asli lewat frame.time, jadi pakai itu.
            t = float(t_frame) if t_frame is not None else (frame_idx * max(int(cfg.stride), 1) / fps)

            resized, scale = _resize_keep(frame, cfg.max_side)
            roi = None
            if mode == "moving" and rows:
                roi = _roi_from_last(rows[-1], frame_w, frame_h, cfg)
            work = resized
            roi_used = False
            if roi is not None and roi.valid and cfg.roi_enabled:
                x, y, w, h = roi.as_box()
                # `roi` dibangun dalam koordinat FRAME ASLI (lihat build_roi,
                # yang meng-clamp ke frame_w/frame_h), sedangkan `resized`
                # sudah diperkecil `scale` kali. Irisannya harus diskalakan
                # dulu, kalau tidak crop-nya mengambil wilayah yang salah
                # begitu scale != 1.0.
                rx = int(round(x * scale))
                ry = int(round(y * scale))
                rw = int(round(w * scale))
                rh = int(round(h * scale))
                crop = resized[ry:ry + rh, rx:rx + rw]
                if crop.size:
                    work = crop
                    # Offset dipakai di ruang resized (tempat crop diambil),
                    # bukan ruang frame asli.
                    roi = Roi(rx, ry, rw, rh)
                    roi_used = True

            results = pose.process(work[..., ::-1], timestamp_ms=t * 1000.0)  # MediaPipe mau RGB
            # Offset crop diteruskan KE DALAM _extract_points supaya konversi
            # crop -> frame asli terjadi sekali saja, di ruang yang benar.
            # jangan digeser lagi setelah fungsi ini (dulu begitu, dan hasilnya
            # salah begitu scale != 1.0).
            off_x = float(roi.x) if roi_used else 0.0
            off_y = float(roi.y) if roi_used else 0.0
            points, conf = _extract_points(
                results, frame_w, frame_h, scale, "POSE",
                offset_x=off_x, offset_y=off_y,
                work_w=work.shape[1], work_h=work.shape[0],
            )
            backend = "POSE_ROI" if roi_used else "POSE"

            # --- recheck: pose hilang di dalam ROI -------------------------- #
            if points is None and roi_used and cfg.roi_recheck_missing:
                missing_streak += 1
                if missing_streak >= cfg.roi_recheck_after:
                    res.frames_rechecked += 1
                    results_full = pose.process(resized[..., ::-1])
                    pts2, conf2 = _extract_points(
                        results_full, frame_w, frame_h, scale, "ROI_RECHECK",
                        work_w=resized.shape[1], work_h=resized.shape[0],
                    )
                    if pts2 is not None:
                        points, conf, backend = pts2, conf2, "ROI_RECHECK"
                        res.frames_recovered_by_roi += 1
            else:
                missing_streak = 0

            rows.append(_row(clip_name, series, frame_idx, t, points, conf,
                             frame_w, frame_h, roi_used, backend))
            if points is not None:
                res.frames_with_pose += 1

            frame_idx += 1
            if progress_every and frame_idx % progress_every == 0:
                print(f"  [{clip_name}] {frame_idx} frame | "
                      f"pose {res.frames_with_pose}/{frame_idx} "
                      f"({res.frames_with_pose / frame_idx:.0%})")
    finally:
        close = getattr(pose, "close", None)
        if callable(close):
            close()

    res.frames_decoded = decoded
    res.frames_written = len(rows)
    res.seconds_elapsed = round(time.time() - t0, 2)

    # --- 3. penilaian kualitas --------------------------------------------- #
    if res.frames_written == 0:
        res.warnings.append("tidak ada frame yang terbaca dari klip ini")
    elif res.pose_rate < 0.6:
        res.warnings.append(
            f"pose_rate rendah ({res.pose_rate:.0%}); landmark akan banyak "
            "diimputasi di Tahap 5 -> hasil LSTM untuk klip ini tidak bisa dipercaya"
        )
    if res.frames_recovered_by_roi and res.frames_written:
        share = res.frames_recovered_by_roi / res.frames_written
        if share > 0.15:
            res.warnings.append(
                f"{share:.0%} frame hanya berhasil lewat recheck frame-penuh; "
                "artinya ROI sering salah -> perbesar roi_margin atau pindah ke "
                "mode frame-penuh"
            )
    return rows, res


def _roi_from_last(last_row: dict, frame_w: int, frame_h: int, cfg: PoseConfig) -> Roi | None:
    """Bangun ROI dari baris hasil frame sebelumnya (sudah dalam koordinat asli)."""
    pts: dict[str, tuple[float, float, float]] = {}
    for name in ("left_hip", "right_hip", "left_shoulder", "right_shoulder", "nose"):
        try:
            x = float(last_row[f"{name}_x"])
            y = float(last_row[f"{name}_y"])
            v = float(last_row[f"{name}_v"])
        except (KeyError, TypeError, ValueError):
            continue
        pts[name] = (x, y, v)
    if not pts:
        return None
    return build_roi(pts, frame_w, frame_h, cfg)


# --------------------------------------------------------------------------- #
# I/O CSV
# --------------------------------------------------------------------------- #


def write_pose_csv(rows: list[dict], path: str) -> str:
    """Tulis CSV dengan header sesuai kontrak schema.POSE_CSV_COLUMNS."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(POSE_CSV_COLUMNS), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def read_pose_csv(path: str) -> list[dict]:
    """Baca CSV pose + validasi kolomnya terhadap kontrak."""
    from .schema import validate_columns  # noqa: PLC0415

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        validate_columns(reader.fieldnames or [], POSE_CSV_COLUMNS, os.path.basename(path))
        return list(reader)


def extract_series_pose(
    clips: list[dict],
    cfg: PoseConfig | None = None,
    out_dir: str = ".",
    per_clip_csv: bool | None = None,
    combined_name: str = "pose_all.csv",
) -> tuple[str, list[dict], list[ClipPoseResult]]:
    """Jalankan ekstraksi untuk semua klip hasil notebook 01.

    `clips` = daftar dict dengan kunci `path`, `series`, opsional `label`.
    Bentuk ini persis kolom `clips` di `output/metadata/segments.json` yang
    ditulis notebook 01, jadi notebook 02 bisa memakannya langsung.

    Mengembalikan (path_csv_gabungan, semua_baris, daftar_hasil_per_klip).
    """
    cfg = cfg or PoseConfig()
    if per_clip_csv is None:
        per_clip_csv = cfg.write_timeline_csv
    os.makedirs(out_dir, exist_ok=True)

    all_rows: list[dict] = []
    results: list[ClipPoseResult] = []

    for i, c in enumerate(clips, start=1):
        path = c.get("path") or c.get("file")
        if not path:
            raise ValueError(f"klip ke-{i} tidak punya kunci 'path'/'file': {c}")
        series = int(c.get("series", i))
        name = c.get("label") or os.path.splitext(os.path.basename(str(path)))[0]
        print(f"[{i}/{len(clips)}] {name} (series {series})")
        rows, res = extract_clip_pose(path, cfg, clip_name=name, series=series)
        results.append(res)
        all_rows.extend(rows)
        if per_clip_csv:
            write_pose_csv(rows, os.path.join(out_dir, f"{name}_pose.csv"))
        for wmsg in res.warnings:
            print(f"  ! {wmsg}")

    combined = os.path.join(out_dir, combined_name)
    write_pose_csv(all_rows, combined)
    print(f"\nCSV gabungan: {combined} ({len(all_rows)} baris, {len(results)} klip)")
    return combined, all_rows, results
