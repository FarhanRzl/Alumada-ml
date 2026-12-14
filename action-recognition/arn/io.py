"""Format-agnostic video I/O berbasis PyAV (FFmpeg bindings).

Alasan modul ini ada: `cv2.VideoCapture` gagal pada banyak container/codec
(WebM/VP9, AV1, MKV/HEVC, MPEG-TS, FLV, WMV/VC-1, ProRes) dan tidak bisa
membaca URL langsung. PyAV memakai libav* yang sama dengan ffmpeg, jadi
selama ffmpeg bisa decode, modul ini bisa decode.

Kontrak: SEMUA frame keluar sebagai uint8 RGB (T,H,W,3) + timestamp detik.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

# Ekstensi yang kita klaim didukung. Dekode sebenarnya ditentukan ffmpeg,
# daftar ini hanya untuk deteksi awal + pesan error yang jelas.
VIDEO_SUFFIXES = {
    ".mp4", ".m4v", ".mov", ".qt", ".mkv", ".webm", ".avi", ".divx", ".flv",
    ".f4v", ".wmv", ".asf", ".mpg", ".mpeg", ".m2v", ".ts", ".mts", ".m2ts",
    ".3gp", ".3g2", ".ogv", ".rm", ".rmvb", ".vob", ".mxf", ".y4m", ".gif",
    ".dav", ".insv", ".mp2", ".h264", ".h265", ".hevc", ".av1", ".mjp",
}

URL_SCHEMES = ("http://", "https://", "rtsp://", "rtmp://", "s3://", "gs://")


def _av():
    try:
        import av  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - pesan actionable
        raise RuntimeError(
            "PyAV belum terpasang. Jalankan: pip install av"
        ) from exc
    return av


def is_url(src: str | os.PathLike) -> bool:
    return isinstance(src, str) and src.lower().startswith(URL_SCHEMES)


def is_probably_video(src: str | os.PathLike) -> bool:
    if is_url(src):
        return True
    return os.path.splitext(str(src))[1].lower() in VIDEO_SUFFIXES


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #


@dataclass
class VideoMeta:
    source: str
    duration: float = 0.0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    codec: str = "?"
    container: str = "?"
    n_frames_est: int = 0
    rotation: int = 0
    has_audio: bool = False
    probe_method: str = "container"  # container | ffprobe | sequential

    def as_dict(self) -> dict:
        return {
            "source": self.source,
            "duration_s": round(self.duration, 3),
            "fps": round(self.fps, 3),
            "resolution": f"{self.width}x{self.height}",
            "codec": self.codec,
            "container": self.container,
            "n_frames_est": self.n_frames_est,
            "rotation": self.rotation,
            "has_audio": self.has_audio,
            "probe_method": self.probe_method,
        }


def _pick_video_stream(container):
    streams = list(container.streams.video)
    if not streams:
        return None
    # Ambil stream dengan area terbesar (menghindari thumbnail/cover art).
    return max(streams, key=lambda s: (s.width or 0) * (s.height or 0))


def probe(src: str | os.PathLike) -> VideoMeta:
    """Ambil metadata. Urutan: PyAV container -> ffprobe -> dekode sekuensial."""
    av = _av()
    meta = VideoMeta(source=str(src))
    try:
        with av.open(str(src), options={"metadata_errors": "ignore"}) as container:
            meta.container = container.format.name or "?"
            stream = _pick_video_stream(container)
            if stream is None:
                raise RuntimeError(f"tidak ada video stream di {src}")
            meta.width = stream.width or 0
            meta.height = stream.height or 0
            meta.codec = getattr(stream.codec_context, "name", "?") or "?"
            meta.rotation = _rotation_of(stream)
            meta.has_audio = len(container.streams.audio) > 0
            if stream.average_rate:
                meta.fps = float(stream.average_rate)
            if stream.frames:
                meta.n_frames_est = int(stream.frames)
            if stream.duration is not None and stream.time_base is not None:
                meta.duration = float(stream.duration * stream.time_base)
            elif container.duration:
                meta.duration = float(container.duration / av.time_base)
            if meta.duration <= 0 and meta.n_frames_est and meta.fps:
                meta.duration = meta.n_frames_est / meta.fps
            if meta.duration > 0 and not meta.n_frames_est and meta.fps:
                meta.n_frames_est = int(round(meta.duration * meta.fps))
            if meta.duration > 0:
                return meta
    except Exception:
        pass

    ff = _ffprobe(src)
    if ff:
        ff.probe_method = "ffprobe"
        return ff
    return meta


def _rotation_of(stream) -> int:
    try:
        for sd in stream.metadata.get("side_data", []) or []:  # jarang tersedia
            if sd.get("rotation") is not None:
                return int(sd["rotation"])
    except Exception:
        pass
    try:
        rot = stream.metadata.get("rotate")
        if rot is not None:
            return int(rot)
    except Exception:
        pass
    return 0


def _ffprobe(src) -> VideoMeta | None:
    if not shutil.which("ffprobe"):
        return None
    cmd = [
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(src),
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=60, check=True).stdout
    except Exception:
        return None
    import json

    try:
        j = json.loads(out)
    except Exception:
        return None
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), None)
    if not v:
        return None
    dur = float(j.get("format", {}).get("duration") or v.get("duration") or 0.0)
    fps = _parse_rate(v.get("avg_frame_rate") or v.get("r_frame_rate"))
    nb = int(v.get("nb_frames") or 0) or (int(dur * fps) if dur and fps else 0)
    return VideoMeta(
        source=str(src),
        duration=dur,
        fps=fps,
        width=int(v.get("width") or 0),
        height=int(v.get("height") or 0),
        codec=v.get("codec_name") or "?",
        container=j.get("format", {}).get("format_name") or "?",
        n_frames_est=nb,
        has_audio=any(s.get("codec_type") == "audio" for s in j.get("streams", [])),
    )


def _parse_rate(rate: str | None) -> float:
    if not rate:
        return 0.0
    if "/" in rate:
        num, den = rate.split("/")[:2]
        try:
            den_f = float(den)
            return float(num) / den_f if den_f else 0.0
        except (TypeError, ValueError):
            return 0.0
    try:
        return float(rate)
    except ValueError:
        return 0.0


# --------------------------------------------------------------------------- #
# Frame access
# --------------------------------------------------------------------------- #


@dataclass
class FrameBatch:
    """Frame + timestamp untuk satu window temporal."""

    frames: np.ndarray            # (T,H,W,3) uint8 RGB
    times: np.ndarray             # (T,) detik
    start: float = 0.0
    end: float = 0.0
    meta: VideoMeta | None = None
    coverage: float = 1.0         # fraksi frame yang benar-benar terbaca

    def __len__(self) -> int:
        return int(self.frames.shape[0])


def _frame_to_array(frame) -> np.ndarray:
    return frame.to_ndarray(format="rgb24")


def iter_frames(
    src: str | os.PathLike,
    stride: int = 1,
    start: float = 0.0,
    end: float | None = None,
    max_frames: int | None = None,
) -> Iterator[tuple[np.ndarray, float]]:
    """Dekode sekuensial. `stride` = ambil tiap frame ke-N.

    Dipakai sebagai jalur fallback (container tanpa duration/nb_frames) dan
    untuk rendering video anotasi.
    """
    av = _av()
    emitted = 0
    seen = 0
    with av.open(str(src), options={"metadata_errors": "ignore"}) as container:
        stream = _pick_video_stream(container)
        if stream is None:
            raise RuntimeError(f"tidak ada video stream di {src}")
        stream.thread_type = "AUTO"
        if start > 0:
            _seek_seconds(av, container, stream, start)
            # buang frame sebelum titik start (keyframe bisa berada lebih awal)
        for frame in container.decode(stream):
            t = float(frame.time) if frame.time is not None else 0.0
            if t < start:
                continue
            if end is not None and t > end:
                break
            if seen % max(stride, 1) == 0:
                yield _frame_to_array(frame), t
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    return
            seen += 1


def sample_frames(
    src: str | os.PathLike,
    num_frames: int,
    start: float = 0.0,
    end: float | None = None,
) -> FrameBatch:
    """Ambil `num_frames` frame tersebar merata pada rentang [start, end].

    Strategi:
      1. Seek per target timestamp (cepat, tetap benar untuk VFR karena kita
         decode maju sampai pts >= target).
      2. Kalau seek tidak didukung (return tanpa frame yang cocok), fallback
         ke dekode sekuensial + subsample.
    """
    av = _av()
    meta = probe(src)
    total_end = end if end is not None else (meta.duration or 0.0)

    if total_end <= start:
        # Durasi tidak diketahui: dekode sekuensial saja.
        return _sample_sequential(src, num_frames, stride_hint=None)

    targets = np.linspace(start, max(total_end - 1e-3, start), num_frames)

    frames: list[np.ndarray] = []
    times: list[float] = []
    # Toleransi: seek boleh mendarat di keyframe terdekat, tapi kalau frame yang
    # didapat lebih jauh dari ini dari target, seek dianggap tidak bisa dipercaya
    # (kasus nyata: MPEG-TS mengembalikan frame yang sama untuk semua target).
    tol = max(0.75, (total_end - start) / max(num_frames, 1) * 2.0)
    mismatched = 0
    try:
        with av.open(str(src), options={"metadata_errors": "ignore"}) as container:
            stream = _pick_video_stream(container)
            if stream is None:
                raise RuntimeError(f"tidak ada video stream di {src}")
            stream.thread_type = "AUTO"
            for tgt in targets:
                frame = _grab_near(av, container, stream, float(tgt), start)
                if frame is None:
                    mismatched += 1
                    continue
                arr, t = frame
                if abs(t - float(tgt)) > tol:
                    mismatched += 1
                frames.append(arr)
                times.append(t)
            reliable = mismatched <= max(1, int(num_frames * 0.3))
            if len(frames) >= max(2, num_frames // 3) and reliable:
                found = len(frames)
                frames, times = _pad_to(frames, times, num_frames)
                return FrameBatch(np.stack(frames), np.asarray(times),
                                  start=start, end=float(total_end), meta=meta,
                                  coverage=min(found / max(num_frames, 1), 1.0))
    except Exception:
        pass

    # Seek tidak bisa dipercaya -> dekode sekuensial (lambat tapi benar).
    batch = _sample_sequential(src, num_frames, stride_hint=None, meta=meta)
    batch.start, batch.end = start, float(total_end)
    return batch


def _seek_seconds(av, container, stream, seconds: float) -> bool:
    """Seek ke `seconds` detik.

    PENTING: PyAV meminta offset dalam time_base STREAM (bukan detik). Kalau
    salah satuan, libav membulatkan ke belakang dan kita mendapat frame jauh
    sebelum/sesudah target tanpa error apa pun — hasil prediksi jadi salah
    secara diam-diam. Satuan yang benar dihitung di sini.
    """
    sec = max(float(seconds), 0.0)
    try:
        tb = float(stream.time_base) if stream is not None and stream.time_base else None
        offset = int(sec / tb) if tb else int(sec * av.time_base)
        container.seek(offset, stream=stream, backward=True)
        return True
    except Exception:
        try:
            container.seek(int(sec * av.time_base), backward=True)
            return True
        except Exception:
            return False


def _grab_near(av, container, stream, target: float, lower_bound: float):
    """Seek ke keyframe <= target lalu decode maju sampai pts >= target."""
    if not _seek_seconds(av, container, stream, target):
        return None
    best = None
    for frame in container.decode(stream):
        if frame.time is None:
            continue
        t = float(frame.time)
        if t < lower_bound - 1e-6:
            continue
        best = (_frame_to_array(frame), t)
        if t >= target - 1e-3:
            break
    return best


def _pad_to(frames: list[np.ndarray], times: list[float], num_frames: int):
    while len(frames) < num_frames:
        frames.append(frames[-1].copy())
        times.append(times[-1] if times else 0.0)
    if len(frames) > num_frames:
        idx = np.linspace(0, len(frames) - 1, num_frames).round().astype(int)
        frames = [frames[i] for i in idx]
        times = [times[i] for i in idx]
    return frames, times


def _sample_sequential(src, num_frames: int, stride_hint: int | None = None,
                       meta: VideoMeta | None = None) -> FrameBatch:
    meta = meta or probe(src)
    collected: list[np.ndarray] = []
    times: list[float] = []
    cap = max(num_frames * 200, 2000)  # plafon memori dekode
    seen = 0
    for arr, t in iter_frames(src, stride=stride_hint or 1):
        seen += 1
        if len(collected) < cap:
            collected.append(arr)
            times.append(t)
        else:
            # reservoir-ish: ganti slot secara merata
            j = int(seen * num_frames / max(meta.n_frames_est or seen, 1)) % len(collected)
            collected[j] = arr
            times[j] = t
    if not collected:
        raise RuntimeError(f"tidak ada frame yang bisa didekode dari {src}")
    idx = np.linspace(0, len(collected) - 1, min(num_frames, len(collected))).round().astype(int)
    out = [collected[i] for i in idx]
    ts = [times[i] for i in idx]
    found = len(out)
    out, ts = _pad_to(out, ts, num_frames)
    return FrameBatch(np.stack(out), np.asarray(ts), start=0.0,
                      end=float(ts[-1] if ts else 0.0), meta=meta,
                      coverage=min(found / max(num_frames, 1), 1.0))


# --------------------------------------------------------------------------- #
# Sumber non-file: URL langsung, atau platform yang butuh yt-dlp
# --------------------------------------------------------------------------- #


def resolve_source(src: str, workdir: str | None = None) -> str:
    """Kembalikan path lokal atau URL yang bisa dibuka PyAV.

    URL langsung (mp4/webm/m3u8/rtsp) dikembalikan apa adanya. URL halaman
    (YouTube/IG/TikTok/dll) diunduh via yt-dlp kalau tersedia.
    """
    if not is_url(src):
        if not os.path.exists(str(src)):
            raise FileNotFoundError(f"file tidak ditemukan: {src}")
        return str(src)

    lower = src.lower().split("?")[0]
    if any(lower.endswith(ext) for ext in VIDEO_SUFFIXES):
        return src
    if lower.endswith(".m3u8") or lower.endswith(".mpd"):
        return src  # HLS/DASH stream: ffmpeg menangani langsung

    if shutil.which("yt-dlp"):
        workdir = workdir or tempfile.mkdtemp(prefix="arn-dl-")
        out_tmpl = os.path.join(workdir, "%(id)s.%(ext)s")
        cmd = [
            "yt-dlp", "--no-playlist", "--quiet", "--no-warnings",
            "-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/bv*+ba/b",
            "--merge-output-format", "mp4", "-o", out_tmpl, src,
        ]
        subprocess.run(cmd, check=True, timeout=900)
        files = sorted(
            (os.path.join(workdir, f) for f in os.listdir(workdir)),
            key=os.path.getmtime,
        )
        if files:
            return files[-1]
    raise RuntimeError(
        "URL halaman (bukan file video langsung) butuh yt-dlp: pip install yt-dlp"
    )


def ffmpeg_transcode(src: str, dst: str, vcodec: str = "libx264",
                     crf: int = 23, scale: str | None = None,
                     fps: float | None = None) -> str:
    """Transcode/remux — dipakai untuk menyiapkan varian format uji."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-c:v", vcodec]
    if vcodec in ("libx264", "libx265"):
        cmd += ["-crf", str(crf), "-pix_fmt", "yuv420p"]
    if scale:
        cmd += ["-vf", f"scale={scale}"]
    if fps:
        cmd += ["-r", str(fps)]
    cmd += ["-an", dst]
    subprocess.run(cmd, check=True, timeout=900)
    return dst


__all__ = [
    "VIDEO_SUFFIXES", "VideoMeta", "FrameBatch", "is_url", "is_probably_video",
    "probe", "iter_frames", "sample_frames", "resolve_source", "ffmpeg_transcode",
]
