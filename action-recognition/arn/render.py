"""Render keluaran: video anotasi (burned-in overlay) + timeline ASCII.

Video overlay memakai ffmpeg `drawtext` kalau font tersedia, kalau tidak
memakai `drawbox` warna per label. Tidak ada dependency Python tambahan.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

from .aggregate import VideoVerdict

# Palet stabil per label (index by hash label) supaya warna konsisten.
PALETTE = [
    "0x1f77b4", "0xd62728", "0x2ca02c", "0xff7f0e", "0x9467bd",
    "0x8c564b", "0xe377c2", "0x17becf", "0xbcbd22", "0x7f7f7f",
]

FONT_CANDIDATES = [
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/ttf-dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def color_for(label: str) -> str:
    return PALETTE[sum(label.encode()) % len(PALETTE)]


def find_font() -> str | None:
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    try:
        out = subprocess.run(["fc-match", "-f", "%{file}", "sans:bold"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        if out and os.path.exists(out):
            return out
    except Exception:
        pass
    return None


def _escape_text(s: str) -> str:
    # drawtext butuh escape : ' \ %
    for a, b in (("\\", "\\\\"), (":", "\\:"), ("'", "\\'"), ("%", "\\%")):
        s = s.replace(a, b)
    return s


def build_filter(verdict: VideoVerdict, width: int = 0, height: int = 0,
                 show_banner: bool = True, show_segments: bool = True) -> str:
    """Filter chain ffmpeg: banner label global + strip timeline + teks segmen."""
    font = find_font()
    parts: list[str] = []
    fs_banner = max(int((height or 720) * 0.045), 18)
    fs_seg = max(int((height or 720) * 0.035), 14)

    if show_banner and verdict.global_top:
        txt = _escape_text(f"{verdict.label}  {verdict.prob * 100:.1f}%  [{verdict.confidence}]")
        if font:
            parts.append(
                f"drawtext=fontfile='{font}':text='{txt}':x=20:y=20:fontsize={fs_banner}"
                f":fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=12"
            )
        else:
            parts.append("drawbox=x=0:y=0:w=iw:h=60:color=black@0.5:t=fill")

    if show_segments:
        for s in verdict.segments:
            lab = _escape_text(s.label)
            col = color_for(s.label)
            if font:
                parts.append(
                    f"drawtext=fontfile='{font}':text='{lab} {s.prob * 100:.0f}%'"
                    f":x=20:y=h-60:fontsize={fs_seg}:fontcolor=white"
                    f":box=1:boxcolor=black@0.6:boxborderw=8"
                    f":enable='between(t,{s.start:.3f},{s.end:.3f})'"
                )
            parts.append(
                f"drawbox=x=0:y=ih-8:w=iw:h=8:color={col}@0.9:t=fill"
                f":enable='between(t,{s.start:.3f},{s.end:.3f})'"
            )
        # progress bar: satu strip tipis yang bergerak sesuai waktu
        for s in verdict.segments:
            parts.append(
                f"drawbox=x=0:y=ih-6:w=iw:h=6:color={color_for(s.label)}@0.85:t=fill"
                f":enable='between(t,{s.start:.3f},{s.end:.3f})'"
            )
    return ",".join(parts) if parts else "null"


def render_video(src: str, verdict: VideoVerdict, out_path: str,
                 max_seconds: float | None = None, crf: int = 23,
                 scale: int | None = 720) -> str:
    """Bakar overlay ke video. Audio tetap (AAC re-encode kalau perlu)."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg tidak ditemukan di PATH")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0", src],
        capture_output=True, text=True, timeout=60,
    ).stdout.strip().splitlines()
    w = h = 0
    if probe:
        try:
            w, h = (int(x) for x in probe[0].split(",")[:2])
        except Exception:
            w = h = 0
    if scale:
        h = min(h or scale, scale)
        w = int((w or scale) * h / max(h, 1)) if w and h else 0

    vf = build_filter(verdict, w, h)
    if scale:
        vf = f"scale=-2:{scale}," + vf

    cmd = ["ffmpeg", "-y", "-loglevel", "error"]
    if max_seconds:
        cmd += ["-t", f"{max_seconds:.3f}"]
    cmd += ["-i", src, "-vf", vf, "-c:v", "libx264", "-preset", "veryfast",
            "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    audio = _has_audio(src)
    cmd += ["-c:a", "aac", "-b:a", "128k"] if audio else ["-an"]
    cmd += [out_path]
    subprocess.run(cmd, check=True, timeout=3600)
    return out_path


def _has_audio(src: str) -> bool:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=index", "-of", "csv=p=0", src],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip()
        return bool(out)
    except Exception:
        return False


def render_contact_sheet(src: str, verdict: VideoVerdict, out_path: str,
                         n: int = 8) -> str | None:
    """Montase frame kunci + label per segmen (sebagai bukti visual)."""
    if not shutil.which("ffmpeg"):
        return None
    import subprocess as sp

    tmp = tempfile.mkdtemp(prefix="arn-sheet-")
    parts = []
    try:
        for i, s in enumerate(verdict.segments[:n]):
            t = (s.start + s.end) / 2
            p = os.path.join(tmp, f"f{i}.jpg")
            sp.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.3f}",
                    "-i", src, "-frames:v", "1", "-vf", "scale=426:-2", p],
                   check=True, timeout=120)
            parts.append(p)
        if not parts:
            return None
        # tile 4 kolom
        cols = 4
        rows = (len(parts) + cols - 1) // cols
        listfile = os.path.join(tmp, "list.txt")
        with open(listfile, "w") as f:
            for p in parts:
                f.write(f"file '{p}'\n")
        sp.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                "-i", listfile, "-vf", f"tile={cols}x{rows}", "-frames:v", "1",
                out_path], check=True, timeout=300)
        return out_path
    except Exception:
        return None


def timeline_text(verdict: VideoVerdict, width: int = 72) -> str:
    """Timeline ASCII: satu baris per segmen + bar proporsional."""
    if not verdict.segments or verdict.duration <= 0:
        return ""
    total = max(verdict.duration, 1e-6)
    lines = []
    for s in verdict.segments:
        a = int(round(s.start / total * width))
        b = max(int(round(s.end / total * width)), a + 1)
        bar = " " * a + "#" * min(b - a, max(width - a, 1))
        lines.append(
            f"  {s.start:6.2f}s -> {s.end:6.2f}s  |{bar:<{width}}|  "
            f"{s.label} ({s.prob * 100:.0f}%)"
        )
    return "\n".join(lines)


__all__ = ["render_video", "render_contact_sheet", "timeline_text", "build_filter",
           "find_font", "color_for"]
