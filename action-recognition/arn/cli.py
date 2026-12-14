"""CLI `arn` — prediksi aksi manusia dari video apa pun."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from . import io as vio
from .aggregate import VideoVerdict
from .engine import Engine, PredictConfig
from .registry import CAPABILITY_TABLE, LABEL_PRESETS, REGISTRY, model_table


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="arn",
        description="Human action recognition untuk video apa pun "
                    "(container/codec/label bebas).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "contoh:\n"
            "  arn predict video.mp4\n"
            "  arn predict rec.webm --model videomae-ssv2 --max-windows 48\n"
            "  arn predict live.mp4 --zero-shot --label-preset surveillance\n"
            "  arn predict clip.mkv --labels 'squat,push up,plank'\n"
            "  arn predict long.mp4 --start 120 --end 300 --render out.mp4\n"
            "  arn predict https://youtu.be/xxx --model videomae-kinetics-400\n"
            "  arn probe video.avi\n"
            "  arn models / arn labels / arn doctor\n"
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("predict", help="prediksi aksi dari satu/lebih video")
    pp.add_argument("sources", nargs="+", help="path lokal, URL file, atau URL halaman")
    pp.add_argument("--model", default="videomae-kinetics-400",
                    help=f"key model: {', '.join(REGISTRY)}")
    pp.add_argument("--labels", default=None,
                    help="daftar label dipisah koma (otomatis zero-shot)")
    pp.add_argument("--label-preset", default=None,
                    help=f"preset label: {', '.join(sorted(LABEL_PRESETS))}")
    pp.add_argument("--zero-shot", action="store_true",
                    help="paksa X-CLIP zero-shot (label dari teks)")
    pp.add_argument("--prompt", default=None,
                    help="prompt bebas untuk model generatif (qwen25vl)")
    pp.add_argument("--checkpoint", default=None,
                    help="path .pth (JHMDB EfficientNet+BiLSTM) atau .pt TorchScript")
    pp.add_argument("--clip", type=float, default=None,
                    help="panjang window detik (default dari model, mis. 2.0)")
    pp.add_argument("--stride", type=float, default=None,
                    help="jarak antar window detik (default 50%% clip)")
    pp.add_argument("--max-windows", type=int, default=32,
                    help="plafon jumlah window untuk video panjang (default 32)")
    pp.add_argument("--coverage", type=float, default=1.0,
                    help="fraksi durasi yang dianalisis, 0-1 (default 1.0)")
    pp.add_argument("--start", type=float, default=0.0, help="mulai analisis (detik)")
    pp.add_argument("--end", type=float, default=None, help="akhir analisis (detik)")
    pp.add_argument("--top-k", type=int, default=5, help="jumlah label ditampilkan")
    pp.add_argument("--batch-size", type=int, default=4)
    pp.add_argument("--device", default="auto", help="auto|cpu|cuda|mps")
    pp.add_argument("--threads", type=int, default=None,
                    help="thread CPU torch (default auto)")
    pp.add_argument("--image-size", type=int, default=None,
                    help="override ukuran input model (default dari model)")
    pp.add_argument("--peak-weight", type=float, default=0.5,
                    help="0=mean antar window, 1=peak (default 0.5)")
    pp.add_argument("--json", dest="json_out", default=None,
                    help="tulis hasil JSON ke path ('-' = stdout)")
    pp.add_argument("--render", dest="render", default=None,
                    help="tulis video anotasi ke path")
    pp.add_argument("--sheet", dest="sheet", default=None,
                    help="tulis contact-sheet JPG ke path")
    pp.add_argument("--quiet", action="store_true", help="hanya hasil akhir")
    pp.add_argument("--no-timeline", action="store_true",
                    help="jangan cetak timeline ASCII")

    pb = sub.add_parser("probe", help="tampilkan metadata video + rencana window")
    pb.add_argument("sources", nargs="+")
    pb.add_argument("--clip", type=float, default=2.0)
    pb.add_argument("--json", dest="json_out", default=None)

    sub.add_parser("models", help="daftar model yang didukung")
    sub.add_parser("labels", help="daftar preset label")
    sub.add_parser("capabilities", help="tabel kemampuan format/kasus")
    sub.add_parser("doctor", help="cek dependency & backend yang siap")
    return p


# --------------------------------------------------------------------------- #


def cmd_models(args) -> int:
    print(model_table())
    return 0


def cmd_labels(args) -> int:
    for name, labels in LABEL_PRESETS.items():
        print(f"\n[{name}] ({len(labels)} label)")
        for l in labels:
            print(f"  - {l}")
    return 0


def cmd_capabilities(args) -> int:
    print(CAPABILITY_TABLE)
    return 0


def cmd_probe(args) -> int:
    out = []
    for src in args.sources:
        try:
            local = vio.resolve_source(src)
            meta = vio.probe(local)
        except Exception as exc:
            print(f"[arn] GAGAL {src}: {type(exc).__name__}: {exc}")
            continue
        from .windows import plan_windows

        wins = plan_windows(meta.duration, clip_duration=args.clip)
        d = meta.as_dict()
        d["planned_windows"] = len(wins)
        d["local_path"] = local if local != src else None
        out.append(d)
        print(f"\n{src}")
        for k, v in d.items():
            if v not in (None, "", 0, 0.0):
                print(f"  {k:16} {v}")
        print(f"  {'window[0]':16} {wins[0][0]:.2f} - {wins[0][1]:.2f} s")
        if len(wins) > 1:
            print(f"  {'window[-1]':16} {wins[-1][0]:.2f} - {wins[-1][1]:.2f} s")
    if args.json_out:
        data = json.dumps(out, indent=2, ensure_ascii=False)
        if args.json_out == "-":
            print(data)
        else:
            with open(args.json_out, "w", encoding="utf-8") as f:
                f.write(data)
    return 0


def cmd_doctor(args) -> int:
    rows = []

    def add(name, ok, detail=""):
        rows.append((name, "OK" if ok else "MISSING", detail))

    import shutil as sh

    for mod, hint in [
        ("numpy", "pip install numpy"),
        ("PIL", "pip install pillow"),
        ("av", "pip install av"),
        ("torch", "pip install torch torchvision (pytorch.org/whl/cpu)"),
        ("transformers", "pip install transformers"),
        ("torchvision", "pip install torchvision"),
        ("gradio", "pip install gradio  (opsional, untuk UI web)"),
        ("yt_dlp", "pip install yt-dlp  (opsional, URL halaman)"),
    ]:
        try:
            import importlib

            m = importlib.import_module(mod)
            add(mod, True, getattr(m, "__version__", ""))
        except Exception:
            add(mod, False, hint)

    add("ffmpeg", bool(sh.which("ffmpeg")), sh.which("ffmpeg") or "apt install ffmpeg")
    add("ffprobe", bool(sh.which("ffprobe")), sh.which("ffprobe") or "apt install ffmpeg")
    try:
        from .render import find_font

        f = find_font()
        add("font", bool(f), f or "font tidak ditemukan (overlay pakai drawbox)")
    except Exception:
        add("font", False, "render module error")

    try:
        import torch

        add("cuda", torch.cuda.is_available(),
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
        add("cpu_threads", torch.get_num_threads() > 0, str(torch.get_num_threads()))
    except Exception:
        pass

    w = max(len(r[0]) for r in rows)
    print(f"{'komponen'.ljust(w)}  status   detail")
    print("-" * (w + 40))
    for n, s, d in rows:
        print(f"{n.ljust(w)}  {s:<8} {d}")
    blocked = [r for r in rows if r[1] != "OK" and not r[0] in
               ("gradio", "yt_dlp", "cuda", "font")]
    print()
    if blocked:
        print("HALANGAN:", ", ".join(r[0] for r in blocked))
        return 1
    print("Semua dependency inti siap.")
    return 0


# --------------------------------------------------------------------------- #


def _fmt_verdict(v: VideoVerdict, top_k: int, show_timeline: bool, width_label: int = 30) -> str:
    lines = []
    lines.append("")
    lines.append(f"VIDEO   : {v.source}")
    lines.append(f"DURASI  : {v.duration:.2f} s   |   window dianalisis: {len(v.windows)}")
    infer = v.extra.get("inference", {})
    if infer:
        lines.append(
            f"WAKTU   : inferensi {infer.get('seconds')}s "
            f"({infer.get('seconds_per_window')}s/window)"
        )
    lines.append("")
    lab, dur, total = v.dominant_label()
    share = (dur / total * 100.0) if total else 0.0
    lines.append(f"AKSI DOMINAN : {lab}   ({share:.0f}% durasi, keyakinan {v.confidence})")
    lines.append(f"SKOR GLOBAL  : {v.label} {v.prob * 100:.1f}%")
    if v.caution:
        lines.append(f"CATATAN      : {v.caution}")
    lines.append("")
    lines.append(f"Top-{min(top_k, len(v.global_top))} (mean+peak antar window):")
    for i, (name, p) in enumerate(v.global_top[:top_k], 1):
        bar = "#" * int(round(p * 40))
        lines.append(f"  {i}. {name.ljust(width_label)} {p * 100:6.2f}%  {bar}")
    if v.extra.get("free_text"):
        lines.append("")
        lines.append(f"TEKS BEBAS (VLM): {v.extra['free_text']}")
    if show_timeline and v.segments:
        from .render import timeline_text

        lines.append("")
        lines.append("TIMELINE:")
        lines.append(timeline_text(v))
    lines.append("")
    return "\n".join(lines)


def cmd_predict(args) -> int:
    if args.threads:
        import torch

        torch.set_num_threads(int(args.threads))

    cfg = PredictConfig(
        model=args.model,
        device=args.device,
        labels=[s for s in args.labels.split(",")] if args.labels else None,
        label_preset=args.label_preset,
        clip=args.clip,
        stride=args.stride,
        max_windows=args.max_windows,
        coverage=args.coverage,
        top_k=args.top_k,
        batch_size=args.batch_size,
        checkpoint=args.checkpoint,
        prompt=args.prompt,
        image_size=args.image_size,
        peak_weight=args.peak_weight,
        zero_shot=args.zero_shot,
        start=args.start,
        end=args.end,
    )

    try:
        engine = Engine(cfg)
    except Exception as exc:
        print(f"[arn] konfigurasi gagal: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    try:
        engine.load(quiet=args.quiet)
    except Exception as exc:
        print(f"[arn] gagal memuat model: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3

    results = []
    rc = 0
    for src in args.sources:
        t0 = time.time()
        try:
            verdict, meta = engine.predict(src)
        except Exception as exc:
            print(f"[arn] GAGAL {src}: {type(exc).__name__}: {exc}", file=sys.stderr)
            rc = 4
            continue

        if not args.quiet:
            print(_fmt_verdict(verdict, args.top_k, not args.no_timeline))

        payload = {
            "source": src,
            "model": {
                **engine.info,
                "labels_used": engine.labels if len(engine.labels) <= 50 else "(dipotong)",
            },
            "video": meta.as_dict(),
            "verdict": {
                "label": verdict.label,
                "prob": round(verdict.prob, 4),
                "confidence": verdict.confidence,
                "caution": verdict.caution,
                "dominant": {
                    "label": verdict.dominant_label()[0],
                    "seconds": round(verdict.dominant_label()[1], 3),
                },
                "top": [{"label": l, "prob": round(float(p), 4)}
                        for l, p in verdict.global_top],
                "peak": [{"label": l, "prob": round(float(p), 4)}
                          for l, p in verdict.peak_top],
            },
            "segments": [s.as_dict() for s in verdict.segments],
            "windows": [w.as_dict() for w in verdict.windows],
            "extra": verdict.extra,
            "elapsed_s": round(time.time() - t0, 2),
        }

        if args.render:
            from .render import render_video

            out = args.render
            if len(args.sources) > 1:
                base, ext = os.path.splitext(args.render)
                out = f"{base}_{os.path.splitext(os.path.basename(src))[0]}{ext or '.mp4'}"
            try:
                render_video(vio.resolve_source(src), verdict, out)
                payload["render"] = out
                print(f"[arn] video anotasi: {out}")
            except Exception as exc:
                payload["render_error"] = f"{type(exc).__name__}: {exc}"
                print(f"[arn] render gagal: {exc}", file=sys.stderr)

        if args.sheet:
            from .render import render_contact_sheet

            out = args.sheet
            if len(args.sources) > 1:
                base, ext = os.path.splitext(args.sheet)
                out = f"{base}_{os.path.splitext(os.path.basename(src))[0]}{ext or '.jpg'}"
            got = render_contact_sheet(vio.resolve_source(src), verdict, out)
            if got:
                payload["sheet"] = got
                print(f"[arn] contact sheet: {got}")

        results.append(payload)

    if args.json_out:
        data = json.dumps(results if len(results) != 1 else results[0],
                          indent=2, ensure_ascii=False)
        if args.json_out == "-":
            print(data)
        else:
            with open(args.json_out, "w", encoding="utf-8") as f:
                f.write(data)
            print(f"[arn] JSON: {args.json_out}")

    return rc


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {
        "predict": cmd_predict,
        "probe": cmd_probe,
        "models": cmd_models,
        "labels": cmd_labels,
        "capabilities": cmd_capabilities,
        "doctor": cmd_doctor,
    }
    try:
        return handlers[args.cmd](args)
    except KeyboardInterrupt:
        print("\n[arn] dibatalkan", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
