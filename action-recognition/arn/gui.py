"""UI Gradio (opsional) untuk arn — drag video apa pun, pilih model, lihat timeline."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time

from . import io as vio
from .engine import Engine, PredictConfig
from .registry import LABEL_PRESETS, REGISTRY, model_table

MODEL_CHOICES = [f"{k}  —  {v.note}" for k, v in REGISTRY.items()]


def _key_from_choice(choice: str) -> str:
    return choice.split("  —  ")[0].strip()


def build_app(engine_cfg: dict | None = None):
    import gradio as gr

    engine_cfg = dict(engine_cfg or {})
    state = {"engine": None, "cfg_key": None}

    def _engine_for(model_key: str, device: str, checkpoint: str | None,
                    clip: float, stride: float, max_windows: int,
                    labels_raw: str, preset: str, prompt: str):
        labels = [s.strip() for s in labels_raw.split(",") if s.strip()] if labels_raw else None
        cfg = PredictConfig(
            model=model_key, device=device, labels=labels,
            label_preset=preset or None, checkpoint=checkpoint or None,
            prompt=prompt or None, max_windows=int(max_windows),
            clip=clip or None, stride=stride or None,
        )
        key = json.dumps({
            "m": model_key, "d": device, "c": checkpoint, "l": labels,
            "p": preset, "pr": prompt, "w": max_windows, "cl": clip, "st": stride,
        }, sort_keys=True)
        if state["engine"] is None or state["cfg_key"] != key:
            eng = Engine(cfg)
            eng.load(quiet=True)
            state["engine"], state["cfg_key"] = eng, key
        return state["engine"]

    def predict(video, model_choice, device, checkpoint, clip, stride, max_windows,
                labels_raw, preset, prompt, top_k, do_render):
        if not video:
            return "Upload/pilih video dulu.", None, None, None
        try:
            eng = _engine_for(_key_from_choice(model_choice), device, checkpoint,
                              float(clip or 0), float(stride or 0), int(max_windows),
                              labels_raw, preset, prompt)
        except Exception as exc:
            return f"Gagal memuat model: `{type(exc).__name__}: {exc}`", None, None, None

        t0 = time.time()
        try:
            verdict, meta = eng.predict(video)
        except Exception as exc:
            return f"Gagal memproses video: `{type(exc).__name__}: {exc}`", None, None, None

        lab, dur, total = verdict.dominant_label()
        lines = [
            f"### {verdict.label} — {verdict.prob * 100:.1f}%  ·  keyakinan **{verdict.confidence}**",
            f"**Aksi dominan:** `{lab}` ({dur:.1f}s dari {total:.1f}s)",
        ]
        if verdict.caution:
            lines.append(f"⚠️ {verdict.caution}")
        lines.append("")
        lines.append("| # | label | probabilitas |")
        lines.append("|---|---|---|")
        for i, (name, p) in enumerate(verdict.global_top[: int(top_k)], 1):
            lines.append(f"| {i} | {name} | {p * 100:.2f}% |")
        if verdict.segments:
            lines.append("")
            lines.append("| mulai | selesai | aksi | prob | window |")
            lines.append("|---|---|---|---|---|")
            for s in verdict.segments:
                lines.append(f"| {s.start:.2f}s | {s.end:.2f}s | **{s.label}** | "
                              f"{s.prob * 100:.0f}% | {s.n_windows} |")
        lines.append("")
        lines.append(
            f"vidio: {meta.width}x{meta.height} @ {meta.fps:.1f}fps · "
            f"{meta.duration:.1f}s · {meta.codec}/{meta.container} · "
            f"window {len(verdict.windows)} · total {time.time() - t0:.1f}s"
        )
        if verdict.extra.get("free_text"):
            lines.append("")
            lines.append(f"**Deskripsi model:** {verdict.extra['free_text']}")

        render_path = None
        if do_render:
            try:
                from .render import render_video

                out = os.path.join(tempfile.mkdtemp(prefix="arn-ui-"),
                                   "annotated.mp4")
                render_video(vio.resolve_source(video), verdict, out)
                render_path = out
            except Exception as exc:
                lines.append(f"\n_render overlay gagal: {exc}_")

        probs = {name: float(p) for name, p in verdict.global_top}
        return "\n".join(lines), verdict.segments and _timeline_json(verdict), render_path, probs

    def _timeline_json(v):
        return json.dumps([s.as_dict() for s in v.segments], indent=2)

    with gr.Blocks(title="ARN — Action Recognition (video apa pun)") as app:
        gr.Markdown(
            "# Human Action Recognition\n"
            "Ekstensi demo JHMDB: **format video apa pun** (mkv/webm/avi/mp4/url), "
            "**label apa pun** (zero-shot), **durasi apa pun** (window bergerak)."
        )
        with gr.Row():
            with gr.Column(scale=1):
                video_in = gr.Video(label="Video uji (drag & drop)")
                model_in = gr.Dropdown(MODEL_CHOICES, value=MODEL_CHOICES[0],
                                       label="Model")
                with gr.Row():
                    device_in = gr.Dropdown(["auto", "cpu", "cuda", "mps"], value="auto",
                                            label="Device")
                    topk_in = gr.Slider(1, 20, value=5, step=1, label="Top-K")
                with gr.Accordion("Label & prompt (untuk zero-shot / VLM)", open=False):
                    labels_in = gr.Textbox(label="Label dipisah koma", lines=2,
                                           placeholder="squat, push up, plank")
                    preset_in = gr.Dropdown([""] + sorted(LABEL_PRESETS), value="",
                                            label="atau preset")
                    prompt_in = gr.Textbox(label="Prompt bebas (VLM)", lines=2)
                with gr.Accordion("Window & model kustom", open=False):
                    clip_in = gr.Number(value=0, label="Panjang window (detik, 0=auto)")
                    stride_in = gr.Number(value=0, label="Stride (detik, 0=auto)")
                    maxw_in = gr.Slider(1, 200, value=32, step=1,
                                        label="Maks window (video panjang)")
                    ckpt_in = gr.File(label="Checkpoint (.pth / .pt / .npz)",
                                      file_types=[".pth", ".pt", ".npz"])
                render_in = gr.Checkbox(label="Render video anotasi", value=False)
                go = gr.Button("Prediksi", variant="primary")
            with gr.Column(scale=1):
                out_md = gr.Markdown("Hasil muncul di sini.")
                out_probs = gr.Label(label="Distribusi probabilitas", num_top_classes=10)
                out_vid = gr.Video(label="Video anotasi", interactive=False)
                out_seg = gr.Code(label="Segmen (JSON)", language="json")
                gr.Markdown("### Daftar model\n" + model_table())

        go.click(predict,
                 [video_in, model_in, device_in, ckpt_in, clip_in, stride_in, maxw_in,
                  labels_in, preset_in, prompt_in, topk_in, render_in],
                 [out_md, out_seg, out_vid, out_probs])
    return app


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="arn-ui", description="UI web arn")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    args = p.parse_args(argv)
    app = build_app()
    app.queue(max_size=16).launch(server_name=args.host, server_port=args.port,
                                  share=args.share, show_error=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
