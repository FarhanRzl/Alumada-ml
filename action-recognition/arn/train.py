"""Latih classifier aksi kustom dari dataset sendiri.

Dua mode:
  head      : backbone beku + head linear (cepat, CPU, puluhan klip cukup)
  finetune  : fine-tune penuh model HF (butuh GPU untuk praktis)

Struktur dataset yang didukung:
  root/<label>/*.mp4|mkv|webm|avi...          (klasifikasi folder)
  manifest.csv dengan kolom `path,label`      (--manifest manifest.csv)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np

VIDEO_EXT = {
    ".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".flv", ".wmv", ".mpg",
    ".mpeg", ".ts", ".m2ts", ".3gp", ".ogv", ".vob", ".mxf", ".gif",
}


# --------------------------------------------------------------------------- #


def discover(root: str | None, manifest: str | None) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    if manifest:
        with open(manifest, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                p = row.get("path") or row.get("file")
                lab = row.get("label") or row.get("class")
                if p and lab:
                    items.append((p, lab.strip()))
    elif root:
        for label in sorted(os.listdir(root)):
            d = os.path.join(root, label)
            if not os.path.isdir(d):
                continue
            for dirpath, _, files in os.walk(d):
                for fn in sorted(files):
                    if os.path.splitext(fn)[1].lower() in VIDEO_EXT:
                        items.append((os.path.join(dirpath, fn), label))
    else:
        raise ValueError("berikan --data atau --manifest")
    if not items:
        raise RuntimeError("tidak ada video ditemukan di dataset")
    return items


def split(items, val_ratio: float, seed: int) -> tuple[list, list]:
    rnd = random.Random(seed)
    by_label: dict[str, list] = {}
    for it in items:
        by_label.setdefault(it[1], []).append(it)
    train, val = [], []
    for lab, group in by_label.items():
        rnd.shuffle(group)
        if len(group) == 1:
            train.extend(group)
            val.extend(group)  # satu sampel: muncul di keduanya, akurasi = sanity check
            continue
        n_val = max(1, int(round(len(group) * val_ratio)))
        val.extend(group[:n_val])
        train.extend(group[n_val:])
    rnd.shuffle(train)
    rnd.shuffle(val)
    return train, val


# --------------------------------------------------------------------------- #


def train_head(items, labels, args, val_items=None) -> dict:
    import torch

    from .embed import Embedder, load_clip

    val_items = val_items if val_items is not None else items

    torch.set_num_threads(args.threads or os.cpu_count() or 4)
    torch.set_grad_enabled(False)
    emb = Embedder(args.backbone, device=args.device, frames=args.frames)
    print(f"[train] backbone {args.backbone} dim={emb.dim} frames={args.frames} "
          f"image_size={emb.image_size}")

    label_index = {l: i for i, l in enumerate(labels)}
    cache: dict[str, np.ndarray] = {}

    def embed_set(pairs):
        X, y = [], []
        for i, (path, lab) in enumerate(pairs, 1):
            if i % 10 == 0 or i == len(pairs):
                print(f"  embedding {i}/{len(pairs)}", flush=True)
            try:
                clip = load_clip(path, emb.frames, cache)
            except Exception as exc:
                print(f"  SKIP {path}: {exc}")
                continue
            X.append(emb.embed_many([clip])[0])
            y.append(label_index[lab])
        if not X:
            raise RuntimeError("tidak ada klip yang berhasil dibaca")
        return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64)

    print("[train] ekstraksi fitur train...")
    Xtr, ytr = embed_set(items)
    Xva, yva = embed_set(val_items)

    # Head linear di atas fitur ternormalisasi (ekuivalen cosine classifier),
    # dilatih dengan Adam + weight decay kecil. Cepat, deterministik (seed).
    torch.manual_seed(args.seed)
    head = torch.nn.Linear(Xtr.shape[1], len(labels))
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
    lossf = torch.nn.CrossEntropyLoss()
    Xtr_t = torch.from_numpy(Xtr)
    ytr_t = torch.from_numpy(ytr)
    Xva_t = torch.from_numpy(Xva)

    best = {"val_acc": -1.0, "state": None, "epoch": -1}
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        head.train()
        perm = torch.randperm(len(Xtr_t))
        total_loss = 0.0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            opt.zero_grad()
            loss = lossf(head(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            total_loss += float(loss) * len(idx)
        head.eval()
        with torch.no_grad():
            val_pred = head(Xva_t).argmax(dim=1)
            val_acc = float((val_pred == torch.from_numpy(yva)).float().mean())
            tr_pred = head(Xtr_t).argmax(dim=1)
            tr_acc = float((tr_pred == ytr_t).float().mean())
        if val_acc >= best["val_acc"]:
            best = {"val_acc": val_acc, "epoch": epoch,
                    "state": {k: v.clone() for k, v in head.state_dict().items()},
                    "train_acc": tr_acc}
        print(f"  epoch {epoch:>3}  loss {total_loss / len(perm):.4f}  "
              f"train_acc {tr_acc:.3f}  val_acc {val_acc:.3f}")

    head.load_state_dict(best["state"])
    head.eval()
    W = head.weight.detach().numpy().astype(np.float32)
    b = head.bias.detach().numpy().astype(np.float32)
    with torch.no_grad():
        val_probs = torch.softmax(head(Xva_t), dim=1).numpy()
    cm = confusion(val_probs.argmax(1), yva, len(labels))

    meta = {
        "type": "linear-head",
        "backbone": args.backbone,
        "frames": emb.frames,
        "image_size": emb.image_size,
        "feature_dim": int(Xtr.shape[1]),
        "labels": labels,
        "train_samples": int(len(Xtr)),
        "val_samples": int(len(Xva)),
        "val_accuracy": round(best["val_acc"], 4),
        "train_accuracy": round(best.get("train_acc", 0.0), 4),
        "best_epoch": best["epoch"],
        "epochs": args.epochs,
        "seconds": round(time.time() - t0, 1),
        "confusion": cm.tolist(),
    }
    return {"weight": W, "bias": b, "meta": meta}


def confusion(pred: np.ndarray, true: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=int)
    for p, t in zip(pred.tolist(), true.tolist()):
        cm[t, p] += 1
    return cm


def train_finetune(items, labels, args, val_items=None) -> dict:
    from transformers import (AutoModelForVideoClassification, Trainer,
                              TrainingArguments)

    import torch

    val_items = val_items if val_items is not None else items

    from . import io as vio
    from .backends import HFVideoClassifier
    from .registry import ModelSpec

    spec = ModelSpec(key="finetune", hf_id=args.backbone, frames=args.frames,
                     clip=2.0, trust_remote_code=args.trust_remote_code)
    helper = HFVideoClassifier(spec, device=args.device)
    label_index = {l: i for i, l in enumerate(labels)}
    cache: dict[str, np.ndarray] = {}

    def to_example(path, lab):
        clip = helper.preprocess([_read(path, helper.frames, cache)])
        item = {k: v[0] for k, v in clip.items()}
        item["labels"] = torch.tensor(label_index[lab])
        return item

    train_ds = [to_example(p, l) for p, l in items]
    val_ds = [to_example(p, l) for p, l in val_items]

    model = AutoModelForVideoClassification.from_pretrained(
        args.backbone, num_labels=len(labels), ignore_mismatched_sizes=True,
        trust_remote_code=args.trust_remote_code,
    )
    targs = TrainingArguments(
        output_dir=args.out_dir, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr, eval_strategy="epoch", save_strategy="epoch",
        logging_steps=5, remove_unused_columns=False, seed=args.seed,
        report_to=[],
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                      eval_dataset=val_ds)
    trainer.train()
    metrics = trainer.evaluate()
    model.save_pretrained(args.out_dir)
    helper.processor.save_pretrained(args.out_dir) if helper.processor else None
    meta = {
        "type": "hf-finetuned",
        "backbone": args.backbone,
        "labels": labels,
        "val_accuracy": round(float(metrics.get("eval_accuracy", 0.0)), 4),
        "epochs": args.epochs,
        "out_dir": args.out_dir,
    }
    return {"meta": meta, "save_dir": args.out_dir}


def _read(path, frames, cache):
    from .embed import load_clip

    return load_clip(path, frames, cache)


# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="arn-train",
        description="Latih classifier aksi kustom dari video apa pun.",
    )
    p.add_argument("--data", default=None, help="root dataset: root/<label>/*.mp4")
    p.add_argument("--manifest", default=None, help="CSV kolom path,label")
    p.add_argument("--mode", choices=["head", "finetune"], default="head")
    p.add_argument("--backbone", default="MCG-NJU/videomae-base")
    p.add_argument("--out", default="custom-head.npz", help="output .npz (mode head)")
    p.add_argument("--out-dir", default="finetuned-model", help="output dir (finetune)")
    p.add_argument("--frames", type=int, default=16)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--report", default=None, help="tulis laporan JSON ke path")
    p.add_argument("--list", action="store_true", help="tampilkan split lalu keluar")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from .backends import pick_device

    args.device = pick_device(args.device)

    items = discover(args.data, args.manifest)
    labels = sorted({l for _, l in items})
    train_items, val_items = split(items, args.val_ratio, args.seed)

    counts = {l: sum(1 for _, x in items if x == l) for l in labels}
    print(f"[train] total {len(items)} klip, {len(labels)} kelas")
    for l in labels:
        print(f"  {l:<28} {counts[l]}")
    if args.list:
        return 0
    if len(labels) < 2:
        print("[train] butuh minimal 2 kelas", file=sys.stderr)
        return 2

    if args.mode == "head":
        out = train_head(train_items, labels, args)
        np.savez_compressed(args.out, weight=out["weight"], bias=out["bias"],
                            labels=np.array(labels, dtype=object),
                            meta=json.dumps(out["meta"]))
        print(f"\n[train] tersimpan: {args.out}")
        print(f"[train] val accuracy: {out['meta']['val_accuracy']}")
        print("[train] pakai:  arn predict video.mp4 --model custom-head "
              f"--checkpoint {args.out}")
        report = out["meta"]
    else:
        out = train_finetune(train_items, labels, args)
        print(f"\n[train] model tersimpan di {out['save_dir']}")
        print("[train] pakai:  arn predict video.mp4 --model "
              f"{out['save_dir']} --labels {','.join(labels)}")
        report = out["meta"]

    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[train] laporan: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
