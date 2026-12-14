#!/usr/bin/env python3
"""Ekstraksi landmark SELURUH frame, 28 klip unik (folder 6 = duplikat dibuang).

Output: pose/<folder>__<seri>.npz berisi
  xy   (T,33,2) koordinat piksel pada frame yang sudah diskalakan max_side=720
  vis  (T,33)   visibility
  det  (T,)     1 kalau pose terdeteksi
  meta json     fps sumber, w/h asli & skala, timestamp

Dipakai untuk: hitung window nyata, kualitas lintas durasi penuh, dan
membandingkan dinamika antar klip (klaster gerakan).
"""
from __future__ import annotations
import json, os, re, time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

ROOT = Path("/home/farharzl/.hermes/cache/scratch/drillds/Drill tongkat dataset")
OUT = Path("/home/farharzl/.hermes/cache/scratch/drillds/pose")
MODEL = "/home/farharzl/.cache/posecore/pose_landmarker_full.task"
MAX_SIDE = 720
OUT.mkdir(parents=True, exist_ok=True)


def run(path: Path, step: int = 1):
    key = f"{path.parent.name.split()[-1]}__{re.search(r'(\d+)\.mp4$', path.name).group(1)}"
    dst = OUT / f"{key}.npz"
    if dst.exists():
        return key, "cache"
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return key, "gagal buka"
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    s = MAX_SIDE / max(w, h)
    nw, nh = (int(round(w * s)), int(round(h * s))) if s < 1.0 else (w, h)
    opts = mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL),
        running_mode=mp_vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5)
    eng = mp_vision.PoseLandmarker.create_from_options(opts)
    XY, VIS, DET = [], [], []
    i = 0
    t0 = time.time()
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        ts = int(round(i / fps * 1000))
        small = cv2.resize(fr, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        out = eng.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
        lms = getattr(out, "pose_landmarks", None) or []
        if lms:
            L = lms[0]
            XY.append([[l.x * nw, l.y * nh] for l in L])
            VIS.append([l.visibility for l in L])
            DET.append(1)
        else:
            XY.append(np.full((33, 2), np.nan))
            VIS.append(np.zeros(33))
            DET.append(0)
        i += 1
    cap.release(); eng.close()
    np.savez_compressed(dst, xy=np.array(XY, dtype=np.float32),
                        vis=np.array(VIS, dtype=np.float32),
                        det=np.array(DET, dtype=np.int8),
                        meta=np.array([json.dumps(dict(folder=path.parent.name, seri=int(re.search(r"(\d+)\.mp4$", path.name).group(1)),
                                                        fps=fps, src_w=w, src_h=h, scale_w=nw, scale_h=nh))]))
    return key, f"{i} frame, pose {sum(DET)} ({sum(DET)/max(i,1):.4f}), {i/max(time.time()-t0,1e-6):.1f} fps"


if __name__ == "__main__":
    todo = []
    for d in sorted(os.listdir(ROOT), key=lambda x: int(x.split()[-1])):
        if d == "Drill tongkat 6":
            continue
        for f in sorted(os.listdir(ROOT / d)):
            todo.append(ROOT / d / f)
    for p in todo:
        k, msg = run(p)
        print(f"{k}: {msg}", flush=True)
