#!/usr/bin/env python3
"""Usulan batas segmen + pratinjau visual, untuk diperbaiki manusia.

LATAR: pengisian label 1-2-3-4 secara otomatis sudah diuji dan GAGAL
(`uji_siklus4_nyata.py`: 0/50 klip punya kemiripan lag-4 lebih tinggi dari
lag-1). Jadi skrip ini TIDAK mengisi label. Ia hanya:

  1. `buat`     -> menebak batas segmen dari ketukan kecepatan tangan, menulis
                   CSV yang bisa Anda sunting: satu baris per segmen.
  2. `pratinjau`-> menggambar batas itu di atas frame video, supaya Anda
                   MELIHAT apakah garisnya jatuh di pergantian gerakan.
  3. `geser`    -> menggeser semua batas satu klip sekaligus.

Menebak batas boleh; menebak label tidak. Label tetap milik Anda.

Pemakaian:
  python scripts/usulan_segmen.py buat --klip D01_seri1 D01_seri2
  python scripts/usulan_segmen.py pratinjau --klip D01_seri1
  python scripts/usulan_segmen.py geser --klip D01_seri1 --detik 0.35
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "dist", "mpstick-src"))

import cv2  # noqa: E402
import pandas as pd  # noqa: E402

CFG = os.path.join(PROJ, "annotasi/dataset03/videos_config.json")
ZIP = "/home/farharzl/Downloads/hasil_dataset03.zip"
OUT = os.path.join(PROJ, "segment_out")
FPS = 30.0
MIN_SEG = 0.8      # detik; segmen lebih pendek dari ini digabung


# ---------------------------------------------------------------- sinyal

def sinyal(d: pd.DataFrame, halus: int = 9) -> np.ndarray:
    v = np.zeros(len(d))
    for j in ("left_wrist", "right_wrist"):
        for ax in ("x", "y"):
            a = pd.to_numeric(d[f"{j}_{ax}"], errors="coerce").to_numpy(float, copy=True)
            m = np.isfinite(a)
            a[~m] = np.nanmedian(a) if m.any() else 0.5
            if ax == "x":
                x = a
            else:
                y = a
        v = np.maximum(v, np.hypot(np.diff(x, prepend=x[0]),
                                   np.diff(y, prepend=y[0])))
    return np.convolve(v, np.ones(halus) / halus, mode="same")


def puncak(v: np.ndarray, jmin: int = 30, rel: float = 0.45) -> np.ndarray:
    lo, hi = np.nanpercentile(v, 10), np.nanpercentile(v, 95)
    if hi <= lo:
        return np.array([], int)
    amb = lo + rel * (hi - lo)
    out, last = [], -10**9
    for i in range(1, len(v) - 1):
        if v[i] < amb:
            continue
        if v[i] >= v[i - 1] and v[i] > v[i + 1] and i - last >= jmin:
            out.append(i)
            last = i
    return np.array(out, int)


def batas_usulan(d: pd.DataFrame, durasi: float) -> list[float]:
    """Batas = tengah antar-ketukan. Selalu mulai 0 dan berakhir durasi."""
    pk = puncak(sinyal(d))
    if len(pk) < 2:
        return [0.0, durasi]
    b = [0.0]
    for i in range(len(pk) - 1):
        t = ((pk[i] + pk[i + 1]) / 2.0) / FPS
        if t - b[-1] >= MIN_SEG:
            b.append(round(t, 3))
    if durasi - b[-1] < MIN_SEG and len(b) > 1:
        b.pop()
    b.append(round(durasi, 3))
    return b


# ---------------------------------------------------------------- pose

def muat_pose() -> pd.DataFrame:
    cache = os.path.join(tempfile.gettempdir(), "pose_all_ds03.csv")
    if os.path.isfile(cache):
        return pd.read_csv(cache)
    import shutil
    import zipfile
    tmp = tempfile.mkdtemp(prefix="usulan_")
    with zipfile.ZipFile(ZIP) as z:
        z.extract("pose_all.csv", tmp)
    p = os.path.join(tmp, "pose_all.csv")
    # simpan salinan ke cache, JANGAN pindahkan -- `tmp` masih dipakai di bawah
    shutil.copyfile(p, cache)
    return pd.read_csv(p)


def peta_klip() -> dict[str, dict]:
    """clip(<sesi>_<seri>) -> info config + nama series_NN di pose_all."""
    import csv as _csv
    man = "/home/farharzl/kaggle-upload/Output/clips_manifest (2).csv"
    rows = list(_csv.DictReader(open(man, newline="", encoding="utf-8")))
    seri_of = {r["video"]: os.path.splitext(r["clip"])[0] for r in rows}
    cfg = json.load(open(CFG, encoding="utf-8"))["videos"]
    out = {}
    for v in cfg:
        clip = v["name"]
        out[clip] = dict(clip=clip, seri=v["segments"][0]["label"],
                         lokasi=v["location"], path=v["path"],
                         durasi=float(v["expect_seconds"]),
                         series=seri_of.get(clip))
    return out


# ---------------------------------------------------------------- buat

def cmd_buat(args) -> int:
    info = peta_klip()
    pose = muat_pose()
    semua = sorted(info) if not args.klip else args.klip
    os.makedirs(os.path.join(OUT, "usulan"), exist_ok=True)

    for clip in semua:
        if clip not in info:
            print(f"  lewati {clip}: tidak ada di config")
            continue
        m = info[clip]
        d = pose[pose["clip"] == m["series"]].sort_values("frame")
        if d.empty:
            print(f"  lewati {clip}: pose tidak ada")
            continue
        b = batas_usulan(d, m["durasi"])
        p = os.path.join(OUT, "usulan", f"{clip}.csv")
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["idx", "mulai_s", "selesai_s", "label"])
            for i in range(len(b) - 1):
                w.writerow([i + 1, b[i], b[i + 1], ""])
        print(f"  {clip:12} {m['seri']:6} {len(b)-1:3d} segmen -> {p}")

    print(f"\nSunting kolom `label` di CSV itu, lalu jalankan `pratinjau`.")
    print("Label kosong = belum ditandai; jangan diisi asal.")
    return 0


# ---------------------------------------------------------------- pratinjau

def cari_video(path_berkas: str) -> str | None:
    """path di config berupa basename; cari di annotasi/dataset03/video/**/."""
    akar = os.path.join(PROJ, "annotasi/dataset03/video")
    for root, _d, files in os.walk(akar):
        if os.path.basename(path_berkas) in files:
            return os.path.join(root, os.path.basename(path_berkas))
    return None


def cmd_pratinjau(args) -> int:
    info = peta_klip()
    semua = sorted(info) if not args.klip else args.klip
    os.makedirs(os.path.join(OUT, "pratinjau"), exist_ok=True)

    for clip in semua:
        if clip not in info:
            continue
        p_csv = os.path.join(OUT, "usulan", f"{clip}.csv")
        if not os.path.isfile(p_csv):
            print(f"  lewati {clip}: belum ada usulan (jalankan `buat`)")
            continue
        seg = list(csv.DictReader(open(p_csv, newline="", encoding="utf-8")))
        vid = cari_video(info[clip]["path"])
        if not vid:
            print(f"  lewati {clip}: video tidak ditemukan")
            continue

        cap = cv2.VideoCapture(vid)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        panel = []
        for s in seg:
            t = (float(s["mulai_s"]) + float(s["selesai_s"])) / 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(min(n - 1, t * FPS)))
            ok, im = cap.read()
            if not ok:
                continue
            h, w = im.shape[:2]
            skala = 200.0 / h
            im = cv2.resize(im, (int(w * skala), 200))
            im = cv2.copyMakeBorder(im, 26, 6, 4, 4, cv2.BORDER_CONSTANT,
                                    value=(28, 28, 28))
            lab = s["label"] or "?"
            cv2.putText(im, f"{s['idx']} {float(s['mulai_s']):.1f}-"
                            f"{float(s['selesai_s']):.1f} [{lab}]",
                        (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (80, 220, 255) if s["label"] else (200, 200, 200), 1)
            panel.append(im)
        cap.release()
        if not panel:
            continue
        pias = np.hstack(panel)
        keluar = os.path.join(OUT, "pratinjau", f"{clip}.jpg")
        cv2.imwrite(keluar, pias)
        print(f"  {clip:12} {len(panel):3d} segmen -> {keluar}")

    print(f"\nBuka JPG itu. Tiap panel = frame TENGAH satu segmen.")
    print("Kalau panel berisi gerakan yang salah tempat, geser batasnya.")
    return 0


# ---------------------------------------------------------------- geser

def cmd_geser(args) -> int:
    p = os.path.join(OUT, "usulan", f"{args.klip}.csv")
    if not os.path.isfile(p):
        print(f"tidak ada: {p}")
        return 2
    rows = list(csv.DictReader(open(p, newline="", encoding="utf-8")))
    if not rows:
        return 2
    durasi = float(rows[-1]["selesai_s"])
    delta = float(args.detik)

    # batas internal (bukan 0 dan bukan durasi akhir) digeser semua
    for r in rows:
        for k in ("mulai_s", "selesai_s"):
            v = float(r[k]) + delta
            r[k] = f"{max(0.0, min(durasi, v)):.3f}"
    # rapikan agar tidak ada segmen terbalik
    for i, r in enumerate(rows):
        if float(r["selesai_s"]) <= float(r["mulai_s"]):
            r["selesai_s"] = f"{min(durasi, float(r['mulai_s']) + 0.5):.3f}"

    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["idx", "mulai_s", "selesai_s", "label"])
        w.writeheader()
        w.writerows(rows)
    print(f"{args.klip}: semua batas digeser {delta:+.3f} s")
    for r in rows[:6]:
        print(f"  {r['idx']:>3} {r['mulai_s']:>8} .. {r['selesai_s']:>8}  "
              f"[{r['label'] or '-'}]")
    if len(rows) > 6:
        print(f"  ... {len(rows)-6} baris lain")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("buat", help="tebak batas segmen -> CSV")
    b.add_argument("--klip", nargs="*", help="nama klip; kosong = semua")
    b.set_defaults(fn=cmd_buat)

    p = sub.add_parser("pratinjau", help="gambar batas di atas frame")
    p.add_argument("--klip", nargs="*")
    p.set_defaults(fn=cmd_pratinjau)

    g = sub.add_parser("geser", help="geser semua batas satu klip")
    g.add_argument("--klip", required=True)
    g.add_argument("--detik", type=float, required=True)
    g.set_defaults(fn=cmd_geser)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())