"""Tahap 5 end-to-end pada CSV sintetis, tanpa mediapipe/torch/ultralytics.

Tujuannya membuktikan klaim notebook 05 sebelum dijalankan di Kaggle:

  * `load_clip` menerima baris CSV berbentuk list-of-dict
  * `assemble_matrix` menghasilkan lebar persis `schema.mode_width(mode)`
  * blok `body_xy` benar-benar ternormalisasi (pinggul ~0, bahu ~1)
  * `stick_available` berisi 1.0/0.5/0.0 sesuai keadaan deteksi
  * `samples_from_features` + `split_clips` + `build_sequences` jalan pada
    jumlah klip yang realistis (4), dan menolak mode yang datanya tidak ada

Data yang dipakai sintetis: 4 klip, 90 frame @30fps, tongkat berputar 360
derajat dengan lubang deteksi buatan pada klip 3.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mpstick import schema
from mpstick import features as F
from mpstick import dataset as D

FPS = 30.0
N_FRAMES = 90
W, H = 1280, 720

fails: list[str] = []
n = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global n
    n += 1
    if cond:
        print(f"  PASS {name}")
    else:
        print(f"  FAIL {name}  <- {detail}")
        fails.append(name)


def synth_rows(series: int, rng: np.random.Generator, drop_stick: bool):
    """Baris pose + stick untuk satu klip sintetis."""
    pose_rows, stick_rows = [], []
    cx, cy = W * 0.5, H * 0.55
    for f in range(N_FRAMES):
        t = f / FPS
        a = 2 * math.pi * f / N_FRAMES

        # Badan: ukuran tetap, sedikit goyang. Pinggul di (cx, cy).
        shoulder = 0.28 * W
        hip = 0.20 * W
        sway = 0.012 * W * math.sin(2 * math.pi * f / 30.0)
        coords = {
            "nose": (cx + sway, cy - 0.42 * W),
            "left_shoulder": (cx - shoulder / 2 + sway, cy - 0.30 * W),
            "right_shoulder": (cx + shoulder / 2 + sway, cy - 0.30 * W),
            "left_elbow": (cx - shoulder * 0.62 + sway, cy - 0.14 * W),
            "right_elbow": (cx + shoulder * 0.62 + sway, cy - 0.14 * W),
            "left_wrist": (cx - shoulder * 0.5 + sway + 0.05 * W * math.sin(a),
                           cy - 0.02 * W + 0.05 * W * math.cos(a)),
            "right_wrist": (cx + shoulder * 0.5 + sway - 0.05 * W * math.sin(a),
                            cy - 0.02 * W - 0.05 * W * math.cos(a)),
            "left_hip": (cx - hip / 2, cy),
            "right_hip": (cx + hip / 2, cy),
            "left_knee": (cx - hip / 2, cy + 0.22 * W),
            "right_knee": (cx + hip / 2, cy + 0.22 * W),
            "left_ankle": (cx - hip / 2, cy + 0.44 * W),
            "right_ankle": (cx + hip / 2, cy + 0.44 * W),
        }

        row = {"clip": f"series_{series:02d}", "series": series, "frame": f, "t": t,
               "pose_detected": 1, "pose_confidence": 0.91,
               "frame_w": W, "frame_h": H, "roi_crop": "", "backend": "mediapipe"}
        for name in schema.BODY_POINTS:
            x, y = coords[name]
            x += rng.normal(0, 0.7)          # derau sub-piksel
            y += rng.normal(0, 0.7)
            row[f"{name}_x"] = round(x, 3)
            row[f"{name}_y"] = round(y, 3)
            # Visibilitas jatuh berkala, tapi tidak di frame yang bersamaan
            # untuk semua titik: menurunkan semuanya serentak membuat acuan
            # skala hilang dan itu bukan yang sedang diuji.
            row[f"{name}_v"] = 0.95 if (f + 8) % 17 else 0.62
        pose_rows.append(row)

        # Tongkat: pusat di pergelangan kanan, berputar penuh, panjang tetap.
        px, py = coords["right_wrist"]
        L = 0.30 * W
        # Lubang deteksi: frame 30-44 klip 3 hilang sepenuhnya.
        missing = drop_stick and 30 <= f < 45
        # Deteksi separuh (satu ujung saja) pada frame 60-64.
        partial = drop_stick and 60 <= f < 65
        st = {"clip": f"series_{series:02d}", "series": series, "frame": f, "t": t,
              "frame_w": W, "frame_h": H, "stick_source": "yolo",
              "stick_confidence": 0.88, "track_id": 1, "track_age": f}
        if missing:
            for k in ("a_x", "a_y", "b_x", "b_y", "length_px", "angle_deg",
                      "a_conf", "b_conf"):
                st[k] = None
        else:
            ax, ay = px + L * math.cos(a), py + L * math.sin(a)
            bx, by = px - L * math.cos(a), py - L * math.sin(a)
            st.update({"a_x": round(ax, 3), "a_y": round(ay, 3), "a_conf": 0.9})
            if partial:
                st.update({"b_x": None, "b_y": None, "b_conf": None,
                           "length_px": None, "angle_deg": None})
            else:
                st.update({"b_x": round(bx, 3), "b_y": round(by, 3), "b_conf": 0.86,
                           "length_px": round(2 * L, 3),
                           "angle_deg": round(math.degrees(a) % 360, 3)})
        stick_rows.append(st)
    return pose_rows, stick_rows


def main() -> int:
    rng = np.random.default_rng(7)

    pose_rows, stick_rows = [], []
    for s in range(1, 5):
        p, k = synth_rows(s, rng, drop_stick=(s == 3))
        pose_rows += p
        stick_rows += k

    print(f"\ndata sintetis: {len(pose_rows)} baris pose, "
          f"{len(stick_rows)} baris stick, 4 klip")

    # ---- Tahap 5a: load + audit per klip -------------------------------
    clips, audits = [], []
    for s in range(1, 5):
        name = f"series_{s:02d}"
        cf = F.load_clip(name, s, pose_rows, stick_rows, fps=FPS)
        clips.append(cf)
        a = F.audit_clip(cf)
        audits.append(a)
        check(f"load_clip {name}: {cf.T} frame", cf.T == N_FRAMES,
              f"dapat {cf.T}")

    check("audit_clip mengembalikan dict", all(isinstance(a, dict) for a in audits))
    a1, a3 = audits[0], audits[2]
    check("audit klip 1: tongkat hadir penuh",
          abs(float(a1.get("stick_present_frac", -1)) - 1.0) < 1e-6,
          str(a1.get("stick_present_frac")))
    check("audit klip 3 melihat lubang tongkat",
          float(a3.get("stick_present_frac", 1.0)) < 0.95,
          f"hadir={a3.get('stick_present_frac')}")
    check("audit klip 3 melaporkan gap terpanjang di tongkat",
          int(a3.get("stick_longest_gap_frames", 0)) >= 15,
          f"gap={a3.get('stick_longest_gap_frames')}")

    # ---- Tahap 5b: fitur ------------------------------------------------
    feats = []
    for s, cf in enumerate(clips, start=1):
        feats.append(F.build_clip_features(cf, smooth_window=5))

    # ---- Tahap 5c: matriks + kontrak dimensi ----------------------------
    for mode in ("body", "stick", "both"):
        mx = F.assemble_matrix(feats, mode)
        want = schema.mode_width(mode)
        check(f"assemble_matrix({mode}) lebar {want}", mx["dim"] == want,
              f"dapat {mx['dim']}")
        for c in mx["clips"]:
            check(f"  {mode}/{c['clip']} tidak ada NaN", np.isfinite(c["X"]).all(),
                  f"{int(np.isnan(c['X']).sum())} NaN")
        check(f"  {mode} blok irisan cocok",
              set(mx["block_slices"]) == set(schema.feature_blocks_for(mode)),
              str(sorted(mx["block_slices"])))

    mx = F.assemble_matrix(feats, "both")
    s_xy = mx["block_slices"]["body_xy"]
    X0 = mx["clips"][0]["X"]
    bxy = X0[:, s_xy[0]:s_xy[1]].reshape(-1, len(schema.BODY_POINTS), 2)
    # Indeks di dalam BODY_POINTS (13 titik), BUKAN indeks landmark MediaPipe
    # (33 titik). Matriks fitur hanya memuat 13 titik yang dipakai.
    li = schema.BODY_POINTS.index("left_hip")
    ri = schema.BODY_POINTS.index("right_hip")
    lsh = schema.BODY_POINTS.index("left_shoulder")
    rsh = schema.BODY_POINTS.index("right_shoulder")
    hip = (bxy[:, li] + bxy[:, ri]) / 2
    # Kontrak skala: TORSO yang ternormalisasi ke 1 (bukan lebar bahu).
    # Lebar bahu menyusut saat orang menoleh; memakainya sebagai pembagi
    # membuat fitur meledak sampai 566 sigma pada data nyata.
    torso = np.linalg.norm((bxy[:, lsh] + bxy[:, rsh]) / 2 - hip, axis=1)
    check("body_xy: pinggul ternormalisasi ke ~0", float(np.abs(hip).max()) < 0.05,
          f"|max|={float(np.abs(hip).max()):.4f}")
    check("body_xy: torso ternormalisasi ke ~1", abs(float(np.median(torso)) - 1.0) < 0.05,
          f"median={float(np.median(torso)):.3f}")

    s_av = mx["block_slices"]["stick_available"]
    av = np.concatenate([c["X"][:, s_av[0]:s_av[1]].ravel() for c in mx["clips"]])
    uniq = sorted({round(float(v), 3) for v in av})
    check("stick_available bernilai 1.0/0.5/0.0", set(uniq) <= {1.0, 0.5, 0.0},
          str(uniq))
    check("stick_available punya nilai 0.0 (ada frame tanpa deteksi)",
          any(abs(v) < 1e-6 for v in uniq), str(uniq))
    check("stick_available punya nilai 1.0 (deteksi penuh)",
          any(abs(v - 1.0) < 1e-6 for v in uniq), str(uniq))

    # ---- Tahap 6a: sampel + split + sequence ----------------------------
    labels = {f"series_{s:02d}": f"gerakan_{s}" for s in range(1, 5)}

    smp = D.samples_from_features(feats, mode="both", labels=labels)
    check("satu sampel per klip", len(smp) == 4, f"dapat {len(smp)}")

    cfg = D.SequenceConfig(seq_len=32, stride=8, mode="both",
                           val_frac=0.25, test_frac=0.25, seed=1)
    split = D.split_clips(smp, cfg)
    rep = D.split_report(split, cfg)
    total = sum(rep["counts"].values())
    check("semua klip masuk tepat satu partisi", total == len(smp),
          f"{rep['counts']}")
    check("tidak ada klip di dua partisi sekaligus",
          len({c.clip for part in split.values() for c in part}) == total)
    check("val berisi klip, bukan window", all(len({c.clip for c in split[p]}) == len(split[p])
                                               for p in ("train", "val", "test") if split[p]))

    tr = D.build_sequences(split["train"], cfg)
    check("X berbentuk (N, seq_len, dim)",
          tr.X.shape[1] == 32 and tr.X.shape[2] == schema.mode_width("both"),
          str(tr.X.shape))
    check("length <= seq_len", bool((tr.length <= 32).all()))
    check("semua sequence ada isinya", bool((tr.length > 0).all()))

    # Mode yang datanya tidak ada harus ditolak, bukan menghasilkan NaN.
    # Fitur dibangun dari klip TANPA data tongkat (stick_rows=None), karena
    # `build_clip_features` membaca `cf.stick_ab` — menimpa atribut setelah
    # fitur dibangun tidak mengubah blok yang sudah dihitung.
    body_only = []
    for s in range(1, 5):
        name = f"series_{s:02d}"
        rows = [r for r in pose_rows if r["clip"] == name]
        cf = F.load_clip(name, s, rows, None, fps=FPS)
        check(f"klip {name} tanpa tongkat: stick_ab None", cf.stick_ab is None)
        body_only.append(F.build_clip_features(cf, smooth_window=5))

    ok_body = D.samples_from_features(body_only, mode="body", labels=labels)
    check("mode body tetap jalan tanpa data tongkat", len(ok_body) == 4)

    try:
        D.samples_from_features(body_only, mode="stick", labels=labels)
        check("mode stick tanpa data ditolak", False, "tidak ada ValueError")
    except ValueError as exc:
        msg = str(exc)
        check("mode stick tanpa data ditolak",
              "stick" in msg and ("hilang" in msg or "NaN" in msg),
              msg[:90])

    print(f"\n{n - len(fails)}/{n} pemeriksaan lulus")
    if fails:
        print(f"GAGAL: {fails}")
        return 1
    print("LULUS — Tahap 5 dan 6a terbukti pada data sintetis 4 klip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
