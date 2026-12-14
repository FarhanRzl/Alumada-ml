"""Tahap 6b end-to-end: latih LSTM sungguhan pada data sintetis.

Torch CPU dipakai betulan di sini — ini bukan mock. Tujuannya membuktikan
klaim notebook 06 sebelum dijalankan di Kaggle:

  * `train_model` mengembalikan riwayat + bobot yang bisa dievaluasi
  * `evaluate` melaporkan akurasi per klip, bukan hanya per window
  * `compare_modes` menghasilkan tiga baris (body/stick/both) dan menolak
    mode yang datanya tidak ada tanpa menghentikan dua mode lainnya
  * `predict_by_clip` menggabungkan window kembali per klip

Dataset sengaja dibuat dengan sinyal yang bisa dipelajari: klip kelas A
mengayunkan tongkat ke satu arah, kelas B ke arah lain. Kalau akurasi tidak
melebihi tebakan, ada yang salah di jalur fitur -> sequence -> model.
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
from mpstick import lstm as L

FPS = 30.0
N_FRAMES = 120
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


def make_clip(series: int, label: str, rng: np.random.Generator) -> tuple[list, list]:
    """Satu klip sintetis. Kelas A: tangan kanan naik-turun cepat.

    Kelas B: tangan kanan bergerak horizontal. Body-only harus bisa membedakan
    keduanya (lengan bergerak beda), dan stick-only juga (tongkat mengikuti
    tangan). Jadi kedua mode punya sinyal; yang diuji adalah jalur kodenya,
    bukan apakah fitur tertentu lebih baik.
    """
    pose_rows, stick_rows = [], []
    cx, cy = W * 0.5, H * 0.55
    updown = label == "naik_turun"
    for f in range(N_FRAMES):
        t = f / FPS
        a = 2 * math.pi * f / N_FRAMES

        shoulder = 0.28 * W
        hip = 0.20 * W
        coords = {
            "nose": (cx, cy - 0.42 * W),
            "left_shoulder": (cx - shoulder / 2, cy - 0.30 * W),
            "right_shoulder": (cx + shoulder / 2, cy - 0.30 * W),
            "left_elbow": (cx - shoulder * 0.62, cy - 0.14 * W),
            "right_elbow": (cx + shoulder * 0.55, cy - 0.14 * W),
            "left_wrist": (cx - shoulder * 0.5, cy - 0.02 * W),
            "left_hip": (cx - hip / 2, cy),
            "right_hip": (cx + hip / 2, cy),
            "left_knee": (cx - hip / 2, cy + 0.22 * W),
            "right_knee": (cx + hip / 2, cy + 0.22 * W),
            "left_ankle": (cx - hip / 2, cy + 0.44 * W),
            "right_ankle": (cx + hip / 2, cy + 0.44 * W),
        }
        # Tangan kanan: kelas menentukan arah gerak, amplitudo besar.
        if updown:
            rx, ry = cx + shoulder * 0.55, cy - 0.02 * W - 0.22 * W * math.sin(2 * a)
        else:
            rx, ry = cx + shoulder * 0.55 + 0.18 * W * math.sin(2 * a), cy - 0.02 * W
        coords["right_wrist"] = (rx, ry)

        row = {"clip": f"series_{series:02d}", "series": series, "frame": f, "t": t,
               "pose_detected": 1, "pose_confidence": 0.92,
               "frame_w": W, "frame_h": H, "roi_crop": "", "backend": "mediapipe"}
        for name in schema.BODY_POINTS:
            x, y = coords[name]
            row[f"{name}_x"] = round(x + rng.normal(0, 0.8), 3)
            row[f"{name}_y"] = round(y + rng.normal(0, 0.8), 3)
            row[f"{name}_v"] = 0.95
        pose_rows.append(row)

        Lstick = 0.28 * W
        ang = a * (3 if updown else -3)     # putaran tongkat ikut kelas
        ax, ay = rx + Lstick * math.cos(ang), ry + Lstick * math.sin(ang)
        bx, by = rx - Lstick * math.cos(ang), ry - Lstick * math.sin(ang)
        stick_rows.append({
            "clip": f"series_{series:02d}", "series": series, "frame": f, "t": t,
            "frame_w": W, "frame_h": H, "stick_source": "yolo",
            "stick_confidence": 0.9, "track_id": 1, "track_age": f,
            "a_x": round(ax, 3), "a_y": round(ay, 3), "a_conf": 0.92,
            "b_x": round(bx, 3), "b_y": round(by, 3), "b_conf": 0.88,
            "length_px": round(2 * Lstick, 3),
            "angle_deg": round(math.degrees(ang) % 360, 3),
        })
    return pose_rows, stick_rows


def main() -> int:
    rng = np.random.default_rng(11)

    # 8 klip: 4 naik_turun, 4 menyamping. Split per klip -> 2 kelas di train,
    # 2 kelas di val/test kalau pembagiannya kebetulan seimbang; split_clips
    # yang menentukan, dan test hanya memeriksa konsistensi.
    labels_map: dict[str, str] = {}
    pose_rows, stick_rows = [], []
    for s in range(1, 9):
        label = "naik_turun" if s <= 4 else "menyamping"
        p, k = make_clip(s, label, rng)
        pose_rows += p
        stick_rows += k
        labels_map[f"series_{s:02d}"] = label

    print(f"\n8 klip x {N_FRAMES} frame @ {FPS:.0f} fps, "
          f"{len(labels_map)} label, 2 kelas")

    clips, feats = [], []
    for s in range(1, 9):
        name = f"series_{s:02d}"
        cf = F.load_clip(name, s, pose_rows, stick_rows, fps=FPS)
        clips.append(cf)
        feats.append(F.build_clip_features(cf, smooth_window=5))

    # ---- sequence -------------------------------------------------------
    seq_cfg = D.SequenceConfig(seq_len=48, stride=12, mode="both",
                               val_frac=0.25, test_frac=0.25, seed=3)
    smp = D.samples_from_features(feats, mode="both", labels=labels_map)
    check("8 sampel (satu per klip)", len(smp) == 8, f"dapat {len(smp)}")

    split = D.split_clips(smp, seq_cfg)
    rep = D.split_report(split, seq_cfg)
    print(f"  split: {rep['counts']}")
    check("train tidak kosong", len(split["train"]) > 0)

    train_b = D.build_sequences(split["train"], seq_cfg)
    val_b = D.build_sequences(split["val"], seq_cfg) if split["val"] else None
    check("train punya >=2 kelas",
          len(set(train_b.y.tolist())) >= 2, f"kelas {sorted(set(train_b.y.tolist()))}")

    # ---- training sungguhan --------------------------------------------
    tcfg = L.TrainConfig(epochs=40, batch_size=4, lr=3e-3, hidden=48,
                         layers=1, dropout=0.1, head="last",
                         seed=3, device="cpu", patience=12)
    device = L.pick_device("auto")
    check("pick_device mengembalikan string", isinstance(device, str), device)

    n_classes = len(train_b.label_names)
    print(f"\n  melatih LSTM ({tcfg.epochs} epoch, hidden={tcfg.hidden}, "
          f"{n_classes} kelas) ...")
    model, res = L.train_model(train_b, val_b, n_classes, tcfg)

    hist = getattr(res, "history", None) or []
    check("ada riwayat training", len(hist) > 0, f"{len(hist)} epoch tercatat")
    if hist:
        first = hist[0]
        last = hist[-1]
        get = (lambda h, k: h.get(k) if isinstance(h, dict) else getattr(h, k, None))
        lo, hi = get(first, "train_loss"), get(last, "train_loss")
        print(f"  loss awal {lo:.4f} -> akhir {hi:.4f}")
        check("loss turun", float(hi) < float(lo), f"{lo} -> {hi}")
    check("model dihasilkan", model is not None)

    # ---- evaluasi per klip ---------------------------------------------
    ev = L.evaluate(model, train_b, n_classes, train_b.label_names)
    acc_w = ev.get("acc_window", ev.get("acc"))
    print(f"  eval train: acc_window={acc_w:.3f} acc_clip={ev.get('acc_clip')}")
    check("evaluate melaporkan acc_clip", "acc_clip" in ev)
    check("evaluate melaporkan clips_per_class", "clips_per_class" in ev)
    n_train_clips = len(set(train_b.clip_id.tolist()))
    check("clips_per_class menjumlah ke jumlah klip",
          sum(ev["clips_per_class"].values()) == n_train_clips,
          f"{ev['clips_per_class']} vs {n_train_clips}")
    check("akurasi train lebih baik dari tebakan (2 kelas)",
          float(acc_w) > 0.6, f"acc={acc_w}")

    # ---- prediksi per klip ---------------------------------------------
    pb = L.predict_by_clip(model, train_b)
    check("predict_by_clip mengembalikan satu entri per klip",
          len(pb) == n_train_clips, f"{len(pb)} vs {n_train_clips}")
    if pb:
        first = next(iter(pb.values()))
        check("prediksi per klip punya probabilitas",
              "probs" in first or "prob" in first or "proba" in first,
              str(list(first.keys()))[:80])

    # ---- bandingkan tiga mode tanpa data tongkat ------------------------
    body_only = []
    for s in range(1, 9):
        name = f"series_{s:02d}"
        rows = [r for r in pose_rows if r["clip"] == name]
        cf = F.load_clip(name, s, rows, None, fps=FPS)
        body_only.append(F.build_clip_features(cf, smooth_window=5))

    cmp_cfg = D.SequenceConfig(seq_len=48, stride=12, mode="both",
                               val_frac=0.25, test_frac=0.25, seed=3)
    tcfg_s = L.TrainConfig(epochs=8, batch_size=4, lr=3e-3, hidden=32,
                           layers=1, dropout=0.0, head="last",
                           seed=3, device="cpu", patience=4)
    results = L.compare_modes(body_only, labels=labels_map, seq_cfg=cmp_cfg,
                              train_cfg=tcfg_s)
    check("compare_modes mengembalikan 3 mode", len(results) == 3, str(sorted(results)))
    status = {m: r.get("status") for m, r in results.items()}
    print(f"  status: {status}")
    check("mode body OK", status.get("body") == "OK", str(results.get("body", {}).get("reason"))[:80])
    check("mode stick GAGAL (tidak ada data tongkat)", status.get("stick") == "GAGAL",
          str(results.get("stick", {}).get("reason"))[:80])
    check("mode both GAGAL (tidak ada data tongkat)", status.get("both") == "GAGAL",
          str(results.get("both", {}).get("reason"))[:80])

    tbl = L.comparison_table(results)
    check("comparison_table memuat 3 baris", len(tbl) == 3, str(len(tbl)))
    check("baris GAGAL tetap muncul di tabel",
          all(any(m == row.get("mode") for row in tbl) for m in ("body", "stick", "both")),
          str([r.get("mode") for r in tbl]))

    print(f"\n{n - len(fails)}/{n} pemeriksaan lulus")
    if fails:
        print(f"GAGAL: {fails}")
        return 1
    print("LULUS — Tahap 6b terlatih dan terekam dengan benar")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
