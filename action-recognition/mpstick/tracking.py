"""Tahap 4 — tracking antarframe dan validasi konsistensi koordinat.

Poin yang sering salah dipahami, dan yang membentuk desain modul ini:

    Tracker TIDAK mendeteksi tongkat. Ia mengasosiasikan deteksi yang sudah
    ada menjadi identitas lintasan yang konsisten antarframe.

Konsekuensinya: kalau detektor melewatkan tongkat pada frame 12, tracker
tidak akan menemukannya. Ia hanya bisa mempertahankan identitas, bukan
menciptakan deteksi. Karena itu modul ini melaporkan tiga hal terpisah:

    detection_rate     berapa persen frame yang DIDETEKSI (batas atas tracker)
    track_gaps         berapa frame yang harus diinterpolasi (kegagalan deteksi)
    identity_switches  berapa kali ujung A dan B bertukar (kegagalan tracker)

Menggabungkan ketiganya jadi satu angka "akurasi tracking" akan
menyembunyikan di mana masalahnya, dan masalahnya butuh perbaikan berbeda:
detection_rate rendah = tambah data training; identity_switch = perbaiki
asosiasi atau tambahkan aturan sudut/panjang.

Aturan tukar-ujung (yang tidak dimiliki tracker bawaan): tongkat adalah
segmen fisik dengan panjang tetap. Kalau tracker menukar A dan B, panjang
tetap sama tapi sudut melompat 180 derajat. Modul ini mendeteksi itu dan
mengoreksinya dengan memilih penugasan yang meminimalkan perubahan panjang,
perubahan sudut, dan perpindahan ujung sekaligus.
"""

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, asdict, field

import numpy as np

from .annotate import stick_geometry
from .schema import STICK_CSV_COLUMNS


# --------------------------------------------------------------------------- #
# Konfigurasi
# --------------------------------------------------------------------------- #


@dataclass
class TrackingConfig:
    tracker: str = "botsort.yaml"     # "botsort.yaml" | "bytetrack.yaml"
    conf: float = 0.25
    imgsz: int = 640
    device: str | None = None

    # --- aturan domain ------------------------------------------------------
    max_angle_jump_deg: float = 35.0   # lompatan sudut antarframe yang dianggap
                                       # bukan gerakan wajar (30 fps: 35 deg/frame
                                       # = 1050 deg/s, sudah sangat cepat)
    max_length_ratio: float = 1.6      # rasio panjang antarframe; tongkat kaku,
                                       # jadi >1.6 hampir pasti salah asosiasi
    min_length_px: float = 12.0        # di bawah ini bukan tongkat, noise
    swap_fix: bool = True              # koreksi tukar-ujung otomatis
    max_gap_fill: int = 5              # frame bolong yang masih boleh diinterpolasi
    smooth_window: int = 3             # moving average pada koordinat ujung


# --------------------------------------------------------------------------- #
# Struktur hasil per frame
# --------------------------------------------------------------------------- #


@dataclass
class FrameTrack:
    frame: int
    t: float
    stick_source: str = "missing"   # yolo | tracked | interpolated | missing
    stick_confidence: float = 0.0
    a: tuple[float, float] | None = None
    b: tuple[float, float] | None = None
    track_id: int = -1
    track_age: int = 0
    flags: list[str] = field(default_factory=list)

    @property
    def length_px(self) -> float:
        if self.a is None or self.b is None:
            return 0.0
        return stick_geometry(self.a, self.b)[0]

    @property
    def angle_deg(self) -> float:
        if self.a is None or self.b is None:
            return float("nan")
        return stick_geometry(self.a, self.b)[1]

    def as_row(self, clip: str, series: int, frame_w: int, frame_h: int) -> dict:
        if self.a is None or self.b is None:
            return {
                "clip": clip, "series": series, "frame": self.frame,
                "t": round(self.t, 4), "stick_source": "missing",
                "stick_confidence": round(self.stick_confidence, 4),
                "a_x": "", "a_y": "", "a_conf": "",
                "b_x": "", "b_y": "", "b_conf": "",
                "length_px": "", "angle_deg": "",
                "frame_w": frame_w, "frame_h": frame_h,
                "track_id": self.track_id, "track_age": self.track_age,
            }
        return {
            "clip": clip, "series": series, "frame": self.frame,
            "t": round(self.t, 4), "stick_source": self.stick_source,
            "stick_confidence": round(self.stick_confidence, 4),
            "a_x": round(self.a[0], 2), "a_y": round(self.a[1], 2),
            "a_conf": round(self.stick_confidence, 3),
            "b_x": round(self.b[0], 2), "b_y": round(self.b[1], 2),
            "b_conf": round(self.stick_confidence, 3),
            "length_px": round(self.length_px, 2),
            "angle_deg": round(self.angle_deg, 2),
            "frame_w": frame_w, "frame_h": frame_h,
            "track_id": self.track_id, "track_age": self.track_age,
        }


# --------------------------------------------------------------------------- #
# Anotasi otomatis: berkas frame hasil deteksi untuk notebook 03
# --------------------------------------------------------------------------- #


def export_detection_frames(
    clip_path: str,
    out_dir: str,
    every: int = 10,
    conf: float = 0.5,
    max_side: int = 0,
) -> list[str]:
    """Ekspor frame klip untuk anotasi manual Tahap 2.

    Sengaja hanya ekstrak frame (tidak menyimpan deteksi apa pun): Tahap 2
    harus dianotasi manusia tanpa "bocoran" dari model yang belum dilatih,
    supaya dataset training tidak mewarisi bias model awal.
    """
    from .stick import export_frames  # noqa: PLC0415

    written = export_frames([{"path": clip_path}], out_dir, every=every, max_side=max_side)
    return [w["path"] for w in written]


# --------------------------------------------------------------------------- #
# Koreksi tukar-ujung
# --------------------------------------------------------------------------- #


def _cost_assignment(
    prev: tuple[tuple[float, float], tuple[float, float]] | None,
    cand: tuple[tuple[float, float], tuple[float, float]],
    cfg: TrackingConfig,
) -> tuple[float, bool]:
    """Biaya memasangkan `cand` sebagai (A, B) atau (B, A).

    Kembalikan (biaya, perlu_swap). Semakin kecil biaya, semakin wajar.
    Tiga suku biaya, semuanya dinormalisasi supaya satuannya sebanding:

      posisi : jarak ujung bergeser (px) / panjang tongkat
      sudut  : perubahan sudut (deg) / max_angle_jump_deg
      panjang: log rasio panjang

    Tanpa frame sebelumnya, tidak ada yang bisa dinilai: kembalikan biaya 0.
    """
    if prev is None:
        return 0.0, False
    len_prev = math.dist(prev[0], prev[1])
    len_cand = math.dist(cand[0], cand[1])
    if len_cand < cfg.min_length_px:
        return float("inf"), False

    ang_prev = stick_geometry(prev[0], prev[1])[1]
    scale = max(len_cand, 1e-6)

    def one_order(a, b) -> float:
        pos = (math.dist(a, prev[0]) + math.dist(b, prev[1])) / 2.0 / scale
        ang = abs(_angle_delta(stick_geometry(a, b)[1], ang_prev)) / max(cfg.max_angle_jump_deg, 1e-6)
        length = abs(math.log(max(len_cand, 1e-6) / max(len_prev, 1e-6)))
        return pos + ang + length

    direct = one_order(cand[0], cand[1])
    swapped = one_order(cand[1], cand[0])
    return (direct, False) if direct <= swapped else (swapped, True)


def _angle_delta(a: float, b: float) -> float:
    """Selisih sudut terpendek pada lingkaran 0..180 (segmen tak berarah)."""
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


# --------------------------------------------------------------------------- #
# Pelacakan utama
# --------------------------------------------------------------------------- #


def track_clip(
    clip_path: str,
    weights: str,
    cfg: TrackingConfig | None = None,
    series: int = 0,
    clip_name: str | None = None,
    fps_override: float | None = None,
) -> tuple[list[FrameTrack], dict]:
    """Jalankan deteksi + tracking pada satu klip, dengan koreksi domain.

    Tidak memakai `model.track()` ultralytics secara membabi-buta. Alasannya:
    `model.track()` memakai tracker yang mengasosiasikan *bbox* dan
    mengembalikan keypoint dari deteksi terbaik di bbox itu. Untuk tongkat,
    asosiasi bbox hampir selalu benar hanya ketika tongkat dekat subjek.
    Kita memakai `model.track()` untuk identitas, lalu MEMPERLAKUKAN keypoint
    hasilnya dengan aturan domain sendiri (panjang tetap, lompatan sudut,
    koreksi swap).

    Kembalikan (daftar FrameTrack, ringkasan).
    """
    from arn.io import probe as av_probe  # noqa: PLC0415
    from ultralytics import YOLO  # noqa: PLC0415

    cfg = cfg or TrackingConfig()
    clip_name = clip_name or os.path.splitext(os.path.basename(str(clip_path)))[0]
    meta = av_probe(clip_path)
    fps = fps_override or meta.fps or 30.0

    model = YOLO(weights)
    tracks: list[FrameTrack] = []
    prev_stick: tuple[tuple[float, float], tuple[float, float]] | None = None
    n_detected = n_swaps = n_rejected = 0

    results_stream = model.track(
        source=str(clip_path),
        stream=True,
        persist=True,
        tracker=cfg.tracker,
        conf=cfg.conf,
        imgsz=cfg.imgsz,
        device=cfg.device,
        verbose=False,
    )

    for idx, res in enumerate(results_stream):
        t = idx / fps
        ft = FrameTrack(frame=idx, t=t)
        kp = _handle_from_result(res, cfg)
        if kp is not None:
            cand, conf, tid, age = kp
            cost, needs_swap = _cost_assignment(prev_stick, cand, cfg)
            if needs_swap and cfg.swap_fix:
                cand = (cand[1], cand[0])
                ft.flags.append("swap_fixed")
                n_swaps += 1
            if cost > 3.0:
                # Terlalu jauh dari keadaan sebelumnya untuk masuk akal sebagai
                # gerakan: lebih baik dibuang daripada mengotori sequence.
                ft.flags.append(f"rejected_cost={cost:.2f}")
                n_rejected += 1
            else:
                n_detected += 1
                ft.stick_source = "detected" if tid < 0 else "tracked"
                ft.stick_confidence = conf
                ft.a, ft.b = cand
                ft.track_id, ft.track_age = tid, age
                prev_stick = cand
        tracks.append(ft)

    # --- isi lubang & haluskan ---------------------------------------------- #
    _fill_gaps(tracks, cfg, fps)
    if cfg.smooth_window > 1:
        _smooth(tracks, cfg.smooth_window)

    summary = {
        "clip": clip_name,
        "series": series,
        "frames": len(tracks),
        "fps": round(fps, 3),
        "tracker": cfg.tracker,
        "detected": n_detected,
        "detection_rate": round(n_detected / max(len(tracks), 1), 4),
        "swap_fixes": n_swaps,
        "rejected": n_rejected,
        "gap_filled": sum(1 for x in tracks if x.stick_source == "interpolated"),
        "still_missing": sum(1 for x in tracks if x.stick_source == "missing"),
        "frame_w": meta.width,
        "frame_h": meta.height,
    }
    summary["verdict"] = _tracking_verdict(summary)
    summary["consistency"] = consistency_report(tracks, cfg)
    return tracks, summary


def _handle_from_result(res, cfg: TrackingConfig):
    """Ambil (titik, conf, track_id, usia) dari satu hasil ultralytics."""
    kps = getattr(res, "keypoints", None)
    if kps is None or kps.xy is None or len(kps.xy) == 0:
        return None
    xy = kps.xy
    confs = getattr(kps, "conf", None)

    best_i, best_score = -1, -1.0
    for i in range(len(xy)):
        pts = xy[i]
        if len(pts) < 2:
            continue
        (x1, y1), (x2, y2) = pts[0], pts[1]
        if float(x1) <= 0 and float(y1) <= 0:
            continue
        if math.dist((float(x1), float(y1)), (float(x2), float(y2))) < cfg.min_length_px:
            continue
        score = float(np.mean(confs[i])) if confs is not None and len(confs) else 1.0
        if score > best_score:
            best_i, best_score = i, score
    if best_i < 0:
        return None

    pts = xy[best_i]
    cand = ((float(pts[0][0]), float(pts[0][1])), (float(pts[1][0]), float(pts[1][1])))

    tid, age = -1, 0
    boxes = getattr(res, "boxes", None)
    if boxes is not None and getattr(boxes, "id", None) is not None and len(boxes.id) > best_i:
        tid = int(boxes.id[best_i])
        age = best_i
    return cand, best_score, tid, age


def _fill_gaps(tracks: list[FrameTrack], cfg: TrackingConfig, fps: float) -> None:
    """Interpolasi linear lubang pendek. Lubang panjang DIBIARKAN kosong.

    Kenapa tidak mengisi semua: LSTM yang menerima baris interpolasi panjang
    akan belajar dari gerakan yang tidak pernah terjadi. Menandai baris
    interpolasi memungkinkan Tahap 5 memutuskan sendiri (mask, bukan isi).
    """
    n = len(tracks)
    i = 0
    while i < n:
        if tracks[i].a is not None:
            i += 1
            continue
        j = i
        while j < n and tracks[j].a is None:
            j += 1
        gap = j - i
        has_left = i - 1 >= 0 and tracks[i - 1].a is not None
        has_right = j < n and tracks[j].a is not None
        if has_left and has_right and 1 <= gap <= cfg.max_gap_fill:
            left, right = tracks[i - 1], tracks[j]
            for k in range(i, j):
                alpha = (k - (i - 1)) / float(j - (i - 1))
                a = _lerp(left.a, right.a, alpha)
                b = _lerp(left.b, right.b, alpha)
                tracks[k].a, tracks[k].b = a, b
                tracks[k].stick_source = "interpolated"
                tracks[k].track_id = left.track_id
                tracks[k].track_age = k - (i - 1)
                tracks[k].stick_confidence = min(left.stick_confidence, right.stick_confidence) * 0.5
        i = j if j > i else i + 1


def _lerp(p, q, alpha: float) -> tuple[float, float]:
    return (p[0] + (q[0] - p[0]) * alpha, p[1] + (q[1] - p[1]) * alpha)


def _smooth(tracks: list[FrameTrack], window: int) -> None:
    """Moving average simetris pada koordinat ujung, hanya melewati frame berisi.

    Alasan smoothing secukupnya dan bukan Savitzky-Golay / Kalman penuh:
    jitter detektor di level ini ~2-5 px, sedangkan gerakan drill yang ingin
    dipertahankan berfrekuensi rendah. MA(window=3) menghilangkan jitter tanpa
    menggeser fase. Kalau nanti terbukti masih berisik, naikkan `smooth_window`
    di Tahap 5 (features) dan BANDINGKAN hasil LSTM-nya — jangan diam-diam.
    """
    if window < 3:
        return
    half = window // 2
    idx_valid = [i for i, t in enumerate(tracks) if t.a is not None]
    if len(idx_valid) < window:
        return
    xs_a = {i: tracks[i].a[0] for i in idx_valid}
    ys_a = {i: tracks[i].a[1] for i in idx_valid}
    xs_b = {i: tracks[i].b[0] for i in idx_valid}
    ys_b = {i: tracks[i].b[1] for i in idx_valid}

    for pos, i in enumerate(idx_valid):
        lo, hi = max(0, pos - half), min(len(idx_valid) - 1, pos + half)
        win = idx_valid[lo:hi + 1]
        # Frame yang diinterpolasi tidak boleh menyumbang bobot penuh.
        weights = [0.5 if tracks[j].stick_source == "interpolated" else 1.0 for j in win]
        wsum = sum(weights)
        tracks[i].a = (sum(xs_a[j] * w for j, w in zip(win, weights)) / wsum,
                       sum(ys_a[j] * w for j, w in zip(win, weights)) / wsum)
        tracks[i].b = (sum(xs_b[j] * w for j, w in zip(win, weights)) / wsum,
                       sum(ys_b[j] * w for j, w in zip(win, weights)) / wsum)


# --------------------------------------------------------------------------- #
# Laporan konsistensi
# --------------------------------------------------------------------------- #


def consistency_report(tracks: list[FrameTrack], cfg: TrackingConfig) -> dict:
    """Ukur apakah hasil tracking masuk akal sebagai benda fisik kaku.

    Tiga uji yang dipakai, karena ketiganya bisa gagal secara independen:

      panjang   : tongkat kaku, panjang piksel harus hampir tetap. Jika tidak,
                  detektor sedang menangkap dua objek berbeda (mis. tongkat +
                  lengan) dan menganggapnya satu tongkat.
      sudut     : lompatan sudut besar antarframe = gerakan tidak wajar atau
                  ujung tertukar.
      kecepatan : ujung tongkat tidak bisa berpindah lebih cepat dari ~1/2
                  panjang tongkat per frame pada gerakan drill manusia.
    """
    valid = [t for t in tracks if t.a is not None and t.b is not None]
    if len(valid) < 3:
        return {"status": "TIDAK CUKUP DATA", "n": len(valid)}

    lengths = np.array([t.length_px for t in valid], dtype=float)
    angles = np.array([t.angle_deg for t in valid], dtype=float)

    ang_jumps = [abs(_angle_delta(angles[i], angles[i - 1]))
                 for i in range(1, len(angles))]
    px_per_frame = []
    for i in range(1, len(valid)):
        d = (math.dist(valid[i].a, valid[i - 1].a) + math.dist(valid[i].b, valid[i - 1].b)) / 2
        px_per_frame.append(d / max(lengths[i], 1e-6))

    big_jumps = [j for j in ang_jumps if j > cfg.max_angle_jump_deg]
    length_cv = float(np.std(lengths) / max(np.mean(lengths), 1e-6))
    ratio_max = float(np.max(lengths) / max(np.min(lengths), 1e-6))

    return {
        "status": "DIPERIKSA",
        "n": len(valid),
        "length_mean_px": round(float(np.mean(lengths)), 2),
        "length_cv": round(length_cv, 4),
        "length_ratio_max": round(ratio_max, 3),
        "angle_jump_max_deg": round(max(ang_jumps), 2) if ang_jumps else None,
        "angle_jumps_over_limit": len(big_jumps),
        "speed_max_body_lengths_per_frame": round(max(px_per_frame), 4) if px_per_frame else None,
        "speed_p90": round(float(np.percentile(px_per_frame, 90)), 4) if px_per_frame else None,
    }


def _tracking_verdict(summary: dict) -> str:
    """Terjemahkan angka jadi keputusan: pakai / perbaiki dulu / buang."""
    det = summary["detection_rate"]
    cons = summary.get("consistency", {})
    length_cv = cons.get("length_cv")
    swaps = summary.get("swap_fixes", 0)

    problems = []
    if det < 0.5:
        problems.append(f"deteksi {det:.0%} < 50%")
    if length_cv is not None and length_cv > 0.15:
        problems.append(f"panjang tongkat tidak stabil (CV {length_cv:.2f})")
    if swaps > max(3, summary["frames"] // 100):
        problems.append(f"{swaps} koreksi tukar-ujung")
    if cons.get("angle_jumps_over_limit"):
        problems.append(f"{cons['angle_jumps_over_limit']} lompatan sudut melebihi batas")

    if not problems:
        return "LAYAK — fitur tongkat bisa dipakai"
    if det < 0.3:
        return "TIDAK LAYAK — deteksi terlalu jarang; perbaiki dataset Tahap 2-3 dulu"
    return "PERLU PERBAIKAN — " + "; ".join(problems)


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #


def write_stick_csv(tracks: list[FrameTrack], path: str, clip: str, series: int,
                    frame_w: int, frame_h: int) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(STICK_CSV_COLUMNS), extrasaction="ignore")
        w.writeheader()
        for t in tracks:
            w.writerow(t.as_row(clip, series, frame_w, frame_h))
    return path


def track_series(
    clips: list[dict],
    weights: str,
    cfg: TrackingConfig | None = None,
    out_dir: str = ".",
    combined_name: str = "stick_all.csv",
) -> tuple[str, list[FrameTrack], list[dict]]:
    """Tracking untuk semua klip. Menulis CSV per klip + CSV gabungan.

    Baris ditulis per klip langsung ke berkas gabungan saat klip itu selesai,
    bukan dikumpulkan di memori lalu ditulis di akhir. Konsekuensinya: kalau
    klip ke-7 dari 10 gagal, CSV gabungan tetap berisi 6 klip yang sudah
    berhasil, dan tidak ada pekerjaan yang hilang.
    """
    cfg = cfg or TrackingConfig()
    os.makedirs(out_dir, exist_ok=True)
    combined = os.path.join(out_dir, combined_name)
    summaries: list[dict] = []
    all_tracks: list[FrameTrack] = []

    with open(combined, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(STICK_CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()

        for i, c in enumerate(clips, start=1):
            path = c.get("path") or c.get("file")
            if not path:
                raise ValueError(f"klip ke-{i} tanpa kunci 'path'/'file': {c}")
            series = int(c.get("series", i))
            name = c.get("label") or os.path.splitext(os.path.basename(str(path)))[0]
            print(f"[{i}/{len(clips)}] tracking {name} (series {series}) ...")
            try:
                tracks, summary = track_clip(path, weights, cfg, series=series, clip_name=name)
            except Exception as exc:
                # Satu klip rusak tidak boleh membatalkan seluruh notebook.
                msg = f"{type(exc).__name__}: {exc}"
                print(f"  GAGAL — {msg}")
                summaries.append({"clip": name, "series": series, "error": msg})
                continue

            summaries.append(summary)
            all_tracks.extend(tracks)
            write_stick_csv(tracks, os.path.join(out_dir, f"{name}_stick.csv"),
                            name, series, summary["frame_w"], summary["frame_h"])
            for t in tracks:
                writer.writerow(t.as_row(name, series, summary["frame_w"], summary["frame_h"]))
            f.flush()
            print(f"  deteksi {summary['detection_rate']:.0%} | "
                  f"swap {summary['swap_fixes']} | isi {summary['gap_filled']} | "
                  f"{summary['verdict']}")

    ok = sum(1 for s in summaries if "error" not in s)
    print(f"\nCSV gabungan: {combined} ({ok}/{len(clips)} klip berhasil, "
          f"{len(all_tracks)} baris track)")
    return combined, all_tracks, summaries


def read_stick_csv(path: str) -> list[dict]:
    from .schema import validate_columns  # noqa: PLC0415

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        validate_columns(reader.fieldnames or [], STICK_CSV_COLUMNS, os.path.basename(path))
        return list(reader)
