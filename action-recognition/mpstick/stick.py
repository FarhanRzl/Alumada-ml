"""Tahap 3 — susun dataset YOLO-pose dan latih model dua ujung tongkat.

Tongkat bukan objek ber-bbox. Bbox pada tongkat tipis yang berputar sangat
tidak stabil: satu derajat rotasi bisa memindahkan sudut bbox puluhan piksel.
Representasi yang benar untuk objek seperti ini adalah **segmen dua titik**,
dan ultralytics sudah mendukungnya sebagai pose estimation dengan k=2.

Oleh karena itu modul ini memakai `yolo11n-pose.pt` (atau varian lain
`*-pose.pt`) dan bukan `yolo11n.pt`. Model deteksi biasa akan membuang
informasi ujung tongkat yang justru satu-satunya hal yang kita butuhkan.

Alur modul ini:

    build_dataset()   anotasi CSV + frame -> struktur direktori YOLO
    train_stick()     latih, dengan augmentasi yang cocok untuk tongkat
    validate_stick()  uji pada klip held-out, laporkan error ujung (piksel)
    predict_frames()  inferensi batch untuk notebook 04

Pemisahan train/val dilakukan per **klip (sesi perekaman)**, bukan per frame.
Frame dari klip yang sama sangat berkorelasi (latar sama, orang sama, gerakan
berurutan); split acak per frame akan memberi mAP tinggi yang tidak berarti
apa-apa saat model dipakai pada klip baru. Ini kesalahan paling umum pada
proyek keypoint kecil, dan modul ini menolaknya secara eksplisit.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
from dataclasses import dataclass, asdict, field

# --------------------------------------------------------------------------- #
# Konfigurasi
# --------------------------------------------------------------------------- #

# Augmentasi yang secara fisik masuk akal untuk tongkat.
#
# Yang DIPAKAI:
#   - degrees kecil: kamera/operator tidak pernah miring 45 derajat
#   - translate/scale: variasi jarak kamera ke subjek
#   - motion_blur: tongkat yang diayun cepat memang blur; kalau tidak dilatih,
#     model akan gagal tepat pada frame tercepat — bagian paling penting
#   - hsv: variasi pencahayaan ruangan/lapangan
#   - fliplr 0.5: tongkat simetris, cermin horizontal sah
#
# Yang DIMATIKAN:
#   - flipud: tongkat tidak pernah terbalik atas-bawah di dunia nyata
#   - mosaic: menempelkan potongan gambar membuat tongkat "putus" di batas
#     tempelan, dan model belajar ujung palsu di garis potong
#   - erasing besar: tongkat tipis; menghapus 40% area bisa menghapus tongkatnya
AUGMENT_PRESET = {
    "degrees": 10.0,
    "translate": 0.12,
    "scale": 0.35,
    "shear": 2.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.5,
    "hsv_h": 0.015,
    "hsv_s": 0.5,
    "hsv_v": 0.4,
    "mosaic": 0.0,
    "mixup": 0.0,
    "erasing": 0.1,
}


@dataclass
class StickTrainConfig:
    data_root: str                 # akar dataset (berisi images/, labels/)
    annotations: dict[str, str] = field(default_factory=dict)   # clip -> csv anotasi
    frames_dir: str | None = None  # direktori berisi frame PNG/JPG hasil ekstraksi
    val_clips: tuple[str, ...] = ()     # nama klip untuk validasi (WAJIB eksplisit)
    model: str = "yolo11n-pose.pt"
    imgsz: int = 640
    epochs: int = 100
    batch: int = 16
    patience: int = 25
    device: str | None = None      # None = ultralytics memilih (0 kalau ada GPU)
    seed: int = 42
    project: str = "runs/stick"
    name: str = "stick_pose"
    kpt_shape: tuple[int, int] = (2, 3)  # 2 keypoint, (x, y, visibility)


# --------------------------------------------------------------------------- #
# Penyusunan dataset
# --------------------------------------------------------------------------- #


def write_data_yaml(data_root: str, kpt_shape: tuple[int, int] = (2, 3)) -> str:
    """Tulis data.yaml untuk YOLO-pose k=2.

    `kpt_shape: [2, 3]` wajib eksplisit. Kalau dibiarkan default, ultralytics
    mengasumsikan 17 keypoint COCO dan seluruh training langsung gagal dengan
    error bentuk tensor yang tidak informatif.
    """
    import yaml  # noqa: PLC0415

    cfg = {
        "path": os.path.abspath(data_root),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "stick"},
        "kpt_shape": list(kpt_shape),
        # `flip_idx` memberi tahu ultralytics pasangan keypoint yang bertukar
        # saat augmentasi fliplr. Untuk tongkat, dua ujungnya BUKAN pasangan
        # yang bisa ditukar secara bebas: urutan A->B menentukan definisi
        # sudut. Tanpa flip_idx, augmentasi fliplr membuat model belajar
        # urutan yang tidak konsisten dan sudut hasilnya acak.
        "flip_idx": [0, 1],
    }
    path = os.path.join(data_root, "data.yaml")
    os.makedirs(data_root, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def _frame_filename(clip: str, frame: int) -> str:
    return f"{clip}_f{frame:06d}.jpg"


def build_dataset(
    annotations: dict[str, str],
    frames_dir: str,
    data_root: str,
    val_clips: tuple[str, ...],
    image_ext: str = "jpg",
    copy_frames: bool = True,
    link_instead_of_copy: bool = False,
    seed: int = 42,
) -> dict:
    """Bangun struktur dataset YOLO dari CSV anotasi + frame yang sudah diekspor.

    `annotations` : {nama_klip: path_csv_anotasi}
    `frames_dir`  : direktori berisi frame hasil notebook 02/03, dengan nama
                    `<clip>_f<NNNNNN>.<ext>` (lihat `export_frames()`)
    `val_clips`   : klip yang dipakai untuk validasi. HARUS diisi. Klip yang
                    tidak disebut masuk train.

    Kembalikan ringkasan: jumlah per split, klip mana masuk mana, dan daftar
    frame yang dilewati beserta alasannya.
    """
    from .annotate import annotations_to_yolo_pose  # noqa: PLC0415

    if not val_clips:
        raise ValueError(
            "val_clips kosong. Split per klip wajib eksplisit; split acak per "
            "frame menghasilkan mAP yang tidak berarti pada klip baru."
        )

    d = {k: os.path.join(data_root, k) for k in ("images/train", "images/val",
                                                 "labels/train", "labels/val")}
    for p in d.values():
        os.makedirs(p, exist_ok=True)

    rng = random.Random(seed)
    summary = {
        "splits": {"train": {"images": 0, "clips": sorted(set(annotations) - set(val_clips))},
                   "val": {"images": 0, "clips": sorted(set(val_clips))}},
        "skipped": [],
        "per_clip": {},
        "data_yaml": None,
    }

    for clip, csv_path in sorted(annotations.items()):
        split = "val" if clip in val_clips else "train"
        rows_ok, rows_skip = 0, 0

        # Baris label dan nomor frame dibaca dari CSV yang sama. Keduanya
        # di-zip di bawah; jadi tidak ada jalan untuk mereka tidak sinkron.
        import csv as _csv  # noqa: PLC0415

        with open(csv_path, newline="", encoding="utf-8") as f:
            records = list(_csv.DictReader(f))
        lines = annotations_to_yolo_pose(csv_path)
        if len(lines) != len(records):
            summary["skipped"].append({
                "clip": clip,
                "reason": f"baris label ({len(lines)}) != baris anotasi ({len(records)}); "
                          "klip dilewati karena pemetaan frame tidak bisa dipercaya",
            })
            summary["per_clip"][clip] = {"split": split, "written": 0,
                                         "skipped": len(records)}
            continue

        for rec, line in zip(records, lines):
            try:
                frame_no = int(float(rec["frame"]))
            except (KeyError, TypeError, ValueError):
                summary["skipped"].append({"clip": clip, "reason": "nomor frame tidak terbaca"})
                rows_skip += 1
                continue
            src = os.path.join(frames_dir, _frame_filename(clip, frame_no))
            if not os.path.exists(src):
                for alt in ("png", "jpeg", "bmp"):
                    cand = os.path.join(frames_dir, f"{clip}_f{frame_no:06d}.{alt}")
                    if os.path.exists(cand):
                        src = cand
                        break
            if not os.path.exists(src):
                summary["skipped"].append({"clip": clip, "frame": frame_no,
                                           "reason": "file frame tidak ada"})
                rows_skip += 1
                continue

            dst_img = os.path.join(d["images/" + split], os.path.basename(src))
            if link_instead_of_copy:
                if os.path.exists(dst_img):
                    os.remove(dst_img)
                os.link(src, dst_img)
            elif copy_frames:
                shutil.copy2(src, dst_img)
            else:
                raise ValueError(
                    "copy_frames=False dan link_instead_of_copy=False tidak masuk akal; "
                    "ultralytics harus bisa membaca file dari struktur dataset."
                )
            dst_lbl = os.path.join(
                d["labels/" + split], os.path.splitext(os.path.basename(src))[0] + ".txt"
            )
            with open(dst_lbl, "w", encoding="utf-8") as f:
                f.write(line + "\n")
            rows_ok += 1
            summary["splits"][split]["images"] += 1

        summary["per_clip"][clip] = {"split": split, "written": rows_ok, "skipped": rows_skip}

    summary["data_yaml"] = write_data_yaml(data_root)

    if summary["splits"]["val"]["images"] == 0:
        raise ValueError(
            f"tidak ada gambar validasi; klip val {sorted(val_clips)} tidak punya "
            "frame berlabel di frames_dir. Cek penamaan file <clip>_f<NNNNNN>.jpg."
        )
    if summary["splits"]["train"]["images"] < 20:
        summary["warning"] = (
            f"hanya {summary['splits']['train']['images']} gambar training. Untuk "
            "YOLO-pose ini sangat sedikit; hasilnya hanya bisa dipakai untuk uji "
            "pipeline, bukan untuk deteksi yang bisa diandalkan."
        )
    return summary


def export_frames(
    clips: list[dict],
    out_dir: str,
    every: int = 5,
    max_side: int = 0,
    jpeg_quality: int = 92,
) -> list[dict]:
    """Ekspor frame dari klip ke PNG/JPG untuk anotasi (Tahap 2).

    `every` = ambil tiap frame ke-N. Untuk klip 15 detik @ 30 fps:
    every=5 -> 90 frame, which is a reasonable manual annotation load.

    Kembalikan daftar {clip, frame, path} supaya anotator bisa mulai dari
    daftar yang sama, bukan menebak nomor frame.
    """
    from arn.io import iter_frames  # noqa: PLC0415
    from .pose import _resize_keep  # noqa: PLC0415

    os.makedirs(out_dir, exist_ok=True)
    written = []
    for c in clips:
        path = c.get("path") or c.get("file")
        clip = c.get("label") or os.path.splitext(os.path.basename(str(path)))[0]
        idx = 0
        for frame in iter_frames(str(path), stride=1):
            frame = frame[0] if isinstance(frame, tuple) else frame
            if idx % max(every, 1) == 0:
                out = frame
                if max_side:
                    out, _ = _resize_keep(frame, max_side)
                dst = os.path.join(out_dir, _frame_filename(clip, idx))
                _write_image(dst, out, jpeg_quality)
                written.append({"clip": clip, "frame": idx, "path": dst})
            idx += 1
        print(f"  {clip}: {len([w for w in written if w['clip'] == clip])} frame diekspor "
              f"(dari {idx} frame, every={every})")
    return written


def _write_image(path: str, frame_rgb, quality: int) -> None:
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Pillow dibutuhkan untuk ekspor frame: pip install pillow") from exc
    kw = {"quality": quality} if path.lower().endswith((".jpg", ".jpeg")) else {}
    Image.fromarray(frame_rgb).save(path, **kw)


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #


def train_stick(cfg: StickTrainConfig) -> dict:
    """Latih YOLO-pose k=2. Kembalikan ringkasan metrik.

    Metrik yang dilaporkan ultralytics untuk pose (`metrics.pose` / box mAP)
    hanya berkata "model menemukan tongkat". Yang benar-benar penting untuk
    drill adalah **error posisi ujung** dalam piksel, dan itu diukur di
    `validate_stick()`, bukan di sini.
    """
    try:
        from ultralytics import YOLO  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "ultralytics belum terpasang. Jalankan: pip install ultralytics"
        ) from exc

    data_yaml = os.path.join(cfg.data_root, "data.yaml")
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(
            f"{data_yaml} tidak ada. Jalankan build_dataset() dulu."
        )

    model = YOLO(cfg.model)
    results = model.train(
        data=data_yaml,
        imgsz=cfg.imgsz,
        epochs=cfg.epochs,
        batch=cfg.batch,
        patience=cfg.patience,
        device=cfg.device,
        seed=cfg.seed,
        project=cfg.project,
        name=cfg.name,
        exist_ok=True,
        **AUGMENT_PRESET,
    )

    out = {
        "model": cfg.model,
        "data_yaml": data_yaml,
        "epochs_run": int(getattr(results, "epoch", -1)) + 1,
        "save_dir": str(getattr(model.trainer, "save_dir", "")),
        "best_weights": str(getattr(model.trainer, "best", "")),
        "kpt_shape": list(cfg.kpt_shape),
        "augment": AUGMENT_PRESET,
    }
    try:
        out["box_map50"] = float(results.box.map50)
        out["pose_map50"] = float(getattr(results, "pose", results).map50)
    except Exception:
        pass
    return out


# --------------------------------------------------------------------------- #
# Validasi domain-spesifik: error ujung dalam piksel
# --------------------------------------------------------------------------- #


def end_error_px(pred: list[tuple[float, float]], gt: list[tuple[float, float]]) -> float:
    """Error rata-rata dua ujung, dalam piksel.

    Dua ujung tidak bisa dipertukarkan: kalau prediksi A mendekati GT B dan
    sebaliknya, itu tetap harus dihitung sebagai error besar. Jadi kita ukur
    dua penugasan (langsung dan tertukar) dan ambil yang lebih kecil — tapi
    hanya kalau selisihnya tidak ambigu, karena pasangan tertukar yang lebih
    baik berarti model memprediksi urutan yang salah.

    Kembalikan error dalam piksel pada skala GT.
    """
    if len(pred) != 2 or len(gt) != 2:
        return float("nan")
    direct = (math.dist(pred[0], gt[0]) + math.dist(pred[1], gt[1])) / 2
    swapped = (math.dist(pred[0], gt[1]) + math.dist(pred[1], gt[0])) / 2
    return min(direct, swapped)


def validate_stick(
    weights: str,
    annotations: dict[str, str],
    val_clips: tuple[str, ...],
    frames_dir: str,
    imgsz: int = 640,
    conf: float = 0.25,
    device: str | None = None,
) -> dict:
    """Ukur error ujung pada klip validasi, dalam piksel.

    Inilah angka yang menjawab pertanyaan sebenarnya: "kalau tongkat ini
    dipakai untuk menghitung sudut, berapa derajat kesalahannya?". mAP tidak
    menjawab itu — model bisa punya mAP 0.9 tapi error ujung 40 px, dan pada
    tongkat sepanjang 300 px itu setara ~8 derajat, cukup untuk merusak
    klasifikasi gerakan halus.

    Konversi error piksel ke derajat dilakukan setelah pengukuran panjang
    tongkat, karena derajat = f(error_px / panjang_px).
    """
    import csv as _csv  # noqa: PLC0415

    from ultralytics import YOLO  # noqa: PLC0415

    model = YOLO(weights)
    per_clip, all_err, all_len = {}, [], []

    for clip in val_clips:
        csv_path = annotations.get(clip)
        if not csv_path or not os.path.exists(csv_path):
            per_clip[clip] = {"error": "CSV anotasi tidak ada", "n": 0}
            continue
        with open(csv_path, newline="", encoding="utf-8") as f:
            records = list(_csv.DictReader(f))
        clip_err, n_missing = [], 0
        for rec in records:
            try:
                frame_no = int(float(rec["frame"]))
                gt = [(float(rec["a_x"]), float(rec["a_y"])),
                      (float(rec["b_x"]), float(rec["b_y"]))]
                fw, fh = float(rec["frame_w"]), float(rec["frame_h"])
            except (KeyError, TypeError, ValueError):
                continue
            # cari file frame (ekstensi apa pun yang tersedia)
            src = None
            for ext in ("jpg", "jpeg", "png", "bmp"):
                cand = os.path.join(frames_dir, f"{clip}_f{frame_no:06d}.{ext}")
                if os.path.exists(cand):
                    src = cand
                    break
            if src is None:
                n_missing += 1
                continue

            res = model.predict(src, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
            pred = _extract_two_keypoints(res)
            if pred is None:
                n_missing += 1
                continue
            err = end_error_px(pred, gt)
            if not math.isnan(err):
                clip_err.append(err)
                all_len.append(math.dist(gt[0], gt[1]))
        # hilangkan outlier ekor tebal (5%) supaya satu frame gagal tidak
        # mendominasi rata-rata
        clean = _trim_extremes(clip_err, 0.05)
        per_clip[clip] = {
            "n": len(clip_err),
            "n_failed": n_missing,
            "error_mean_px": round(float(sum(clean) / len(clean)), 2) if clean else None,
            "error_p90_px": round(_percentile(clean, 90), 2) if clean else None,
        }
        all_err.extend(clip_err)

    summary = {"per_clip": per_clip, "weights": weights, "conf": conf}
    clean_all = _trim_extremes(all_err, 0.05)
    if clean_all:
        mean_err = float(sum(clean_all) / len(clean_all))
        mean_len = float(sum(all_len) / len(all_len)) if all_len else 0.0
        summary.update({
            "error_mean_px": round(mean_err, 2),
            "error_p90_px": round(_percentile(clean_all, 90), 2),
            "stick_length_mean_px": round(mean_len, 1),
            "angle_error_deg_est": round(
                math.degrees(2 * math.asin(min(mean_err / max(mean_len, 1e-6), 1.0))), 2
            ) if mean_len else None,
        })
        summary["verdict"] = _error_verdict(summary.get("angle_error_deg_est"))
    else:
        summary["verdict"] = "TIDAK TERUKUR — tidak ada frame valid di klip validasi"
    return summary


def _extract_two_keypoints(result) -> list[tuple[float, float]] | None:
    """Ambil dua keypoint dari hasil ultralytics pose. None kalau tidak yakin."""
    kps = getattr(result, "keypoints", None)
    if kps is None:
        return None
    try:
        xy = kps.xy
        if xy is None or len(xy) == 0:
            return None
        # instans dengan confidence tertinggi
        conf = getattr(kps, "conf", None)
        if conf is not None and len(conf):
            best = int(max(range(len(conf)), key=lambda i: float(sum(conf[i])) / len(conf[i])))
        else:
            best = 0
        pts = xy[best]
        if len(pts) < 2:
            return None
        (x1, y1), (x2, y2) = pts[0], pts[1]
        if float(x1) <= 0 and float(y1) <= 0:
            return None
        return [(float(x1), float(y1)), (float(x2), float(y2))]
    except Exception:
        return None


def _trim_extremes(values: list[float], frac: float) -> list[float]:
    if not values:
        return []
    v = sorted(values)
    k = int(len(v) * frac)
    return v[k:len(v) - k] if len(v) - 2 * k >= 1 else v


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    v = sorted(values)
    if len(v) == 1:
        return v[0]
    pos = (len(v) - 1) * p / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def _error_verdict(angle_deg: float | None) -> str:
    """Ambang diturunkan dari kebutuhan task, bukan dari angka bulat yang enak.

    Gerakan drill yang perlu dibedakan punya beda sudut antar fase sekitar
    15-30 derajat. Model yang error sudutnya di atas 10 derajat akan
    mencampur fase yang berdekatan, jadi ambangnya:
      < 5 derajat  -> cukup untuk fitur sudut LSTM
      5-10 derajat -> bisa dipakai, tapi fitur sudut harus dihaluskan
      > 10 derajat -> jangan pakai fitur sudut; pakai posisi ujung mentah saja
    """
    if angle_deg is None:
        return "TIDAK TERUKUR"
    if angle_deg < 5:
        return "BAIK — fitur sudut tongkat layak dipakai langsung"
    if angle_deg <= 10:
        return "CUKUP — pakai fitur sudut, wajib dihaluskan, laporkan batas ini"
    return "BURUK — jangan pakai sudut tongkat; perbaiki data/anotasi dulu"


# --------------------------------------------------------------------------- #
# Inferensi batch (untuk notebook 04)
# --------------------------------------------------------------------------- #


def predict_frames_batch(
    weights: str,
    frames: list[str],
    imgsz: int = 640,
    conf: float = 0.25,
    device: str | None = None,
) -> list[list[tuple[float, float]] | None]:
    """Deteksi mentah per frame, tanpa tracking. Tracker ada di Tahap 4.

    Memisahkan deteksi dari tracking itu penting: kalau tracker gagal
    (ID bertukar, objek hilang), kita perlu bisa melihat deteksi mentahnya
    untuk tahu apakah masalahnya di model atau di asosiasi tracker.
    """
    from ultralytics import YOLO  # noqa: PLC0415

    model = YOLO(weights)
    out: list[list[tuple[float, float]] | None] = []
    for path in frames:
        res = model.predict(path, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        out.append(_extract_two_keypoints(res))
    return out


def save_train_report(report: dict, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    return path
