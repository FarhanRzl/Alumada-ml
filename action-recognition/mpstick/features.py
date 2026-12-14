"""Tahap 5 — feature engineering: normalisasi, sudut, kecepatan, imputasi, smoothing.

Modul ini menjawab satu pertanyaan: **apa sebenarnya yang dilihat LSTM?**

Kalau jawabannya "koordinat mentah dalam piksel", maka model akan belajar
posisi kamera, bukan gerakan. Subjek yang berdiri 1 meter lebih jauh
menghasilkan koordinat yang berbeda jauh untuk gerakan yang identik. Semua
normalisasi di sini ada untuk membunuh sumber variasi yang tidak relevan,
dan menyisakan hanya gerakan.

Tiga sistem koordinat dipakai, dan pemilihan ketiganya bukan selera:

    image space   (x, y) piksel. Dipakai HANYA untuk audit dan overlay.
    body-centered (x - hip_mid) / shoulder_span.
                  Translasi hilang (subjek bergeser di frame), skala hilang
                  (jarak kamera berubah). Ini yang masuk LSTM.
    polar tongkat (panjang/span, sin θ, cos θ).
                  Sudut disimpan sebagai sin/cos, bukan derajat mentah. Alasannya:
                  derajat 179 dan 1 adalah 2 derajat berdekatan, tapi sebagai
                  skalar bernilai 178. Jaringan saraf akan melihatnya sebagai
                  lompatan raksasa. sin/cos menghilangkan diskontinuitas itu.

Urutan pemrosesan penting dan tidak bisa ditukar:
    1. audit mentah       (deteksi lubang & outlier SEBELUM diisi)
    2. imputasi           (isi, tandai mana yang hasil isian)
    3. normalisasi        (pakai skala dari data valid saja)
    4. turunan waktu      (setelah normalisasi & imputasi, supaya tidak
                           menghitung selisih dari koordinat piksel mentah
                           yang skalanya berubah-ubah)
    5. smoothing          (paling akhir, supaya turunan sudah dihitung dari
                           sinyal yang jujur — menghaluskan dulu lalu
                           menurunkan akan menyembunyikan lonjakan asli)
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from .schema import BODY_POINTS, FEATURE_SETS, LANDMARK_INDEX

# Indeks titik tubuh yang dipakai untuk menghitung sudut sendi.
# Hanya memakai BODY_POINTS (yang memang diekstrak Tahap 1).
_IDX = {name: i for i, name in enumerate(BODY_POINTS)}

# Definisi sudut sendi: (nama, titik A, titik puncak B, titik C).
# Sudut diukur di B. Dipilih yang benar-benar berubah saat drill tongkat:
# siku (ayunan), bahu (angkat lengan), lutut (kuda-kuda), dan inklinasi
# batang tubuh (bungkuk/tegak).
JOINT_ANGLES: tuple[tuple[str, str, str, str], ...] = (
    ("left_elbow", "left_shoulder", "left_elbow", "left_wrist"),
    ("right_elbow", "right_shoulder", "right_elbow", "right_wrist"),
    ("left_shoulder", "left_elbow", "left_shoulder", "left_hip"),
    ("right_shoulder", "right_elbow", "right_shoulder", "right_hip"),
    ("left_knee", "left_hip", "left_knee", "left_ankle"),
    ("right_knee", "right_hip", "right_knee", "right_ankle"),
    ("left_hip", "left_shoulder", "left_hip", "left_knee"),
    ("right_hip", "right_shoulder", "right_hip", "right_knee"),
    ("left_wrist_rel_branch", "left_shoulder", "left_hip", "left_wrist"),
    ("right_wrist_rel_branch", "right_shoulder", "right_hip", "right_wrist"),
)

MIN_VISIBILITY = 0.5      # di bawah ini landmark dianggap tidak ada
MAX_GAP_FILL = 10         # frame bolong maksimum yang masih diimputasi
OUTLIER_Z = 4.0           # ambang outlier pada turunan (z-score robust)
SPAN_FLOOR_FRAC = 0.3     # lantai lebar bahu = 0.3 x median klip (lihat body_scale_ex)
SPAN_MIN_MEDIAN_PX = 5.0  # median lebar bahu < ini = seluruh klip rusak -> ValueError
TORSO_FLOOR_FRAC = 0.8    # lantai panjang torso = 0.8 x median klip (skala normalisasi)


class Skala(NamedTuple):
    """Hasil `body_scale_ex` — named, bukan tuple posisi.

    Sebelumnya fungsi ini mengembalikan tuple 4 lalu 5 lalu 6 nilai. Setiap
    penambahan bidang membuat pemanggil yang tidak diperbarui gagal dengan
    `too many values to unpack` atau, lebih buruk, menukar arti dua nilai
    (span dipakai sebagai torso). NamedTuple membuat kesalahan itu mustahil.
    """
    hip_mid: np.ndarray        # (T,2) titik tengah pinggul, asal koordinat
    span: np.ndarray           # (T,)  lebar bahu 2D px — acuan panjang tongkat
    torso: np.ndarray          # (T,)  panjang torso px — INI skala normalisasi
    n_hip: int                 # frame dengan pinggul benar-benar terlihat
    n_sh: int                  # frame dengan bahu benar-benar terlihat
    n_span_floored: int        # frame yang lebar bahunya dilantai
    n_torso_floored: int       # frame yang panjang torsonya dilantai


@dataclass
class ClipFrames:
    """Data satu klip dalam bentuk python murni, siap dinormalisasi."""

    clip: str
    series: int
    frames: np.ndarray            # (T,) int, harus rapat 0..T-1
    fps: float
    frame_w: float
    frame_h: float
    body_xy: np.ndarray           # (T, P, 2) piksel, NaN kalau tidak ada
    body_vis: np.ndarray          # (T, P) 0..1
    stick_ab: np.ndarray | None   # (T, 2, 2) piksel, NaN kalau tidak ada
    stick_conf: np.ndarray | None  # (T, 2)
    stick_source: np.ndarray | None  # (T,) str

    @property
    def T(self) -> int:
        return int(self.frames.shape[0])


# --------------------------------------------------------------------------- #
# Muat dari CSV (keluaran notebook 02 dan 04)
# --------------------------------------------------------------------------- #


def _f(v, default=float("nan")) -> float:
    try:
        if v is None or v == "":
            return default
        return float(v)
    except (TypeError, ValueError):
        return default


def load_clip(
    clip: str,
    series: int,
    pose_rows: list[dict],
    stick_rows: list[dict] | None,
    fps: float,
) -> ClipFrames:
    """Gabungkan baris CSV pose + tongkat menjadi satu tensor per klip.

    Penggabungan memakai kolom `frame` sebagai kunci. Frame yang ada di CSV
    pose tapi tidak ada di CSV tongkat (atau sebaliknya) diisi NaN, bukan
    dibuang — supaya kedua sinyal tetap sinkron secara temporal. Membuang
    baris akan membuat indeks waktu body dan stick bergeser relatif satu
    sama lain, dan LSTM akan belajar korelasi palsu.
    """
    pose_by_frame = {}
    for r in pose_rows:
        if r.get("clip") and r["clip"] != clip:
            continue
        fr = int(_f(r.get("frame"), -1))
        if fr < 0:
            continue
        pose_by_frame[fr] = r

    stick_by_frame = {}
    if stick_rows:
        for r in stick_rows:
            if r.get("clip") and r["clip"] != clip:
                continue
            fr = int(_f(r.get("frame"), -1))
            if fr < 0:
                continue
            stick_by_frame[fr] = r

    all_frames = sorted(set(pose_by_frame) | set(stick_by_frame))
    if not all_frames:
        raise ValueError(f"klip {clip}: tidak ada baris pose maupun tongkat")
    if all_frames != list(range(all_frames[0], all_frames[-1] + 1)):
        # Ada nomor frame yang hilang total (bukan sekadar pose/stick kosong).
        # Tanpa ini, fps efektif jadi bohong dan turunan waktu salah skala.
        missing = sorted(set(range(all_frames[0], all_frames[-1] + 1)) - set(all_frames))
        raise ValueError(
            f"klip {clip}: {len(missing)} nomor frame hilang (mis. {missing[:5]}). "
            "Rentang frame harus rapat; periksa ekstraksi Tahap 1/4."
        )

    T = len(all_frames)
    P = len(BODY_POINTS)
    body_xy = np.full((T, P, 2), np.nan, dtype=np.float32)
    body_vis = np.zeros((T, P), dtype=np.float32)
    frame_w = frame_h = np.nan

    for i, fr in enumerate(all_frames):
        r = pose_by_frame.get(fr)
        if not r:
            continue
        frame_w = _f(r.get("frame_w"), frame_w)
        frame_h = _f(r.get("frame_h"), frame_h)
        for p, name in enumerate(BODY_POINTS):
            x, y, v = _f(r.get(f"{name}_x")), _f(r.get(f"{name}_y")), _f(r.get(f"{name}_v"), 0.0)
            body_vis[i, p] = 0.0 if math.isnan(v) else float(v)
            if not (math.isnan(x) or math.isnan(y)):
                body_xy[i, p, 0] = x
                body_xy[i, p, 1] = y

    stick_ab = stick_conf = stick_source = None
    if stick_rows:
        stick_ab = np.full((T, 2, 2), np.nan, dtype=np.float32)
        stick_conf = np.zeros((T, 2), dtype=np.float32)
        stick_source = np.empty(T, dtype=object)
        stick_source[:] = "missing"
        for i, fr in enumerate(all_frames):
            r = stick_by_frame.get(fr)
            if not r:
                continue
            stick_source[i] = r.get("stick_source") or "missing"
            c = _f(r.get("stick_confidence"), 0.0)
            for k, pfx in enumerate(("a", "b")):
                x, y = _f(r.get(f"{pfx}_x")), _f(r.get(f"{pfx}_y"))
                if not (math.isnan(x) or math.isnan(y)):
                    stick_ab[i, k, 0] = x
                    stick_ab[i, k, 1] = y
                    stick_conf[i, k] = 0.0 if math.isnan(c) else float(c)
            if math.isnan(frame_w) or math.isnan(frame_h):
                frame_w = _f(r.get("frame_w"), frame_w)
                frame_h = _f(r.get("frame_h"), frame_h)

    return ClipFrames(
        clip=clip, series=series, frames=np.array(all_frames, dtype=np.int32),
        fps=float(fps), frame_w=float(frame_w), frame_h=float(frame_h),
        body_xy=body_xy, body_vis=body_vis,
        stick_ab=stick_ab, stick_conf=stick_conf, stick_source=stick_source,
    )


# --------------------------------------------------------------------------- #
# Audit kualitas (sebelum apa pun diubah)
# --------------------------------------------------------------------------- #


def audit_clip(cf: ClipFrames) -> dict:
    """Ukur kualitas data MENTAH. Dijalankan sebelum imputasi apa pun.

    Angka dari fungsi ini yang masuk laporan akhir. Kalau imputasi dijalankan
    dulu, audit akan selalu terlihat sehat karena NaN sudah terisi — itu
    pelaporan yang menyesatkan.
    """
    T = cf.T
    body_missing = int(np.sum(np.isnan(cf.body_xy[..., 0])))
    body_cells = T * cf.body_xy.shape[1]
    low_vis = int(np.sum(cf.body_vis < MIN_VISIBILITY))
    longest_gap = _longest_nan_run(np.isnan(cf.body_xy[:, :, 0]).any(axis=1))

    out = {
        "clip": cf.clip,
        "series": cf.series,
        "frames": T,
        "duration_s": round(T / cf.fps, 2) if cf.fps else None,
        "body_missing_frac": round(body_missing / max(body_cells, 1), 4),
        "body_low_visibility_frac": round(low_vis / max(body_cells, 1), 4),
        "body_longest_gap_frames": longest_gap,
    }
    if cf.stick_ab is not None:
        stick_present = ~np.isnan(cf.stick_ab[:, 0, 0])
        out.update({
            "stick_present_frac": round(float(np.mean(stick_present)), 4),
            "stick_longest_gap_frames": _longest_nan_run(~stick_present),
            "stick_sources": _count_values(cf.stick_source),
        })
    return out


def _longest_nan_run(mask: np.ndarray) -> int:
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return int(best)


def _count_values(arr) -> dict:
    if arr is None:
        return {}
    out: dict[str, int] = {}
    for v in arr:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


# --------------------------------------------------------------------------- #
# Imputasi
# --------------------------------------------------------------------------- #


def impute_series(values: np.ndarray, mask: np.ndarray, max_gap: int = MAX_GAP_FILL) -> tuple[np.ndarray, np.ndarray]:
    """Isi lubang pendek dengan interpolasi linear. Kembalikan (nilai, mask_terisi).

    `values` (T,) atau (T, D). `mask` True = nilai sah, bentuk sama dengan values.

    Lubang > `max_gap` tidak diisi (tetap NaN). Alasannya sederhana: gerakan
    drill berlangsung dalam hitungan detik, jadi lubang 30 frame (= 1 detik
    pada 30 fps) berarti seluruh fase gerakan hilang. Mengisinya dengan garis
    lurus berarti mengarang gerakan.

    Untuk input (T, D), setiap kolom diimputasi independen terhadap lubangnya
    sendiri. Ini penting: satu koordinat bisa terlihat sementara koordinat
    lain tidak (visibility per-landmark), dan mengisi keduanya berdasarkan
    lubang gabungan akan mengisi nilai yang sebenarnya sudah ada.
    """
    values = np.asarray(values, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if values.shape != mask.shape:
        raise ValueError(
            f"bentuk values {values.shape} != bentuk mask {mask.shape}; "
            "mask harus menandai tiap sel, bukan tiap baris"
        )

    single = values.ndim == 1
    out = values[:, None] if single else values.copy()
    msk = mask[:, None] if single else mask
    filled = np.zeros_like(msk)

    for d in range(out.shape[1]):
        out[:, d], filled[:, d] = _impute_one(out[:, d], msk[:, d], max_gap)

    return (out[:, 0] if single else out), (filled[:, 0] if single else filled)


def _impute_one(col: np.ndarray, m: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Imputasi satu kolom 1D."""
    col = col.copy()
    filled = np.zeros_like(m)
    valid_idx = np.flatnonzero(m)
    if len(valid_idx) == 0:
        return col, filled

    # ekor depan/belakang: ulangi nilai terdekat (bukan NaN), karena frame
    # pertama tanpa pose berarti subjek sudah bergerak saat kamera mulai.
    first, last = int(valid_idx[0]), int(valid_idx[-1])
    for i in range(first):
        col[i] = col[first]
        filled[i] = True
    for i in range(last + 1, col.shape[0]):
        col[i] = col[last]
        filled[i] = True

    # lubang di tengah
    i = first
    while i <= last:
        if m[i]:
            i += 1
            continue
        j = i
        while j <= last and not m[j]:
            j += 1
        gap = j - i
        if gap <= max_gap and i - 1 >= 0 and j < col.shape[0]:
            for k in range(i, j):
                alpha = (k - (i - 1)) / float(j - (i - 1))
                col[k] = col[i - 1] * (1 - alpha) + col[j] * alpha
                filled[k] = True
        i = j

    return col, filled


# --------------------------------------------------------------------------- #
# Normalisasi
# --------------------------------------------------------------------------- #


def body_scale_ex(body_xy: np.ndarray, body_vis: np.ndarray) -> "Skala":
    """Skala per frame. Lihat `Skala` untuk arti tiap bidang.

    Kenapa bukan lebar bahu: lebar bahu adalah jarak 2D antara dua bahu,
    sehingga menyusut sampai 0.3 px saat orang menoleh (bahu saling menutupi).
    Membagi koordinat dengan angka yang menyusut membuat fitur meledak tanpa
    batas — terukur 566 sigma (1751 setelah windowing) pada 12 klip nyata,
    padahal skala wajar |x| < 5. Panjang torso hampir tegak lurus arah pandang
    dan tidak menyusut saat rotasi.

    Skala yang dipakai normalisasi adalah `torso`. `span` tetap dihitung dan
    dikembalikan karena tongkat butuh acuan panjang yang sama untuk semua klip
    (`panjang_tongkat / span`) dan karena diagnostiknya berguna.
    """
    ls, rs = _IDX["left_shoulder"], _IDX["right_shoulder"]
    lh, rh = _IDX["left_hip"], _IDX["right_hip"]
    T = body_xy.shape[0]

    hip_mid = np.full((T, 2), np.nan, dtype=np.float32)
    ok_hip = (body_vis[:, lh] >= MIN_VISIBILITY) & (body_vis[:, rh] >= MIN_VISIBILITY)
    hip_mid[ok_hip] = (body_xy[ok_hip, lh] + body_xy[ok_hip, rh]) / 2.0

    span = np.full(T, np.nan, dtype=np.float32)
    ok_sh = (body_vis[:, ls] >= MIN_VISIBILITY) & (body_vis[:, rs] >= MIN_VISIBILITY)
    d = np.linalg.norm(body_xy[ok_sh, ls] - body_xy[ok_sh, rs], axis=1)
    span[ok_sh] = d

    hip_mid, _ = impute_series(hip_mid, ~np.isnan(hip_mid[:, 0])[:, None].repeat(2, axis=1),
                               max_gap=MAX_GAP_FILL * 3)
    span, _ = impute_series(span, ~np.isnan(span), max_gap=MAX_GAP_FILL * 3)

    # Panjang torso: bahu-tengah ke pinggul-tengah. Butuh bahu DAN pinggul.
    # Frame yang hanya punya salah satunya tetap bisa dihitung karena hip_mid
    # sudah diimputasi di atas.
    torso = np.full(T, np.nan, dtype=np.float32)
    sh_mid = np.full((T, 2), np.nan, dtype=np.float32)
    sh_mid[ok_sh] = (body_xy[ok_sh, ls] + body_xy[ok_sh, rs]) / 2.0
    ok_both = ok_sh & ~np.isnan(hip_mid[:, 0])
    torso[ok_both] = np.linalg.norm(sh_mid[ok_both] - hip_mid[ok_both], axis=1)
    torso, _ = impute_series(torso, ~np.isnan(torso), max_gap=MAX_GAP_FILL * 3)

    _cek_skala_hidup(span, torso)
    if np.isnan(span).all():
        raise ValueError(
            "lebar bahu tidak pernah terdeteksi di klip ini; normalisasi skala "
            "tidak mungkin. Periksa ekstraksi pose (model_complexity/max_side)."
        )

    med_span = float(np.nanmedian(span))
    span = np.where(np.isnan(span), med_span, span)
    lantai_span = SPAN_FLOOR_FRAC * med_span
    n_span_floor = int(np.sum(span < lantai_span))
    span = np.maximum(span, max(lantai_span, 1e-3))

    med_torso = float(np.nanmedian(torso))
    torso = np.where(np.isnan(torso), med_torso, torso)
    lantai_torso = TORSO_FLOOR_FRAC * med_torso
    n_torso_floor = int(np.sum(torso < lantai_torso))
    torso = np.maximum(torso, max(lantai_torso, 1e-3))

    return Skala(hip_mid=hip_mid, span=span, torso=torso,
                 n_hip=int(np.sum(ok_hip)), n_sh=int(np.sum(ok_sh)),
                 n_span_floored=n_span_floor, n_torso_floored=n_torso_floor)


def _cek_skala_hidup(span: np.ndarray, torso: np.ndarray) -> None:
    """Skala yang kolaps di SELURUH klip = data rusak, harus berisik.

    Median beberapa piksel berarti pose detector gagal sepanjang klip (subjek
    terlalu jauh / bahu tidak pernah terbaca). Normalisasi tetap bisa dihitung
    secara matematis, tapi hasilnya tak bermakna dan masuk training sebagai
    angka ratusan sigma tanpa peringatan. Lebih baik gagal keras.
    """
    for arr, label in ((span, "lebar bahu"), (torso, "panjang torso")):
        med = float(np.nanmedian(arr)) if not np.isnan(arr).all() else float("nan")
        if not np.isfinite(med) or med < SPAN_MIN_MEDIAN_PX:
            raise ValueError(
                f"{label} kolaps di SELURUH klip (median {med:.2f} px < "
                f"{SPAN_MIN_MEDIAN_PX} px). Tidak ada normalisasi yang bermakna: "
                "membagi koordinat dengan skala sekecil ini menghasilkan fitur "
                "ratusan sigma yang diam-diam masuk training. Periksa ekstraksi "
                "pose klip ini (bahu saling menutupi / subjek terlalu jauh)."
            )


def body_scale(body_xy: np.ndarray, body_vis: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Versi 4-nilai untuk pemanggil lama: (hip_mid, span, n_hip, n_sh)."""
    s = body_scale_ex(body_xy, body_vis)
    return s.hip_mid, s.span, s.n_hip, s.n_sh


def normalize_body(body_xy: np.ndarray, body_vis: np.ndarray,
                   hip_mid: np.ndarray, skala: np.ndarray) -> np.ndarray:
    """(T,P,2) piksel -> (T,P,2) berpusat pinggul dan berskala `skala`.

    `skala` adalah panjang torso per frame (lihat body_scale_ex), BUKAN lebar
    bahu: lebar bahu menyusut saat orang menoleh dan membuat fitur meledak.
    """
    centered = body_xy - hip_mid[:, None, :]
    return (centered / skala[:, None, None]).astype(np.float32)


def stick_polar(stick_ab: np.ndarray, hip_mid: np.ndarray, skala: np.ndarray) -> np.ndarray:
    """(T,2,2) piksel -> (T,3) [panjang/span, sin θ, cos θ].

    Sudut diukur dari vektor A->B, dan panjang dinormalisasi dengan lebar bahu
    sehingga "tongkat 2x selebar bahu" tetap bermakna meski kamera menjauh.
    """
    T = stick_ab.shape[0]
    out = np.full((T, 3), np.nan, dtype=np.float32)
    ok = ~np.isnan(stick_ab[:, 0, 0]) & ~np.isnan(stick_ab[:, 1, 0])
    if not np.any(ok):
        return out
    vec = stick_ab[ok, 1, :] - stick_ab[ok, 0, :]
    length = np.linalg.norm(vec, axis=1)
    safe = np.maximum(length, 1e-6)
    out[ok, 0] = length / skala[ok]
    out[ok, 1] = vec[:, 1] / safe     # sin
    out[ok, 2] = vec[:, 0] / safe     # cos
    return out


# --------------------------------------------------------------------------- #
# Sudut sendi
# --------------------------------------------------------------------------- #


def joint_angles(norm_xy: np.ndarray, vis: np.ndarray) -> np.ndarray:
    """(T, P, 2) -> (T, n_angle) sudut dalam derajat, NaN kalau titik tak terlihat.

    Konvensi: sudut di titik puncak B dari vektor B->A dan B->C.
    Vektor nol (dua titik berimpit) menghasilkan NaN, bukan 0 — 0 derajat
    berarti "lurus sempurna", dan itu klaim yang salah untuk data hilang.
    """
    T = norm_xy.shape[0]
    out = np.full((T, len(JOINT_ANGLES)), np.nan, dtype=np.float32)
    for k, (_name, a, b, c) in enumerate(JOINT_ANGLES):
        ia, ib, ic = _IDX[a], _IDX[b], _IDX[c]
        va = norm_xy[:, ia] - norm_xy[:, ib]
        vc = norm_xy[:, ic] - norm_xy[:, ib]
        na = np.linalg.norm(va, axis=1)
        nc = np.linalg.norm(vc, axis=1)
        ok = (na > 1e-6) & (nc > 1e-6)
        cos = np.full(T, np.nan, dtype=np.float32)
        cos[ok] = np.clip(np.sum(va[ok] * vc[ok], axis=1) / (na[ok] * nc[ok]), -1.0, 1.0)
        out[:, k] = np.degrees(np.arccos(cos))
        # tandai tak terlihat
        out[~ok, k] = np.nan
        low = (vis[:, ia] < MIN_VISIBILITY) | (vis[:, ib] < MIN_VISIBILITY) | (vis[:, ic] < MIN_VISIBILITY)
        out[low, k] = np.nan
    return out


# --------------------------------------------------------------------------- #
# Turunan waktu
# --------------------------------------------------------------------------- #


def velocity(values: np.ndarray, fps: float, smooth_win: int = 0) -> np.ndarray:
    """Turunan waktu per detik. NaN mengalir ke tetangga (central difference).

    Memakai central difference (bukan forward difference) karena lebih akurat
    untuk sinyal halus dan tidak bias ke depan — penting saat fase gerakan
    ditentukan oleh posisi puncak.
    """
    a = np.asarray(values, dtype=np.float32)
    T = a.shape[0]
    if T < 2 or fps <= 0:
        return np.zeros_like(a)
    if smooth_win and smooth_win > 1:
        a = moving_average(a, smooth_win)
    out = np.zeros_like(a)
    out[1:-1] = (a[2:] - a[:-2]) * (fps / 2.0)
    out[0] = (a[1] - a[0]) * fps
    out[-1] = (a[-1] - a[-2]) * fps
    return out


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Moving average simetris yang tahan NaN.

    NaN diabaikan (bukan dianggap nol) lalu hasilnya dinormalisasi dengan
    jumlah sampel sah. Kalau seluruh jendela NaN, hasilnya NaN — jangan
    mengarang nilai.

    Jendela untuk `window=3` adalah [t-1, t, t+1] (3 sampel). Untuk `window=5`
    adalah [t-2 .. t+2]. Implementasi sebelumnya hanya memakai `window//2`
    sampel per sisi dan menghasilkan jendela 3 untuk `window=5` — jendela
    lebih kecil dari yang diminta, tanpa error apa pun.
    """
    if window < 2:
        return np.asarray(values, dtype=np.float32)
    a = np.asarray(values, dtype=np.float32)
    # Jendela asimetris: window=3 -> [-1,0,+1]; window=6 -> [-3,-2,-1,0,+1,+2].
    # Rumus `left = window//2; right = window-1-left` memberi jumlah sampel
    # TEPAT sebanyak `window`, sehingga window=3 tidak menjadi jendela 2.
    left = window // 2
    right = window - 1 - left
    flat = a.reshape(a.shape[0], -1) if a.ndim > 1 else a[:, None]
    T = flat.shape[0]
    num = np.zeros_like(flat)
    den = np.zeros_like(flat)
    for k in range(-left, right + 1):
        if k < 0:
            src = np.concatenate([np.full((-k, flat.shape[1]), np.nan, dtype=np.float32),
                                  flat[:T + k]], axis=0)
        elif k > 0:
            src = np.concatenate([flat[k:],
                                  np.full((k, flat.shape[1]), np.nan, dtype=np.float32)], axis=0)
        else:
            src = flat
        ok = ~np.isnan(src)
        num += np.where(ok, src, 0.0)
        den += ok.astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        res = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
    return res.reshape(a.shape).astype(np.float32)


def despike(values: np.ndarray, z_thresh: float = OUTLIER_Z, window: int = 15) -> tuple[np.ndarray, int]:
    """Buang lonjakan tunggal (spike) yang bukan gerakan.

    Metode: bandingkan tiap nilai dengan median lokal. Spike detektor (1-2
    frame meleset jauh) lolos dari moving average karena tetangganya sedikit,
    tapi gagal terhadap uji median lokal. Nilai yang diganti ditandai.

    Kembalikan (nilai_bersih, jumlah_diganti).
    """
    a = np.asarray(values, dtype=np.float32).copy()
    if a.shape[0] < window:
        return a, 0
    flat = a.reshape(a.shape[0], -1)
    mad = np.nanmedian(np.abs(flat - np.nanmedian(flat, axis=0)), axis=0)
    mad = np.where(mad < 1e-6, 1e-6, mad)
    replaced = 0
    for t in range(a.shape[0]):
        lo, hi = max(0, t - window // 2), min(a.shape[0], t + window // 2 + 1)
        local = np.nanmedian(flat[lo:hi], axis=0)
        z = np.abs(flat[t] - local) / (1.4826 * mad)
        bad = z > z_thresh
        if np.any(bad):
            flat[t, bad] = local[bad]
            replaced += int(np.sum(bad))
    return flat.reshape(a.shape).astype(np.float32), replaced


# --------------------------------------------------------------------------- #
# Perakitan fitur per klip
# --------------------------------------------------------------------------- #


@dataclass
class ClipFeatures:
    clip: str
    series: int
    fps: float
    blocks: dict[str, np.ndarray]   # nama blok -> array (T, ...)
    report: dict = field(default_factory=dict)


def build_clip_features(
    cf: ClipFrames,
    smooth_window: int = 5,
    gap_fill: int = MAX_GAP_FILL,
    despike: bool = True,
) -> ClipFeatures:
    """Bangun semua blok fitur untuk satu klip.

    Blok yang dihasilkan selalu LENGKAP (body + stick), apa pun mode yang
    nanti dipakai LSTM. Pemilihan mode terjadi di Tahap 6 lewat
    `schema.feature_blocks_for(mode)`. Alasannya: menjalankan ekstraksi dua
    kali (sekali untuk body, sekali untuk both) berisiko menghasilkan fitur
    yang tidak identik karena parameter berbeda. Satu kali bangun, dua kali
    pakai.

    CAKUPAN `despike` — HANYA LINTASAN TONGKAT.
    Blok badan (body_xy/body_dxy) tidak pernah didespike, apa pun nilai
    `despike`. Sudah terukur pada 12 klip: body_dxy mencapai 24.95
    torso/detik. Memasang despike_track pada badan TERBUKTI tidak menolong --
    max hanya turun 24.95 -> 6.37 (paling banter 4x), sementara selisih sinyal
    antar kelas ikut terpotong 60% (-0.0495 -> -0.0201) dan 60 sel gerakan
    sehat (visibilitas 0.999) di klip yang nol spike ikut diganti. Kalau
    ekstrem badan perlu dibatasi, pakai clamp, bukan despike. Sebelum
    menghapus "spike" badan, periksa dulu visibilitas sendinya: 68% di
    antaranya bergerak nyata (vis >= 0.5).
    """
    T = cf.T
    fps = cf.fps
    report: dict = {"clip": cf.clip, "frames": T, "smoothing": smooth_window}

    # --- 1. skala tubuh ---------------------------------------------------- #
    # body_scale dijalankan SEBELUM imputasi, jadi yang diukur hanya landmark
    # yang benar-benar terlihat. Acuan skala yang berasal dari nilai isian akan
    # membuat normalisasi seluruh klip bergantung pada tebakan imputasi.
    sk = body_scale_ex(cf.body_xy, cf.body_vis)
    hip_mid, span, skala = sk.hip_mid, sk.span, sk.torso
    report["frames_with_hip_scale"] = sk.n_hip
    report["frames_with_shoulder_scale"] = sk.n_sh
    report["frames_span_floored"] = sk.n_span_floored
    report["frames_torso_floored"] = sk.n_torso_floored

    # --- 2. imputasi badan -------------------------------------------------- #
    # Mask harus per-sel: koordinat x bisa ada sementara y hilang (jarang, tapi
    # MediaPipe mengizinkan visibility per-landmark bukan per-sumBu).
    mask = ~np.isnan(cf.body_xy.reshape(T, -1))
    flat_xy = cf.body_xy.reshape(T, -1)
    xy_imp, filled = impute_series(flat_xy, mask, max_gap=gap_fill)
    body_xy = xy_imp.reshape(T, -1, 2)
    body_vis = cf.body_vis.copy()
    report["body_cells_imputed"] = int(np.sum(filled & ~mask))
    report["body_cells_unresolved"] = int(np.sum(np.isnan(body_xy[..., 0])))
    # Landmark yang titiknya tidak sah (x atau y NaN) dianggap tidak terlihat,
    # supaya joint_angles di bawah tidak menghitung sudut dari koordinat isian
    # seolah-olah itu pengukuran nyata.
    unresolved = np.isnan(body_xy[:, :, 0]) | np.isnan(body_xy[:, :, 1])
    body_vis[unresolved] = 0.0

    # --- 3. normalisasi ----------------------------------------------------- #
    norm_xy = normalize_body(body_xy, body_vis, hip_mid, skala)

    # --- 4. tongkat -------------------------------------------------------- #
    blocks: dict[str, np.ndarray] = {}
    if cf.stick_ab is not None and not np.isnan(cf.stick_ab[:, 0, 0]).all():
        ab = cf.stick_ab
        st_mask = (~np.isnan(ab[:, 0, 0])) & (~np.isnan(ab[:, 1, 0]))
        ab_imp, st_filled = impute_series(
            ab.reshape(T, -1), st_mask[:, None].repeat(4, axis=1), max_gap=gap_fill
        )
        ab = ab_imp.reshape(T, 2, 2)
        st_filled = st_filled.reshape(T, 2, 2)
        report["stick_frames_imputed"] = int(np.sum(st_filled.any(axis=(1, 2)) & ~st_mask))
        report["stick_frames_missing_after"] = int(np.sum(np.isnan(ab[:, 0, 0])))

        # Penanda ketersediaan dihitung dari keadaan SEBELUM smoothing dan
        # langkah-langkah lain yang bisa menggeser nilai. Kalau dihitung dari
        # stick_source mentah di akhir, frame yang baru saja diimputasi tetap
        # terbaca "missing" dan LSTM akan mengabaikan sinyal yang sebenarnya
        # ada (walau hasil isian). Ini yang membedakan 1.0 / 0.5 / 0.0.
        avail = np.where(
            ~np.isnan(cf.stick_ab[:, 0, 0]),
            1.0,
            np.where(st_filled.any(axis=(1, 2)), 0.5, 0.0),
        ).astype(np.float32)

        if despike:
            ab[:, 0, :], _n0 = despike_track(ab[:, 0, :])
            ab[:, 1, :], _n1 = despike_track(ab[:, 1, :])
            report["stick_points_despiked"] = _n0 + _n1

        pol_raw = stick_polar(ab, hip_mid, skala)
        # Sebelum dihaluskan, paksa kanonik (cos >= 0). Tongkat adalah segmen
        # tak berarah, jadi (sin, cos) dan (-sin, -cos) menyatakan posisi yang
        # sama. Tanpa ini, frame dengan sudut mendekati 0/180 akan berganti
        # tanda antara +1 dan -1 dan smoothing menjadikannya nol — derau yang
        # tidak berasal dari gerakan.
        pol = _canonicalize_polar(pol_raw, smooth=False)
        d_pol = velocity(pol, fps)

        if smooth_window > 1:
            pol = _canonicalize_polar(moving_average(pol, smooth_window), smooth=True)
            ab = moving_average(ab.reshape(T, -1), smooth_window).reshape(T, 2, 2)

        # koordinat mentah -> ruang ternormalisasi
        st_norm = (ab - hip_mid[:, None, :]) / skala[:, None, None]

        blocks["stick_xy"] = st_norm.reshape(T, 4).astype(np.float32)
        blocks["stick_polar"] = pol.astype(np.float32)
        blocks["stick_dpolar"] = d_pol.astype(np.float32)
        blocks["stick_vis"] = (cf.stick_conf if cf.stick_conf is not None
                               else np.ones((T, 2), dtype=np.float32)).astype(np.float32)
    else:
        report["stick_frames_missing_after"] = T
        avail = np.zeros(T, dtype=np.float32)
        blocks["stick_xy"] = np.full((T, 4), np.nan, dtype=np.float32)
        blocks["stick_polar"] = np.full((T, 3), np.nan, dtype=np.float32)
        blocks["stick_dpolar"] = np.full((T, 3), np.nan, dtype=np.float32)
        blocks["stick_vis"] = np.zeros((T, 2), dtype=np.float32)

    # --- 5. blok badan ------------------------------------------------------ #
    if smooth_window > 1:
        norm_xy = moving_average(norm_xy.reshape(T, -1), smooth_window).reshape(T, -1, 2)

    ang = joint_angles(norm_xy, body_vis)
    if smooth_window > 1:
        ang = moving_average(ang, smooth_window)
    # Sudut disimpan sebagai (sin, cos), bukan derajat. Alasannya sudut
    # melingkar: 179 deg dan 1 deg hanya 2 deg terpisah, tapi sebagai skalar
    # terlihat seperti lompatan 178. LSTM akan menganggapnya gerakan besar.
    # Dekomposisi ini yang membuat keduanya berdekatan di ruang fitur.
    ang_rad = np.radians(ang)
    ang_sc = np.concatenate([np.sin(ang_rad), np.cos(ang_rad)], axis=1)
    d_xy = velocity(norm_xy.reshape(T, -1), fps)

    blocks["body_xy"] = norm_xy.reshape(T, -1).astype(np.float32)
    blocks["body_vis"] = body_vis.astype(np.float32)
    blocks["body_dxy"] = d_xy.astype(np.float32)
    blocks["body_angles"] = ang_sc.astype(np.float32)

    # Sudut NaN setelah semua imputasi berarti titik itu memang tidak pernah
    # terlihat. Untuk LSTM, NaN harus jadi angka: pakai 0 pada sudut (yang
    # berarti "tidak ada informasi"), tapi laporkan berapa banyak.
    for k in ("body_angles",):
        n_nan = int(np.sum(np.isnan(blocks[k])))
        report[f"{k}_nan"] = n_nan
        if n_nan:
            blocks[k] = np.nan_to_num(blocks[k], nan=0.0)
    nan_xy = int(np.sum(np.isnan(blocks["body_xy"])))
    report["body_xy_nan"] = nan_xy
    if nan_xy:
        blocks["body_xy"] = np.nan_to_num(blocks["body_xy"], nan=0.0)
    blocks["body_dxy"] = np.nan_to_num(blocks["body_dxy"], nan=0.0)

    report["stick_xy_nan"] = int(np.sum(np.isnan(blocks["stick_xy"])))
    report["stick_available_frac"] = (
        float(np.mean(blocks["stick_available"])) if "stick_available" in blocks else 0.0
    )

    # Blok tongkat: NaN diganti 0.0 HANYA kalau klip ini memang punya data
    # tongkat. Kalau `avail` nol sepanjang klip, klip ini tidak punya informasi
    # tongkat sama sekali; mengisinya dengan 0.0 membuat mode `stick` terlihat
    # sah padahal isinya nol murni, dan LSTM akan melatih itu sebagai gerakan.
    # NaN dibiarkan supaya `samples_from_features` menolaknya dengan pesan.
    if np.any(avail > 0):
        for k in ("stick_xy", "stick_polar", "stick_dpolar", "stick_vis"):
            if np.isnan(blocks[k]).any():
                blocks[k] = np.nan_to_num(blocks[k], nan=0.0)
        report["stick_blocks_filled_with_zero"] = True
    else:
        # Tidak ada deteksi sama sekali. `stick_xy` tetap NaN; `stick_vis` dan
        # `stick_available` tetap 0.0 karena keduanya sinyal biner, bukan
        # koordinat — 0.0 di situ berarti "tidak terlihat", bukan "di titik 0".
        report["stick_blocks_filled_with_zero"] = False
        report["stick_unusable"] = (
            "tidak ada deteksi tongkat di klip ini; blok tongkat dibiarkan NaN "
            "agar mode stick/both ditolak, bukan dilatih di atas nol"
        )

    # penanda ketersediaan tongkat — SINYAL, bukan sekadar metadata.
    # LSTM harus tahu kapan fitur tongkat hasil isian, karena gerakan yang
    # "terlihat" dari hasil interpolasi tidak boleh punya bobot yang sama.
    blocks["stick_available"] = avail.reshape(T, 1)

    return ClipFeatures(clip=cf.clip, series=cf.series, fps=fps, blocks=blocks, report=report)


def _canonicalize_polar(pol: np.ndarray, smooth: bool) -> np.ndarray:
    """Paksa (sin, cos) ke belahan kanan: cos >= 0.

    Tongkat adalah segmen tak berarah, jadi vektor (dx, dy) dan (-dx, -dy)
    adalah tongkat yang sama. Konsekuensinya dalam koordinat polar:
    θ dan θ+180 identik, artinya (sin, cos) dan (-sin, -cos) juga identik.

    Tanpa kanonisasi, tongkat yang berayun melewati sudut 0/180 akan
    menghasilkan cos yang melompat +1 -> -1 walau gerakannya hanya 1 derajat.
    Moving average kemudian merata-ratakan +1 dan -1 menjadi 0, yang berarti
    "tongkat vertikal" — tongkat yang tidak ada di frame itu.

    Argumen `smooth` mengubah kekakuan penanganan titik tegak lurus. Pada
    polar mentah, cos < 0 SELALU dibalik. Setelah smoothing, cos sangat kecil
    (mendekati tegak lurus) tidak bisa dibalik berdasar tandanya sendiri karena
    tandanya sudah tercampur oleh rata-rata; di situ dipakai tanda frame
    sebelumnya.
    """
    if pol.size == 0:
        return pol
    out = pol.copy()
    cos = out[:, 2]
    if not smooth:
        neg = cos < 0
    else:
        neg = np.zeros(len(cos), dtype=bool)
        prev_sign = 1.0
        for i, c in enumerate(cos):
            # titik tegak lurus: tanda tidak informatif, jangan balik
            if abs(c) < 0.2:
                continue
            s = 1.0 if c >= 0 else -1.0
            neg[i] = (s != prev_sign)
            prev_sign = s
    out[neg, 1] = -out[neg, 1]
    out[neg, 2] = -out[neg, 2]
    return out


def despike_track(points: np.ndarray, z_thresh: float = OUTLIER_Z, window: int = 15):
    """despike khusus lintasan 2D titik (T,2). Per-dimensi, tidak lintas sumbu."""
    if points.shape[0] < window:
        return points.astype(np.float32), 0
    x, nx = despike(points[:, 0], z_thresh, window)
    y, ny = despike(points[:, 1], z_thresh, window)
    out = np.stack([x, y], axis=1).astype(np.float32)
    # titik yang jadi NaN karena tidak ada data valid tetap NaN
    keep = ~np.isnan(points).any(axis=1)
    out[~keep] = np.nan
    return out, nx + ny


# --------------------------------------------------------------------------- #
# Susun mode fitur
# --------------------------------------------------------------------------- #


def assemble_matrix(feats: list[ClipFeatures], mode: str) -> dict:
    """Tempel blok fitur sesuai mode -> satu matriks (T, D) per klip.

    Kembalikan {"clips": [{"clip","series","fps","X","T"}], "dim": D,
                "block_slices": {nama: (start, stop)}, "columns": [...]}

    `block_slices` dipakai Tahap 6 untuk melaporkan kontribusi per blok dan
    untuk ablasi (matikan satu blok, lihat efeknya) tanpa membangun ulang.
    """
    blocks = FEATURE_SETS.get(mode)
    if blocks is None:
        raise ValueError(f"mode tidak dikenal: {mode}")
    if not blocks:
        raise ValueError(f"mode {mode} tidak punya blok")

    out_clips = []
    slices: dict[str, tuple[int, int]] = {}
    columns: list[str] = []
    cursor = 0

    # Tentukan lebar tiap blok dari klip pertama yang punya blok itu
    widths: dict[str, int] = {}
    for f in feats:
        for b in blocks:
            if b in f.blocks and b not in widths:
                arr = f.blocks[b]
                widths[b] = int(arr.reshape(arr.shape[0], -1).shape[1])
        if len(widths) == len(blocks):
            break
    missing = [b for b in blocks if b not in widths]
    if missing:
        raise ValueError(f"blok fitur tidak tersedia di klip mana pun: {missing}")

    for b in blocks:
        slices[b] = (cursor, cursor + widths[b])
        columns.extend(f"{b}[{i}]" for i in range(widths[b]))
        cursor += widths[b]

    for f in feats:
        parts = []
        for b in blocks:
            arr = f.blocks[b].reshape(f.blocks[b].shape[0], -1).astype(np.float32)
            if arr.shape[1] != widths[b]:
                raise ValueError(
                    f"klip {f.clip}: blok {b} punya {arr.shape[1]} kolom, "
                    f"klip lain {widths[b]} — data tidak bisa digabung"
                )
            parts.append(arr)
        X = np.concatenate(parts, axis=1) if parts else np.zeros((0, 0), np.float32)
        if X.size and not np.isfinite(X).all():
            raise ValueError(f"klip {f.clip}: ada NaN/inf pada matriks fitur setelah perakitan")
        out_clips.append({"clip": f.clip, "series": f.series, "fps": f.fps, "X": X, "T": X.shape[0]})

    return {"clips": out_clips, "dim": cursor, "block_slices": slices,
            "columns": columns, "mode": mode}
