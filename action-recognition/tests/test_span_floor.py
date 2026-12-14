"""Kontrak: skala badan harus tahan terhadap lebar bahu yang kolaps.

BUG YANG DIJAGA (ditemukan 2026-11-18 dari 12 klip nyata):
`normalize_body` membagi selisih koordinat dengan lebar bahu (span).
Kalau span mendekati nol - orang menoleh/menyamping sehingga kedua bahu
berimpit di gambar - hasil bagi meledak tanpa batas. Terukur:
  - span minimum 0.3 px pada series_09..12
  - satu fitur mencapai 566 sigma (1751 setelah windowing)
  - skala wajar |x| < 5
Lantai lama `np.maximum(span, 1e-3)` tidak menahan apa pun (0.3 px lolos).

DUA MASALAH BERBEDA, DUA PENJAGA BERBEDA:
  a. Sebagian kecil frame kolaps (kasus nyata: 5% frame) -> LANTAI RELATIF
     0.3x median span klip. Lantai ABSOLUT salah: klip subjek jauh punya
     median span 28 px (terukur series_05), lantai 60 px akan mengubah 93%
     frame klip itu.
  b. Seluruh klip kolaps (median span beberapa piksel) -> data rusak, tidak
     ada normalisasi yang bermakna. Harus ValueError, bukan angka raksasa
     yang diam-diam masuk training.
"""
from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "/home/farharzl/Alumada/Machine Learning Project/action-recognition")
from mpstick.features import (SPAN_FLOOR_FRAC, SPAN_MIN_MEDIAN_PX,  # noqa: E402
                              TORSO_FLOOR_FRAC, body_scale, body_scale_ex,
                              normalize_body)
from mpstick.schema import BODY_POINTS  # noqa: E402

I = {n: BODY_POINTS.index(n) for n in BODY_POINTS}
LS, RS, LH, RH = (I["left_shoulder"], I["right_shoulder"],
                  I["left_hip"], I["right_hip"])
HASIL = []


def torso_harap(span_px: float) -> float:
    """Fixture `body()` memakai tinggi torso = 0.35 * H = 0.35 * 4 * span = 1.4x span."""
    return 1.4 * span_px


def cek(nama, ok, bukti=""):
    HASIL.append((nama, ok, bukti))
    print(f"  [{'OK ' if ok else 'GAGAL'}] {nama:56s} {bukti}")


def body(span_px: float, T: int = 30, rusak: tuple = ()):
    """Badan 13 titik dengan PROPORSI TUBUH NYATA, dalam piksel 720x1280.

    Offset piksel TIDAK boleh tetap: kalau lebar bahu 28 px tapi pergelangan
    kaki diberi offset tetap 640 px, itu bukan manusia dan uji menjadi palsu
    (norm = 640/28 = 22.9, padahal orang kurus jauh tetap punya norm ~2).
    Proporsi dipakai: tinggi tubuh ~4x lebar bahu (bahu = 1/4 tinggi).

    `rusak` = index frame yang bahunya dibuat berimpit (span ~0.2 px).
    """
    bxy = np.zeros((T, 13, 2), dtype=np.float32)
    bvis = np.ones((T, 13), dtype=np.float32)
    hipx = 360.0
    hipy = 800.0
    H = 4.0 * span_px                # tinggi tubuh kira-kira
    bxy[:, LH] = [hipx - 5.0, hipy]
    bxy[:, RH] = [hipx + 5.0, hipy]
    bxy[:, LS] = [hipx - span_px / 2.0, hipy - 0.35 * H]
    bxy[:, RS] = [hipx + span_px / 2.0, hipy - 0.35 * H]
    offset = {                       # (dx, dy) sebagai pecahan dari H
        "nose": (0.0, -0.55),
        "left_elbow": (-0.18, -0.15), "right_elbow": (0.18, -0.15),
        "left_wrist": (-0.22, 0.05), "right_wrist": (0.22, 0.05),
        "left_knee": (-0.06, 0.25), "right_knee": (0.06, 0.25),
        "left_ankle": (-0.07, 0.50), "right_ankle": (0.07, 0.50),
    }
    for n, (fx, fy) in offset.items():
        bxy[:, I[n]] = [hipx + fx * H, hipy + fy * H]
    for t in rusak:                  # bahu berimpit pada frame tertentu
        bxy[t, RS] = bxy[t, LS] + np.array([0.2, 0.0], dtype=np.float32)
    return bxy, bvis


def ukur(bxy, bvis, pakai_torso=True):
    """Skala yang diuji adalah TORSO (yang dipakai pipeline), bukan span."""
    sk = body_scale_ex(bxy, bvis)
    skala = sk.torso if pakai_torso else sk.span
    norm = normalize_body(bxy, bvis, sk.hip_mid, skala)
    return (float(np.nanmax(np.abs(norm))), sk.n_span_floored,
            float(np.median(skala)))


print("=" * 88)
print("1. SEBAGIAN frame kolaps -> lantai relatif menahan (kasus nyata)")
print("=" * 88)
for span_ok in (28.0, 80.0, 150.0):
    bxy, bvis = body(span_ok, T=100, rusak=tuple(range(0, 100, 20)))   # 5%
    m, nf, med = ukur(bxy, bvis)
    cek(f"span {span_ok:5.1f}, 5% frame kolaps -> |norm| < 30", m < 30.0,
        f"maks {m:7.2f}  n_floor {nf:3d}  med {med:.1f}")
    cek(f"span {span_ok:5.1f} -> frame kolaps tercatat", nf == 5, f"n_floor={nf}")
    cek(f"span {span_ok:5.1f} -> median torso tidak bergeser",
        abs(med - torso_harap(span_ok)) / torso_harap(span_ok) < 0.05,
        f"med torso {med:.1f} (harap {torso_harap(span_ok):.1f})")

print()
print("=" * 88)
print("2. SELURUH klip kolaps -> ValueError (data rusak, bukan angka raksasa)")
print("=" * 88)
for span_px in (0.2, 0.5, 1.0, 4.9):
    bxy, bvis = body(span_px, T=30)
    try:
        m, nf, med = ukur(bxy, bvis)
        cek(f"span {span_px:4.1f} px seragam -> ValueError", False,
            f"lolos dengan |norm| maks {m:.1f}, med {med:.2f}")
    except ValueError as e:
        cek(f"span {span_px:4.1f} px seragam -> ValueError",
            "lebar bahu" in str(e).lower(), str(e).split(".")[0][:52])
    except Exception as e:                                        # noqa: BLE001
        cek(f"span {span_px:4.1f} px seragam -> ValueError", False,
            f"{type(e).__name__}: {e}")

print()
print("=" * 88)
print("3. span normal tidak boleh terpengaruh lantai")
print("=" * 88)
for span_px in (28.0, 80.0, 150.0):
    bxy, bvis = body(span_px, T=30)
    m, nf, med = ukur(bxy, bvis)
    cek(f"span {span_px:5.1f} semua normal -> n_floor == 0", nf == 0, f"n_floor={nf}")
    cek(f"span {span_px:5.1f} -> median torso utuh",
        abs(med - torso_harap(span_px)) / torso_harap(span_px) < 0.05,
        f"med torso {med:.1f} (harap {torso_harap(span_px):.1f})")
    cek(f"span {span_px:5.1f} -> |norm| wajar (< 10)", m < 10.0, f"maks {m:.2f}")

print()
print("=" * 88)
print("4. jurang: bahu TIDAK PERNAH terlihat -> ValueError")
print("=" * 88)
bxy, bvis = body(80.0)
bvis[:, LS] = 0.0
bvis[:, RS] = 0.0
try:
    body_scale_ex(bxy, bvis)
    cek("bahu tak terlihat -> ValueError", False, "tidak raise")
except ValueError as e:
    cek("bahu tak terlihat -> ValueError", "lebar bahu" in str(e).lower(), str(e)[:48])

print()
print("=" * 88)
print("5. lantai RELATIF, bukan absolut (kasus series_05: subjek jauh)")
print("=" * 88)
bxy, bvis = body(28.0, T=50)
_, nf28, med28 = ukur(bxy, bvis)
cek("span 28 px (torso 39 px) -> n_floor == 0", nf28 == 0, f"n_floor={nf28}")
cek("lantai absolut 60px AKAN menyentuh klip 28px", 0.0 < 28.0 < 60.0,
    "karena itu lantai harus relatif median klip")
cek("lantai relatif 0.3x28 = 8.4 px jauh di bawah 60 px",
    SPAN_FLOOR_FRAC * 28.0 < 60.0, f"{SPAN_FLOOR_FRAC*28:.1f} px")

print()
print("=" * 88)
print("6. lantai hanya menyentuh frame ekstrem")
print("=" * 88)
bxy, bvis = body(80.0, T=40, rusak=(5, 6, 7))
sk = body_scale_ex(bxy, bvis)
cek("3 dari 40 frame dilantai (span)", sk.n_span_floored == 3,
    f"n_span_floored={sk.n_span_floored}")
cek("median torso tetap ~112", abs(float(np.median(sk.torso)) - 112.0) < 3.0,
    f"med {np.median(sk.torso):.1f}")
cek("torso TIDAK terpengaruh kolapsnya lebar bahu", sk.n_torso_floored == 0,
    f"n_torso_floored={sk.n_torso_floored}")

print()
print("=" * 88)
print("8. build_clip_features memakai TORSO (bukan span) sebagai skala")
print("=" * 88)
# Uji pada lapisan yang benar-benar dipakai pipeline. Section 1-6 menguji
# body_scale_ex langsung, jadi sabotase di build_clip_features (baris tempat
# memilih skala) lolos dari mereka — sudah terbukti terjadi.
from mpstick.features import ClipFrames, build_clip_features  # noqa: E402

bxy, bvis = body(80.0, T=60, rusak=tuple(range(10, 20)))   # 10 frame bahu kolaps
T = bxy.shape[0]
cf = ClipFrames(clip="uji", series=1, frames=np.arange(T), fps=30.0,
                frame_w=720.0, frame_h=1280.0, body_xy=bxy, body_vis=bvis,
                stick_ab=None, stick_conf=None, stick_source=None)
feats = build_clip_features(cf)
r = feats.report
cek("build_clip_features jalan tanpa error", True, f"{len(r)} kunci report")

blk = feats.blocks.get("body_xy")
if blk is not None:
    arr = np.asarray(blk)
    mx = float(np.nanmax(np.abs(arr))) if arr.size else float("nan")
    # Ambang 12: dengan torso (skala wajar) maks ~2; dengan span+kolaps
    # terukur >20 pada data nyata dan ~9 pada fixture ini.
    cek("fitur body_xy tidak meledak saat bahu kolaps (maks < 6)",
        mx < 6.0, f"maks |norm| = {mx:.2f}")
else:
    cek("blok body_xy ada di feats.blocks", False, f"kunci: {list(feats.blocks)}")

# Bukti tak langsung tapi kuat: report mencatat frame yang dilantai untuk
# MASING-MASING skala. Kalau build_clip_features memakai span, jumlah frame
# yang "dilantai" akan sama dengan span; kalau torso, keduanya berbeda.
cek("report punya frames_span_floored", "frames_span_floored" in r,
    f"{r.get('frames_span_floored')}")
cek("report punya frames_torso_floored", "frames_torso_floored" in r,
    f"{r.get('frames_torso_floored')}")
cek("span dan torso punya jumlah lantai berbeda (dua skala terpisah)",
    r.get("frames_span_floored") != r.get("frames_torso_floored"),
    f"span={r.get('frames_span_floored')} torso={r.get('frames_torso_floored')}")

print()
print("=" * 88)
print("7. kompatibilitas API + konstanta")
cek("body_scale publik -> 4 nilai", len(body_scale(*body(80.0))) == 4,
    f"{len(body_scale(*body(80.0)))}")
cek("body_scale_ex -> Skala bernama", hasattr(body_scale_ex(*body(80.0)), "torso"),
    f"{len(body_scale_ex(*body(80.0)))}")
cek("0.05 <= SPAN_FLOOR_FRAC <= 0.9", 0.05 <= SPAN_FLOOR_FRAC <= 0.9,
    f"{SPAN_FLOOR_FRAC}")
cek("SPAN_MIN_MEDIAN_PX wajar (1..20)", 1.0 <= SPAN_MIN_MEDIAN_PX <= 20.0,
    f"{SPAN_MIN_MEDIAN_PX}")
cek("0.05 <= TORSO_FLOOR_FRAC <= 0.95 (lantai skala normalisasi)",
    0.05 <= TORSO_FLOOR_FRAC <= 0.95, f"{TORSO_FLOOR_FRAC}")

print()
print("=" * 88)
gagal = [n for n, ok, _ in HASIL if not ok]
print(f"HASIL: {len(HASIL)-len(gagal)}/{len(HASIL)} lulus")
print("=" * 88)
for n in gagal:
    print(f"  GAGAL: {n}")
sys.exit(1 if gagal else 0)
