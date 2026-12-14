"""Uji unit untuk mpstick tanpa dependency model (mediapipe/torch/ultralytics).

Semua uji di sini harus lulus di device CPU-only ini. Yang diuji adalah
matematika pipeline: geometri tongkat, imputasi, smoothing, sudut sendi,
perakitan matriks fitur, dan validasi skema. Bagian model diuji di Kaggle.

Jalankan:  ../.venv/bin/python tests/test_mpstick.py
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mpstick import schema                                  # noqa: E402
from mpstick.annotate import (                              # noqa: E402
    stick_geometry, validate_annotation, Annotation, AnnotationStore,
    annotations_to_yolo_pose, ANNOTATION_COLUMNS,
)
from mpstick.features import (                              # noqa: E402
    ClipFrames, audit_clip, build_clip_features, impute_series, moving_average,
    velocity, joint_angles, despike, assemble_matrix, BODY_POINTS, _IDX,
    MIN_VISIBILITY,
)

PASS, FAIL = [], []


def check(name: str, cond: bool, detail: str = "") -> None:
    (PASS if cond else FAIL).append(name)
    print(f"{'ok  ' if cond else 'FAIL'} {name}" + (f"  <- {detail}" if detail and not cond else ""))


def _check_body_columns() -> None:
    """Kontrak dua arah: kolom CSV dan BODY_POINTS harus saling melengkapi.

    Satu arah saja tidak cukup. Kalau kolom ada di CSV tapi tidak di
    BODY_POINTS, kolom itu ditulis lalu dibuang tanpa ada yang sadar. Kalau
    ada di BODY_POINTS tapi tidak di CSV, ekstraksi akan KeyError di runtime
    Kaggle — jauh lebih mahal daripada gagal di sini.
    """
    csv_landmark_cols = set()
    for c in schema.POSE_CSV_COLUMNS:
        for suffix in ("_x", "_y", "_v"):
            if c.endswith(suffix):
                csv_landmark_cols.add(c[: -len(suffix)])
    declared = set(schema.BODY_POINTS)

    missing_in_csv = sorted(declared - csv_landmark_cols)
    extra_in_csv = sorted(csv_landmark_cols - declared)
    check("schema: setiap BODY_POINT punya kolom CSV", not missing_in_csv, str(missing_in_csv))
    check("schema: tidak ada kolom landmark yatim di CSV", not extra_in_csv, str(extra_in_csv))
    check("schema: kolom CSV pose mencakup semua BODY_POINTS", not missing_in_csv and not extra_in_csv)


# --------------------------------------------------------------------------- #
# 1. Skema
# --------------------------------------------------------------------------- #

def test_schema():
    check("schema: 33 landmark", len(schema.POSE_LANDMARKS) == 33)
    check("schema: indeks landmark konsisten",
          schema.LANDMARK_INDEX["nose"] == 0 and schema.LANDMARK_INDEX["right_foot_index"] == 32)
    check("schema: semua BODY_POINTS ada di POSE_LANDMARKS",
          all(b in schema.LANDMARK_INDEX for b in schema.BODY_POINTS))

    # Setiap kolom landmark di CSV harus benar-benar ada di BODY_POINTS,
    # kalau tidak ada kolom yang ditulis tapi tidak pernah dibaca (atau sebaliknya).
    _check_body_columns()

    check("schema: mode both = body + stick",
          schema.FEATURE_SETS["both"] == schema.FEATURE_SETS["body"] + schema.FEATURE_SETS["stick"])
    try:
        schema.feature_blocks_for("tidak_ada")
        check("schema: mode tak dikenal ditolak", False)
    except ValueError:
        check("schema: mode tak dikenal ditolak", True)

    try:
        schema.validate_columns(["frame", "t"], ["frame", "t", "x"], "tes.csv")
        check("schema: validate_columns menolak kolom kurang", False)
    except ValueError as e:
        check("schema: validate_columns menolak kolom kurang", "x" in str(e))


# --------------------------------------------------------------------------- #
# 2. Geometri tongkat
# --------------------------------------------------------------------------- #

def test_stick_geometry():
    # horizontal ke kanan -> 0 derajat
    length, ang = stick_geometry((0, 0), (100, 0))
    check("geo: horizontal panjang 100", abs(length - 100) < 1e-9, f"{length}")
    check("geo: horizontal sudut 0", abs(ang - 0) < 1e-9, f"{ang}")

    # vertikal ke bawah -> 90 derajat
    _, ang = stick_geometry((0, 0), (0, 50))
    check("geo: vertikal ke bawah sudut 90", abs(ang - 90) < 1e-6, f"{ang}")

    # vertikal ke atas -> juga 90 (segmen tak berarah!)
    _, ang = stick_geometry((0, 0), (0, -50))
    check("geo: vertikal ke atas tetap 90 (tak berarah)", abs(ang - 90) < 1e-6, f"{ang}")

    # A dan B ditukar -> sudut identik
    _, a1 = stick_geometry((10, 20), (80, 90))
    _, a2 = stick_geometry((80, 90), (10, 20))
    check("geo: tukar ujung tidak mengubah sudut", abs(a1 - a2) < 1e-6, f"{a1} vs {a2}")

    # semua sudut berada di [0, 180)
    rng = np.random.default_rng(7)
    ok = True
    for _ in range(2000):
        p, q = rng.normal(size=2) * 100, rng.normal(size=2) * 100
        if math.dist(p, q) < 1e-3:
            continue
        _, a = stick_geometry(tuple(p), tuple(q))
        if not (0.0 <= a < 180.0):
            ok = False
            break
    check("geo: sudut selalu dalam [0,180)", ok)

    # dua titik berimpit
    length, ang = stick_geometry((5, 5), (5, 5))
    check("geo: titik berimpit -> panjang 0", length == 0.0 and ang == 0.0)


def test_annotation_validation():
    err = validate_annotation((10, 10), (12, 11), 640, 480)
    check("validasi: ujung terlalu dekat ditolak", err is not None and "px" in err)

    err = validate_annotation((10, 10), (100, 10), 640, 480)
    check("validasi: anotasi normal diterima", err is None)

    err = validate_annotation((-5, 10), (100, 10), 640, 480)
    check("validasi: titik di luar frame ditolak", err is not None and "luar frame" in err)


def test_annotation_store_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        store = AnnotationStore(td, "series_01", 1)
        check("store: kosong di awal", store.count == 0)

        a = Annotation("series_01", 1, 42, 1.4, 100, 200, 250, 260, 1280, 720)
        store.save(a)
        check("store: simpan 1 anotasi", store.count == 1)
        check("store: panjang terhitung", abs(a.length_px - math.dist((100, 200), (250, 260))) < 1e-6)

        # muat ulang dari disk -> data harus identik
        store2 = AnnotationStore(td, "series_01", 1)
        check("store: muat ulang dari CSV", store2.count == 1)
        got = store2.get(42)
        check("store: koordinat identik setelah roundtrip",
              got is not None and (got.ax, got.ay, got.bx, got.by) == (100.0, 200.0, 250.0, 260.0))

        # timpa frame yang sama -> tidak jadi duplikat
        store2.save(Annotation("series_01", 1, 42, 1.4, 110, 210, 260, 270, 1280, 720))
        check("store: simpan ulang frame sama tidak menduplikasi", store2.count == 1)

        check("store: hapus", store2.delete(42) and store2.count == 0)

        try:
            store2.save(Annotation("series_01", 1, 7, 0.2, 10, 10, 12, 11, 640, 480))
            check("store: menolak anotasi tidak sah", False)
        except ValueError:
            check("store: menolak anotasi tidak sah", True)


def test_yolo_pose_export():
    with tempfile.TemporaryDirectory() as td:
        store = AnnotationStore(td, "cl", 1)
        store.save(Annotation("cl", 1, 0, 0.0, 100, 100, 400, 300, 1000, 500))
        rows = annotations_to_yolo_pose(store.path)
        check("yolo: satu baris keluaran", len(rows) == 1)
        parts = rows[0].split()
        check("yolo: 11 kolom (cls + bbox + 2x3 keypoint)", len(parts) == 11, f"{len(parts)}")
        vals = [float(p) for p in parts]
        check("yolo: class 0", vals[0] == 0.0)
        check("yolo: bbox ternormalisasi 0..1", all(0.0 <= v <= 1.0 for v in vals[1:5]))
        check("yolo: keypoint A ternormalisasi",
              abs(vals[5] - 100 / 1000) < 1e-6 and abs(vals[6] - 100 / 500) < 1e-6)
        check("yolo: visibility = 2", vals[7] == 2.0 and vals[10] == 2.0)

        # bbox tidak boleh degenerate untuk tongkat vertikal
        store.save(Annotation("cl", 1, 1, 0.04, 500, 50, 500, 400, 1000, 500))
        rows2 = annotations_to_yolo_pose(store.path)
        bbox = [float(p) for p in rows2[1].split()[1:5]]
        check("yolo: tongkat vertikal tetap punya lebar bbox > 0", bbox[2] > 0, f"w={bbox[2]}")


# --------------------------------------------------------------------------- #
# 3. Imputasi, smoothing, turunan
# --------------------------------------------------------------------------- #

def test_impute():
    v = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.float32)
    mask = np.ones(10, bool)
    mask[4:6] = False
    out, filled = impute_series(v, mask, max_gap=5)
    check("imputasi: lubang pendek diisi", filled[4] and filled[5])
    check("imputasi: nilai interpolasi linier benar",
          abs(out[4] - 4.0) < 1e-6 and abs(out[5] - 5.0) < 1e-6, f"{out[4]},{out[5]}")

    mask2 = np.ones(10, bool)
    mask2[2:9] = False
    out2, filled2 = impute_series(v, mask2, max_gap=3)
    check("imputasi: lubang panjang TIDAK diisi", not filled2[4])

    # ekor depan/belakang diisi dengan nilai terdekat
    mask3 = np.array([False, False, True, True, True], bool)
    out3, filled3 = impute_series(np.array([0, 0, 7, 8, 9], np.float32), mask3, max_gap=2)
    check("imputasi: ekor depan diisi nilai terdekat",
          bool(filled3[0]) and abs(float(out3[0]) - 7.0) < 1e-6)

    # multidimensi
    m = np.zeros((6, 3), bool)
    m[:, 0] = True
    m[2, 0] = False
    vals = np.arange(18, dtype=np.float32).reshape(6, 3)
    outm, fillm = impute_series(vals, m, max_gap=2)
    check("imputasi: bekerja pada array (T,D)",
          bool(fillm[2, 0]) and outm.shape == (6, 3))

    # tanpa satu pun nilai sah
    outn, filln = impute_series(np.full((4, 2), np.nan, np.float32), np.zeros((4, 2), bool), 5)
    check("imputasi: semua kosong tetap NaN", bool(np.isnan(outn).all()))


def test_moving_average():
    x = np.array([0, 0, 10, 0, 0], dtype=np.float32)
    sm = moving_average(x, 3)
    check("smoothing: puncak tunggal diredam", sm[2] < 10 and sm[2] > 0, f"{sm[2]}")
    check("smoothing: bentuk tetap", sm.shape == x.shape)

    # NaN harus diabaikan saat smoothing, bukan dianggap nol. Kalau dianggap
    # nol, satu frame hilang akan menarik rata-rata ke bawah dan menciptakan
    # "gerakan" yang tidak pernah terjadi. Nilai yang benar untuk
    # [1, 2, NaN, 4, 5] dengan window 3 di posisi 2 adalah (1+2+4)/3.
    y = np.array([1, 2, np.nan, 4, 5], dtype=np.float32)
    smy = moving_average(y, 5)
    want = (1 + 2 + 4 + 5) / 4.0
    check("smoothing: NaN diabaikan, bukan dianggap nol",
          abs(float(smy[2]) - want) < 1e-5, f"dapat {float(smy[2]):.4f}, harus {want:.4f}")

    # Jendela t=2 untuk window=3 adalah y[1], y[2], y[3] = {2, NaN, 4}.
    # NaN dibuang, sisanya dirata-rata: (2 + 4)/2 = 3.0. Ini membuktikan NaN
    # tidak dihitung sebagai nol (hasilnya akan 2.0) dan tidak membuang
    # seluruh jendela (hasilnya NaN) — dan sekaligus bahwa jendelanya benar
    # selebar 3 frame, bukan 2.
    smy3 = moving_average(y, 3)
    check("smoothing: window 3 melewati NaN dengan benar",
          abs(float(smy3[2]) - 3.0) < 1e-5, f"{float(smy3[2]):.4f}")

    # Kasus di mana semua tetangga juga NaN: seluruh jendela tak sah -> NaN,
    # bukan 0. Menghasilkan 0 di sini akan tampak seperti sendi yang tiba-tiba
    # pindah ke titik asal koordinat.
    # Jendela t=2 di sini adalah {y[1], y[2], y[3]} = {NaN, NaN, NaN}.
    y2 = np.array([5, np.nan, np.nan, np.nan, np.nan], dtype=np.float32)
    check("smoothing: jendela seluruhnya NaN -> NaN, bukan 0",
          bool(np.isnan(moving_average(y2, 3)[2])),
          f"dapat {float(moving_average(y2, 3)[2])}")

    # Jumlah sampel efektif harus tepat `window` saat tidak ada NaN. Uji ini
    # menangkap bug lama `half = window // 2` yang membuat window=5 hanya
    # merata-ratakan 3 sampel — tidak error, hanya hasil yang salah.
    # Jendela yang dipakai: [t-left, t+right] dengan left=w//2, right=w-1-left.
    for w in (3, 4, 5, 6, 7):
        ramp = np.arange(50, dtype=np.float32)
        s = moving_average(ramp, w)
        left = w // 2
        right = w - 1 - left
        want_mid = float(ramp[25 - left: 25 + right + 1].mean())
        check(f"smoothing: window {w} memakai tepat {w} sampel",
              abs(float(s[25]) - want_mid) < 1e-3, f"{float(s[25]):.4f} vs {want_mid:.4f}")

    # konstan tetap konstan (tidak ada edge effect)
    c = np.full(20, 3.5, dtype=np.float32)
    check("smoothing: sinyal konstan tidak berubah",
          np.allclose(moving_average(c, 5), c, atol=1e-5))


def test_velocity():
    # garis lurus dengan slope 2 unit/frame @ 30 fps -> 60 unit/detik
    t = np.arange(20, dtype=np.float32)
    v = (t * 2).reshape(-1, 1)
    d = velocity(v, fps=30.0)
    check("kecepatan: kemiringan linier terukur benar",
          np.allclose(d[1:-1], 60.0, atol=1e-3), f"{d[5]}")
    check("kecepatan: bentuk sama dengan input", d.shape == v.shape)

    # signal.halus -> turunan pusat lebih akurat dari forward difference
    x = np.sin(2 * np.pi * np.arange(100) / 30.0).reshape(-1, 1)  # 1 Hz @ 30fps
    dv = velocity(x, 30.0)
    expect = 2 * np.pi * np.cos(2 * np.pi * np.arange(100) / 30.0).reshape(-1, 1)
    err_central = float(np.max(np.abs(dv[2:-2] - expect[2:-2])))
    check("kecepatan: turunan sinus 1 Hz terukur < 0.05", err_central < 0.05, f"err={err_central:.4f}")

    check("kecepatan: fps invalid -> nol", np.allclose(velocity(x, 0.0), 0.0))


def test_despike():
    x = np.zeros((40, 2), dtype=np.float32)
    x[:, 0] = np.linspace(0, 10, 40)
    x[20, 0] = 500.0  # spike
    out, n = despike(x[:, 0], z_thresh=4.0, window=15)
    check("despike: spike dihapus", n >= 1 and abs(out[20] - x[19, 0]) < 5.0, f"n={n} out={out[20]}")


# --------------------------------------------------------------------------- #
# 4. Sudut sendi
# --------------------------------------------------------------------------- #

def test_joint_angles():
    P = len(BODY_POINTS)
    xy = np.zeros((1, P, 2), dtype=np.float32)
    vis = np.ones((1, P), dtype=np.float32)

    # siku kiri membentuk 90 derajat di bidang
    xy[0, _IDX["left_shoulder"]] = (0, 0)
    xy[0, _IDX["left_elbow"]] = (1, 0)
    xy[0, _IDX["left_wrist"]] = (1, 1)
    ang = joint_angles(xy, vis)
    k = [i for i, (n, *_r) in enumerate(__import__("mpstick.features", fromlist=["JOINT_ANGLES"]).JOINT_ANGLES)
         if n == "left_elbow"][0]
    check("sudut: siku 90 derajat terukur", abs(ang[0, k] - 90.0) < 1e-3, f"{ang[0, k]}")

    # lengan lurus -> 180
    xy[0, _IDX["left_wrist"]] = (2, 0)
    ang2 = joint_angles(xy, vis)
    check("sudut: lengan lurus 180 derajat", abs(ang2[0, k] - 180.0) < 1e-3, f"{ang2[0, k]}")

    # landmark tak terlihat -> NaN, bukan 0
    vis2 = vis.copy()
    vis2[0, _IDX["left_wrist"]] = 0.1
    ang3 = joint_angles(xy, vis2)
    check("sudut: titik tak terlihat -> NaN", math.isnan(ang3[0, k]))

    # titik berimpit -> NaN (bukan 0 yang berarti 'lurus')
    xy2 = xy.copy()
    xy2[0, _IDX["left_elbow"]] = xy2[0, _IDX["left_shoulder"]]
    ang4 = joint_angles(xy2, vis)
    check("sudut: vektor nol -> NaN", math.isnan(ang4[0, k]))


# --------------------------------------------------------------------------- #
# 5. Pipeline fitur end-to-end (sintetis)
# --------------------------------------------------------------------------- #

def _synth_clip(T=120, fps=30.0, seed=3, with_stick=True, gap=None):
    rng = np.random.default_rng(seed)
    P = len(BODY_POINTS)
    body = np.full((T, P, 2), np.nan, dtype=np.float32)
    vis = np.zeros((T, P), dtype=np.float32)

    # subjek berdiri di tengah, bahu 100 px, bergerak pelan
    for t in range(T):
        cx, cy = 640 + 20 * math.sin(2 * math.pi * t / 60), 360
        hip = (cx, cy)
        for name, dx, dy in (
            ("left_hip", -25, 0), ("right_hip", 25, 0),
            ("left_shoulder", -50, -120), ("right_shoulder", 50, -120),
            ("left_elbow", -70, -60), ("right_elbow", 70, -60),
            ("left_wrist", -80, 0), ("right_wrist", 80, 0),
            ("left_knee", -30, 80), ("right_knee", 30, 80),
            ("left_ankle", -30, 180), ("right_ankle", 30, 180),
            ("nose", 0, -160),
        ):
            body[t, _IDX[name]] = (hip[0] + dx, hip[1] + dy)
            vis[t, _IDX[name]] = 0.95
        body[t] += rng.normal(0, 0.4, size=(P, 2)).astype(np.float32)

    stick = None
    conf = None
    src = None
    if with_stick:
        stick = np.full((T, 2, 2), np.nan, dtype=np.float32)
        conf = np.full((T, 2), 0.9, dtype=np.float32)
        src = np.array(["tracked"] * T, dtype=object)
        for t in range(T):
            ang = math.radians(200 * t / T)
            cx, cy = 640, 240
            half = 150.0
            stick[t, 0] = (cx - half * math.cos(ang), cy - half * math.sin(ang))
            stick[t, 1] = (cx + half * math.cos(ang), cy + half * math.sin(ang))
        if gap:
            a, b = gap
            stick[a:b] = np.nan
            conf[a:b] = 0.0
            src[a:b] = "missing"

    frames = np.arange(T, dtype=np.int32)
    return ClipFrames(clip="synth", series=1, frames=frames, fps=fps,
                      frame_w=1280.0, frame_h=720.0,
                      body_xy=body, body_vis=vis,
                      stick_ab=stick, stick_conf=conf, stick_source=src)


def test_feature_pipeline():
    cf = _synth_clip(T=120)
    audit = audit_clip(cf)
    check("audit: mendeteksi 0 body missing pada data bersih",
          audit["body_missing_frac"] == 0.0, f"{audit['body_missing_frac']}")
    check("audit: stick present penuh", abs(audit["stick_present_frac"] - 1.0) < 1e-6)

    f = build_clip_features(cf, smooth_window=5)
    check("fitur: semua blok mode 'both' dihasilkan",
          all(b in f.blocks for b in schema.FEATURE_SETS["both"]),
          f"ada {sorted(f.blocks)}")
    T = cf.T
    check("fitur: panjang blok = T", all(v.shape[0] == T for v in f.blocks.values()))

    # dimensi blok harus sesuai kontrak
    exp = {"body_xy": 2 * len(BODY_POINTS), "body_vis": len(BODY_POINTS),
           "body_dxy": 2 * len(BODY_POINTS),
           "stick_xy": 4, "stick_polar": 3, "stick_dpolar": 3, "stick_vis": 2}
    for k, want in exp.items():
        got = f.blocks[k].reshape(T, -1).shape[1]
        check(f"fitur: dimensi {k} = {want}", got == want, f"{got}")

    check("fitur: tidak ada NaN tersisa",
          all(np.isfinite(v).all() for v in f.blocks.values()),
          str([k for k, v in f.blocks.items() if not np.isfinite(v).all()]))

    # normalisasi: koordinat tubuh harus berpusat di pinggul (~0) dan skala bahu
    b = f.blocks["body_xy"].reshape(T, -1, 2)
    hip_left = b[:, _IDX["left_hip"]]
    hip_right = b[:, _IDX["right_hip"]]
    hip_mid = (hip_left + hip_right) / 2
    check("fitur: tubuh terpusat di pinggul (|mid| < 0.05)",
          float(np.max(np.abs(hip_mid))) < 0.05, f"{float(np.max(np.abs(hip_mid))):.4f}")

    # Kontrak skala: yang ternormalisasi ke 1 adalah PANJANG TORSO
    # (bahu-tengah ke pinggul-tengah), bukan lebar bahu. Lebar bahu dipakai
    # untuk tongkat dan menyusut saat orang menoleh.
    from mpstick.features import body_scale_ex
    _sk = body_scale_ex(cf.body_xy, cf.body_vis)
    _torso_n = np.linalg.norm(
        (b[:, _IDX["left_shoulder"]] + b[:, _IDX["right_shoulder"]]) / 2, axis=1)
    check("fitur: skala torso ternormalisasi = 1",
          float(np.max(np.abs(_torso_n - 1.0))) < 0.05, f"{float(np.max(np.abs(_torso_n-1.0))):.4f}")

    # polar tongkat: panjang konstan (tongkat kaku)
    pol = f.blocks["stick_polar"]
    check("fitur: panjang tongkat ternormalisasi relatif tetap (CV < 0.05)",
          float(np.std(pol[:, 0]) / np.mean(pol[:, 0])) < 0.05,
          f"CV={float(np.std(pol[:, 0])/np.mean(pol[:, 0])):.4f}")

    # sin^2+cos^2 = 1 hanya berlaku pada polar MENTAH. Setelah smoothing,
    # komponennya dirata-rata secara terpisah sehingga vektornya mengecil —
    # itu justru tujuannya (meredam jitter sudut). Yang harus dijaga adalah
    # sudut hasil rata-rata tetap dekat dengan sudut MENTAH SETELAH
    # KANONISASI, karena kanonisasi memang membalik segmen tak berarah dan
    # perbandingan terhadap polar pra-kanonisasi akan salah 180 derajat.
    from mpstick.features import stick_polar as _sp, body_scale as _bs, _canonicalize_polar
    raw_pol = _sp(cf.stick_ab, *_bs(cf.body_xy, cf.body_vis)[:2])
    n_raw = raw_pol[:, 1] ** 2 + raw_pol[:, 2] ** 2
    ok_raw = raw_pol[:, 0] > 0
    check("fitur: sin^2 + cos^2 = 1 pada polar mentah",
          float(np.max(np.abs(n_raw[ok_raw] - 1.0))) < 1e-3,
          f"{float(np.max(np.abs(n_raw[ok_raw]-1.0))):.5f}")

    # vektor hasil smoothing harus SEARAH dengan polar mentah yang sudah
    # dikanonisasi (bukan berbalik arah)
    can_pol = _canonicalize_polar(raw_pol, smooth=False)
    ang_raw = np.arctan2(can_pol[:, 1], can_pol[:, 2])
    ang_sm = np.arctan2(pol[:, 1], pol[:, 2])
    d = np.abs(np.degrees(np.angle(np.exp(1j * (ang_sm - ang_raw)))))
    check("fitur: arah polar setelah smoothing tetap dekat mentah (< 15 deg)",
          float(np.nanmax(d[ok_raw])) < 15.0, f"{float(np.nanmax(d[ok_raw])):.2f} deg")

    # kanonisasi: seluruh cos harus >= 0 (kecuali titik persis tegak lurus
    # yang dijaga oleh frame sebelumnya) — ini yang mencegah smoothing
    # merata-ratakan +1 dan -1 menjadi 0.
    check("fitur: polar terkanonisasi ke cos >= 0",
          float(np.nanmax(np.abs(np.where(can_pol[:, 2] < -0.2, can_pol[:, 2], 0.0)))) < 1e-6,
          f"cos negatif maks = {float(np.nanmin(can_pol[:, 2])):.3f}")

    check("fitur: stick_available = 1 pada klip tanpa lubang",
          float(np.mean(f.blocks["stick_available"])) == 1.0)


def test_feature_with_gap():
    cf = _synth_clip(T=120, gap=(40, 46))   # lubang 6 frame < max_gap 10
    f = build_clip_features(cf, smooth_window=5, gap_fill=10)
    avail = f.blocks["stick_available"].ravel()
    check("lubang: frame interpolasi ditandai 0.5",
          np.any(np.abs(avail - 0.5) < 1e-6), f"nilai unik={np.unique(avail)}")
    check("lubang: frame terisi (bukan missing)",
          np.all(avail[40:46] > 0.0), f"{avail[40:46]}")
    check("lubang: tidak ada NaN setelah imputasi", np.isfinite(f.blocks["stick_xy"]).all())

    # lubang panjang -> tetap ditandai missing, bukan dikarang
    cf2 = _synth_clip(T=120, gap=(30, 70))  # 40 frame
    f2 = build_clip_features(cf2, smooth_window=3, gap_fill=10)
    a2 = f2.blocks["stick_available"].ravel()
    check("lubang panjang: ditandai 0 (missing), tidak dikarang",
          np.all(a2[35:65] == 0.0), f"uniq={np.unique(a2)}")


def test_assemble_matrix():
    clips = [_synth_clip(T=100, seed=1), _synth_clip(T=140, seed=2)]
    feats = [build_clip_features(c, smooth_window=3) for c in clips]

    for mode in ("body", "stick", "both"):
        m = assemble_matrix(feats, mode)
        # Dimensi diambil dari kontrak schema, bukan angka hardcode: `body_angles`
        # menyimpan (sin, cos) per sendi, jadi lebarnya 2x jumlah sendi dan
        # angka yang ditulis tangan di test akan basi tanpa ketahuan.
        want_dim = schema.mode_width(mode)
        check(f"matriks: dimensi mode {mode} = {want_dim}",
              m["dim"] == want_dim, f"dapat {m['dim']} vs kontrak {want_dim}")
        check(f"matriks: mode {mode} punya {len(clips)} klip", len(m["clips"]) == 2)
        check(f"matriks: mode {mode} kolom konsisten dengan dim",
              all(c["X"].shape[1] == m["dim"] for c in m["clips"]))
        check(f"matriks: mode {mode} semua finite",
              all(np.isfinite(c["X"]).all() for c in m["clips"]))
        check(f"matriks: mode {mode} T benar",
              [c["T"] for c in m["clips"]] == [100, 140])

    mb = assemble_matrix(feats, "body")
    mt = assemble_matrix(feats, "stick")
    mboth = assemble_matrix(feats, "both")
    check("matriks: both = body + stick",
          mboth["dim"] == mb["dim"] + mt["dim"],
          f"{mboth['dim']} vs {mb['dim']}+{mt['dim']}")

    # blok body harus berada di kolom yang sama antara mode body dan both
    check("matriks: irisan body identik antara mode body dan both",
          np.allclose(mb["clips"][0]["X"],
                      mboth["clips"][0]["X"][:, :mb["dim"]], atol=1e-5))

    # stick_available harus ikut di kedua mode yang memakainya
    check("matriks: stick_available ada di mode stick",
          any(c.startswith("stick_available") for c in mt["columns"]))
    check("matriks: stick_available ada di mode both",
          any(c.startswith("stick_available") for c in mboth["columns"]))


def test_consistency_of_repeated_build():
    """Ekstraksi dua kali dengan parameter sama harus menghasilkan angka identik.

    Ini penjaga terhadap non-determinisme yang tersembunyi (mis. urutan dict,
    random tanpa seed). Kalau ini gagal, hasil training tidak bisa direproduksi
    dan laporan kehilangan nilainya.
    """
    cf = _synth_clip(T=90, seed=11)
    f1 = build_clip_features(cf, smooth_window=5)
    f2 = build_clip_features(cf, smooth_window=5)
    same = all(np.allclose(f1.blocks[k], f2.blocks[k], atol=0.0) for k in f1.blocks)
    check("determinisme: dua ekstraksi identik", same)


# --------------------------------------------------------------------------- #
# 6. Konversi koordinat MediaPipe -> frame asli
# --------------------------------------------------------------------------- #

def test_extract_points_scale() -> None:
    """_extract_points harus mengembalikan koordinat dalam ruang FRAME ASLI.

    Regresi: versi lama memakai `frame_w` sebagai pengali, padahal MediaPipe
    mengembalikan x,y ternormalisasi relatif terhadap gambar yang DIKIRIM
    (yang sudah diperkecil `scale` kali kalau max_side < sisi terpanjang).
    Akibatnya semua koordinat membengkak 1/scale kali.

    Pada footage proyek ini (720x1280, max_side=720 -> scale 0.5625) x,y
    membengkak 1.78x, dan 100% baris jatuh di luar bingkai. Bug ini tidak
    terlihat selama scale == 1.0 sehingga lolos dari semua uji sebelumnya.
    """
    from mpstick.pose import _extract_points

    # Palang palsu: landmark ke-i di posisi ternormalisasi yang diketahui.
    class _P:
        def __init__(self, x, y):
            self.x, self.y, self.visibility = x, y, 0.9

    class _Lm:
        def __init__(self):
            self.landmark = [_P(0.0, 0.0) for _ in range(33)]

    class _Res:
        def __init__(self):
            self.pose_landmarks = _Lm()

    frame_w, frame_h = 720, 1280

    # Kasus 1: inferensi frame-penuh, scale < 1 (max_side=720).
    # Landmark di tengah gambar kerja -> harus jatuh di tengah frame asli.
    scale = 720 / 1280.0          # 0.5625
    work_w, work_h = int(frame_w * scale), int(frame_h * scale)   # 405 x 720
    res = _Res()
    res.pose_landmarks.landmark[0] = _P(0.5, 0.5)                  # nose
    pts, _ = _extract_points(res, frame_w, frame_h, scale, "POSE",
                             work_w=work_w, work_h=work_h)
    check("tengah gambar kerja -> tengah frame",
          abs(pts["nose"][0] - frame_w / 2) < 2 and abs(pts["nose"][1] - frame_h / 2) < 2,
          f"dapat {pts['nose'][:2]}, harus ({frame_w/2}, {frame_h/2})")

    # Kasus 2: tepi kanan-bawah gambar kerja -> tepi kanan-bawah frame asli.
    res2 = _Res()
    res2.pose_landmarks.landmark[0] = _P(1.0, 1.0)
    pts2, _ = _extract_points(res2, frame_w, frame_h, scale, "POSE",
                              work_w=work_w, work_h=work_h)
    check("tepi gambar kerja -> tepi frame",
          abs(pts2["nose"][0] - frame_w) < 2 and abs(pts2["nose"][1] - frame_h) < 2,
          f"dapat {pts2['nose'][:2]}, harus ({frame_w}, {frame_h})")

    # Kasus 3: crop dengan offset. Titik (0,0) di crop = sudut crop di frame.
    # Inilah yang dulu salah: offset ditambahkan SETELAH konversi.
    res3 = _Res()
    res3.pose_landmarks.landmark[0] = _P(0.0, 0.0)
    crop_off_x, crop_off_y = 100, 200            # ruang resized (px)
    crop_w, crop_h = 200, 300
    pts3, _ = _extract_points(res3, frame_w, frame_h, scale, "POSE_ROI",
                              offset_x=crop_off_x, offset_y=crop_off_y,
                              work_w=crop_w, work_h=crop_h)
    harus_x = crop_off_x / scale
    harus_y = crop_off_y / scale
    check("offset crop dikonversi ke ruang frame",
          abs(pts3["nose"][0] - harus_x) < 2 and abs(pts3["nose"][1] - harus_y) < 2,
          f"dapat {pts3['nose'][:2]}, harus ({harus_x:.0f}, {harus_y:.0f})")

    # Kasus 4: scale == 1.0 harus tetap benar (jalur lama yang selama ini lolos).
    res4 = _Res()
    res4.pose_landmarks.landmark[0] = _P(0.5, 0.5)
    pts4, _ = _extract_points(res4, frame_w, frame_h, 1.0, "POSE")
    check("scale 1.0 tetap benar",
          abs(pts4["nose"][0] - frame_w / 2) < 2 and abs(pts4["nose"][1] - frame_h / 2) < 2,
          f"dapat {pts4['nose'][:2]}")

    # Kasus 5: koordinat hasil harus berada di dalam frame untuk titik yang
    # berada di dalam gambar kerja. Ini yang menangkap bug secara langsung.
    for scale in (0.25, 0.5, 0.5625, 0.75, 1.0):
        ww, wh = int(frame_w * scale), int(frame_h * scale)
        rr = _Res()
        rr.pose_landmarks.landmark[0] = _P(0.5, 0.5)
        for j in range(13):
            rr.pose_landmarks.landmark[j] = _P(0.5, 0.5)
        p, _ = _extract_points(rr, frame_w, frame_h, scale, "POSE", work_w=ww, work_h=wh)
        ok = all(0 <= v[0] <= frame_w and 0 <= v[1] <= frame_h for v in p.values())
        check(f"scale {scale}: 13 titik tetap di dalam frame", ok,
              f"contoh {list(p.values())[0][:2]}")


# --------------------------------------------------------------------------- #
# 7. Pelaporan
# --------------------------------------------------------------------------- #

def main():
    print("=" * 70)
    print("mpstick — uji unit tanpa model")
    print("=" * 70)
    for fn in (test_schema, test_stick_geometry, test_annotation_validation,
               test_annotation_store_roundtrip, test_yolo_pose_export,
               test_impute, test_moving_average, test_velocity, test_despike,
               test_joint_angles, test_feature_pipeline, test_feature_with_gap,
               test_assemble_matrix, test_consistency_of_repeated_build,
               test_extract_points_scale):
        print(f"\n--- {fn.__name__} ---")
        try:
            fn()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            check(f"{fn.__name__} tidak melempar exception", False, f"{type(exc).__name__}: {exc}")

    print("\n" + "=" * 70)
    print(f"LULUS {len(PASS)} | GAGAL {len(FAIL)}")
    if FAIL:
        print("gagal:")
        for f in FAIL:
            print(f"  - {f}")
    print("=" * 70)
    return 0 if not FAIL else 1


if __name__ == "__main__":
    raise SystemExit(main())
