"""Tes Tahap 6 — sequence building, split, model, training, evaluasi.

Dijalankan tanpa GPU dan tanpa mediapipe/ultralytics. Torch opsional: kalau
tidak ada, bagian model dilewati dengan pesan jelas (bukan gagal diam-diam).

Fokus tes ini bukan "apakah fungsinya jalan", tapi pada sifat-sifat yang kalau
salah akan menghasilkan angka bagus yang menyesatkan:

  * split per KLIP (bukan per window)  -> tanpa ini, akurasi test palsu
  * padding + length benar             -> tanpa ini, nol padding dianggap gerakan
  * probabilitas per klip, bukan per window -> tanpa ini, klip panjang menang
  * kebocoran klip terdeteksi          -> penjaga terakhir sebelum laporan
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for p in (_ROOT, _HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from mpstick.dataset import (  # noqa: E402
    ClipSample, SequenceBatch, SequenceConfig, assert_no_clip_leak,
    build_sequences, class_balance, load_sequences, samples_from_features,
    save_sequences, split_clips, split_report,
)
from mpstick.features import ClipFeatures  # noqa: E402
from mpstick import schema  # noqa: E402

PASS: list[str] = []
FAIL: list[str] = []


def check(name: str, cond, detail: str = "") -> None:
    if cond:
        PASS.append(name)
        print(f"ok   {name}")
    else:
        FAIL.append(f"{name}{'  <- ' + detail if detail else ''}")
        print(f"FAIL {name}{'  <- ' + detail if detail else ''}")


# --------------------------------------------------------------------------- #
# fixture
# --------------------------------------------------------------------------- #

def _feat(clip: str, series: int, T: int, fps: float = 30.0, seed: int = 0,
          nan_stick: bool = False, with_stick: bool = True) -> ClipFeatures:
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float32) / fps
    blocks: dict[str, np.ndarray] = {}
    nb = len(schema.BODY_POINTS)
    blocks["body_xy"] = (np.sin(t[:, None] + np.arange(2 * nb)[None, :] * 0.1)
                         ).astype(np.float32)
    blocks["body_vis"] = np.ones((T, nb), dtype=np.float32)
    blocks["body_dxy"] = rng.normal(0, 0.01, (T, 2 * nb)).astype(np.float32)
    na = schema.N_JOINT_ANGLES * schema.ANGLE_COMPONENTS
    blocks["body_angles"] = rng.normal(0, 0.1, (T, na)).astype(np.float32)
    if with_stick:
        sxy = np.zeros((T, 4), dtype=np.float32)
        sxy[:, 0] = np.sin(t)
        sxy[:, 1] = np.cos(t)
        sxy[:, 2] = -np.sin(t)
        sxy[:, 3] = -np.cos(t)
        blocks["stick_xy"] = sxy
        pol = np.zeros((T, 3), dtype=np.float32)
        pol[:, 0] = 1.0
        pol[:, 1] = np.sin(t)
        pol[:, 2] = np.cos(t)
        blocks["stick_polar"] = pol
        blocks["stick_dpolar"] = rng.normal(0, 0.05, (T, 3)).astype(np.float32)
        blocks["stick_vis"] = np.ones((T, 2), dtype=np.float32)
        avail = np.ones((T, 1), dtype=np.float32)
        if nan_stick:
            avail[T // 3: T // 2] = 0.0
        blocks["stick_available"] = avail
    return ClipFeatures(clip=clip, series=series, fps=fps, blocks=blocks, report={})


def _feats(n_clips: int = 6, T: int = 120) -> list[ClipFeatures]:
    out = []
    for i in range(n_clips):
        out.append(_feat(f"s{i // 2:02d}_clip{i:02d}", i % 2, T, seed=i))
    return out


# --------------------------------------------------------------------------- #
# 1. samples_from_features
# --------------------------------------------------------------------------- #

def test_samples_from_features():
    fs = _feats(4)
    s = samples_from_features(fs, mode="body")
    check("samples: satu sampel per klip", len(s) == 4, str(len(s)))
    # Bandingkan dengan kontrak schema, bukan angka yang ditulis tangan —
    # angka hardcode di test akan terus "lulus" walaupun kontrak berubah.
    check("samples: dimensi mode body sesuai kontrak",
          s[0].X.shape[1] == schema.mode_width("body"),
          f"{s[0].X.shape[1]} vs {schema.mode_width('body')}")

    sb = samples_from_features(fs, mode="stick")
    check("samples: dimensi mode stick = 13", sb[0].X.shape[1] == 13, f"{sb[0].X.shape[1]}")

    sboth = samples_from_features(fs, mode="both")
    check("samples: dimensi both = mode_width('both')",
          sboth[0].X.shape[1] == schema.mode_width("both"),
          f"{sboth[0].X.shape[1]} vs {schema.mode_width('both')}")
    check("samples: both = body + stick",
          sboth[0].X.shape[1] == s[0].X.shape[1] + sb[0].X.shape[1],
          f"{sboth[0].X.shape[1]}")

    # urutan harus deterministik walau masukan diacak
    shuf = list(np.random.default_rng(1).permutation(fs))
    a = [x.clip for x in samples_from_features(fs, mode="body")]
    b = [x.clip for x in samples_from_features(shuf, mode="body")]
    check("samples: urutan keluaran deterministik", a == b, f"{a} vs {b}")

    # mode tidak dikenal -> ValueError
    try:
        samples_from_features(fs, mode="nope")
        check("samples: mode tak dikenal ditolak", False, "tidak melempar")
    except ValueError:
        check("samples: mode tak dikenal ditolak", True)

    # label sebagai string vs int
    lab = {"s00_clip00": 1, "s01_clip02": "gerakan_b"}
    l2 = samples_from_features(fs[:3], mode="stick", labels=lab)
    by_clip = {x.clip: x for x in l2}
    check("samples: label int dipertahankan",
          by_clip["s00_clip00"].label == 1 and by_clip["s00_clip00"].label_name is None,
          f"{by_clip['s00_clip00'].label}/{by_clip['s00_clip00'].label_name}")
    check("samples: label string masuk label_name",
          by_clip["s01_clip02"].label is None
          and by_clip["s01_clip02"].label_name == "gerakan_b",
          f"{by_clip['s01_clip02'].label}/{by_clip['s01_clip02'].label_name}")
    check("samples: klip tanpa label -> label None",
          by_clip["s00_clip01"].label is None
          and by_clip["s00_clip01"].label_name is None)


# --------------------------------------------------------------------------- #
# 2. windowing & padding
# --------------------------------------------------------------------------- #

def test_windows_and_padding():
    fs = _feats(4, T=120)
    s = samples_from_features(fs, mode="stick")
    cfg = SequenceConfig(seq_len=48, stride=8, mode="stick", val_frac=0.0, test_frac=0.0)

    b = build_sequences(s[:1], cfg)
    # T=120, seq_len=48, stride=8 -> start 0,8,...,72 -> 10 window; 72+48=120 jadi
    # tidak ada window ekor tambahan
    check("window: jumlah window sesuai (T-L)/stride + 1",
          len(b) == (120 - 48) // 8 + 1, f"{len(b)}")
    check("window: bentuk X (N, L, D)",
          b.X.shape == (len(b), 48, 13), f"{b.X.shape}")
    check("window: tidak ada padding saat klip lebih panjang dari seq_len",
          bool((b.length == 48).all()), f"{np.unique(b.length)}")
    check("window: label -1 kalau tidak ada label",
          bool((b.y == -1).all()))

    # klip pendek -> satu window, di-pad, length benar
    short = samples_from_features([_feat("short", 0, T=20)], mode="stick")
    bs = build_sequences(short, cfg)
    check("window: klip pendek menghasilkan 1 window", len(bs) == 1, f"{len(bs)}")
    check("window: klip pendek di-pad ke seq_len", bs.X.shape == (1, 48, 13),
          f"{bs.X.shape}")
    check("window: length mencatat panjang asli (20)", int(bs.length[0]) == 20,
          f"{bs.length[0]}")
    check("window: langkah padding benar-benar nol",
          bool(np.allclose(bs.X[0, 20:], 0.0)),
          f"maks={float(np.abs(bs.X[0,20:]).max()):.3e}")
    check("window: langkah sah tidak nol",
          bool(np.abs(bs.X[0, :20]).max() > 1e-6))

    # center_pad memindahkan data ke tengah
    cfgc = SequenceConfig(seq_len=48, stride=8, mode="stick", center_pad=True, val_frac=0.0, test_frac=0.0)
    bc = build_sequences(short, cfgc)
    off = (48 - 20) // 2
    check("window: center_pad menaruh data di tengah",
          bool(np.allclose(bc.X[0, off:off + 20], bs.X[0, :20])))

    # ekor klip harus terpakai: T=130 dengan L=48 stride=8 -> start 0..80;
    # 80+48=128 != 130 jadi harus ada window ekor di 82
    fs2 = samples_from_features([_feat("tail", 0, T=130)], mode="stick")
    b2 = build_sequences(fs2, cfg)
    starts = [int(np.flatnonzero(np.abs(b2.X[i]).sum(axis=1) > 0)[0]) for i in range(len(b2))]
    check("window: ekor klip tetap terpakai (window terakhir mentok T)",
          len(b2) >= 2 and int(b2.length[-1]) == 48,
          f"{len(b2)} window, length terakhir {b2.length[-1]}")

    # seq_len terlalu kecil -> ditolak
    try:
        build_sequences(s[:1], SequenceConfig(seq_len=4, val_frac=0.0, test_frac=0.0))
        check("window: seq_len terlalu pendek ditolak", False, "tidak melempar")
    except ValueError:
        check("window: seq_len terlalu pendek ditolak", True)

    # dimensi tidak konsisten antar klip -> ditolak
    bad = [samples_from_features([_feat("a", 0, 60)], mode="stick")[0],
           samples_from_features([_feat("b", 0, 60)], mode="both")[0]]
    try:
        build_sequences(bad, cfg)
        check("window: dimensi tidak konsisten ditolak", False, "tidak melempar")
    except ValueError:
        check("window: dimensi tidak konsisten ditolak", True)


# --------------------------------------------------------------------------- #
# 3. split per klip
# --------------------------------------------------------------------------- #

def test_split_per_clip():
    fs = _feats(8, T=120)
    s = samples_from_features(fs, mode="stick")
    cfg = SequenceConfig(seq_len=48, stride=8, val_frac=0.25, test_frac=0.25, seed=0)
    sp = split_clips(s, cfg)
    rep = split_report(sp, cfg)
    check("split: semua klip terbagi habis",
          sum(rep["counts"].values()) == 8, str(rep["counts"]))
    check("split: train tidak kosong", rep["counts"].get("train", 0) > 0)
    check("split: val dan test terisi",
          rep["counts"].get("val", 0) > 0 and rep["counts"].get("test", 0) > 0,
          str(rep["counts"]))

    # yang paling penting: satu klip tidak boleh muncul di dua split
    tr_ids = {x.clip for x in sp["train"]}
    va_ids = {x.clip for x in sp["val"]}
    te_ids = {x.clip for x in sp["test"]}
    check("split: klip train/val/test saling lepas",
          not (tr_ids & va_ids) and not (tr_ids & te_ids) and not (va_ids & te_ids),
          f"{sorted(tr_ids & va_ids)} {sorted(tr_ids & te_ids)}")

    # window dari klip yang sama harus mendarat di split yang sama
    ca = SequenceConfig(mode="stick", seq_len=48, stride=8, val_frac=0.25, test_frac=0.25)
    tr = build_sequences(sp["train"], ca)
    va = build_sequences(sp["val"], ca)
    assert_no_clip_leak(tr, va, "val")
    check("split: tidak ada klip bocor train->val (assert_no_clip_leak)", True)

    # determinisme: seed sama -> pembagian sama
    rep2 = split_report(split_clips(s, cfg), cfg)
    check("split: deterministik dengan seed sama",
          rep["counts"] == rep2["counts"], f"{rep['counts']} vs {rep2['counts']}")

    # data terlalu sedikit -> val/test kosong + peringatan jujur
    tiny = samples_from_features(fs[:1], mode="stick")
    rep3 = split_report(split_clips(tiny, cfg), cfg)
    check("split: 1 klip -> val & test kosong",
          rep3["counts"].get("val", 0) == 0 and rep3["counts"].get("test", 0) == 0,
          str(rep3["counts"]))
    check("split: 1 klip -> ada peringatan eksplisit",
          any("hanya ada" in w for w in rep3["warnings"]), str(rep3["warnings"]))


def test_leak_detector():
    fs = _feats(4, T=120)
    s = samples_from_features(fs, mode="stick")
    cfg = SequenceConfig(seq_len=48, stride=8, mode="stick", val_frac=0.0, test_frac=0.0)
    b = build_sequences(s, cfg)
    try:
        assert_no_clip_leak(b, b, "val")
        check("leak: kebocoran klip terdeteksi", False, "tidak melempar")
    except AssertionError:
        check("leak: kebocoran klip terdeteksi", True)

    # subset yang benar-benar berbeda tidak boleh melempar
    i1 = np.where(np.array([str(c) == s[0].clip for c in b.clip_id]))[0]
    i2 = np.where(np.array([str(c) == s[1].clip for c in b.clip_id]))[0]
    assert_no_clip_leak(b.subset(i1), b.subset(i2), "val")
    check("leak: split bersih lolos penjaga", True)


# --------------------------------------------------------------------------- #
# 4. split per subjek
# --------------------------------------------------------------------------- #

def test_split_by_subject():
    fs = _feats(6, T=100)
    s = samples_from_features(fs, mode="stick",
                              subjects={f.clip: f"orang{int(f.clip[-2:]) % 2}" for f in fs})
    cfg = SequenceConfig(seq_len=48, stride=8, val_frac=0.5, test_frac=0.0, seed=0)
    sp = split_clips(s, cfg)
    subj_tr = {x.subject for x in sp["train"]}
    subj_va = {x.subject for x in sp["val"]}
    check("split subjek: subjek tidak muncul di dua split",
          not (subj_tr & subj_va), f"train={subj_tr} val={subj_va}")
    check("split subjek: grouping dilaporkan sebagai 'subject'",
          split_report(sp, cfg)["grouping"] == "subject")


# --------------------------------------------------------------------------- #
# 5. simpan / muat
# --------------------------------------------------------------------------- #

def test_save_load_roundtrip():
    fs = _feats(4, T=120)
    s = samples_from_features(fs, mode="stick", labels={f.clip: i % 2 for i, f in enumerate(fs)})
    cfg = SequenceConfig(seq_len=48, stride=8, mode="stick", val_frac=0.0, test_frac=0.0)
    b = build_sequences(s, cfg)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "sub", "seq.npz")
        save_sequences(b, p, meta={"catatan": "uji"})
        check("simpan: file .npz dibuat", os.path.exists(p))
        check("simpan: metadata JSON berdampingan",
              os.path.exists(os.path.join(td, "sub", "seq.meta.json")))
        b2, meta = load_sequences(p)
        check("muat: bentuk X sama", b2.X.shape == b.X.shape, f"{b2.X.shape}")
        check("muat: nilai X identik", bool(np.array_equal(b2.X, b.X)))
        check("muat: length identik", bool(np.array_equal(b2.length, b.length)))
        check("muat: clip_id identik",
              [str(x) for x in b2.clip_id] == [str(x) for x in b.clip_id])
        check("muat: mode tersimpan", b2.mode == "stick", b2.mode)
        check("muat: meta tambahan terbaca", meta.get("catatan") == "uji")
        check("muat: list klip unik terdaftar", len(meta["clips"]) == 4, str(meta["clips"]))


# --------------------------------------------------------------------------- #
# 6. masking
# --------------------------------------------------------------------------- #

def test_masked_mean():
    fs = _feats(2, T=120)
    s = samples_from_features(fs, mode="stick")
    b = build_sequences(s, SequenceConfig(seq_len=48, stride=8, mode="stick", val_frac=0.0, test_frac=0.0))
    b.X[:] = 2.0
    # semua sampel length=48 -> masked_mean harus 2.0
    check("masking: masked_mean = nilai asli saat tanpa padding",
          float(np.abs(b.masked_mean() - 2.0).max()) < 1e-6)

    b2 = b.subset(np.array([0]))
    b2.X = np.zeros_like(b2.X)
    b2.X[0, :10, :] = 5.0
    b2.length = np.array([10], dtype=np.int32)
    mm = b2.masked_mean()
    # rata-rata atas (T, D) lalu bagi jumlah langkah sah -> harus 5.0, bukan 5*10/48
    check("masking: masked_mean mengabaikan padding (5.0, bukan 1.04)",
          float(np.abs(mm - 5.0).max()) < 1e-6, f"{float(mm.max()):.4f}")


# --------------------------------------------------------------------------- #
# 7. kelas & batch
# --------------------------------------------------------------------------- #

def test_class_balance():
    y = np.array([0, 0, 1, -1, 1], dtype=np.int64)
    cb = class_balance(y, ["diam", "pukul"])
    check("kelas: hitung per kelas", cb.get("diam") == 2 and cb.get("pukul") == 2, str(cb))
    check("kelas: -1 dilaporkan sebagai unlabeled", cb.get("unlabeled") == 1, str(cb))


def test_batch_subset():
    fs = _feats(3, T=120)
    s = samples_from_features(fs, mode="stick", labels={f.clip: 0 for f in fs})
    b = build_sequences(s, SequenceConfig(seq_len=48, stride=8, mode="stick", val_frac=0.0, test_frac=0.0))
    n = len(b)
    sub = b.subset(np.arange(0, 2))
    check("batch: subset mengambil baris yang diminta", len(sub) == 2, f"{len(sub)}")
    check("batch: subset menjaga label",
          bool(np.array_equal(sub.y, b.y[:2])))
    check("batch: subset menjaga clip_id",
          [str(x) for x in sub.clip_id] == [str(x) for x in b.clip_id[:2]])
    check("batch: subset memperbarui length",
          bool(np.array_equal(sub.length, b.length[:2])))
    check("batch: len(SequenceBatch) = N", len(b) == n)


# --------------------------------------------------------------------------- #
# 8. lstm (butuh torch)
# --------------------------------------------------------------------------- #

def test_lstm_training():
    try:
        import torch  # noqa: F401
    except ImportError:
        check("lstm: torch tidak tersedia -> dilewati", True, "skip")
        return

    from mpstick.lstm import (TrainConfig, build_model, evaluate, pick_device,
                              predict_by_clip, predict_proba, compare_modes)

    fs = _feats(8, T=150)
    # dua kelas buatan: kelas 0 dari klip genap, kelas 1 dari klip ganjil
    labels = {f.clip: (i % 2) for i, f in enumerate(fs)}
    s = samples_from_features(fs, mode="stick", labels=labels)
    cfg = SequenceConfig(seq_len=32, stride=8, mode="stick", val_frac=0.25, test_frac=0.25, seed=0)
    sp = split_clips(s, cfg)
    tr = build_sequences(sp["train"], cfg)
    va = build_sequences(sp["val"], cfg)
    check("lstm: train punya >1 kelas",
          len(np.unique(tr.y)) == 2, f"{np.unique(tr.y)}")

    dev = pick_device("auto")
    check("lstm: device terpilih eksplisit", dev in ("cpu", "cuda"), dev)

    m = build_model(tr.dim, 2, TrainConfig(hidden=16, layers=1, epochs=2))
    check("lstm: model terbangun", m is not None)

    # forward dengan length berbeda harus jalan (pack_padded)
    x = torch.as_tensor(tr.X[:5])
    ln = torch.as_tensor(np.array([32, 20, 32, 8, 1], dtype=np.int32))
    logits = m(x, ln)
    check("lstm: forward (5, 32, D) -> (5, 2)", tuple(logits.shape) == (5, 2),
          f"{tuple(logits.shape)}")

    # head='last' juga harus jalan
    m2 = build_model(tr.dim, 2, TrainConfig(hidden=16, layers=1, head="last"))
    check("lstm: head='last' jalan",
          tuple(m2(x, ln).shape) == (5, 2))

    # model harus toleran terhadap length=1 (clamp minimal 1)
    xb = torch.as_tensor(tr.X[:3])
    lb = torch.as_tensor(np.array([1, 1, 1], dtype=np.int32))
    check("lstm: length=1 tidak crash", tuple(m(xb, lb).shape) == (3, 2))

    p = predict_proba(m, tr, dev)
    check("lstm: probabilitas menjumlah 1",
          float(np.abs(p.sum(axis=1) - 1.0).max()) < 1e-4, f"{float(np.abs(p.sum(1)-1).max()):.2e}")
    check("lstm: bentuk probabilitas (N, 2)", p.shape == (len(tr), 2), f"{p.shape}")

    byc = predict_by_clip(m, tr, dev)
    check("lstm: prediksi per klip mencakup semua klip di batch",
          set(byc) == {str(c) for c in tr.clip_id}, f"{sorted(byc)}")
    check("lstm: tiap entri per klip punya probs sepanjang n_classes",
          all(len(v["probs"]) == 2 for v in byc.values()))

    ev = evaluate(m, va, 2, ["a", "b"], dev)
    check("lstm: evaluate mengembalikan verdict", "verdict" in ev, str(ev.keys()))
    check("lstm: verdict jujur untuk data sedikit (bukan 'LAYAK')",
          "LAYAK DILAPORKAN" not in str(ev.get("verdict")), str(ev.get("verdict")))
    check("lstm: evaluate tanpa label -> INFERENSI SAJA",
          "INFERENSI SAJA" in str(evaluate(m, build_sequences(
              samples_from_features(fs[:2], mode="stick"), cfg), 2, ["a", "b"], dev).get("verdict")))

    # class weight tidak boleh meledak saat satu kelas absen di train
    only0 = samples_from_features(fs[:2], mode="stick", labels={fs[0].clip: 0, fs[1].clip: 0})
    b0 = build_sequences(only0, SequenceConfig(seq_len=32, stride=8, mode="stick", val_frac=0.0, test_frac=0.0))
    from mpstick.lstm import train_model
    try:
        train_model(b0, None, 2, TrainConfig(hidden=8, layers=1, epochs=1))
        check("lstm: training dengan kelas tunggal tidak crash", True)
    except Exception as exc:  # noqa: BLE001
        check("lstm: training dengan kelas tunggal tidak crash", False,
              f"{type(exc).__name__}: {exc}")

    # training sebenarnya: harus turun loss-nya pada data yang bisa dipisah
    import torch.nn as nn
    from mpstick.lstm import TrainResult
    model, res = train_model(tr, va, 2, TrainConfig(hidden=24, layers=1, epochs=25,
                                                    patience=25, lr=5e-3, seed=0))
    check("lstm: history terisi", len(res.history) > 0, str(len(res.history)))
    check("lstm: loss epoch terakhir < epoch pertama",
          res.history[-1]["train_loss"] < res.history[0]["train_loss"],
          f"{res.history[0]['train_loss']:.4f} -> {res.history[-1]['train_loss']:.4f}")
    check("lstm: best_epoch tercatat", res.best_epoch >= 1, str(res.best_epoch))
    check("lstm: device dilaporkan", res.device in ("cpu", "cuda"), res.device)
    check("lstm: jumlah parameter > 0", res.n_params > 0, str(res.n_params))


def test_compare_modes():
    try:
        import torch  # noqa: F401
    except ImportError:
        check("bandingkan: torch tidak tersedia -> dilewati", True, "skip")
        return

    from mpstick.lstm import TrainConfig, compare_modes, comparison_table

    fs = _feats(6, T=150)
    labels = {f.clip: (i % 2) for i, f in enumerate(fs)}
    res = compare_modes(
        fs, labels=labels,
        seq_cfg=SequenceConfig(seq_len=32, stride=8, val_frac=0.34, test_frac=0.34, seed=0),
        train_cfg=TrainConfig(hidden=16, layers=1, epochs=3, seed=0),
    )
    check("bandingkan: tiga mode diproses", set(res) == {"body", "stick", "both"},
          str(sorted(res)))
    check("bandingkan: semua mode sukses",
          all(v.get("status") == "OK" for v in res.values()),
          str({k: v.get("reason") for k, v in res.items() if v.get("status") != "OK"}))
    check("bandingkan: dimensi stick = 13", res["stick"]["dim"] == 13, str(res["stick"]["dim"]))
    check("bandingkan: dimensi both = body + stick",
          res["both"]["dim"] == res["body"]["dim"] + res["stick"]["dim"],
          f"{res['both']['dim']} vs {res['body']['dim']}+{res['stick']['dim']}")
    check("bandingkan: protokol split sama di ketiga mode",
          all(v["split"]["counts"] == res["body"]["split"]["counts"] for v in res.values()),
          str({k: v["split"]["counts"] for k, v in res.items()}))

    tbl = comparison_table(res)
    check("bandingkan: tabel punya 3 baris", len(tbl) == 3, str(len(tbl)))
    check("bandingkan: tabel memuat verdict", all("verdict" in r for r in tbl))

    # mode yang mustahil: feats tanpa blok stick harus GAGAL dengan alasan
    # eksplisit, bukan diam-diam membangun matriks dengan dimensi salah.
    body_only = [_feat("x0", 0, 100, seed=1, with_stick=False)]
    res2 = compare_modes(body_only, labels={"x0": 0},
                         seq_cfg=SequenceConfig(seq_len=32, stride=8, mode="stick", val_frac=0.0, test_frac=0.0),
                         train_cfg=TrainConfig(epochs=1))
    check("bandingkan: mode stick tanpa blok stick -> GAGAL, bukan crash diam",
          res2["stick"]["status"] == "GAGAL", str(res2["stick"].get("status")))
    check("bandingkan: alasan GAGAL menyebut blok yang hilang",
          "stick_xy" in str(res2["stick"].get("reason")),
          str(res2["stick"].get("reason"))[:120])
    check("bandingkan: mode body tetap bisa jalan pada feats body-only",
          res2["body"]["status"] == "OK", str(res2["body"].get("status")))
    tbl2 = comparison_table(res2)
    check("bandingkan: baris GAGAL tetap muncul di tabel dengan alasan",
          any(r.get("catatan") for r in tbl2 if r.get("status") == "GAGAL"),
          str(tbl2))


def test_schema_contract():
    """Dimensi yang dideklarasikan schema harus cocok dengan kenyataan."""
    from mpstick import features as F
    check("kontrak: N_JOINT_ANGLES cocok dengan features.JOINT_ANGLES",
          schema.N_JOINT_ANGLES == len(F.JOINT_ANGLES),
          f"schema={schema.N_JOINT_ANGLES} features={len(F.JOINT_ANGLES)}")

    # lebar tiap blok harus cocok dengan array nyata dari satu klip
    f = _feat("k", 0, 40)
    nb = len(schema.BODY_POINTS)
    real = {"body_xy": f.blocks["body_xy"].reshape(40, -1).shape[1],
            "body_vis": f.blocks["body_vis"].reshape(40, -1).shape[1],
            "body_dxy": f.blocks["body_dxy"].reshape(40, -1).shape[1],
            "body_angles": f.blocks["body_angles"].reshape(40, -1).shape[1],
            "stick_xy": 4, "stick_polar": 3, "stick_dpolar": 3,
            "stick_vis": 2, "stick_available": 1}
    bad = {k: (schema.block_width(k), v) for k, v in real.items()
           if schema.block_width(k) != v}
    check("kontrak: block_width cocok dengan array nyata", not bad, str(bad))

    check("kontrak: mode_width('stick') = 13", schema.mode_width("stick") == 13,
          str(schema.mode_width("stick")))
    check("kontrak: mode_width('both') = body + stick",
          schema.mode_width("both") == schema.mode_width("body") + schema.mode_width("stick"),
          f"{schema.mode_width('both')}")
    check("kontrak: block_slices menutupi seluruh kolom tanpa celah",
          schema.block_slices_for_mode("both")["stick_available"][1] == schema.mode_width("both"),
          str(schema.block_slices_for_mode("both")))
    check("kontrak: panjang column_names_for_mode = mode_width",
          len(schema.column_names_for_mode("both")) == schema.mode_width("both"))


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #

def main() -> int:
    for fn in (test_schema_contract, test_samples_from_features, test_windows_and_padding,
               test_split_per_clip, test_leak_detector, test_split_by_subject,
               test_save_load_roundtrip, test_masked_mean, test_class_balance,
               test_batch_subset, test_lstm_training, test_compare_modes):
        print(f"\n--- {fn.__name__} ---")
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(f"{fn.__name__} tidak melempar exception", False,
                  f"{type(exc).__name__}: {exc}")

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
