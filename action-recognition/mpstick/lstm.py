"""Tahap 6b — model LSTM, training, dan evaluasi body/stick/both.

Prinsip modul ini:

* **Torch diimpor di dalam fungsi.** Notebook Kaggle memasang torch setelah
  mengimpor paket ini; impor di level modul akan memaksa restart kernel.
* **Padding dihormati.** Model menerima `length` dan mengabaikan langkah
  padding lewat masking, bukan dengan mengandalkan "nilai padding = 0"
  (nol adalah nilai sah untuk `stick_available`).
* **Evaluasi per klip, bukan per window.** Melaporkan akurasi per window
  melebih-lebihkan performa karena window dari klip yang sama saling
  tumpang tindih. Fungsi `predict_by_clip` menggabungkan window satu klip
  menjadi satu prediksi.
* **Tiga mode dibandingkan dengan protokol yang sama.** `compare_modes`
  menjalankan body/stick/both dengan seed, arsitektur, dan split identik,
  sehingga perbedaan hasil bisa diatribusikan ke fitur, bukan ke keberuntungan
  inisialisasi.
* **Tidak ada angka akurasi yang dilaporkan tanpa konteks.** Dengan satu klip
  per kelas, akurasi 100% berarti model menghafal. `evaluate` mengembalikan
  `verdict` eksplisit soal apakah metrik itu layak dipercaya.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Sequence

import numpy as np

from .dataset import SequenceBatch, SequenceConfig, assert_no_clip_leak


# --------------------------------------------------------------------------- #
# konfigurasi
# --------------------------------------------------------------------------- #

@dataclass
class TrainConfig:
    hidden: int = 96
    layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = True
    lr: float = 3e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 60
    patience: int = 12          # early stopping pada val loss / train loss bila val kosong
    seed: int = 42
    device: str = "auto"        # "auto" | "cpu" | "cuda"
    grad_clip: float = 1.0
    class_weight: bool = True
    head: str = "mean"          # "mean" | "last" — cara meringkas keluaran LSTM


def pick_device(pref: str = "auto") -> str:
    """Pilih device; default ke cpu bila cuda tidak ada.

    Dipanggil eksplisit oleh notebook supaya baris "device: cuda" yang dicetak
    adalah kenyataan, bukan harapan. Kaggle T4 vs CPU-only mengubah waktu
    training dari detik menjadi menit, dan itu mempengaruhi pilihan
    `epochs`/`hidden`.
    """
    if pref != "auto":
        return pref
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #

def build_model(dim: int, n_classes: int, cfg: TrainConfig | None = None):
    """Bangun jaringan. torch diimpor di dalam fungsi (lihat docstring modul)."""
    cfg = cfg or TrainConfig()
    import torch
    import torch.nn as nn

    class MaskedLSTM(nn.Module):
        """LSTM dengan masking panjang sequence.

        Dua keputusan yang mempengaruhi hasil secara nyata:

        * `pack_padded_sequence` dipakai agar langkah padding tidak pernah
          masuk ke perhitungan LSTM. Alternatif "kalikan topeng setelah LSTM"
          tetap meninggalkan pengaruh padding pada state internal karena
          padding sudah diproses sebagai token.
        * Untuk `head="mean"`, peringkasan memakai rata-rata berbobot topeng.
          Rata-rata biasa akan membagi dengan `seq_len` penuh sehingga klip
          pendek (banyak padding) menghasilkan vektor yang lebih kecil dan
          mudah dibedakan dari klip panjang — model akan belajar panjang, bukan
          gerakan.
        """

        def __init__(self) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=dim, hidden_size=cfg.hidden, num_layers=cfg.layers,
                batch_first=True, dropout=cfg.dropout if cfg.layers > 1 else 0.0,
                bidirectional=cfg.bidirectional,
            )
            out_dim = cfg.hidden * (2 if cfg.bidirectional else 1)
            self.norm = nn.LayerNorm(out_dim)
            self.drop = nn.Dropout(cfg.dropout)
            self.fc = nn.Linear(out_dim, n_classes)
            self.head = cfg.head

        def forward(self, x, length):
            import torch
            import torch.nn.utils.rnn as rnn_utils

            lengths = length.clamp(min=1).to("cpu")
            packed = rnn_utils.pack_padded_sequence(
                x, lengths, batch_first=True, enforce_sorted=False
            )
            out, _ = self.lstm(packed)
            out, _ = rnn_utils.pad_packed_sequence(
                out, batch_first=True, total_length=x.shape[1]
            )
            if self.head == "last":
                # langkah sah terakhir per sampel
                idx = (length.clamp(min=1) - 1).long().to(out.device)
                h = out.gather(
                    1, idx[:, None, None].expand(-1, 1, out.shape[2])
                ).squeeze(1)
            else:
                # rata-rata berbobot topeng; membagi dengan jumlah langkah SAH,
                # bukan seq_len, supaya klip pendek tidak menghasilkan vektor
                # yang lebih kecil (itu akan membuat model belajar panjang).
                steps = torch.arange(out.shape[1], device=out.device)[None, :]
                m = (steps < length[:, None].to(out.device)).to(out.dtype)
                m3 = m[:, :, None]
                h = (out * m3).sum(dim=1) / m3.sum(dim=1).clamp(min=1.0)
            return self.fc(self.drop(self.norm(h)))

    return MaskedLSTM()


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #

@dataclass
class TrainResult:
    history: list[dict] = field(default_factory=list)
    best_epoch: int = -1
    best_score: float = float("nan")
    stopped_early: bool = False
    device: str = "cpu"
    n_params: int = 0
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)


def train_model(
    train: SequenceBatch,
    val: SequenceBatch | None,
    n_classes: int,
    cfg: TrainConfig | None = None,
    model=None,
) -> tuple[Any, TrainResult]:
    """Latih model dengan early stopping.

    Kalau `val` kosong atau tidak punya label, early stopping memakai train
    loss dan `note` yang dicetak menyatakan hal itu. Ini bukan detail kosmetik:
    memantau loss train dan menyebutnya "validasi" adalah bagaimana kurva
    overfit terlihat bagus.
    """
    cfg = cfg or TrainConfig()
    import torch
    import torch.nn as nn

    res = TrainResult(device=pick_device(cfg.device))
    if len(train) == 0:
        raise ValueError("train kosong")
    if (train.y < 0).any():
        raise ValueError(
            "ada sampel train tanpa label. Isi `labels` di samples_from_features "
            "atau buang klip tanpa label sebelum training."
        )

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = res.device
    model = model or build_model(train.dim, n_classes, cfg)
    model = model.to(dev)
    res.n_params = int(sum(p.numel() for p in model.parameters()))

    has_val = val is not None and len(val) > 0 and (val.y >= 0).all() and len(val) > 0
    if not has_val:
        res.notes.append(
            "val kosong/tanpa label → early stopping memakai train loss. "
            "Angka ini TIDAK mengukur generalisasi."
        )
    monitor = "val_loss" if has_val else "train_loss"

    # class weight: penting kalau salah satu kelas jarang. Tanpa ini, model
    # cukup menebak kelas mayoritas dan loss tetap turun.
    w = None
    if cfg.class_weight:
        cnt = np.bincount(train.y, minlength=n_classes).astype(np.float64)
        cnt[cnt == 0] = 1.0
        w = torch.tensor((cnt.sum() / (n_classes * cnt)), dtype=torch.float32, device=dev)
    ce = nn.CrossEntropyLoss(weight=w)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)

    def batches(b: SequenceBatch, shuffle: bool):
        idx = np.arange(len(b))
        if shuffle:
            np.random.default_rng(cfg.seed).shuffle(idx)
        for i in range(0, len(idx), cfg.batch_size):
            yield b.subset(idx[i:i + cfg.batch_size])

    def run_epoch(b: SequenceBatch, train_mode: bool) -> tuple[float, float]:
        model.train(train_mode)
        tot, corr, n = 0.0, 0, 0
        with torch.set_grad_enabled(train_mode):
            for sb in batches(b, shuffle=train_mode):
                x = torch.as_tensor(sb.X, device=dev)
                ln = torch.as_tensor(sb.length, device=dev)
                yy = torch.as_tensor(sb.y, device=dev)
                logits = model(x, ln)
                loss = ce(logits, yy)
                if train_mode:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if cfg.grad_clip:
                        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    opt.step()
                tot += float(loss.item()) * len(yy)
                corr += int((logits.argmax(1) == yy).sum())
                n += len(yy)
        return tot / max(n, 1), corr / max(n, 1)

    best = float("inf")
    best_state = None
    t0 = time.time()
    for ep in range(1, cfg.epochs + 1):
        tr_loss, tr_acc = run_epoch(train, True)
        row = {"epoch": ep, "train_loss": tr_loss, "train_acc": tr_acc}
        if has_val:
            vl_loss, vl_acc = run_epoch(val, False)
            row.update(val_loss=vl_loss, val_acc=vl_acc)
            score = vl_loss
        else:
            score = tr_loss
        res.history.append(row)
        sched.step(score)
        if score < best - 1e-5:
            best, res.best_epoch, res.best_score = score, ep, score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif ep - res.best_epoch >= cfg.patience:
            res.stopped_early = True
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    res.seconds = time.time() - t0
    return model, res


# --------------------------------------------------------------------------- #
# inferensi & evaluasi
# --------------------------------------------------------------------------- #

def predict_proba(model, batch: SequenceBatch, device: str | None = None) -> np.ndarray:
    """Probabilitas per window: (N, n_classes)."""
    import torch
    dev = device or pick_device("auto")
    model = model.to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(batch), 64):
            sb = batch.subset(np.arange(i, min(i + 64, len(batch))))
            logits = model(torch.as_tensor(sb.X, device=dev),
                           torch.as_tensor(sb.length, device=dev))
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


def predict_by_clip(
    model,
    batch: SequenceBatch,
    device: str | None = None,
) -> dict[str, dict]:
    """Gabungkan prediksi window menjadi satu prediksi per KLIP.

    Penggabungan memakai rata-rata probabilitas per klip. Ini mengurangi
    keunggulan palsu dari evaluasi per window: satu klip dengan 8 window
    tumpang tindih tidak boleh punya bobot 8x dibanding klip dengan 1 window.
    """
    p = predict_proba(model, batch, device)
    if p.size == 0:
        return {}
    out: dict[str, dict] = {}
    for clip in sorted(set(str(c) for c in batch.clip_id)):
        sel = np.array([str(c) == clip for c in batch.clip_id])
        pc = p[sel].mean(axis=0)
        yc = batch.y[sel]
        y_true = int(yc[0]) if len(yc) and (yc == yc[0]).all() else -2  # -2 = label campur
        out[clip] = {
            "n_windows": int(sel.sum()),
            "probs": pc.tolist(),
            "pred": int(np.argmax(pc)),
            "y_true": y_true,
            "window_agreement": float(np.mean(p[sel].argmax(1) == np.argmax(pc))),
        }
    return out


def evaluate(
    model,
    batch: SequenceBatch,
    n_classes: int,
    label_names: Sequence[str] | None = None,
    device: str | None = None,
    n_clips_per_class: int | None = None,
) -> dict:
    """Metrik + verdict eksplisit soal kelayakan angka tersebut.

    `verdict` bukan hiasan. Dengan jumlah klip sedikit (mis. satu video berisi
    empat seri), akurasi sempurna adalah tanda kebocoran atau hafalan, dan
    laporan harus mengatakan itu alih-alih menampilkan "Akurasi: 100%".
    """
    names = list(label_names or [str(i) for i in range(n_classes)])
    out: dict[str, Any] = {"n": len(batch), "label_names": names}
    if len(batch) == 0:
        out.update({"verdict": "TIDAK ADA DATA", "note": "batch evaluasi kosong"})
        return out

    p = predict_proba(model, batch, device)
    y = batch.y
    labeled = y >= 0
    out["n_labeled"] = int(labeled.sum())
    out["by_clip"] = predict_by_clip(model, batch, device)

    # Benar/salah per KLIP, bukan per window. LOOCV butuh ini: tanpa daftar
    # klip yang jatuh, mean 0.66 tidak bisa dijelaskan — 0.66 bisa berarti
    # "semua klip separuh benar" atau "separuh klip sempurna, separuh hancur",
    # dan dua itu masalah yang berbeda. Nama kelas ikut supaya laporan bisa
    # dibaca tanpa membuka `label_names` di tempat lain.
    pred_per_clip: dict[str, dict] = {}
    for clip, v in out["by_clip"].items():
        yt = v["y_true"]
        dapat_label = yt >= 0
        pred_per_clip[clip] = {
            "pred": v["pred"],
            "pred_name": names[v["pred"]] if v["pred"] < len(names) else str(v["pred"]),
            "y_true": yt,
            "y_true_name": (names[yt] if yt < len(names) else str(yt)) if dapat_label else None,
            "benar": (v["pred"] == yt) if dapat_label else None,
            "n_windows": v["n_windows"],
            "probs": v["probs"],
            "window_agreement": v["window_agreement"],
        }
    out["pred_per_clip"] = pred_per_clip
    if pred_per_clip:
        dinilai = [v for v in pred_per_clip.values() if v["benar"] is not None]
        out["clip_salah"] = sorted(k for k, v in pred_per_clip.items() if v["benar"] is False)
        out["n_clip_salah"] = len(out["clip_salah"]) if dinilai else 0

    if labeled.sum() == 0:
        out.update({
            "verdict": "INFERENSI SAJA",
            "note": "tidak ada label pada batch ini; hanya distribusi prediksi yang bisa dilaporkan",
            "pred_distribution": {names[i]: int(v) for i, v in
                                  enumerate(np.bincount(p.argmax(1), minlength=len(names)))},
        })
        return out

    yv, pv = y[labeled], p[labeled]
    pred = pv.argmax(1)
    acc = float((pred == yv).mean())
    out["acc_window"] = acc

    per_class = {}
    for c in range(n_classes):
        sel = yv == c
        if sel.sum() == 0:
            per_class[names[c]] = {"support": 0, "recall": None}
            continue
        per_class[names[c]] = {
            "support": int(sel.sum()),
            "recall": float((pred[sel] == c).mean()),
            "mean_conf": float(pv[sel, c].mean()),
        }
    out["per_class_window"] = per_class

    # Jumlah sampel efektif dihitung per KLIP, bukan per window. Window dari
    # klip yang sama saling tumpang tindih berat (stride << seq_len), jadi
    # 16 window dari 2 klip bukan 16 sampel independen — dan memakai angka
    # window akan membuat verdict "layak dilaporkan" untuk data yang jelas
    # tidak cukup.
    by_clip = out["by_clip"]
    ok = [v for v in by_clip.values() if v["y_true"] >= 0]
    clips_per_class: dict[int, int] = {}
    for v in ok:
        clips_per_class[v["y_true"]] = clips_per_class.get(v["y_true"], 0) + 1
    out["clips_per_class"] = {names[k]: c for k, c in sorted(clips_per_class.items())}
    if ok:
        out["acc_clip"] = float(np.mean([v["pred"] == v["y_true"] for v in ok]))
        out["mean_window_agreement"] = float(np.mean([v["window_agreement"] for v in ok]))
    else:
        out["acc_clip"] = None

    n_cls_present = len({int(v) for v in yv})
    eff = n_clips_per_class if n_clips_per_class is not None else int(
        min(clips_per_class.values()) if clips_per_class else 0
    )
    if n_cls_present < 2:
        out["verdict"] = "TIDAK BERMAKNA — hanya satu kelas ada di data evaluasi"
    elif eff < 2:
        out["verdict"] = (
            f"TIDAK BERMAKNA — kurang dari 2 KLIP per kelas ({eff}). Akurasi apa pun di "
            f"sini mengukur hafalan, bukan pengenalan gerakan."
        )
    elif eff < 5:
        out["verdict"] = (
            f"INDIKATIF SAJA — {eff} klip per kelas. Berguna untuk memastikan pipeline "
            "berjalan dan membandingkan mode secara kasar, bukan untuk klaim akurasi."
        )
    else:
        out["verdict"] = f"LAYAK DILAPORKAN dengan catatan — {eff} klip per kelas"
    return out


# --------------------------------------------------------------------------- #
# perbandingan tiga mode
# --------------------------------------------------------------------------- #

def compare_modes(
    feats: Sequence[Any],
    labels: dict[str, Any] | None = None,
    subjects: dict[str, str] | None = None,
    modes: Sequence[str] = ("body", "stick", "both"),
    n_classes: int | None = None,
    seq_cfg: SequenceConfig | None = None,
    train_cfg: TrainConfig | None = None,
    out_dir: str | None = None,
) -> dict[str, dict]:
    """Latih & evaluasi body / stick / both dengan protokol identik.

    Untuk tiap mode: split klip yang sama, seed yang sama, arsitektur yang sama.
    Hanya matriks fiturnya yang berbeda. Tanpa kontrol ini, perbandingan
    "body-only vs stick-only" tidak bisa disimpulkan karena perbedaan hasil
    bisa berasal dari inisialisasi bobot.

    `n_classes` diturunkan dari label kalau tidak diberikan. Kalau hanya ada
    satu kelas (kasus satu video / satu gerakan), training tetap dijalankan
    untuk membuktikan pipeline hidup, dan verdict-nya menyatakan bahwa
    akurasinya tidak bermakna.
    """
    seq_cfg = seq_cfg or SequenceConfig()
    train_cfg = train_cfg or TrainConfig()
    labels = labels or {}

    import mpstick.dataset as ds

    results: dict[str, dict] = {}
    for mode in modes:
        cfg_m = SequenceConfig(**{**asdict(seq_cfg), "mode": mode})
        entry: dict[str, Any] = {"mode": mode}
        try:
            samples = ds.samples_from_features(feats, mode=mode, labels=labels, subjects=subjects)
        except ValueError as exc:
            entry.update({"status": "GAGAL", "reason": str(exc)})
            results[mode] = entry
            continue
        if not samples:
            entry.update({"status": "GAGAL", "reason": "tidak ada sampel"})
            results[mode] = entry
            continue

        split = ds.split_clips(samples, cfg_m)
        rep = ds.split_report(split, cfg_m)
        entry["split"] = rep
        if not split["train"]:
            entry.update({"status": "GAGAL", "reason": "train kosong setelah split"})
            results[mode] = entry
            continue

        try:
            tr = ds.build_sequences(split["train"], cfg_m)
            va = ds.build_sequences(split["val"], cfg_m) if split["val"] else None
            te = ds.build_sequences(split["test"], cfg_m) if split["test"] else None
        except ValueError as exc:
            entry.update({"status": "GAGAL", "reason": str(exc)})
            results[mode] = entry
            continue

        if va is not None:
            assert_no_clip_leak(tr, va, "val")
        if te is not None:
            assert_no_clip_leak(tr, te, "test")

        entry["dim"] = tr.dim
        entry["n_train_windows"] = len(tr)
        entry["n_val_windows"] = len(va) if va else 0
        entry["n_test_windows"] = len(te) if te else 0
        entry["class_balance_train"] = ds.class_balance(tr.y, tr.label_names)

        nc = n_classes or max(1, len(tr.label_names) or (int(tr.y.max()) + 1 if len(tr) else 1))
        try:
            model, res = train_model(tr, va, nc, train_cfg)
        except ValueError as exc:
            entry.update({"status": "GAGAL", "reason": str(exc)})
            results[mode] = entry
            continue

        entry["status"] = "OK"
        entry["train"] = {"best_epoch": res.best_epoch, "best_score": res.best_score,
                          "stopped_early": res.stopped_early, "n_params": res.n_params,
                          "seconds": round(res.seconds, 2), "device": res.device,
                          "notes": res.notes}
        entry["history"] = res.history
        entry["eval_train"] = evaluate(model, tr, nc, tr.label_names, res.device)
        if va is not None:
            entry["eval_val"] = evaluate(model, va, nc, tr.label_names, res.device)
        if te is not None:
            entry["eval_test"] = evaluate(model, te, nc, tr.label_names, res.device)

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            import torch
            torch.save(model.state_dict(), os.path.join(out_dir, f"lstm_{mode}.pt"))
            with open(os.path.join(out_dir, f"lstm_{mode}.json"), "w", encoding="utf-8") as fh:
                json.dump(_jsonable(entry), fh, indent=2, ensure_ascii=False)
        results[mode] = entry

    return results


def _jsonable(obj: Any) -> Any:
    """Ubah numpy/torch scalar → tipe Python agar json.dump tidak gagal."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def comparison_table(results: dict[str, dict]) -> list[dict]:
    """Tabel ringkas untuk dicetak di notebook.

    `acc_test` bisa None (test kosong) dan itu ditampilkan apa adanya — kolom
    kosong lebih jujur daripada angka yang diambil dari split train.
    """
    rows = []
    for mode, r in results.items():
        row = {"mode": mode, "status": r.get("status"), "dim": r.get("dim"),
               "n_train": r.get("n_train_windows"), "n_val": r.get("n_val_windows"),
               "n_test": r.get("n_test_windows")}
        if r.get("status") != "OK":
            row["catatan"] = r.get("reason")
            rows.append(row)
            continue
        ev_t = r.get("eval_test") or {}
        ev_v = r.get("eval_val") or {}
        ev_r = r.get("eval_train") or {}
        row.update({
            "acc_train": ev_r.get("acc_window"),
            "acc_val": ev_v.get("acc_window"),
            "acc_test": ev_t.get("acc_window"),
            "acc_test_clip": ev_t.get("acc_clip"),
            "best_epoch": (r.get("train") or {}).get("best_epoch"),
            "n_params": (r.get("train") or {}).get("n_params"),
            "detik": (r.get("train") or {}).get("seconds"),
            "verdict": ev_t.get("verdict") or ev_v.get("verdict"),
        })
        rows.append(row)
    return rows
