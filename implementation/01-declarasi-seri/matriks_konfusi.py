"""Matriks konfusi per seri pada split uji tersimpan.

Menggantikan `acc_clip` 4 kelas sebagai metrik utama. Alasannya: `acc_clip`
merata-ratakan empat seri, sehingga satu seri yang selalu salah bisa tersembunyi
di angka 0.500. Matriks konfusi menunjukkan recall per seri dan ke mana klip yang
salah pergi.

SEMANTIK BARIS/KOLOM (penting):
  baris = label BENAR (dari data)
  kolom = prediksi model
  Inilah bentuk yang dipakai menghitung recall per seri. Di produk, pengguna
  MENDEKLARASIKAN seri, jadi baris == sumbu deklarasi. Keduanya sepakat:
  baris = "apa yang seharusnya", kolom = "apa yang dikatakan sistem".

Pemakaian:
    python implementation/01-declarasi-seri/matriks_konfusi.py
    python implementation/01-deklarasi-seri/matriks_konfusi.py --split val
    python implementation/01-deklarasi-seri/matriks_konfusi.py --json hasil.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

SEQ_DIR = "/home/farharzl/kaggle-upload/5-seq/seqdir"
PT = ("/home/farharzl/Alumada/Machine Learning Project/web/sidecar/model/lstm_body.pt")
AR = "/home/farharzl/Alumada/Machine Learning Project/action-recognition"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-dir", default=SEQ_DIR)
    ap.add_argument("--model", default=PT)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"],
                    help="partisi mana yang dievaluasi (default test: jangan pilih train "
                         "untuk klaim apa pun, itu in-sample)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)

    import numpy as np
    import torch

    seq = os.path.join(a.seq_dir, f"seq_body_{a.split}.npz")
    if not os.path.isfile(seq):
        print("berkas split tidak ada:", seq)
        return 2
    if not os.path.isfile(a.model):
        print("artefak model tidak ada:", a.model)
        return 2
    if AR not in sys.path:
        sys.path.insert(0, AR)
    from mpstick.lstm import TrainConfig, build_model  # noqa: E402

    d = np.load(seq, allow_pickle=True)
    X, y, clip_id = d["X"], d["y"], d["clip_id"]
    length = (d["length"] if "length" in d
              else np.full(len(X), X.shape[1], "int32"))

    pak = torch.load(a.model, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**{k: v for k, v in pak["cfg"].items()
                         if k in TrainConfig.__dataclass_fields__})
    cfg.device = "cpu"
    labels = list(pak["label_names"])
    model = build_model(int(pak["dim"]), int(pak["n_classes"]), cfg)
    model.load_state_dict(pak["state_dict"])
    model.eval()

    with torch.no_grad():
        probs = torch.softmax(
            model(torch.as_tensor(X), torch.as_tensor(length)), 1).numpy()

    # satu prediksi per klip: rata-rata probabilitas seluruh window klip itu
    per_clip = {}
    for i, cid in enumerate(clip_id):
        per_clip.setdefault(str(cid), []).append(probs[i])

    n_kelas = len(labels)
    M = np.zeros((n_kelas, n_kelas), dtype=int)
    detail = []
    for cid, ps in sorted(per_clip.items()):
        m = np.mean(ps, axis=0)
        idxs = [j for j, c in enumerate(clip_id) if str(c) == cid]
        benar = int(y[idxs[0]])
        pred = int(m.argmax())
        M[benar, pred] += 1
        detail.append({
            "clip": cid,
            "benar": labels[benar],
            "prediksi": labels[pred],
            "share_prediksi": round(float(m[pred]), 4),
            "share_benar": round(float(m[benar]), 4),
            "probabilities": {labels[k]: round(float(v), 4)
                              for k, v in enumerate(m)},
            "n_window": len(ps),
        })

    # --- laporan -------------------------------------------------------- #
    print("=" * 78)
    print(f"MATRIKS KONFUSI — split '{a.split}'")
    print("=" * 78)
    print(f"model  : {os.path.basename(a.model)} ({n_kelas} kelas, dim {pak['dim']})")
    print(f"split  : {seq}")
    print(f"klip   : {len(per_clip)}   window: {len(X)}")
    print()

    w = max(len(l) for l in labels) + 2
    print("baris = BENAR (deklarasi), kolom = PREDIKSI")
    print(" " * (w + 6) + "".join(f"{l:>{w}}" for l in labels) + f"{'total':>{w}}")
    for i, l in enumerate(labels):
        tot = int(M[i].sum())
        print(f"  {l:<{w - 2}}  " + "".join(f"{int(v):>{w}}" for v in M[i]) +
              f"{tot:>{w}}")

    print()
    print("recall per seri (diagonal / baris):")
    rec = []
    for i, l in enumerate(labels):
        tot = int(M[i].sum())
        r = (M[i, i] / tot) if tot else float("nan")
        rec.append(r if tot else None)
        salah_ke = {labels[j]: int(M[i, j]) for j in range(n_kelas)
                    if j != i and M[i, j] > 0}
        print(f"  {l:<10} {M[i, i]}/{tot} = {r:.3f}" if tot
              else f"  {l:<10} 0/0 = TIDAK ADA DATA")
        if salah_ke:
            print(f"             salah diprediksi sebagai: {salah_ke}")

    peluang = 1.0 / max(n_kelas, 1)
    terbanyak = int(M.sum(axis=1).max()) / max(int(M.sum()), 1)
    pakai = [r for r in rec if r is not None]
    mean_rec = sum(pakai) / len(pakai) if pakai else float("nan")
    print()
    print(f"recall rata-rata        : {mean_rec:.3f}")
    print(f"peluang tebak           : 1/{n_kelas} = {peluang:.3f}")
    print(f"lift vs peluang         : {mean_rec / peluang:.2f}x")
    print(f"akurasi selalu-tebak-terbanyak: {terbanyak:.3f}")
    print(f"  -> model harus JELAS di atas {terbanyak:.3f}, bukan hanya di atas {peluang:.3f}")
    n_klip = int(M.sum())
    if n_klip < 30:
        print(f"\n  CATATAN: n = {n_klip} klip. Satu klip beda menggeser recall "
              f"sebesar {1.0 / max(n_klip / n_kelas, 1):.3f}.")
        print("  Jangan kutip angka ini sebagai kemampuan model; kutip sebagai "
              "pengukuran pada n kecil.")

    # uji bahwa matriks bisa menunjukkan kegagalan total
    print()
    print("uji baca matriks (sanity):")
    print("  diagonal 0 pada satu baris = seri itu TIDAK PERNAH dikenali.")
    print("  Bila semua klip satu seri jatuh ke satu kolom, model memakai jalan")
    print("  pintas (latar/urutan), bukan gerakan. Lihat")
    print("  docs/HASIL-UJI-KEBOCORAN-LATAR.md.")

    hasil = {
        "split": a.split,
        "model": a.model,
        "seq": seq,
        "n_kelas": n_kelas,
        "labels": labels,
        "matriks": M.tolist(),
        "recall_per_seri": {labels[i]: rec[i] for i in range(n_kelas)},
        "recall_rata_rata": round(float(mean_rec), 4),
        "peluang_tebak": round(peluang, 4),
        "lift_vs_peluang": round(float(mean_rec / peluang), 3),
        "akurasi_selalu_tebak_terbanyak": round(float(terbanyak), 4),
        "n_klip": n_klip,
        "detail": detail,
    }
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(hasil, f, indent=2, ensure_ascii=False)
        print(f"\nJSON: {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())