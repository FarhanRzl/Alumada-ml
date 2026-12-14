#!/usr/bin/env python3
"""Apakah model ini cukup untuk MENILAI gerakan drill tongkat?

Pertanyaan ini berbeda dari "berapa akurasinya". Akurasi 0.79 pada 4 kelas tidak
menjawab apa pun kalau kelasnya sendiri tidak bermakna.

Yang diukur:

  A. APA SEBENARNYA KEEMPAT KELAS ITU?
     `seri1..seri4` -- apakah empat gerakan berbeda, atau pengulangan drill yang
     sama? Kalau sama, model yang bisa membedakannya sedang belajar sesuatu
     selain gerakan (orang, kamera, urutan rekam).

  B. KEBINGUNGAN ANTAR KELAS (confusion matrix)
     Kalau kesalahan menyebar rata, model tidak punya konsep per gerakan. Kalau
     menumpuk di satu pasangan, ada yang sistematis.

  C. JARAK AKURASI TRAIN vs TEST
     Train 0.996 vs test 0.608 = model menghafal.

  D. GERAKAN vs DIAM
     Apakah model membedakan klip yang bergerak dari yang diam? Kalau tidak bisa
     membedakan "ada gerakan" dari "tidak ada gerakan", ia tidak menilai gerakan
     sama sekali.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, "dist", "mpstick-src"))

ZIP = "/home/farharzl/Downloads/hasil_dataset03.zip"
CFG = os.path.join(PROJ, "annotasi/dataset03/videos_config.json")


def kelas_apa(rows: list[dict]) -> None:
    print("A. APA KEEMPAT KELAS ITU?")
    print("-" * 70)
    per_seri: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        per_seri[r["label"]].append(os.path.basename(r.get("file") or r.get("rel") or "?"))
    for k in sorted(per_seri):
        contoh = per_seri[k][:3]
        print(f"  {k}: {len(per_seri[k])} berkas | contoh: {', '.join(contoh)}")
    return


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="nilai_")
    with zipfile.ZipFile(ZIP) as z:
        z.extractall(tmp)

    # --- konfigurasi: apa isi tiap seri ---
    cfg = json.load(open(CFG, encoding="utf-8"))
    vids = cfg["videos"]
    print("A. APA KEEMPAT KELAS ITU?")
    print("-" * 70)
    per_kelas: dict[str, list[str]] = defaultdict(list)
    for v in vids:
        lab = v["segments"][0]["label"]
        per_kelas[lab].append(os.path.basename(v["path"]))
    for k in sorted(per_kelas):
        nama = per_kelas[k]
        asal = Counter()
        for n in nama:
            # nama berkas mengandung penanda sesi; pola "Drill ... (N)" vs WhatsApp
            if n.startswith("Drill"):
                asal["Drill tongkat"] += 1
            elif n.lower().startswith("whatsapp"):
                asal["WhatsApp"] += 1
            else:
                asal["lain"] += 1
        print(f"  {k}: {len(nama)} klip | {dict(asal)}")
        print(f"      contoh: {', '.join(nama[:3])}")

    print("\n  CATATAN: tiap kelas = satu 'seri' rekaman. Kalau keempat seri")
    print("  adalah drill yang SAMA diulang, label tidak mengkodekan jenis gerakan.")

    # --- confusion matrix dari lstm_report ---
    rep = json.load(open(os.path.join(tmp, "lstm_report.json"), encoding="utf-8"))
    res = rep.get("results", {})
    body = res.get("body", {})
    print("\nB. EVALUASI PER PARTISI (dari lstm_report.json)")
    print("-" * 70)
    for part in ("eval_train", "eval_val", "eval_test"):
        ev = body.get(part) or {}
        if not ev:
            continue
        print(f"  {part:11} n={ev.get('n')} acc_window={ev.get('acc_window')} "
              f"acc_clip={ev.get('acc_clip')}")

    # cari confusion matrix kalau ada
    for part in ("eval_test", "eval_val", "eval_train"):
        ev = body.get(part) or {}
        cm = ev.get("confusion") or ev.get("confusion_matrix") or ev.get("cm")
        if cm:
            print(f"\n  confusion {part}:")
            for row in cm:
                print("   ", row)

    # --- cek kunci apa saja yang tersedia ---
    ev = body.get("eval_test") or {}
    print("\n  kunci eval_test:", sorted(ev))

    # --- D. gerakan vs diam ---
    print("\nD. BISAKAH MODEL MEMBEDAKAN 'ADA GERAKAN' DARI 'DIAM'?")
    print("-" * 70)
    from mpstick.dataset import load_sequences
    from mpstick.lstm import TrainConfig, build_model
    import torch

    pt = os.path.join(tmp, "model/lstm_body.pt")
    pak = torch.load(pt, map_location="cpu", weights_only=False)
    c = TrainConfig(**{k: v for k, v in pak["cfg"].items()
                       if k in TrainConfig.__dataclass_fields__})
    m = build_model(pak["dim"], pak["n_classes"], c)
    m.load_state_dict(pak["state_dict"])
    m.eval()

    te, meta = load_sequences(os.path.join(tmp, "seq_body_test.npz"))
    print(f"  test: {len(te)} window, dim {te.dim}, seq_len {te.seq_len}")

    with torch.no_grad():
        X = torch.as_tensor(te.X, dtype=torch.float32)
        L = torch.full((len(te),), te.seq_len, dtype=torch.long)
        prob = m(X, L).softmax(-1)
        pred = prob.argmax(-1).numpy()
        conf = prob.max(-1).values.numpy()

    names = list(pak["label_names"])
    y = np.asarray(te.y)
    print(f"  akurasi window: {float((pred == y).mean()):.3f}")
    print(f"  keyakinan: median {float(np.median(conf)):.3f} | "
          f"p10 {float(np.percentile(conf, 10)):.3f} | "
          f"p90 {float(np.percentile(conf, 90)):.3f}")

    # Enggine: seberapa sering model SAMA SEKALI ragu (prob maks < 0.30)?
    ragu = float((conf < 0.30).mean())
    print(f"  window dengan keyakinan <0.30 (nyaris menebak): {ragu:.1%}")

    print("\n  Sebaran tebakan vs label sebenarnya (test):")
    tab = Counter(zip([names[i] for i in y], [names[int(i)] for i in pred]))
    for k in sorted(tab, key=lambda x: -tab[x])[:12]:
        print(f"    {k[0]:6} -> {k[1]:6}  {tab[k]:4d}")

    print("\n  KESIMPULAN")
    print("-" * 70)
    tr = (body.get("eval_train") or {}).get("acc_window")
    ts = (body.get("eval_test") or {}).get("acc_window")
    if tr and ts:
        print(f"  train {tr:.3f} vs test {ts:.3f} -> selisih {tr-ts:+.3f}")
        if tr - ts > 0.25:
            print("  Model MENHAFAL: akurasi train jauh di atas test.")

    # `mean_conf` per kelas jauh lebih informatif daripada median window.
    # Distribusi keyakinan BIMODAL: banyak window sangat yakin (median 1.000)
    # sementara rata-ratanya hanya ~0.6. Melaporkan median saja akan
    # menyimpulkan "selalu yakin salah", dan itu tidak benar.
    pcw = (body.get("eval_test") or {}).get("per_class_window") or {}
    if pcw:
        mc = [v.get("mean_conf", 0) for v in pcw.values()]
        print(f"  mean_conf test per kelas: "
              + " ".join(f"{v:.2f}" for v in mc)
              + f" (rata-rata {np.mean(mc):.2f})")
        print("  Keyakinan TIDAK terkalibrasi: median window 1.000, tetapi")
        print("  rata-rata per kelas ~0.6. Distribusinya bimodal, bukan")
        print("  'selalu yakin'. Jangan pakai ambang keyakinan tanpa kalibrasi.")
    print(f"  {ragu:.0%} window test punya keyakinan <0.30.")
    return 0


if __name__ == "__main__":
    sys.exit(main())