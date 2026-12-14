#!/usr/bin/env python3
"""E4 — turunkan enam kondisi uji dari CSV per frame, lalu tuliskannya.

Kenapa tahap ini terpisah dari pengambilan frame:

1. **Ambang kondisi harus dari sebaran data, bukan tebakan.** Percobaan pertama
   memakai ambang mutlak (kontras < 12, blur < 60). Hasilnya: kondisi
   "kontras_rendah" berisi 0 frame, karena kontras lokal terendah di seluruh
   dataset adalah 17.5 — ambangnya tidak pernah tercapai, dan kondisi wajib
   dilaporkan kosong tanpa alasan yang benar. Di sini ambang diambil dari
   KUNTIL data (desil/kuartil) dan dicetak, sehingga setiap kondisi pasti
   berisi frame nyata dan pembaca bisa melihat batasnya.

2. **Menandai kondisi tidak butuh decode video ulang.** Memisahkan tahap ini
   membuat mengubah ambang murah (detik) dan hasilnya tetap bisa ditelusuri:
   dari CSV yang sama, dengan ambang yang tercatat di JSON.

3. **Satu frame boleh masuk beberapa kondisi.** Kejadian nyata bertumpuk
   (gerak cepat + dekat batas frame). Memaksa satu label per frame akan
   menyembunyikan tumpang tindih dan membuat recall per kondisi terlihat lebih
   baik daripada kenyataannya.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
HASIL = os.path.join(HERE, "hasil")

KONDISI_WAJIB = ["kontras_rendah", "oklusi_tangan", "motion_blur",
                 "dekat_batas_frame", "dua_orang", "latar_bertekstur"]

# Kondisi yang ambangnya dari kuantil data (desil 10 / kuartil 75), plus dua yang
# ambangnya sudah bermakna secara fisik dan tidak perlu diquantilkan.
KUANTIL = {
    "kontras_rendah": ("kontras_lokal", 0.10, "bawah"),
    "motion_blur": ("blur_lap", 0.10, "bawah"),
    "latar_bertekstur": ("n_kandidat_hough", 0.75, "atas"),
}
BSEPATU = {
    "dekat_batas_frame": ("jarak_tepi_rel", 0.12, "bawah"),
    "oklusi_tangan": ("panjang_rasio", 0.55, "bawah"),
}

KETERBATASAN = {
    "kontras_rendah": (
        "Hough bergantung pada gradien Canny. Pada desil kontras terendah, "
        "gradien tongkat dan gradien latar berukuran sama, sehingga segmen "
        "terpanjang menang tanpa alasan yang berkaitan dengan tongkat. "
        "Dark-stick lebih tahan karena memakai intensitas mutlak, tetapi ambang "
        "70 itu tetap konstanta: klip yang lebih terang dari kalibrasi akan "
        "gagal total, bukan gagal sebagian."),
    "oklusi_tangan": (
        "Kedua metode memotong tongkat di titik pergelangan karena ROI berpusat "
        "di sana; bagian batang di sisi lain tangan tidak berada dalam ROI pada "
        "radius 130 px. Akibatnya panjang terbaca lebih pendek secara sistematis "
        "dan ujung B bergeser sepanjang oklusi, sedangkan sudut bisa tetap benar "
        "kalau sisa batang yang terlihat cukup panjang untuk menetapkan arah. "
        "Detektor tidak bisa membedakan 'tongkat pendek' dari 'tongkat terpotong'."),
    "motion_blur": (
        "Pada gerak cepat, Canny menghasilkan tepi yang memanjang ke arah gerak. "
        "Hough memilih garis itu dan melaporkan sudut searah gerak — sudutnya "
        "masih terlihat wajar sehingga galat ini tidak terdeteksi tanpa anotasi. "
        "Dark-stick menggabungkan jejak blur ke dalam satu komponen, elongasi "
        "turun di bawah 2.0, dan deteksi ditolak: recall jatuh, tetapi yang "
        "tersisa lebih sedikit yang salah. Dua mode kegagalan yang berbeda arah."),
    "dekat_batas_frame": (
        "ROI terpotong tepi citra membuat perpanjangan segmen berhenti di tepi "
        "frame, bukan di ujung tongkat. Panjang sistematis terlalu pendek; sudut "
        "masih bisa benar selama sebagian besar batang terlihat. Detektor tidak "
        "punya cara melaporkan 'terpotong', jadi baris ini tetap dihitung sebagai "
        "deteksi berhasil meski panjangnya tidak sah."),
    "dua_orang": (
        "ROI hanya diambil dari orang pertama yang dikembalikan MediaPipe "
        "(indeks 0). Bila dua praktisi berdekatan, tangan orang kedua bisa masuk "
        "ROI dan komponen gelapnya menyatu dengan tongkat orang pertama. Tidak "
        "ada penugasan identitas: sistem tidak tahu tongkat mana milik siapa, dan "
        "tidak ada penanda bahwa hal itu terjadi."),
    "latar_bertekstur": (
        "Ini mode kegagalan utama Hough: nat keramik, garis lantai, dan tiang "
        "menghasilkan kandidat yang lebih panjang dan lebih lurus daripada "
        "tongkat. Hukuman tepi-ROI hanya menekan garis yang memotong seluruh "
        "crop; nat yang berhenti di tengah tidak tertekan sama sekali. Dark-stick "
        "tidak terpengaruh tekstur terang, tetapi gagal bila nat-nya sendiri "
        "gelap — dan itu yang terjadi di lantai gelap."),
}


def muat(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    for r in rows:
        # jarak_tepi_rel bisa negatif karena MediaPipe mengembalikan koordinat
        # ternormalisasi sedikit di luar [0,1]; nilai terukur -0.11. Tanpa clip,
        # frame itu masuk "dekat batas" dengan alasan yang salah.
        if r.get("jarak_tepi_rel") not in ("", None):
            r["jarak_tepi_rel"] = max(0.0, float(r["jarak_tepi_rel"]))
        for k in ("kontras_lokal", "blur_lap", "n_kandidat_hough",
                  "dark_len", "hough_len", "wrist_vis",
                  "hough_angle", "dark_angle"):
            v = r.get(k, "")
            r[k] = float(v) if v not in ("", None) else None
        # CSV hasil tulis-ulang menyimpan bool sebagai "True"/"False", bukan "1"/"0".
        # Tanpa menerima keduanya, menjalankan ulang skrip ini pada CSV-nya sendiri
        # membuat seluruh baris terbaca "tanpa pose" (terukur: berpose 0 dari 15219).
        def _bool(v):
            return str(v).strip().lower() in ("1", "true", "yes")

        r["ada_pose"] = _bool(r.get("ada_pose"))
        r["n_pose"] = int(float(r.get("n_pose") or 0))
        for m in ("hough", "dark"):
            r[f"{m}_ok"] = _bool(r.get(f"{m}_ok"))
    return rows


def hitung_ambang(rows):
    """Ambang dari sebaran data, dicetak supaya bisa diperiksa."""
    berpose = [r for r in rows if r["ada_pose"]]
    amb = {}
    for nama, (kol, q, arah) in KUANTIL.items():
        v = np.array([r[kol] for r in berpose if r[kol] is not None], float)
        if v.size == 0:
            amb[nama] = None; continue
        amb[nama] = {"kolom": kol, "kuantil": q, "arah": arah,
                     "nilai": round(float(np.quantile(v, q)), 4)}
    for nama, (kol, val, arah) in BSEPATU.items():
        amb[nama] = {"kolom": kol, "kuantil": None, "arah": arah, "nilai": val}
    return amb


def tandai(rows, amb):
    # rasio panjang terhadap median klip, untuk oklusi
    per_klip = {}
    for r in rows:
        if r.get("dark_len") is not None:
            per_klip.setdefault(r["klip"], []).append(r["dark_len"])
    med = {k: float(np.median(v)) for k, v in per_klip.items() if v}
    for r in rows:
        m = med.get(r["klip"])
        r["panjang_rasio"] = (r["dark_len"] / m) if (m and r.get("dark_len") is not None) else None

    for r in rows:
        k = []
        if not r["ada_pose"]:
            k.append("tanpa_pose")
        else:
            for nama, a in amb.items():
                if a is None:
                    continue
                v = r.get(a["kolom"])
                if v is None:
                    continue
                cocok = v <= a["nilai"] if a["arah"] == "bawah" else v >= a["nilai"]
                if cocok:
                    k.append(nama)
            if r["n_pose"] >= 2:
                k.append("dua_orang")
        r["kondisi"] = k
    return rows


def ringkas(rows, nama, amb):
    sub = [r for r in rows if nama in r["kondisi"]]
    berpose = [r for r in sub if r["ada_pose"]]
    d = {
        "kondisi": nama,
        "ambang": amb.get(nama),
        "n_frame": len(sub),
        "n_frame_dengan_pose": len(berpose),
        "n_klip": len({r["klip"] for r in sub}),
        "lokasi": sorted({r["lokasi"] for r in sub}),
        "metode": {},
        "keterbatasan": KETERBATASAN[nama],
    }
    for m in ("hough", "dark"):
        ok = [r for r in berpose if r[f"{m}_ok"]]
        ang = [r[f"{m}_angle"] for r in ok if r.get(f"{m}_angle") not in (None, "")]
        ln = [r[f"{m}_len"] for r in ok if r.get(f"{m}_len") not in (None, "")]
        d["metode"][m] = {
            # NAMANYA BUKAN recall. Recall = terdeteksi / yang benar-benar ada,
            # dan "yang benar-benar ada" belum pernah dianotasi di dataset ini.
            # Yang terukur di sini adalah laju deteksi: berapa persen frame
            # berpose yang menghasilkan segmen/komponen. Angka ini bisa 1.00
            # sambil seluruhnya salah, seperti terbukti di uji sintetis (Hough
            # MAE 28 derajat pada latar aspal walau deteksinya 100%).
            "fraksi_frame_terdeteksi": round(len(ok) / max(len(berpose), 1), 4),
            "fraksi_frame_hilang": round(1 - len(ok) / max(len(berpose), 1), 4),
            "recall_ada_tongkat": None,
            "catatan_recall": "butuh anotasi keberadaan tongkat per frame",
            "n_deteksi": len(ok),
            "sudut_median_deg": round(float(np.median(ang)), 2) if ang else None,
            "sudut_iqr_deg": [round(float(np.percentile(ang, 25)), 2),
                              round(float(np.percentile(ang, 75)), 2)] if ang else None,
            "panjang_median_px": round(float(np.median(ln)), 1) if ln else None,
            "orientation_MAE_deg": None,
            "catatan_MAE": "butuh anotasi sudut manual; lihat E4_orientation_mae.json",
        }
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(HASIL, "E4_per_frame.csv"))
    ap.add_argument("--out", default=HASIL)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows = muat(a.csv)
    amb = hitung_ambang(rows)
    rows = tandai(rows, amb)

    # TIDAK menulis ulang a.csv. Berkas itu kontrak keluaran harness dan harus
    # tetap persis seperti yang diproduksi pengukuran; menimpanya membuat
    # menjalankan skrip ini dua kali mengubah inputnya sendiri (pernah terjadi:
    # seluruh 15219 baris menjadi "tanpa pose"). Kondisi ditulis ke berkas
    # terpisah yang bisa di-join lewat (klip, frame).
    kolom = list(rows[0].keys())
    f_kond = os.path.join(a.out, "E4_kondisi_per_frame.csv")
    with open(f_kond, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=kolom, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r = dict(r)
            r["kondisi"] = "|".join(r["kondisi"])
            w.writerow(r)
    # `tandai` sudah meninggalkan kondisi sebagai list di memori; yang digabung
    # hanya salinan yang ditulis ke CSV di atas. Mengubah `rows` di sini akan
    # memecah ringkas() yang mengharapkan list.

    hasil = {}
    for k in KONDISI_WAJIB:
        d = ringkas(rows, k, amb)
        hasil[k] = d
        with open(os.path.join(a.out, f"E4_{k}.json"), "w", encoding="utf-8") as f:
            json.dump(d, f, indent=1, ensure_ascii=False)

    berpose = sum(1 for r in rows if r["ada_pose"])
    gab = {
        "n_frame_tersampel": len(rows),
        "n_frame_berpose": berpose,
        "n_klip": len({r["klip"] for r in rows}),
        "ambang_kondisi": amb,
        "kondisi": {k: {"n_frame": v["n_frame"], "n_klip": v["n_klip"],
                        "hough_terdeteksi": v["metode"]["hough"]["fraksi_frame_terdeteksi"],
                        "dark_terdeteksi": v["metode"]["dark"]["fraksi_frame_terdeteksi"]}
                    for k, v in hasil.items()},
        "catatan_ambang": "kuantil dihitung dari frame berpose pada CSV ini; "
                          "mengubah sampel mengubah ambang, jadi CSV dan JSON "
                          "harus selalu dipakai berpasangan.",
    }
    with open(os.path.join(a.out, "E4_ringkasan.json"), "w", encoding="utf-8") as f:
        json.dump(gab, f, indent=1, ensure_ascii=False)

    print(f"frame {len(rows)}  berpose {berpose}  klip {gab['n_klip']}")
    print("\nambang dari data:")
    for k, v in amb.items():
        print(f"  {k:20s} {v['kolom']:18s} {v['arah']:6s} {v['nilai']}")
    print(f"\n{'kondisi':22s}{'frame':>7s}{'klip':>6s}{'H.terdet':>10s}{'D.terdet':>10s}")
    for k, v in hasil.items():
        print(f"{k:22s}{v['n_frame']:>7d}{v['n_klip']:>6d}"
              f"{v['metode']['hough']['fraksi_frame_terdeteksi']:>10.3f}"
              f"{v['metode']['dark']['fraksi_frame_terdeteksi']:>10.3f}")


if __name__ == "__main__":
    main()
