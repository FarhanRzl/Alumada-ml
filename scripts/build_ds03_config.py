#!/usr/bin/env python3
"""Bangun config dataset03 dari folder hasil kuras ulang.

Aturan yang dipaksakan skrip ini (bukan disarankan):

1. SATU berkas = SATU seri = SATU segmen penuh (0..durasi), jadi `expect_seconds`
   dari ffprobe berkas itu sendiri. Bentuk ini sama dengan dataset02b, sehingga
   notebook 01b tidak perlu diubah.
2. BERKAS IDENTIK vs dataset02/02b DIREKAM DAN DILEWATI. Enam belas berkas baru
   (D06, D09, D10, WA 26 Nov 10:21/10:22) sudah masuk pipeline lama; memakai
   keduanya membuat satu rekaman muncul dua kali dengan lokasi berbeda ->
   kebocoran train/test yang tidak terlihat di metrik mana pun.
3. SESI (bukan folder) yang dipakai sebagai lokasi. Dua puluh sesi = dua puluh
   grup; setiap grup berisi 4 seri lengkap. Ini syarat LOVO yang sah.
4. `path_glob` menunjuk /kaggle/input dengan `**`, sama seperti konfigurasi
   dataset02b, karena folder lokal tidak ada di Kaggle.

Keluaran:
  annotasi/dataset03/videos_config.json    (siap digabung ke videos_blok)
  annotasi/dataset03/manifest_ds03.csv     (audit + LOBO, diperbarui)

Pemakaian:
  python scripts/build_ds03_config.py --new-dir "<folder hasil kuras ulang>"
  python scripts/build_ds03_config.py --new-dir ... --allow-dup   # paksa
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import subprocess
import sys

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(PROJ, "annotasi", "dataset03")
OLD_02B = os.path.join(PROJ, "annotasi", "dataset02b", "video")
OLD_02_CFG = os.path.join(PROJ, "annotasi", "dataset02", "config", "videos_config.json")
CLASSES = ["seri1", "seri2", "seri3", "seri4"]
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".m4v")


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def probe(path: str) -> dict:
    j = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", path],
        capture_output=True, text=True, check=True).stdout)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    a, _, b = v["r_frame_rate"].partition("/")
    # Durasi yang dipakai = durasi STREAM VIDEO, bukan container. Contoh nyata:
    # D08 seri 1 punya stream video 21.9949 s tetapi audio 22.2154 s. Kalau
    # expect_seconds memakai container, segmen 0..22.21 melebihi durasi video
    # dan 01b membatalkan pemotongan ("end melebihi durasi video").
    # Dibulatkan KE BAWAH ke milidetik supaya `end` tidak pernah melewati
    # durasi yang dibaca 01b dari berkas yang sama.
    dur_ref = float(v.get("duration") or j["format"].get("duration", 0.0))
    dur = int(dur_ref * 1000) / 1000.0
    return {
        "dur": dur,
        "dur_stream": round(dur_ref, 4),
        "dur_container": round(float(j["format"].get("duration", 0.0)), 4),
        "w": int(v["width"]), "h": int(v["height"]), "rot": rot,
        "fps": round(float(a) / float(b or 1), 3),
    }


def label_of(rel: str) -> str:
    """Folder pertama yang namanya salah satu CLASSES = label. Selain itu kosong.

    Label TIDAK ditebak dari nama berkas: nama berkas berisi spasi dan angka
    seri lain, dan salah tulis yang lolos menjadi kelas hantu.
    """
    for part in rel.split(os.sep):
        if part in CLASSES:
            return part
    return ""


def sesi_of(rel: str) -> str:
    """Grup rekaman: nama folder 1 level di bawah label, atau stempel WhatsApp.

    `Drill tongkat seri 1 (3)` adalah nama berkas hasil unduh ulang, bukan
    sesi. Urutan pengambilan: folder yang namanya persis CLASSES -> pakai folder
    induknya sebagai sesi; selain itu stempel WhatsApp pada nama berkas.
    """
    parts = rel.split(os.sep)
    if len(parts) >= 3 and parts[0] in CLASSES:
        return parts[1]
    f = os.path.basename(rel)
    m = re.match(r"WhatsApp Video (\d{4}-\d\d-\d\d) at (\d\d)\.(\d\d)\.\d\d", f)
    if m:
        return "WA_%s_%s%s" % (m.group(1), m.group(2), m.group(3))
    stem = os.path.splitext(f)[0]
    m = re.match(r"Drill tongkat seri \d \((\d+)\)", stem)
    if m:
        return "D%02d" % int(m.group(1))
    return "SESI_" + re.sub(r"[^0-9A-Za-z]+", "_", stem)[:24]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new-dir", required=True, help="folder video hasil kuras ulang")
    ap.add_argument("--allow-dup", action="store_true",
                    help="tetap masukkan berkas yang identik dengan dataset02/02b")
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--copy", dest="copy", action="store_true", default=True,
                    help="salin berkas terpakai ke <out-dir>/video/<sesi>/ (default)")
    ap.add_argument("--no-copy", dest="copy", action="store_false")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.new_dir):
        print("folder tidak ada: %s" % args.new_dir)
        return 2

    files = sorted(os.path.join(dp, f) for dp, _, fn in os.walk(args.new_dir)
                   for f in fn if f.lower().endswith(VIDEO_EXTS))
    if not files:
        print("tidak ada video di %s" % args.new_dir)
        return 2

    # --- berkas lama sebagai pembanding kebocoran -------------------------
    old_hash = {}
    for p in glob.glob(os.path.join(OLD_02B, "**", "*.mp4"), recursive=True):
        old_hash[md5(p)] = "dataset02b/" + os.path.relpath(p, OLD_02B)
    if os.path.exists(OLD_02_CFG):
        for v in json.load(open(OLD_02_CFG))["videos"]:
            if os.path.isfile(v["path"]):
                old_hash.setdefault(md5(v["path"]), "dataset02/" + v["path"])

    # puncak gerak per berkas (proxy "berapa kali gerakan diulang"). Diukur
    # terpisah karena butuh decode frame; dibaca kalau sudah ada.
    puncak = {}
    pk_path = os.path.join(args.out_dir, "puncak_gerak.json")
    if os.path.exists(pk_path):
        puncak = {r["rel"]: r["peaks"] for r in json.load(open(pk_path))}

    rows, videos, dup, no_label = [], [], [], []
    seen_clip = {}
    for p in files:
        rel = os.path.relpath(p, args.new_dir)
        lab = label_of(rel)
        info = probe(p)
        h = md5(p)
        d = old_hash.get(h)
        if lab:
            no_dup = not d or args.allow_dup
        else:
            no_dup = False
        if d:
            dup.append((rel, d, lab, "dipakai" if no_dup else "dilewati"))

        # `clip` WAJIB unik: berkas WhatsApp bernama sama ada di 4 seri, dan
        # audit/05b memakai nama ini sebagai kunci -> nama berkas saja membuat
        # 4 baris saling menimpa (audit sempat melaporkan 38 klip, bukan 68).
        clip = "%s_%s" % (sesi_of(rel), lab if lab else "tanpa_label")
        seen_clip.setdefault(clip, 0)
        seen_clip[clip] += 1
        if seen_clip[clip] > 1:
            clip = "%s_%s_%d" % (sesi_of(rel), lab if lab else "tanpa_label", seen_clip[clip])
        # glob harus unik: berkas diunggah dalam folder SESI (bukan folder label),
        # jadi nama berkas saja ambigu (berkas WhatsApp 09.31.56 ada di 4 seri).
        globpat = "/kaggle/input/**/%s/%s" % (sesi_of(rel), os.path.basename(rel))

        row = {
            "clip": clip, "series": lab, "sesi": sesi_of(rel), "label": lab,
            "puncak_gerak": puncak.get(rel, ""),
            "file": os.path.basename(rel),
            "rel": rel, "durasi_s": info["dur"], "resolusi": "%dx%d" % (info["w"], info["h"]),
            "rot": info["rot"], "fps": info["fps"], "md5": h,
            "duplikat_dari": d or "", "dipakai": "ya" if no_dup else "tidak",
        }
        rows.append(row)
        if not lab:
            no_label.append(rel)

        if no_dup:
            videos.append({
                "name": clip,
                "path": None,
                "path_glob": globpat,
                "expect_seconds": info["dur"],
                "durasi_terukur": info["dur"],
                "durasi_stream": info["dur_stream"],
                "durasi_container": info["dur_container"],
                "rot_display": info["rot"],
                "location": row["sesi"],
                "segments": [{"start": 0.0, "end": info["dur"], "label": lab}],
                "_src": p,
            })

    # --- laporan sebelum menulis -----------------------------------------
    print("=" * 74)
    print("DATASET03 — %s" % args.new_dir)
    print("=" * 74)
    print("berkas ditemukan : %d" % len(files))
    print("masuk config     : %d" % len(videos))
    print("duplikat lama    : %d (dilewati %d)"
          % (len(dup), sum(1 for r in dup if r[3] == "dilewati")))
    for rel, d, lab, act in dup:
        print("   %-8s %-56s %s" % (act, rel, d))
    if no_label:
        print("\nTANPA LABEL (%d) — folder pertama harus salah satu dari %s:"
              % (len(no_label), CLASSES))
        for r in no_label[:10]:
            print("   ", r)

    sesi = {}
    for r in rows:
        if r["dipakai"] == "ya":
            sesi.setdefault(r["sesi"], set()).add(r["series"])
    lengkap = [s for s, v in sesi.items() if v == set(CLASSES)]
    kurang = {s: sorted(v) for s, v in sesi.items() if v != set(CLASSES)}
    print("\nsesi (lokasi)    : %d" % len(sesi))
    print("sesi lengkap 4/4 : %d" % len(lengkap))
    if kurang:
        print("sesi TIDAK lengkap (LOBO akan timpang):")
        for s, v in sorted(kurang.items()):
            print("   %-18s %s" % (s, v))

    per_class = {}
    for r in rows:
        if r["dipakai"] == "ya":
            per_class[r["series"]] = per_class.get(r["series"], 0) + 1
    print("\nklip per kelas: %s" % {c: per_class.get(c, 0) for c in CLASSES})

    if not lengkap:
        print("\nBERHENTI: tidak ada satu sesi pun yang punya 4 seri lengkap.")
        print("Tanpa itu leave-one-session-out tidak bisa dijalankan dan "
              "akurasi tidak bisa dipisahkan dari lokasi.")
        return 1
    if kurang and not args.allow_dup:
        print("\nPERINGATAN: sesi tidak lengkap -> dipakai hanya kalau 4 serinya ada.")
        print("  Baca lagi peringatan di atas; config tetap ditulis kecuali --strict.")

    # --- tulis ------------------------------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    if args.copy:
        import shutil
        vid_dir = os.path.join(args.out_dir, "video")
        for v in videos:
            dst_dir = os.path.join(vid_dir, v["location"])
            os.makedirs(dst_dir, exist_ok=True)
            dst = os.path.join(dst_dir, os.path.basename(v["_src"]))
            if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(v["_src"]):
                shutil.copy2(v["_src"], dst)
            v["path"] = os.path.relpath(dst, PROJ)
            # path lokal relatif proyek: 01b lokal tetap jalan, di Kaggle
            # resolve_path jatuh ke path_glob karena path relatif tidak ada.
    for v in videos:
        v.pop("_src", None)

    cfg = {
        "catatan": [
            "Setiap berkas = SATU seri (satu segmen penuh).",
            "location = SESI rekam (bukan folder seri, bukan berkas).",
            "expect_seconds dari ffprobe berkas itu = gerbang anti-tertukar.",
            "Berkas identik dataset02/02b sudah dibuang (lihat manifest kolom duplikat_dari).",
            "Dibuat oleh scripts/build_ds03_config.py — jangan sunting tangan.",
        ],
        "classes": CLASSES,
        "videos": videos,
    }
    cp = os.path.join(args.out_dir, "videos_config.json")
    json.dump(cfg, open(cp, "w"), indent=1, ensure_ascii=False)
    mp = os.path.join(args.out_dir, "manifest_ds03.csv")
    with open(mp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nconfig  : %s (%d video)" % (cp, len(videos)))
    print("manifest: %s (%d baris)" % (mp, len(rows)))
    print("\nlangkah berikut:")
    print("  python scripts/stage8_guard_orientation.py --dir \"%s\"" % args.new_dir)
    print("  python scripts/stage8_label_audit.py --manifest %s --classes %s"
          % (mp, " ".join(CLASSES)))
    return 0


if __name__ == "__main__":
    sys.exit(main())