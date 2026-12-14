#!/usr/bin/env python3
"""Gabungkan konfigurasi video dari beberapa dataset jadi SATU daftar VIDEOS.

Kenapa perlu: 01b memotong klip dan menomori seri secara GLOBAL, sementara data
datang bertahap (dataset02 = 7 lokasi, dataset02b = 3 lokasi baru). Menyalin
blok VIDEOS_02 secara manual setiap kali data bertambah adalah cara paling mudah
membuat dua entri menunjuk berkas yang sama.

Skrip ini:
  1. membaca tiap videos_config.json yang diberikan,
  2. menolak kalau ada path yang sama muncul dua kali (kebocoran train/test),
  3. menolak kalau ada md5 yang sama muncul dua kali (rekaman sama, nama beda),
  4. membuang kelas yang jumlah klipnya di bawah ambang (dilaporkan, bukan
     didiamkan),
  5. menulis blok Python siap tempel + JSON ringkas.

Berkas yang md5-nya duplikat lintas dataset dibuang dari yang BELAKANGAN,
karena dataset yang lebih dulu sudah dilatih/dilaporkan di atasnya.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blok in iter(lambda: fh.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True,
                    help="videos_config.json, urut prioritas (dulu = menang)")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-py", default=None,
                    help="tulis blok VIDEOS siap tempel ke 01b")
    ap.add_argument("--min-clips", type=int, default=3,
                    help="kelas dengan klip < ini dibuang (default 3)")
    ap.add_argument("--prefix", default="sesi",
                    help="awalan nama entri")
    ap.add_argument("--allow-dup-md5", action="store_true",
                    help="JANGAN dipakai: meloloskan rekaman kembar = kebocoran")
    ap.add_argument("--path-glob", action="store_true",
                    help="tambahkan path_glob /kaggle/input/**/<folder>/<berkas> "
                         "supaya entri yang sama jalan di lokal (path literal) "
                         "DAN di Kaggle (glob), tanpa dua varian konfigurasi")
    args = ap.parse_args()

    entri, asal, dibuang = [], {}, []
    seen_path, seen_md5 = {}, {}

    for cfg_path in args.config:
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        for v in cfg["videos"]:
            p = v.get("path")
            if not p or not os.path.isfile(p):
                dibuang.append((v.get("name", "?"), f"berkas tidak ada: {p}"))
                continue
            real = os.path.realpath(p)
            if real in seen_path:
                dibuang.append((v.get("name", "?"),
                                f"PATH kembar dengan {seen_path[real]}"))
                continue
            m = md5(p)
            if m in seen_md5 and not args.allow_dup_md5:
                dibuang.append((v.get("name", "?"),
                                f"MD5 kembar dengan {seen_md5[m]} ({m[:8]})"))
                continue
            seen_path[real] = v.get("name", "?")
            seen_md5[m] = v.get("name", "?")
            entri.append({"cfg": cfg_path, "v": dict(v, path=real), "md5": m,
                          "lokasi": os.path.basename(os.path.dirname(real))})
    # --- buang kelas yang terlalu tipis -----------------------------------
    # Sebelum itu: jepit `end` ke durasi STREAM video. 01b menolak
    # `end > duration_video`, dan config lama diisi dari format.duration
    # (kontainer) sehingga bisa lebih besar 0.001-0.22s. Dijepit di sini supaya
    # satu sumber config bisa dipakai apa pun versi helper yang menghasilkannya.
    dijept = []
    for e in entri:
        p = e["v"]["path"]
        try:
            j = json.loads(subprocess.run(
                ["ffprobe", "-v", "error", "-print_format", "json",
                 "-show_streams", p], capture_output=True, text=True).stdout)
            vs = next(s for s in j["streams"] if s["codec_type"] == "video")
            dur = float(vs.get("duration") or j["format"].get("duration") or 0.0)
        except Exception:
            continue
        if dur <= 0:
            continue
        for s in e["v"].get("segments") or []:
            if float(s["end"]) > dur:
                dijept.append((e["v"].get("name", "?"),
                               round(float(s["end"]), 3), round(dur, 3)))
                s["end"] = dur
    if dijept:
        print(f"end dijepit ke durasi stream ({len(dijept)} segmen):")
        for n, lama, baru in dijept[:5]:
            print(f"  - {n}: {lama} -> {baru}")
        if len(dijept) > 5:
            print(f"  ... dan {len(dijept)-5} lainnya")

    per_kelas = defaultdict(list)
    for e in entri:
        for s in e["v"].get("segments") or []:
            per_kelas[s["label"]].append(e)

    tipis = {k: len(v) for k, v in per_kelas.items() if len(v) < args.min_clips}
    if tipis:
        print(f"kelas < {args.min_clips} klip -> DIBUANG: {tipis}")
        entri = [e for e in entri
                 if not any(s["label"] in tipis for s in e["v"].get("segments") or [])]
        per_kelas = defaultdict(list)
        for e in entri:
            for s in e["v"].get("segments") or []:
                per_kelas[s["label"]].append(e)

    if dibuang:
        print(f"\nberkas DIBUANG ({len(dibuang)}):")
        for n, alasan in dibuang:
            print(f"  - {n:44s} {alasan}")

    # --- nomor + nama final ------------------------------------------------
    def _lokasi_singkat(nama: str) -> str:
        """'Drill tongkat 3' -> 'lok3'. Nama entri dipakai di manifest & laporan,
        jadi harus pendek dan stabil, bukan nama folder lengkap."""
        angka = [t for t in nama.replace("_", " ").split() if t.isdigit()]
        if angka:
            return "lok" + angka[-1]
        return "".join(ch if ch.isalnum() else "_" for ch in nama).strip("_").lower()[:12]

    def _berkas_singkat(path: str, lokasi: str) -> str:
        """'Drill tongkat dataset/Drill tongkat 3/Drill tongkat seri 1.mp4'
        -> 'seri_1'. Lokasi sudah diwakili _lokasi_singkat, jadi jangan diulang."""
        dasar = os.path.splitext(os.path.basename(path))[0]
        for buang in (lokasi, "Drill tongkat", "WhatsApp Video", "sesi"):
            dasar = dasar.replace(buang, " ")
        token = "_".join(t for t in dasar.replace("__", " ").split() if t)
        return token.lower()[:24] or "klip"

    final = []
    for i, e in enumerate(entri, 1):
        v = dict(e["v"])
        # unik sejak karakter pertama: nomor global + lokasi + nama berkas
        v["name"] = (f"{args.prefix}_{i:02d}_"
                     f"{_lokasi_singkat(e['lokasi'])}_{_berkas_singkat(v['path'], e['lokasi'])}")
        if args.path_glob:
            # glob dicoba 01b HANYA kalau path literal tidak ada, jadi entri yang
            # sama bekerja lokal (literal) dan di Kaggle (glob). Folder induk ikut
            # masuk pola supaya dua "Drill tongkat seri 1.mp4" di lokasi berbeda
            # tidak saling tertukar -> itu gerbang anti-tertukar yang sesungguhnya.
            v["path_glob"] = (f"/kaggle/input/**/{e['lokasi']}/"
                              f"{os.path.basename(v['path'])}")
        final.append(v)

    kelas = sorted({s["label"] for v in final for s in v.get("segments") or []})
    n_seg = sum(len(v.get("segments") or []) for v in final)
    lokasi = sorted({e["lokasi"] for e in entri})

    print(f"\nberkas dipakai : {len(final)}")
    print(f"segmen/klip    : {n_seg} -> series_01..series_{n_seg:02d}")
    print(f"kelas          : {kelas}")
    print(f"lokasi         : {len(lokasi)} -> {lokasi}")
    print("\nklip per kelas:")
    for k in kelas:
        n = sum(1 for v in final for s in v.get("segments") or [] if s["label"] == k)
        lok = sorted({os.path.basename(os.path.dirname(v["path"])) for v in final
                      for s in v.get("segments") or [] if s["label"] == k})
        print(f"  {k:10s} {n:3d} klip di {len(lok)} lokasi: {lok}")
        if len(lok) == 1:
            print(f"      PERINGATAN: kelas '{k}' hanya di 1 lokasi -> "
                  f"generalisasi antar-ruangan tidak teruji untuk kelas ini")

    # --- tulis -------------------------------------------------------------
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump({"classes": kelas, "n_videos": len(final),
                   "n_clips": n_seg, "lokasi": lokasi,
                   "dibuang": dibuang, "videos": final}, fh, indent=1,
                  ensure_ascii=False)
    print(f"\nJSON -> {args.out_json}")

    if args.out_py:
        baris = ["# blok VIDEOS hasil scripts/gabung_config_video.py",
                 "# JANGAN disunting tangan: jalankan ulang skripnya kalau data bertambah.",
                 "VIDEOS_02B = ["]
        for v in final:
            baris.append("    {")
            baris.append(f'        "name": {v["name"]!r},')
            baris.append(f'        "path": {v["path"]!r},')
            baris.append(f'        "path_glob": {v.get("path_glob")!r},')
            baris.append(f'        "expect_seconds": {v["expect_seconds"]!r},')
            baris.append('        "segments": [')
            for s in v["segments"]:
                baris.append('            {"start": %r, "end": %r, "label": %r},'
                             % (s["start"], s["end"], s["label"]))
            baris.append("        ],")
            baris.append("    },")
        baris.append("]")
        baris.append(f"CLASSES_02B = {kelas!r}")
        with open(args.out_py, "w", encoding="utf-8") as fh:
            fh.write("\n".join(baris) + "\n")
        print(f"PY   -> {args.out_py}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
