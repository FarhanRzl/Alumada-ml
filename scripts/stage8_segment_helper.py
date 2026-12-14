#!/usr/bin/env python3
"""Bantu menentukan batas segmen + label untuk video baru.

Keluaran:
  1. contact sheet bertimestamp per berkas  -> untuk ANDA lihat dan tandai
  2. segments_skeleton.json                 -> kerangka konfigurasi VIDEOS 01b,
                                               siap diisi label
  3. --validate                             -> memeriksa konfigurasi terisi
                                               SEBELUM dijalankan di 01b

Catatan penting: pemisahan gerakan terjadi di tingkat SEGMEN, bukan berkas.
Satu berkas boleh menghasilkan beberapa segmen dengan label berbeda — itu
memang yang diharapkan untuk rekaman yang berisi lebih dari satu gerakan.
Jadi berkas TIDAK perlu dipotong manual lebih dulu.

Contoh:
  # 1. buat contact sheet + kerangka
  python stage8_segment_helper.py --dir ~/video_baru --out sheet_out

  # 2. isi label di segments_skeleton.json, lalu validasi
  python stage8_segment_helper.py --validate sheet_out/segments_skeleton.json \
      --classes penangkis pemukul borgol lalulintas
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys

EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".ts", ".mts", ".3gp")
LABEL_TODO = "ISI_LABEL_INI"
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def probe(path):
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError("ffprobe tidak ada")
    p = subprocess.run([exe, "-v", "error", "-print_format", "json",
                        "-show_format", "-show_streams", path],
                       capture_output=True, text=True, timeout=180)
    if p.returncode != 0:
        return None
    j = json.loads(p.stdout)
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), None)
    if v is None:
        return None
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            try:
                rot = int(float(sd["rotation"]))
            except Exception:
                pass
    try:
        dur_fmt = float(j["format"].get("duration") or 0.0)
    except Exception:
        dur_fmt = 0.0
    # Durasi STREAM video, bukan kontainer. Ini yang divalidasi notebook 01b
    # (`if b > info.duration`, dengan info.duration = duration_video). Kalau
    # segmen penuh diisi dari format.duration, berkas yang track audionya lebih
    # panjang sedikit ditolak 01b dengan "end melebihi durasi video" — terukur
    # di Drill tongkat 8: format 22.215s vs stream 21.995s (selisih 0.220s).
    try:
        dur_vid = float(v.get("duration") or 0.0)
    except Exception:
        dur_vid = 0.0
    if dur_vid <= 0:
        dur_vid = dur_fmt          # sebagian kontainer tidak menulis duration stream
    # FLOOR, bukan round: segmen penuh memakai nilai ini sebagai `end`, dan 01b
    # menolak `end > duration_video`. round() bisa membulatkan KE ATAS
    # (59.5613 -> 59.561 aman, tapi 59.5606 -> 59.561 = melebihi). Floor tidak
    # pernah melebihi; selisih maksimum 0.001s tidak berarti apa-apa.
    def _floor3(x: float) -> float:
        return math.floor(x * 1000.0) / 1000.0

    return {"dur": _floor3(dur_fmt), "dur_video": _floor3(dur_vid),
            "w": int(v.get("width") or 0),
            "h": int(v.get("height") or 0), "rot": rot}


def slug(name):
    """Nama pendek aman untuk kunci konfigurasi."""
    s = os.path.splitext(os.path.basename(name))[0]
    s = re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_")
    return s[:40] or "video"


def contact_sheet(path, dst, n=16, cols=4, scale=300):
    """Sheet n frame bertimestamp -> agar batas segmen bisa ditandai mata."""
    exe = shutil.which("ffmpeg")
    info = probe(path)
    if not info or info["dur"] <= 0:
        return None
    ts = [info["dur"] * i / max(n - 1, 1) for i in range(n)]
    tiles = []
    for t in ts:
        raw = subprocess.run(
            [exe, "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
             "-vf", f"scale={scale}:-2", "-f", "image2pipe", "-vcodec", "png", "-"],
            capture_output=True).stdout
        if raw:
            tiles.append((raw, t))
    if not tiles:
        return None
    try:
        from PIL import Image, ImageDraw
        import io as _io
    except ImportError:
        # tanpa PIL: tulis frame mentah sebagai PNG terpisah
        d = dst + ".frames"
        os.makedirs(d, exist_ok=True)
        for i, (raw, t) in enumerate(tiles):
            with open(os.path.join(d, f"f{i:02d}_{t:07.2f}s.png"), "wb") as f:
                f.write(raw)
        return d
    ims = [(Image.open(_io.BytesIO(raw)).convert("RGB"), t) for raw, t in tiles]
    w = max(i.width for i, _ in ims)
    h = max(i.height for i, _ in ims)
    rows = (len(ims) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * (h + 20)), (12, 12, 14))
    dr = ImageDraw.Draw(sheet)
    for i, (im, t) in enumerate(ims):
        x, y = (i % cols) * w, (i // cols) * (h + 20)
        sheet.paste(im, (x, y))
        dr.rectangle([x, y, x + 92, y + 16], fill=(0, 0, 0))
        dr.text((x + 4, y + 3), f"{t:7.2f}s", fill=(255, 255, 255))
    sheet.save(dst, quality=88)
    return dst


def cmd_build(args):
    files = sorted(p for p in glob.glob(os.path.join(args.dir, "**", "*"),
                                        recursive=True)
                   if os.path.isfile(p) and p.lower().endswith(EXTS))
    if not files:
        print("tidak ada video di %s" % args.dir)
        return 1
    os.makedirs(args.out, exist_ok=True)

    entries, ringkas = [], []
    print("%-46s %8s %11s %6s  %s" % ("file", "durasi", "ukuran", "rot", "sheet"))
    print("-" * 96)
    for i, p in enumerate(files, 1):
        info = probe(p)
        if not info:
            print("%-46s  TIDAK TERBACA" % os.path.basename(p)[:46])
            continue
        name = "sesi_%02d_%s" % (i, slug(p))
        sheet = contact_sheet(p, os.path.join(args.out, f"{name}.jpg"))
        print("%-46s %8.2f %11s %6d  %s"
              % (os.path.basename(p)[:46], info["dur"],
                 f"{info['w']}x{info['h']}", info["rot"],
                 os.path.basename(sheet) if sheet else "-"))
        entries.append({
            "name": name,
            "path": p,
            "path_glob": None,
            "expect_seconds": info["dur"],
            "durasi_terukur": info["dur"],
            "durasi_stream": info["dur_video"],
            "rot_display": info["rot"],
            "sheet": sheet,
            # end = durasi STREAM, bukan kontainer: 01b menolak `end` yang
            # melebihi duration_video. Lihat catatan di probe().
            "segments": [
                {"start": 0.0, "end": info["dur_video"], "label": LABEL_TODO},
            ],
        })
        ringkas.append({"name": name, "file": os.path.basename(p),
                        "dur": info["dur"], "rot": info["rot"]})

    skel = {"catatan": [
        "Isi 'label' pada tiap segmen. Pecah tiap entry menjadi beberapa segmen "
        "kalau satu berkas berisi beberapa gerakan.",
        "start/end dalam DETIK dari awal berkas itu. Urutan segmen = urutan "
        "nomor seri global.",
        "label harus dari CLASSES; label lain ditolak 01b.",
        "expect_seconds adalah gerbang anti-tertukar — jangan diubah.",
    ], "classes_placeholder": ["penangkis", "pemukul"],
        "videos": entries}

    sp = os.path.join(args.out, "segments_skeleton.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(skel, f, indent=2, ensure_ascii=False)

    tot = sum(r["dur"] for r in ringkas)
    print("\n%d berkas, total %.1fs (%.2f menit)" % (len(ringkas), tot, tot / 60))
    nrot = sum(1 for r in ringkas if r["rot"] != 0)
    if nrot:
        print("display-matrix terdeteksi di %d berkas -> aman SETELAH lewat 01b,"
              " BERBAHAYA bila diekstraksi langsung" % nrot)
    print("\nkerangka: %s" % sp)
    print("LANGKAH: buka contact sheet di %s, tandai batas tiap gerakan," % args.out)
    print("        isi label, lalu --validate.")
    return 0


def cmd_apply(args):
    """Terapkan PETA label per berkas -> konfigurasi siap tempel ke 01b.

    Dipakai kalau setiap berkas sudah berisi TEPAT SATU seri (satu gerakan),
    sehingga tidak ada batas di dalam berkas yang perlu ditandai. Yang perlu
    diketahui hanya label tiap berkas.
    """
    # peta: {nama_berkas atau kunci: label}
    peta = {}
    if args.map.endswith(".json"):
        peta = {str(k): str(v) for k, v in
                json.load(open(args.map, encoding="utf-8")).items()}
    else:
        with open(args.map, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = r.get("file") or r.get("berkas") or r.get("name")
                lab = r.get("label") or r.get("kelas")
                if k:
                    peta[os.path.basename(k.strip())] = (lab or "").strip()

    files = sorted(p for p in glob.glob(os.path.join(args.dir, "**", "*"),
                                        recursive=True)
                   if os.path.isfile(p) and p.lower().endswith(EXTS))
    if not files:
        print("tidak ada video di %s" % args.dir)
        return 1

    entries, kosong, tak_petakan = [], [], []
    print("%-46s %8s %6s  %s" % ("berkas", "durasi", "rot", "label"))
    print("-" * 76)
    for i, p in enumerate(files, 1):
        base = os.path.basename(p)
        info = probe(p)
        if not info:
            print("%-46s  TIDAK TERBACA" % base[:46])
            continue
        lab = peta.get(base, "")
        if not lab:
            # coba cocokkan tanpa ekstensi / tanpa spasi
            stem = os.path.splitext(base)[0]
            for k, v in peta.items():
                if os.path.splitext(k)[0] == stem:
                    lab = v
                    break
        if not lab:
            kosong.append(base)
            lab = LABEL_TODO
        if lab != LABEL_TODO and args.classes and lab not in set(args.classes):
            tak_petakan.append((base, lab))
        print("%-46s %8.2f %6d  %s" % (base[:46], info["dur"], info["rot"], lab))
        entries.append({
            "name": "sesi_%02d_%s" % (i, slug(p)),
            "path": p,
            "path_glob": None,
            "expect_seconds": info["dur"],
            "durasi_terukur": info["dur"],
            "durasi_stream": info["dur_video"],
            "rot_display": info["rot"],
            # end = durasi STREAM (yang divalidasi 01b), bukan kontainer
            "segments": [{"start": 0.0, "end": info["dur_video"], "label": lab}],
        })

    os.makedirs(args.out, exist_ok=True)
    cfg = {
        "catatan": [
            "Setiap berkas = SATU seri (satu gerakan) -> satu segmen penuh.",
            "expect_seconds dari ffprobe berkas itu = gerbang anti-tertukar.",
            "Urutan entri = urutan nomor seri global yang dibuat 01b.",
            "path/url Kaggle perlu disesuaikan setelah diunggah.",
        ],
        "classes": args.classes or [],
        "videos": entries,
    }
    cp = os.path.join(args.out, "videos_config.json")
    with open(cp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print("\nkonfigurasi: %s" % cp)

    if kosong:
        print("\n%d berkas BELUM punya label:" % len(kosong))
        for b in kosong:
            print("  - " + b)
        print("Isi di peta label, lalu jalankan ulang (peta CSV hanya perlu kolom"
              " 'file' dan 'label').")
    if tak_petakan:
        print("\nlabel di luar daftar kelas:")
        for b, l in tak_petakan:
            print(f"  - {b}: {l!r}")

    # validasi memakai mesin yang sama dengan --validate
    print()
    args_validate = argparse.Namespace(validate=cp, classes=args.classes or [],
                                       min_seconds=args.min_seconds,
                                       min_coverage=args.min_coverage)
    rc = cmd_validate(args_validate)
    return rc


def cmd_from_batas(args):
    """Bangun videos_config.json dari batas gerakan manual (segment_out/batas.csv).

    Satu berkas video -> BANYAK segmen, satu per gerakan. Ini jalur F2 di
    `docs/KEBUTUHAN-SEGMENTASI-PER-GERAKAN.md`: 01b sudah menerima `segments[]`
    lebih dari satu per berkas, jadi tidak ada perubahan di 01b/02.

    Pemetaan `series_NN` global -> (sesi, gerakan ke-berapa) DITULIS ke
    `peta_series.csv`; tanpa itu satu segmen tidak bisa dilacak balik ke video
    asal saat audit.
    """
    import collections

    man_path = os.path.join(PROJ, "annotasi", "dataset03", "manifest_ds03.csv")
    if not os.path.isfile(man_path):
        print("manifest tidak ada: %s" % man_path)
        return 2
    man = {}
    for r in csv.DictReader(open(man_path, newline="", encoding="utf-8")):
        if str(r.get("dipakai", "")).strip() == "ya":
            man[r["clip"]] = r

    by = collections.OrderedDict()
    for r in csv.DictReader(open(args.from_batas, newline="", encoding="utf-8")):
        by.setdefault(r["clip"], []).append(r)

    # Kelas: hanya label yang benar-benar dipakai, urut sesuai kemunculan.
    semua_label = []
    for rs in by.values():
        for r in rs:
            if r["label"] not in semua_label:
                semua_label.append(r["label"])
    if args.classes:
        kelas = list(args.classes)
    else:
        kelas = [l for l in semua_label if l in ("persiapan", "transisi", "penutupan")] + \
                [l for l in semua_label if l not in ("persiapan", "transisi", "penutupan")]

    entries, peta, asing, error = [], [], [], []
    gid = 0
    for clip, rs in by.items():
        if clip not in man:
            error.append("%s: tidak ada di manifest" % clip)
            continue
        rs = sorted(rs, key=lambda r: int(r["index"]))
        vid = os.path.join(PROJ, "annotasi", "dataset03", "video",
                           man[clip]["sesi"], man[clip]["file"])
        info = probe(vid) if os.path.isfile(vid) else None
        if info is None:
            error.append("%s: video tidak terbaca/tiada: %s" % (clip, vid))
        dur_man = float(man[clip]["durasi_s"])
        dur_end = float(rs[-1]["selesai_s"])
        if abs(dur_end - dur_man) > 1e-6:
            error.append("%s: ujung %.3f != durasi manifest %.3f"
                         % (clip, dur_end, dur_man))
        segs = []
        for r in rs:
            lab = r["label"]
            if lab not in kelas:
                asing.append((clip, lab))
                continue
            gid += 1
            series = "series_%02d" % gid
            a, b = float(r["mulai_s"]), float(r["selesai_s"])
            segs.append({"start": round(a, 3), "end": round(b, 3), "label": lab,
                         "series": series})
            peta.append({"series": series, "sesi": man[clip]["sesi"],
                         "clip": clip, "index": r["index"], "label": lab,
                         "start": a, "end": b,
                         "gerakan_ke": sum(1 for x in rs[:int(r["index"])]
                                           if x["label"].split("_")[0].startswith("s")
                                           and "_g" in x["label"])})
        if not segs:
            continue
        entries.append({
            "name": clip, "path": vid, "path_glob": None,
            "expect_seconds": dur_man,
            "durasi_terukur": info["dur"] if info else dur_man,
            "durasi_stream": info["dur_video"] if info else dur_man,
            "rot_display": info["rot"] if info else int(man[clip].get("rot") or 0),
            "location": man[clip]["sesi"],
            "segments": segs,
        })

    os.makedirs(args.out, exist_ok=True)
    cfg = {
        "catatan": [
            "Satu berkas = SATU seri rekaman; BANYAK segmen = banyak gerakan.",
            "Batas berasal dari anotasi manual %s (grid 0,1 s)." % os.path.basename(args.from_batas),
            "expect_seconds = durasi manifest = gerbang anti-tertukar.",
            "peta_series.csv memetakan series_NN global -> (sesi, gerakan ke-berapa).",
        ],
        "classes": kelas,
        "videos": entries,
    }
    cp = os.path.join(args.out, "videos_config.json")
    with open(cp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    pp = os.path.join(args.out, "peta_series.csv")
    with open(pp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["series", "sesi", "clip", "index", "label",
                                          "start", "end", "gerakan_ke"])
        w.writeheader()
        w.writerows(peta)

    print("berkas %d | segmen %d -> series_01..series_%02d" % (len(entries), gid, gid))
    print("konfigurasi: %s" % cp)
    print("peta: %s" % pp)
    per = collections.Counter(s["label"] for v in entries for s in v["segments"])
    print("\nsegmen per kelas:")
    for c in kelas:
        print("  %-12s %3d%s" % (c, per.get(c, 0),
                                 "  <-- KOSONG" if per.get(c, 0) == 0 else ""))
    if asing:
        print("\n%s label tidak dipakai (di luar --classes):" % len(asing))
        for c, l in asing[:5]:
            print("  - %s: %s" % (c, l))
    if error:
        print("\n%d MASALAH, konfigurasi JANGAN dipakai 01b:" % len(error))
        for e in error[:10]:
            print("  - " + e)
        return 1
    return 0


def cmd_validate(args):
    d = json.load(open(args.validate, encoding="utf-8"))
    vids = d.get("videos") or []
    classes = set(args.classes)

    print("=" * 76)
    print("VALIDASI KONFIGURASI SEGMEN")
    print("=" * 76)
    print(f"berkas: {len(vids)} | kelas dimaksud: {sorted(classes)}")

    errors, warns = [], []
    gid = 0
    seen_names, per_kelas, per_file_kelas = set(), {}, {}
    for v in vids:
        name = v.get("name") or "?"
        if name in seen_names:
            errors.append(f"{name}: nama duplikat")
        seen_names.add(name)
        if v.get("path_glob") is None and not v.get("path"):
            errors.append(f"{name}: path dan path_glob dua-duanya kosong")
        exp = v.get("expect_seconds")
        if not isinstance(exp, (int, float)) or exp <= 0:
            errors.append(f"{name}: expect_seconds tidak diisi (gerbang anti-tertukar)")
        segs = v.get("segments") or []
        if not segs:
            errors.append(f"{name}: segments kosong")
            continue
        prev_end = -1.0
        covered = 0.0
        for j, s in enumerate(segs, 1):
            lab = s.get("label")
            try:
                a, b = float(s["start"]), float(s["end"])
            except Exception:
                errors.append(f"{name} seg {j}: start/end tidak terbaca")
                continue
            if lab == LABEL_TODO:
                errors.append(f"{name} seg {j}: label belum diisi ({LABEL_TODO})")
            elif lab not in classes:
                errors.append(f"{name} seg {j}: label {lab!r} tidak ada di kelas")
            if a >= b:
                errors.append(f"{name} seg {j}: start {a} >= end {b}")
                continue
            if isinstance(exp, (int, float)) and b > exp + 1e-6:
                errors.append(f"{name} seg {j}: end {b} > expect_seconds {exp}")
            if a < prev_end - 1e-6:
                errors.append(f"{name} seg {j}: mulai {a} < akhir seg sebelumnya "
                              f"{prev_end}")
            if b - a < args.min_seconds:
                warns.append(f"{name} seg {j}: hanya {b-a:.2f}s "
                             f"(< {args.min_seconds}s, akan ditolak 01b)")
            prev_end = max(prev_end, b)
            covered += max(b - a, 0)
            gid += 1
            per_kelas[lab] = per_kelas.get(lab, 0) + 1
            per_file_kelas.setdefault(name, set()).add(lab)
        if isinstance(exp, (int, float)) and exp > 0:
            r = covered / exp
            if r < args.min_coverage:
                warns.append(f"{name}: cakupan {r*100:.1f}% < "
                             f"{args.min_coverage*100:.0f}%")

    print(f"\nsegmen total: {gid} -> series_01..series_{gid:02d}.mp4")
    print("\nsegmen per kelas:")
    for c in sorted(classes):
        n = per_kelas.get(c, 0)
        mark = "  <-- KOSONG" if n == 0 else \
               ("  <-- di bawah 3, tidak bisa dinilai" if n < 3 else "")
        print(f"  {c:16s} {n:3d}{mark}")
    asing = sorted(set(per_kelas) - classes)
    for c in asing:
        print(f"  {c:16s} {per_kelas[c]:3d}  (tidak ada di daftar kelas)")

    n_multi = sum(1 for s in per_file_kelas.values() if len(s) > 1)
    if n_multi:
        print(f"\n{n_multi} berkas berisi lebih dari satu kelas (diharapkan)")
    n_tautan = sum(1 for n, s in per_file_kelas.items() if len(s) == 1)
    if gid >= 3 and n_tautan and not n_multi:
        warns.append("setiap berkas hanya satu kelas — kalau tiap kelas dari "
                     "lokasi berbeda, model bisa belajar latar bukan gerakan")

    print("\n-- kekuatan bukti yang bisa diharapkan " + "-" * 34)
    n_kelas = len(classes)
    chance = 1.0 / max(n_kelas, 1)
    print(f"  peluang tebak (1/{n_kelas}) : {chance:.3f}")
    print(f"  harus jelas di atas        : {1.5*chance:.3f}")
    if gid >= 1:
        vals = [per_kelas.get(c, 0) for c in classes if per_kelas.get(c, 0) > 0]
        if vals:
            maj = max(vals) / sum(vals)
            print(f"  selalu tebak terbanyak     : {maj:.3f}")
    print(f"  fold LOOCV tersedia        : {gid}"
          + ("  (INDIKATIF SAJA, butuh >=5)" if gid < 5 else ""))

    if warns:
        print("\n" + "-" * 76)
        for w in warns:
            print("  PERINGATAN: " + w)
    print("\n" + "=" * 76)
    if errors:
        print(f"VERDICT: {len(errors)} KESALAHAN — perbaiki sebelum 01b")
        for e in errors:
            print("  - " + e)
        return 1
    print("VERDICT: konfigurasi sah" +
          (f" ({len(warns)} peringatan)" if warns else ""))
    print("=" * 76)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Helper batas segmen + label")
    ap.add_argument("--dir", help="folder berisi video mentah")
    ap.add_argument("--out", default="segment_out", help="folder keluaran")
    ap.add_argument("--validate", help="validasi segments_skeleton.json terisi")
    ap.add_argument("--apply", metavar="DIR",
                    help="terapkan peta label per berkas (satu seri per berkas)")
    ap.add_argument("--from-batas", metavar="CSV",
                    help="bangun videos_config.json dari batas gerakan manual "
                         "(satu berkas = banyak segmen)")
    ap.add_argument("--map", help="peta label: CSV kolom file,label atau JSON")
    ap.add_argument("--classes", nargs="+", default=[],
                    help="daftar kelas yang sah (default: semua label di batas.csv)")
    ap.add_argument("--min-seconds", type=float, default=1.0)
    ap.add_argument("--min-coverage", type=float, default=0.50)
    args = ap.parse_args(argv)

    if args.validate:
        return cmd_validate(args)
    if args.from_batas:
        return cmd_from_batas(args)
    if args.apply:
        if not args.map:
            ap.error("--apply butuh --map")
        args.dir = args.apply
        return cmd_apply(args)
    if not args.dir:
        ap.error("perlu --dir, --validate, atau --apply")
    return cmd_build(args)


if __name__ == "__main__":
    sys.exit(main())
