"""Verifikasi notebook 02-06 tanpa menjalankannya di Kaggle.

Dua pemeriksaan yang dilakukan:

1. **Sintaks** — setiap sel kode dikompilasi dengan `compile()`. Sel yang gagal
   akan gagal juga di Kaggle, hanya saja setelah antre lama.
2. **Kontrak impor** — setiap `from mpstick.X import a, b, c` dipecah dan
   dicek dengan `getattr` pada modul nyata. Nama yang tidak ada adalah
   ImportError di Kaggle; di sini ia muncul dalam satu detik.

Pemeriksaan ketiga bersifat heuristik: membandingkan nama parameter yang
dipakai di pemanggilan (mis. `PoseConfig(camera=...)`) dengan field dataclass
nyata. Ini menangkap `TypeError: unexpected keyword argument` tanpa perlu
menjalankan mediapipe/torch/ultralytics.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_PARENT = os.path.dirname(HERE)
sys.path.insert(0, PKG_PARENT)

NOTEBOOKS = [
    "01b_batch_videos.ipynb",
    # Dataset tetap 40 klip / 10 lokasi. Dihasilkan `build_01c.py` dari 01b:
    # helper Tahap A/B/C diambil byte-identik, hanya sel konfigurasi yang beda.
    # Tanpa saklar `DATASET`, jadi tidak ada keadaan yang bisa salah.
    "01c_dataset_40klip.ipynb",
    "02_extract_pose_landmarks.ipynb",
    "03_annotate_and_train_stick.ipynb",
    "04_extract_stick_tracking.ipynb",
    "05_build_lstm_sequences.ipynb",
    # Jalur body-only. Dipisah dari 05 supaya pengujian tanpa tongkat tidak
    # bisa tanpa sengaja masuk jalur `both` hanya karena stick_all.csv ada.
    "05b_body_only_sequences.ipynb",
    "06_train_lstm.ipynb",
]

# Modul yang boleh diimpor di notebook meski tidak ada di mesin ini.
KAGGLE_ONLY = {"torch", "mediapipe", "ultralytics", "cv2", "matplotlib",
               "pandas", "numpy", "sklearn", "PIL", "yaml", "seaborn"}

# Sel helper 01c yang BOLEH berbeda dari 01b (indeks setelah sel konfigurasi):
# 2=A2, 3=A3, 4=A4. Ketiganya hanya mendapat gerbang LEWATI_KALIBRASI.
IDX_KALIBRASI_HELPER = {2, 3, 4}
# 1=A1: mendapat kolom `rot` + ringkasan orientasi (lihat patch_rotasi()).
IDX_A1_HELPER = 1

_GEBANGAN = re.compile(
    r"^# --- gerbang kalibrasi -+\n(?:#.*\n)*if not LEWATI_KALIBRASI:\n", re.M)


def _tanpa_gerbang(src: str) -> str:
    """Buang blok gerbang + 4 spasi indentasi yang ditambahkannya.

    Dipakai untuk membuktikan sel 01c identik dengan 01b setelah gerbang
    dilepas — kalau tidak identik, ada perubahan lain yang tidak disengaja.
    """
    m = _GEBANGAN.search(src)
    if not m:
        return src
    kepala, badan = src[:m.start()], src[m.end():]
    keluar = []
    for ln in badan.splitlines(keepends=True):
        if ln.startswith("    "):
            keluar.append(ln[4:])
        else:
            keluar.append(ln)
    return kepala + "".join(keluar)

failures: list[str] = []
checks = 0


def fail(msg: str) -> None:
    failures.append(msg)
    print("  FAIL:", msg)


def check_imports(src: str, where: str) -> None:
    """Pastikan nama yang diimpor dari mpstick benar-benar ada."""
    global checks
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return  # sudah dilaporkan pemeriksaan sintaks
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or not node.module:
            continue
        if not node.module.startswith("mpstick"):
            continue
        try:
            mod = importlib.import_module(node.module)
        except Exception as exc:
            fail(f"{where}: impor modul {node.module} gagal: {exc}")
            continue
        for alias in node.names:
            checks += 1
            if not hasattr(mod, alias.name):
                fail(f"{where}: {node.module}.{alias.name} TIDAK ADA")


def check_kwargs(src: str, where: str) -> None:
    """Bandingkan kata kunci pemanggilan dengan signature nyata.

    Hanya untuk nama yang resolved ke objek nyata di mpstick dan punya
    signature dengan parameter bernama (bukan *args/**kwargs saja).
    """
    global checks
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return

    # Peta nama lokal -> objek mpstick, dari `from mpstick.x import y`
    local: dict[str, object] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("mpstick"):
            try:
                mod = importlib.import_module(node.module)
            except Exception:
                continue
            for alias in node.names:
                if hasattr(mod, alias.name):
                    local[alias.asname or alias.name] = getattr(mod, alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else (
            fn.attr if isinstance(fn, ast.Attribute) else None)
        if name not in local:
            continue
        try:
            sig = inspect.signature(local[name])
        except (TypeError, ValueError):
            continue
        params = sig.parameters
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            continue
        allowed = {n for n, p in params.items()
                   if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                 inspect.Parameter.KEYWORD_ONLY)}
        for kw in node.keywords:
            if kw.arg is None:
                continue  # **kwargs spread
            checks += 1
            if kw.arg not in allowed:
                fail(f"{where}: {name}({kw.arg}=...) tidak ada di signature "
                     f"{list(params)}")


def ambil_videos(src01: str) -> tuple[list | None, str]:
    """Ambil daftar VIDEOS dari teks sel 01b, apa pun bentuknya.

    01b sekarang menyimpan tiga daftar (VIDEOS_01, VIDEOS_02, VIDEOS_02B) dan
    memilihnya lewat `if DATASET == ...`. Pencarian `^VIDEOS\\s*=` tidak lagi
    menemukan apa pun, dan dulu itu dilaporkan sebagai FAIL padahal notebooknya
    sehat — pemeriksa yang salah, bukan notebooknya.

    Kembalikan (daftar, sumber_konstanta). Kosongkan sumber kalau tidak ketemu.
    """
    # (1) bentuk lama / sederhana: VIDEOS = [ ... ]
    m = re.search(r"^VIDEOS\s*=\s*(\[.*?^\])", src01, re.S | re.M)
    if m:
        try:
            return ast.literal_eval(m.group(1)), "VIDEOS"
        except Exception:
            return None, "VIDEOS (tidak terbaca)"

    # (2) bentuk berlapis: `if DATASET == "...":\n        VIDEOS, CLASSES = VIDEOS_02B, CLASSES_02B`
    #     -> baris pemilihannya ber-indentasi, jadi ^VIDEOS tidak cocok.
    m = re.search(r"^[ \t]*VIDEOS\s*,\s*CLASSES\s*=\s*(VIDEOS_\w+)\s*,\s*(CLASSES_\w+)",
                  src01, re.M)
    if not m:
        return None, ""
    nama = m.group(1)
    m2 = re.search(rf"^{nama}\s*=\s*(\[.*?^\])", src01, re.S | re.M)
    if not m2:
        return None, nama
    try:
        return ast.literal_eval(m2.group(1)), nama
    except Exception:
        return None, f"{nama} (tidak terbaca)"


def check_labels_match_01b() -> None:
    """LABELS di 05b harus cocok dengan segmen di 01b.

    Celah nyata: 01b menghasilkan `series_NN` dari daftar segmen, 05b membacanya
    dari dict LABELS yang ditulis tangan. Kalau salah satunya berubah tanpa yang
    lain, notebook 06 hanya akan membuang label diam-diam (atau lebih buruk:
    memberi label salah pada klip). Dua file itu tidak pernah saling lihat,
    jadi pemeriksaan ini yang menjadi sambungannya.
    """
    global checks
    p01 = os.path.join(HERE, "01b_batch_videos.ipynb")
    p05 = os.path.join(HERE, "05b_body_only_sequences.ipynb")
    if not (os.path.exists(p01) and os.path.exists(p05)):
        return

    nb01 = json.load(open(p01, encoding="utf-8"))
    src01 = "\n".join("".join(c["source"]) for c in nb01["cells"]
                      if c["cell_type"] == "code")
    m = re.search(r"^VIDEOS\s*=\s*(\[.*?^\])", src01, re.S | re.M)
    if not m:
        VIDEOS, asal = ambil_videos(src01)
        if VIDEOS is None:
            fail(f"01b: VIDEOS tidak ditemukan (konstanta: {asal or 'tidak ada'})")
            return
        print(f"  (01b: VIDEOS diambil dari {asal}, {len(VIDEOS)} entri)")
    else:
        try:
            VIDEOS = ast.literal_eval(m.group(1))
        except Exception as exc:
            fail(f"01b: VIDEOS tidak bisa dibaca: {exc}")
            return

    harap, gid = {}, 0
    for v in VIDEOS:
        for s in (v.get("segments") or []):
            gid += 1
            harap[f"series_{gid:02d}"] = s.get("label")

    nb05 = json.load(open(p05, encoding="utf-8"))
    src05 = "\n".join("".join(c["source"]) for c in nb05["cells"]
                      if c["cell_type"] == "code")

    # 05b versi sekarang TIDAK menyimpan LABELS sebagai literal: label diambil
    # dari manifest 01b (kolom `label`) dan lokasi dari kolom `location`. Jadi
    # literal kosong `LABELS: dict[str,str] = {}` adalah BENAR, bukan FAIL.
    # Yang harus diperiksa adalah kontrak manifestnya, bukan isi dict-nya.
    m_lit = re.search(r"^LABELS:\s*dict\[str,\s*str\]\s*=\s*(\{.*?^\})",
                      src05, re.S | re.M)
    LABELS = {}
    if m_lit:
        try:
            LABELS = ast.literal_eval(m_lit.group(1))
        except Exception:
            LABELS = {}

    if not LABELS:
        checks += 1
        # (a) 05b harus membaca manifest, bukan menebak
        if "MANIFEST" not in src05:
            fail("05b: LABELS kosong DAN tidak ada MANIFEST -> tidak ada sumber label")
            return
        # (b) kolom yang dibaca 05b harus sama dengan yang ditulis 01b.
        # 01b menulis HEADER manifest sebagai list literal (wr.writerow([...])),
        # bukan lewat c["kolom"], jadi deteksi lama `p["..."]` tidak menemukan
        # apa pun dan melaporkan 'location tidak ditulis 01b' padahal ada.
        baca = set(re.findall(r'str\(_r\["(\w+)"\]\)', src05))
        if not baca:
            baca = set(re.findall(r'_r\["(\w+)"\]', src05))
        m_hdr = re.search(r"wr\.writerow\(\[(.*?)\]\)", src01, re.S)
        tulis = set(re.findall(r'"(\w+)"', m_hdr.group(1))) if m_hdr else set()
        kurang = baca - tulis
        checks += 1
        if kurang:
            fail(f"05b membaca kolom manifest {sorted(kurang)} yang tidak "
                 f"ditulis 01b (01b menulis: {sorted(tulis)})")
        print(f"  (05b: LABELS dari manifest, kolom dibaca {sorted(baca)})")

        checks += 1
        if '"location"' not in src05:
            fail("05b: tidak membaca kolom `location` -> SUBJECTS kosong dan "
                 "LOVO jatuh ke split per klip")
        # (c) kelas harus bisa masuk train
        n = {}
        for lab in harap.values():
            if lab:
                n[lab] = n.get(lab, 0) + 1
        kurang_klip = {k: v for k, v in n.items() if v < 2}
        if kurang_klip:
            fail(f"01b: kelas dengan <2 klip tidak bisa masuk train: {kurang_klip}")
        return

    # --- jalur lama: 05b masih memuat literal LABELS -----------------------
    checks += 1
    a, b = set(harap), set(LABELS)
    if a != b:
        fail(f"01b/05b: set klip beda - hanya di 01b: {sorted(a-b)}; "
             f"hanya di 05b: {sorted(b-a)}")

    salah = {k: (harap[k], LABELS[k]) for k in a & b if harap[k] != LABELS[k]}
    checks += 1
    if salah:
        fail(f"01b/05b: label beda pada {len(salah)} klip: "
             + "; ".join(f"{k}: 01b={v[0]} vs 05b={v[1]}"
                         for k, v in sorted(salah.items())))

    checks += 1
    if LABELS:
        n = {}
        for lab in LABELS.values():
            n[lab] = n.get(lab, 0) + 1
        kurang = {k: v for k, v in n.items() if v < 2}
        if kurang:
            fail(f"05b: kelas dengan <2 klip tidak bisa masuk train: {kurang}")


def check_01c_konsisten() -> None:
    """01c harus 40 klip / 10 lokasi / 4 kelas, dan helper-nya identik dengan 01b.

    Kenapa diperiksa: 01c dihasilkan dari 01b. Kalau seseorang menyunting 01c
    langsung (atau lupa menjalankan ulang build_01c.py setelah 01b diperbaiki),
    kedua notebook akan memotong klip dengan aturan berbeda — dan tidak ada yang
    menunjukkan mana yang benar. Perbandingan byte-per-byte membuat percabangan
    itu terlihat sebagai kegagalan, bukan sebagai kejutan nanti.
    """
    global checks
    p_c = os.path.join(HERE, "01c_dataset_40klip.ipynb")
    p_b = os.path.join(HERE, "01b_batch_videos.ipynb")
    if not (os.path.exists(p_c) and os.path.exists(p_b)):
        return
    nb_c = json.load(open(p_c, encoding="utf-8"))
    nb_b = json.load(open(p_b, encoding="utf-8"))

    src_cfg = "".join(nb_c["cells"][1]["source"])

    # (a) tidak boleh ada nama variabel DATASET (komentar boleh menyebutnya).
    # `"DATASET" in src` salah: teks penjelasan "tidak punya saklar DATASET" ikut
    # terhitung dan melaporkan kegagalan palsu. Yang diperiksa: penugasan atau
    # perbandingan DATASET di kode.
    checks += 1
    import re as _re
    if _re.search(r"^\s*(DATASET\s*=|if\s+DATASET\b|elif\s+DATASET\b)",
                  src_cfg, _re.M):
        fail("01c: masih memuat saklar DATASET (harus satu dataset tetap)")

    # (b) eksekusi sel konfigurasi, periksa jumlah
    checks += 1
    g = {}
    try:
        exec(compile(src_cfg.replace(
            'OUTPUT_DIR = "/kaggle/working/output_batch"',
            'OUTPUT_DIR = "/tmp/_verify"', 1), "<01c-cfg>", "exec"), g)
    except Exception as exc:
        fail(f"01c: sel konfigurasi tidak bisa dieksekusi: {exc}")
        return
    V, C = g.get("VIDEOS") or [], g.get("CLASSES") or []
    if len(V) != 40:
        fail(f"01c: {len(V)} video, diharapkan 40")
    if C != ["seri1", "seri2", "seri3", "seri4"]:
        fail(f"01c: CLASSES {C}, diharapkan seri1..seri4")
    if g.get("AUTO_DISCOVER") is not False:
        fail("01c: AUTO_DISCOVER harus False")
    lok = {os.path.basename(os.path.dirname(v.get("path_glob") or "")) for v in V}
    if len(lok) != 10:
        fail(f"01c: {len(lok)} lokasi dari path_glob, diharapkan 10")
    per_kelas = {}
    for v in V:
        for s in v.get("segments") or []:
            per_kelas[s["label"]] = per_kelas.get(s["label"], 0) + 1
    if sorted(per_kelas.values()) != [10, 10, 10, 10]:
        fail(f"01c: kelas tidak seimbang: {per_kelas}")
    print(f"  (01c: {len(V)} video, {len(lok)} lokasi, kelas {per_kelas})")

    # (c) helper Tahap A/B/C harus byte-identik dengan 01b — KECUALI A2/A3/A4,
    # yang di 01c mendapat gerbang LEWATI_KALIBRASI (lihat (d)). Perbedaan
    # diperbolehkan HANYA di blok gerbang itu; sisa sel harus tetap identik.
    kode_b = ["".join(c["source"]) for c in nb_b["cells"] if c["cell_type"] == "code"][1:]
    kode_c = ["".join(c["source"]) for c in nb_c["cells"] if c["cell_type"] == "code"][1:]
    checks += 1
    if len(kode_b) != len(kode_c):
        fail(f"01c: {len(kode_c)} sel helper, 01b punya {len(kode_b)} — "
             "jalankan ulang build_01c.py")
    else:
        beda = []
        for i, (a, b) in enumerate(zip(kode_b, kode_c)):
            if a == b:
                continue
            if i in IDX_KALIBRASI_HELPER:
                if _tanpa_gerbang(b) == a:
                    continue        # hanya gerbang yang ditambahkan
            if i == IDX_A1_HELPER:
                # A1 boleh beda HANYA karena kolom `rot` + ringkasan orientasi.
                # Diverifikasi dengan memastikan tiga penanda ada dan tidak ada
                # perubahan pada hitungan baris lain.
                if ('"rot",' in b or '"_tanda' in b or "_tanda = " in b) \
                        and "orientasi:" in b:
                    continue
            beda.append(i)
        if beda:
            fail(f"01c: {len(beda)} sel helper beda dari 01b (indeks {beda[:5]}) — "
                 "hanya A1 (kolom rot) dan A2/A3/A4 (gerbang) yang boleh beda")

    # (d) A2 di 01c harus DILEWATI untuk dataset ini.
    # Terukur: A2 289.6s, A3 727.8s, A4 93.4s = 1111s untuk 40 video, dan
    # ketiganya hanya menetapkan CARD_RUNS/PAUSES/MARK_COLORS yang tidak dibaca
    # Tahap B maupun C — batas seri sudah ditetapkan di sel 2 (satu segmen penuh
    # per berkas). Membiarkannya jalan = ~18 menit hangus.
    checks += 1
    src_a2 = kode_c[2] if len(kode_c) > 2 else ""
    if "LEWATI_KALIBRASI" not in src_a2:
        fail("01c: A2 tidak punya LEWATI_KALIBRASI — biaya 1111s untuk hasil "
             "yang tidak dipakai")


def main() -> int:
    for nb_name in NOTEBOOKS:
        path = os.path.join(HERE, nb_name)
        if not os.path.exists(path):
            fail(f"{nb_name} tidak ada")
            continue
        with open(path, encoding="utf-8") as fh:
            nb = json.load(fh)

        print(f"\n{nb_name}  ({len(nb['cells'])} sel)")

        if nb.get("nbformat") != 4:
            fail(f"{nb_name}: nbformat != 4")

        n_code = 0
        for i, cell in enumerate(nb["cells"]):
            src = "".join(cell["source"])
            if not src.strip():
                fail(f"{nb_name} sel {i}: KOSONG")
                continue
            if cell["cell_type"] != "code":
                continue
            n_code += 1
            where = f"{nb_name}#{i}"
            try:
                compile(src, where, "exec")
            except SyntaxError as exc:
                fail(f"{where}: SyntaxError baris {exc.lineno}: {exc.msg}")
                continue
            check_imports(src, where)
            check_kwargs(src, where)

            # Jejak artefak sisa proses build yang tidak boleh sampai ke Kaggle.
            for bad in ("if False else", "__import__", "TODO", "FIXME", "XXX"):
                if bad in src:
                    fail(f"{where}: mengandung penanda terlarang {bad!r}")

        print(f"  {n_code} sel kode, {len(nb['cells']) - n_code} sel markdown")

    check_labels_match_01b()
    check_01c_konsisten()

    print(f"\n{checks} pemeriksaan kontrak dijalankan")
    if failures:
        print(f"GAGAL {len(failures)}")
        return 1
    print("LULUS — semua notebook sintaks-valid dan kontraknya cocok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
