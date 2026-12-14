"""Apakah fitur `body` memuat jejak ruangan, dan apakah kelas masih terbaca
kalau jejak itu dibuang?

KENAPA INI PENTING
  LOVO (leave-one-location-out) hanya sah kalau ruangan baru benar-benar
  "baru". Kalau fitur memuat sesuatu yang menandai ruangan — komposisi
  kamera, tinggi badan relatif terhadap frame, kebiasaan posisi di lantai —
  maka model bisa memisahkan kelas lewat latar, bukan gerakan, dan LOVO
  tidak menangkapnya karena setiap ruangan punya latar yang konsisten
  sepanjang 4 klipnya.

  `docs/SKEMA-LABEL.md` §"Perangkap utama: kelas bercampur lokasi" sudah
  menyebut uji ini ("latar di-blur atau di-crop ketat ke tubuh ... belum
  dijalankan"). Skrip ini menjalankannya pada koordinat yang sudah ada, tanpa
  perlu menyentuh video.

TIGA UJI, SEMUA DARI pose_all.csv + manifest (tidak ada video yang dibaca)
  A. UJI KEBOCORAN. Bisakah LOKASI ditebak dari fitur yang sama? Kalau ya
     (jauh di atas 0.10 untuk 10 lokasi), fitur memuat jejak ruangan.
  B. UJI PEMBANDING. Akurasi KELAS sebelum vs sesudah jejak ruangan dibuang.
     Kalau akurasi tidak turun setelah dibuang, model memakai gerakan.
  C. UJI PERMUTASI. Label diacak DI DALAM tiap lokasi (sebaran 4 kelas per
     lokasi dipertahankan), 20 kali. Memberi angka yang harus dilampaui,
     bukan sekadar "di atas 0.25".

YANG DIBUANG, DAN KENAPA ITU BUKAN "MEMBLUR LATAR"
  Latar tidak ada di pose_all.csv — yang ada hanya 13 titik tubuh dalam
  koordinat piksel. Yang BISA dibuang adalah penanda ruangan yang menempel
  pada tubuh:
    - `body_vis`   : visibilitas titik = merek model MediaPipe, bukan gerakan.
                     Terukur: menebak lokasi dari vis saja 0.425 (4.2x).
    - `posisi`     : pusat pinggul di dalam frame (x/w, y/h) dan ukuran tubuh
                     relatif frame (torso/h). Ini yang paling langsung
                     mengkodekan "kamera di mana, orang berdiri di mana".
    - skala absolut: `body_xy` sudah dibagi panjang torso, jadi ia invarian
                     ukuran — tetapi titik-titiknya tetap dihitung dalam
                     frame; posisi pusatnya tetap terbaca kalau tidak dibuang.

  Membuang ketiganya = "crop ketat ke tubuh + normalisasi skala" versi
  koordinat. Batasnya harus disebut: ini BUKAN uji blur latar yang
  sebenarnya, karena blur mengubah frame yang dilihat MediaPipe dan bisa
  mengubah deteksi itu sendiri. Uji ini menjawab "apakah model bisa memakai
  jejak ruangan yang ADA di fitur", bukan "apakah model memakai piksel latar".

Pemakaian:
    python scripts/uji_kebocoran_latar.py                    # dari pose_all.csv
    python scripts/uji_kebocoran_latar.py --permutasi 50
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSE = os.path.normpath("/home/farharzl/kaggle-upload/2-pose/pose_all.csv")
MANIFEST = os.path.normpath("/home/farharzl/kaggle-upload/3-manifest/metadata/clips_manifest.csv")

BODY = ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle")


def muat_pose(path: str) -> dict[str, dict]:
    """clip -> {label? belum; 'pts': (T,13,2), 'vis': (T,13), 'w','h','torso'}."""
    out: dict[str, dict] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            clip = row["clip"]
            d = out.setdefault(clip, {"pts": [], "vis": [], "w": [], "h": [],
                                      "torso": []})
            pts, vis = [], []
            for name in BODY:
                try:
                    pts.append([float(row[f"{name}_x"]), float(row[f"{name}_y"])])
                    vis.append(float(row[f"{name}_v"]))
                except (KeyError, ValueError):
                    pts.append([np.nan, np.nan])
                    vis.append(0.0)
            d["pts"].append(pts)
            d["vis"].append(vis)
            d["w"].append(float(row.get("frame_w") or 0))
            d["h"].append(float(row.get("frame_h") or 0))
            # panjang torso per frame, sama seperti mpstick (bahu -> pinggul)
            ls, rs = pts[1], pts[2]
            lh, rh = pts[7], pts[8]
            sh = np.nanmean(np.array([ls, rs]), axis=0)
            hp = np.nanmean(np.array([lh, rh]), axis=0)
            d["torso"].append(float(np.linalg.norm(sh - hp)))
    for d in out.values():
        d["pts"] = np.asarray(d["pts"], dtype="float64")
        d["vis"] = np.asarray(d["vis"], dtype="float64")
        for k in ("w", "h", "torso"):
            d[k] = np.asarray(d[k], dtype="float64")
    return out


def fitur(pose: dict, clip: str, buang: set[str]) -> np.ndarray:
    """Vektor per klip: median + std sepanjang waktu.

    Median, bukan mean: klip drill punya transisi dan jeda; mean menyeret
    dua fase itu menjadi satu titik yang tidak dimiliki klip lain.
    """
    d = pose[clip]
    T = d["pts"].shape[0]
    bagian = []

    xy = d["pts"] - np.nanmean(d["pts"][:, [7, 8], :], axis=1)[:, None, :]
    torso = np.where(d["torso"] > 1e-6, d["torso"], np.nan)[:, None, None]
    xy = xy / torso                       # (T,13,2) skala torso, sama seperti mpstick
    xy = np.nan_to_num(xy, nan=0.0)
    if "xy" not in buang:
        bagian.append(np.concatenate([np.median(xy, 0).ravel(), xy.std(0).ravel()]))

    if "vis" not in buang:
        v = np.clip(d["vis"], 0, 1)
        bagian.append(np.concatenate([np.median(v, 0), v.std(0)]))

    if "posisi" not in buang:
        # posisi & ukuran tubuh DI DALAM frame: inilah penanda ruangan/kamera
        w = np.where(d["w"] > 0, d["w"], 1.0)
        h = np.where(d["h"] > 0, d["h"], 1.0)
        hip = np.nanmean(d["pts"][:, [7, 8], :], axis=1)
        px = np.nan_to_num(hip[:, 0] / w)
        py = np.nan_to_num(hip[:, 1] / h)
        skala = np.nan_to_num(d["torso"] / h)
        pos = np.stack([px, py, skala], axis=1)
        bagian.append(np.concatenate([np.median(pos, 0), pos.std(0)]))

    return np.concatenate(bagian) if bagian else np.zeros(0)


def jarak_ke_centroid(Xtr, ytr, Xte, kls) -> np.ndarray:
    mu = Xtr.mean(0)
    sd = Xtr.std(0) + 1e-6
    C = np.stack([((Xtr[ytr == c] - mu) / sd).mean(0) for c in kls])
    D = ((Xte - mu) / sd)[:, None, :] - C[None]
    return (D ** 2).sum(-1)


def loo_acc(X, y) -> float:
    kls = sorted(set(y.tolist()))
    benar = 0
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        D = jarak_ke_centroid(X[tr], y[tr], X[i:i + 1], kls)[0]
        benar += int(kls[int(np.argmin(D))] == y[i])
    return benar / len(y)


def lovo_acc(X, y, unit) -> tuple[float, list[float]]:
    units = sorted(set(unit.tolist()))
    akur = []
    for g in units:
        te = unit == g
        tr = ~te
        kls = sorted(set(y[tr].tolist()))
        D = jarak_ke_centroid(X[tr], y[tr], X[te], kls)
        pred = [kls[i] for i in D.argmin(1)]
        akur.append(float(np.mean(np.array(pred) == y[te])))
    return float(np.mean(akur)), akur


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pose", default=POSE)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--permutasi", type=int, default=20)
    ap.add_argument("--json", default="")
    a = ap.parse_args()

    if not os.path.isfile(a.pose):
        print(f"pose tidak ditemukan: {a.pose}", file=sys.stderr)
        return 2

    pose = muat_pose(a.pose)
    man = {r["clip"]: r for r in csv.DictReader(open(a.manifest, newline="",
                                                     encoding="utf-8"))}
    label_map = {"seri1": 0, "seri2": 1, "seri3": 2, "seri4": 3}
    clips, y, loc = [], [], []
    for clip in sorted(pose):
        m = man.get(clip) or man.get(clip + ".mp4")
        if not m or m["label"] not in label_map:
            continue
        clips.append(clip)
        y.append(label_map[m["label"]])
        loc.append(m["location"])
    y = np.array(y)
    loc = np.array(loc)
    print(f"{len(clips)} klip · {len(set(loc))} lokasi · "
          f"{len(set(y.tolist()))} kelas · {pose[clips[0]]['pts'].shape[0]} frame (klip pertama)")

    variasi = {
        "semua fitur (sekarang)": set(),
        "tanpa body_vis": {"vis"},
        "tanpa posisi/ukuran di frame": {"posisi"},
        "tanpa vis + posisi": {"vis", "posisi"},
        "hanya body_xy": {"vis", "posisi"},
    }

    print("\n=== A. Bisakah LOKASI ditebak dari fitur ini? (1 clip out, 10 kelas) ===")
    print("    kalau jauh di atas 0.100, fitur memuat jejak ruangan")
    hasil_lokasi = {}
    for nama, buang in variasi.items():
        X = np.array([fitur(pose, c, buang) for c in clips])
        ak = loo_acc(X, loc_idx := np.array([sorted(set(loc)).index(l) for l in loc]))
        hasil_lokasi[nama] = ak
        print(f"    {nama:30} {ak:.3f}  ({ak*len(set(loc)):.1f}x peluang)")

    print("\n=== B. Akurasi KELAS sebelum vs sesudah jejak ruangan dibuang ===")
    print(f"    {'varian':30} {'LOOCV':>7} {'LOVO':>7} {'sd LOVO':>8} {'lift':>6}")
    hasil_kelas = {}
    for nama, buang in variasi.items():
        X = np.array([fitur(pose, c, buang) for c in clips])
        loocv = loo_acc(X, y)
        lovo, per = lovo_acc(X, y, loc)
        hasil_kelas[nama] = {"loocv": loocv, "lovo": lovo,
                             "sd": float(np.std(per)), "per_lokasi": per,
                             "lokasi_tertebak": hasil_lokasi[nama]}
        print(f"    {nama:30} {loocv:7.3f} {lovo:7.3f} {np.std(per):8.3f} {lovo/0.25:5.1f}x")

    terbaik = max(hasil_kelas, key=lambda k: hasil_kelas[k]["lovo"])
    print(f"\n    terbaik: {terbaik} (LOVO {hasil_kelas[terbaik]['lovo']:.3f})")

    print("\n=== C. Uji permutasi: label diacak DI DALAM tiap lokasi ===")
    print(f"    {a.permutasi} kali, sebaran 4 kelas per lokasi dipertahankan")
    rng = np.random.default_rng(42)
    X = np.array([fitur(pose, c, variasi[terbaik]) for c in clips])
    null = []
    for _ in range(a.permutasi):
        yp = y.copy()
        # urutkan grup: iterasi `set` bergantung PYTHONHASHSEED, sehingga urutan
        # undian rng bergeser antarproses dan z berubah tiap kali dijalankan.
        for g in sorted(set(loc.tolist())):
            idx = np.where(loc == g)[0]
            yp[idx] = rng.permutation(yp[idx])
        null.append(lovo_acc(X, yp, loc)[0])
    null = np.array(null)
    asli = hasil_kelas[terbaik]["lovo"]
    z = (asli - null.mean()) / (null.std() + 1e-9)
    print(f"    null {null.mean():.3f} +- {null.std():.3f} | asli {asli:.3f} | z = {z:.1f}")

    ringkas = {
        "n_klip": len(clips),
        "n_lokasi": int(len(set(loc))),
        "varian": hasil_kelas,
        "terbaik": terbaik,
        "permutasi": {"n": a.permutasi, "null_mean": float(null.mean()),
                      "null_std": float(null.std()), "asli": asli, "z": float(z)},
    }
    if a.json:
        with open(a.json, "w") as f:
            json.dump(ringkas, f, indent=2, ensure_ascii=False)
        print(f"\nditulis: {a.json}")

    print("\n=== CARA MEMBACA ===")
    print("  A tinggi (mis. >0.30)      -> fitur memuat jejak ruangan; LOVO tidak")
    print("                                membuktikan generalisasi ke ruangan baru")
    print("  B tidak turun             -> kelas dibaca dari gerakan, bukan latar")
    print("  B turun mendekati 0.25    -> seluruh akurasi sebelumnya berasal dari latar")
    print("  z > 3                     -> di atas label acak, bukan kebetulan split")
    return 0


if __name__ == "__main__":
    sys.exit(main())