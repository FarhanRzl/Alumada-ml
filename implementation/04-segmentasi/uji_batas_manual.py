#!/usr/bin/env python3
"""Ukur batas gerakan MANUAL (segment_out/batas.csv) terhadap hal-hal yang
selama ini hanya punya angka detektor.

Kenapa skrip ini ada:
  `docs/KEBUTUHAN-SEGMENTASI-PER-GERAKAN.md` menyusun seluruh argumennya dari
  detektor yang dikalibrasi terhadap `puncak_gerak` di manifest (950 puncak ->
  970 segmen, median gerak 51 f). `puncak_gerak` menghitung LECUTAN PERGELANGAN,
  bukan gerakan drill. Anotasi manual seri1-3 sekarang memberi jumlah gerakan
  yang sebenarnya, jadi setiap angka turunan detektor harus diukur ulang
  terhadap batas manual — kalau tidak, dokumen mengutip 2,5x terlalu banyak
  gerakan sebagai kebenaran.

Yang diukur:
  1. struktur   : kontigu, ujung == durasi manifest, siklus g1..g4 utuh
  2. panjang    : gerakan inti vs blok non-gerak (persiapan/transisi/penutupan)
  3. grid       : resolusi anotasi (0,1 s = 3 f?) dan sebaran pembulatan
  4. g4         : apakah label g4 sah, atau ekor yang dipadatkan ke 5,0 s
  5. siklus-4   : d(lag4) vs d(lag 2,3,5,6,7) pada fitur LINTASAN + uji permutasi;
                  postur rata-rata TIDAK dipakai (memberi arah yang salah)
  6. keterpisahan kelas: 4 indeks / 3 seri / 12 gerakan, k-NN, leave-one-CLIP
                  dan leave-one-SESI (bukan k-fold acak)
  7. detektor   : F1 batas (@9f dan @14f) & IoU segmen terhadap batas manual
                  (bisa GAGAL; tol. 14 f = IoU 0,70 pada segmen manual median 81 f)
  8. audio      : onset vs null GESER-SIRKULAR (bukan waktu acak: onset ~2/s,
                  jadi waktu acak selalu dekat onset dan baseline itu menyesatkan)

Pemakaian:
    python implementation/04-segmentasi/uji_batas_manual.py \
        --json implementation/04-segmentasi/hasil_batas_manual.json
    python implementation/04-segmentasi/uji_batas_manual.py --audio   # +2 menit

Keluaran dipakai oleh `docs/HASIL-ANOTASI-BATAS-MANUAL.md`. Kalau skrip ini
diubah, dokumen itu harus diukur ulang — angka di sana bukan taksiran.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import statistics
import subprocess
import sys

import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BATAS = os.path.join(PROJ, "segment_out", "batas.csv")
MANIFEST = os.path.join(PROJ, "annotasi", "dataset03", "manifest_ds03.csv")
VIDEO = os.path.join(PROJ, "annotasi", "dataset03", "video")
POSE_DEF = "/home/farharzl/.hermes/cache/scratch/ds03_pose.csv"
FPS = 30.0
SEQ_LEN = 48
STRIDE = 8
NON_GERAK = ("persiapan", "transisi", "penutupan")


# ---------------------------------------------------------------- pemuatan ---
def baca_batas(path):
    rows = [r for r in csv.DictReader(open(path, newline="", encoding="utf-8"))]
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault(r["clip"], []).append(r)
    for c in by:
        by[c].sort(key=lambda r: int(r["index"]))
    return by


def peta_pose(pose, man):
    """clip manifest -> clip pose (series_NN), lewat URUTAN NAMA + cek durasi.

    Nama cache pose = `series_NN` global, diberikan dalam urutan abjad nama
    klip untuk klip `dipakai == ya`. Diverifikasi: seluruh 68 klip cocok
    posisional (selisih durasi maks 0,016 s), dan dua klip berdurasi 20,0 s
    jatuh tepat di posisi 52 dan 64 — posisi yang sama dengan series_52 dan
    series_64 — sehingga pencocokan posisional lebih kuat daripada pencocokan
    durasi (yang ambigu untuk dua klip itu).

    Durasi tetap diperiksa; kalau posisional tidak cocok, jatuh ke pencocokan
    durasi supaya kesalahan urutan tidak diam-diam memetakan klip ke pose klip
    lain.
    """
    dur = ((pose.groupby("clip")["frame"].max() + 1) / FPS).to_dict()
    urut = sorted(man, key=lambda c: c)
    out, ambigu, posisional = {}, [], 0
    for i, clip in enumerate(urut, 1):
        k = "series_%02d" % i
        d = float(man[clip]["durasi_s"])
        if k in dur and abs(dur[k] - d) < 0.02:
            out[clip] = k
            posisional += 1
            continue
        c = [k2 for k2, v in dur.items() if abs(v - d) < 0.02]
        if len(c) == 1:
            out[clip] = c[0]
        elif len(c) > 1:
            ambigu.append(clip)
    return out, ambigu, posisional


# ------------------------------------------------------------------ sinyal ---
def sinyal(seg):
    v = np.zeros(len(seg))
    for j in ("left_wrist", "right_wrist"):
        x = pd.to_numeric(seg[j + "_x"], errors="coerce").to_numpy(float)
        y = pd.to_numeric(seg[j + "_y"], errors="coerce").to_numpy(float)
        if not np.isfinite(x).any():
            continue
        x = np.nan_to_num(x, nan=np.nanmedian(x))
        y = np.nan_to_num(y, nan=np.nanmedian(y))
        v = np.maximum(v, np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])))
    return np.convolve(v, np.ones(5) / 5, mode="same")


def puncak(v, jarak_min, ambang_rel):
    lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
    if hi <= lo:
        return np.array([], int)
    amb = lo + ambang_rel * (hi - lo)
    out, last = [], -10 ** 9
    for i in range(1, len(v) - 1):
        if v[i] < amb:
            continue
        if v[i] >= v[i - 1] and v[i] > v[i + 1] and i - last >= jarak_min:
            out.append(i)
            last = i
    return np.array(out, int)


def f1_batas(prop, ref, tau):
    used, hit = set(), 0
    for b in ref:
        best, bd = None, 1e9
        for i, p in enumerate(prop):
            if i in used:
                continue
            d = abs(p - b)
            if d < bd:
                bd, best = d, i
        if best is not None and bd <= tau:
            used.add(best)
            hit += 1
    return 2.0 * hit / (len(prop) + len(ref)) if (prop or ref) else 1.0


# ------------------------------------------------------------------- utama ---
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batas", default=BATAS)
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--pose", default=POSE_DEF)
    ap.add_argument("--json", default="")
    ap.add_argument("--audio", action="store_true",
                    help="ukur onset audio vs batas manual (butuh decode 51 klip)")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.batas):
        print("batas.csv tidak ada: %s (jalankan scripts/gabung_batas_manual.py)" % args.batas)
        return 2
    by = baca_batas(args.batas)
    man = {r["clip"]: r for r in csv.DictReader(open(args.manifest, newline="", encoding="utf-8"))
           if r["dipakai"].strip() == "ya"}
    pose = pd.read_csv(args.pose)
    c2p, ambigu, n_pos = peta_pose(pose, man)
    print("peta pose: %d/%d klip lewat urutan abjad + durasi; ambigu %d"
          % (n_pos, len(man), len(ambigu)))
    hasil = {}

    # ---- 1. struktur -------------------------------------------------------
    seri_of = {c: r["series"] for c, r in man.items()}
    galat = []
    n_gerak = collections.Counter()
    for clip, rs in by.items():
        pfx = "s" + seri_of[clip][-1]
        if abs(float(rs[-1]["selesai_s"]) - float(man[clip]["durasi_s"])) > 1e-6:
            galat.append("%s ujung != durasi manifest" % clip)
        for a, b in zip(rs, rs[1:]):
            if abs(float(a["selesai_s"]) - float(b["mulai_s"])) > 1e-6:
                galat.append("%s celah di %s" % (clip, a["selesai_s"]))
        mv = [r for r in rs if r["label"].startswith(pfx + "_g")]
        n_gerak[len(mv)] += 1
        if [r["label"].split("_")[1] for r in mv] != (["g1", "g2", "g3", "g4"] * 4)[:len(mv)]:
            galat.append("%s urutan gerakan tidak g1..g4" % clip)
    hasil["struktur"] = {"klip": len(by), "baris": sum(len(v) for v in by.values()),
                         "gerak": sum(len([r for r in v if "_g" in r["label"]]) for v in by.values()),
                         "klip_4_gerak": n_gerak.get(4, 0), "klip_8_gerak": n_gerak.get(8, 0),
                         "per_seri": dict(collections.Counter(seri_of[c] for c in by)),
                         "galat": galat}
    print("struktur: %d klip, %d baris, %d gerakan (4 gerak: %d, 8 gerak: %d); galat %d"
          % (len(by), hasil["struktur"]["baris"], hasil["struktur"]["gerak"],
             n_gerak.get(4, 0), n_gerak.get(8, 0), len(galat)))

    # ---- 2. panjang & duty ------------------------------------------------
    def dur(r):
        return float(r["selesai_s"]) - float(r["mulai_s"])

    L, non = [], collections.defaultdict(list)
    for clip, rs in by.items():
        for r in rs:
            (non[r["label"]] if r["label"] in NON_GERAK else L).append(dur(r))
    L = np.array(L)
    Lf = np.round(L * FPS).astype(int)
    total = sum(dur(r) for rs in by.values() for r in rs)
    hasil["panjang"] = {
        "gerak_s": {"median": round(float(np.median(L)), 2),
                     "p10": round(float(np.percentile(L, 10)), 2),
                     "p90": round(float(np.percentile(L, 90)), 2),
                     "max": round(float(L.max()), 2)},
        "gerak_f": {"median": int(np.median(Lf)), "p10": int(np.percentile(Lf, 10)),
                     "p90": int(np.percentile(Lf, 90)), "max": int(Lf.max())},
        "lebih_dari_48f": round(float((Lf > SEQ_LEN).mean()), 3),
        "seq_len_untuk_p90": int(np.percentile(Lf, 90)),
        "seq_len_untuk_p95": int(np.percentile(Lf, 95)),
        "total_s": round(total, 1), "gerak_s_total": round(float(L.sum()), 1),
        "pangsa_gerak": round(float(L.sum() / total), 3),
        "non_gerak": {k: {"n": len(v), "median_s": round(statistics.median(v), 2),
                           "total_s": round(sum(v), 1)} for k, v in non.items()},
    }
    print("panjang gerak: median %d f (%.2f s), p10 %d, p90 %d, max %d; >48 f %.1f%%"
          % (int(np.median(Lf)), float(np.median(L)), np.percentile(Lf, 10),
             np.percentile(Lf, 90), Lf.max(), 100 * (Lf > SEQ_LEN).mean()))
    print("pangsa gerak %.1f%% dari %.1f s; non-gerak %s"
          % (100 * L.sum() / total, total,
             {k: "%d blok/%.1f s" % (len(v), statistics.median(v)) for k, v in non.items()}))

    # ---- 3. grid anotasi --------------------------------------------------
    batas = [float(r["mulai_s"]) for rs in by.values() for r in rs[1:]]
    b = np.array(batas)

    def frac(k):
        return round(float((np.abs(b * k - np.round(b * k)) < 1e-6).mean()), 3)

    hasil["grid"] = {"n_batas": len(b), "grid_0_1s": frac(10), "grid_0_2s": frac(5),
                     "grid_0_5s": frac(2), "grid_1_0s": frac(1),
                     "acak_0_5s": 0.20, "acak_1_0s": 0.10,
                     "frame_per_0_1s": FPS / 10}
    print("grid batas: 0,1 s %.0f%% (semua, = %.0f frame) | 0,5 s %.0f%% (acak 20%%) | 1,0 s %.0f%% (acak 10%%)"
          % (100 * frac(10), FPS / 10, 100 * frac(2), 100 * frac(1)))

    # ---- 4. g4 ------------------------------------------------------------
    g4_next = collections.defaultdict(list)
    g4_ratio = collections.defaultdict(list)
    for clip, rs in by.items():
        pfx = "s" + seri_of[clip][-1]
        mv = [r for r in rs if r["label"].startswith(pfx + "_g")]
        for i, r in enumerate(rs):
            if r["label"] != pfx + "_g4":
                continue
            nxt = rs[i + 1]["label"] if i + 1 < len(rs) else "END"
            g4_next[nxt].append(dur(r))
        for k in range(0, len(mv), 4):
            ch = mv[k:k + 4]
            if len(ch) == 4:
                g4_ratio[len(mv)].append(dur(ch[3]) / np.mean([dur(x) for x in ch[:3]]))
    g123 = [dur(r) for rs in by.values() for r in rs
            if "_g" in r["label"] and not r["label"].endswith("g4")]
    hasil["g4"] = {
        "median_g1_g3": round(statistics.median(g123), 2),
        "median_g4": round(statistics.median([dur(r) for rs in by.values() for r in rs
                                              if r["label"].endswith("g4")]), 2),
        "menurut_label_berikut": {k: {"n": len(v), "median_s": round(statistics.median(v), 2)}
                                   for k, v in g4_next.items()},
        "rasio_dalam_klip": {str(k): round(float(np.median(v)), 2) for k, v in g4_ratio.items()},
        "klip_tanpa_penutupan": sum(1 for rs in by.values()
                                    if not any(r["label"] == "penutupan" for r in rs)),
    }
    print("g4: median %.2f s vs g1-g3 %.2f s; rasio dalam klip %s; diikuti %s"
          % (hasil["g4"]["median_g4"], hasil["g4"]["median_g1_g3"],
             hasil["g4"]["rasio_dalam_klip"],
             {k: "%d x %.1fs" % (v["n"], v["median_s"])
              for k, v in hasil["g4"]["menurut_label_berikut"].items()}))

    # ---- daftar segmen gerakan berpose ----------------------------------
    # Dipakai hanya untuk (a) jumlah segmen, (b) fitur durasi kontrol, (c) daftar
    # label/klip/sesi. Fitur postur TIDAK dipakai uji apa pun: postur memberi arah
    # siklus yang salah dan akurasi lebih rendah dari fitur lintasan.
    segs = []   # (clip, label, None, panjang_f)
    for clip, rs in by.items():
        if clip not in c2p:
            continue
        pfx = "s" + seri_of[clip][-1]
        for r in rs:
            if not r["label"].startswith(pfx + "_g"):
                continue
            a = int(round(float(r["mulai_s"]) * FPS))
            e = int(round(float(r["selesai_s"]) * FPS))
            if e - a < 8:
                continue
            segs.append((clip, r["label"], r["index"], e - a))
    y = np.array([s[1] for s in segs])
    print("segmen gerak berpose: %d (klip tanpa pasangan pose: %d)"
          % (len(segs), len([c for c in by if c not in c2p])))

    # ---- 4b. dead time di dalam segmen ------------------------------------
    # Porsi awal/akhir segmen tanpa gerakan pergelangan. Penting karena label
    # "g1" yang 20% isinya ancang-ancang akan mengajari model hal yang salah.
    def kecepatan(g):
        v = np.zeros(len(g))
        for j in ("left_wrist", "right_wrist"):
            x = pd.to_numeric(g[j + "_x"], errors="coerce").to_numpy(float)
            y = pd.to_numeric(g[j + "_y"], errors="coerce").to_numpy(float)
            x = np.nan_to_num(x, nan=np.nanmedian(x))
            y = np.nan_to_num(y, nan=np.nanmedian(y))
            v = np.maximum(v, np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])))
        return np.convolve(v, np.ones(9) / 9, mode="same")

    head, tail = collections.defaultdict(list), collections.defaultdict(list)
    for clip, rs in by.items():
        if clip not in c2p:
            continue
        pfx = "s" + seri_of[clip][-1]
        g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
        v = kecepatan(g)
        for r in rs:
            if not r["label"].startswith(pfx + "_g"):
                continue
            a = int(round(float(r["mulai_s"]) * FPS))
            e = int(round(float(r["selesai_s"]) * FPS))
            seg = v[a:e]
            if len(seg) < 15:
                continue
            thr = max(np.percentile(seg, 85) * 0.35, 0.5)
            on = np.where(seg > thr)[0]
            if len(on) == 0:
                continue
            head[r["label"][-2:]].append(on[0] / len(seg))
            tail[r["label"][-2:]].append((len(seg) - 1 - on[-1]) / len(seg))
    hasil["dead_time"] = {k: {"n": len(head[k]),
                              "dead_head": round(float(np.median(head[k])), 2),
                              "dead_tail": round(float(np.median(tail.get(k, [0]))), 2)}
                          for k in sorted(head)}
    print("dead time (porsi durasi tanpa gerak): %s"
          % {k: "kepala %.2f/ekor %.2f" % (v["dead_head"], v["dead_tail"])
             for k, v in hasil["dead_time"].items()})

    # ---- 5. siklus 4 dengan batas manual ----------------------------------
    # Postur rata-rata TIDAK bisa dipakai: ia mencampur posisi tubuh absolut dengan
    # bentuk gerakan, dan hasilnya menyesatkan (lag-4 tampak lebih JAUH). Yang
    # menentukan "gerakan sama" adalah bentuk perpindahan tangan, jadi dipakai
    # lintasan pergelangan rel bahu, di-resample ke K titik, plus kecepatannya.
    def lintasan(seg, K=24):
        if len(seg) < 6:
            return np.zeros(4 * K)
        cx = (pd.to_numeric(seg["left_shoulder_x"], errors="coerce").to_numpy(float) +
              pd.to_numeric(seg["right_shoulder_x"], errors="coerce").to_numpy(float)) / 2
        cy = (pd.to_numeric(seg["left_shoulder_y"], errors="coerce").to_numpy(float) +
              pd.to_numeric(seg["right_shoulder_y"], errors="coerce").to_numpy(float)) / 2
        sc = np.nanmedian(np.hypot(
            pd.to_numeric(seg["left_shoulder_x"], errors="coerce").to_numpy(float) -
            pd.to_numeric(seg["right_shoulder_x"], errors="coerce").to_numpy(float),
            pd.to_numeric(seg["left_shoulder_y"], errors="coerce").to_numpy(float) -
            pd.to_numeric(seg["right_shoulder_y"], errors="coerce").to_numpy(float)))
        sc = sc if np.isfinite(sc) and sc > 1e-6 else 1.0
        t, tk, out = np.linspace(0, 1, len(seg)), np.linspace(0, 1, K), []
        for side in ("left", "right"):
            x = (pd.to_numeric(seg[side + "_wrist_x"], errors="coerce").to_numpy(float) - cx) / sc
            y = (pd.to_numeric(seg[side + "_wrist_y"], errors="coerce").to_numpy(float) - cy) / sc
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 4:
                out += [np.zeros(K), np.zeros(K)]
                continue
            out += [np.interp(tk, t[ok], x[ok]) - np.interp(0, t[ok], x[ok]),
                    np.interp(tk, t[ok], y[ok]) - np.interp(0, t[ok], y[ok])]
        arr = np.array(out)
        return np.nan_to_num(np.concatenate([arr.ravel(), np.gradient(arr, axis=1).ravel()]))

    def zz(V):
        V = np.array(V, float)
        s = V.std(0)
        s[s < 1e-9] = 1e-9
        return (V - V.mean(0)) / s

    V8 = {}          # clip -> (matriks z, series)
    for clip, rs in by.items():
        pfx = "s" + seri_of[clip][-1]
        mv = [r for r in rs if r["label"].startswith(pfx + "_g")]
        if len(mv) != 8 or clip not in c2p:
            continue
        g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
        VV = []
        for r in mv:
            a = int(round(float(r["mulai_s"]) * FPS))
            e = int(round(float(r["selesai_s"]) * FPS))
            VV.append(lintasan(g.iloc[a:e]))
        V8[clip] = (zz(VV), seri_of[clip])

    def efek_lag(V8map):
        """median d(lag4)/d(kontrol) - 1, kontrol = lag 2,3,5,6,7."""
        d4, dc = [], []
        for clip, (VV, _) in V8map.items():
            D = np.linalg.norm(VV[:, None, :] - VV[None, :, :], axis=2)
            n = len(VV)
            for i in range(n):
                for j in range(i + 1, n):
                    k = j - i
                    if k == 4:
                        d4.append(D[i, j])
                    elif k in (2, 3, 5, 6, 7):
                        dc.append(D[i, j])
        return float(np.median(d4) / np.median(dc) - 1), float(np.median(d4)), float(np.median(dc))

    if V8:
        obs, m4, mc = efek_lag(V8)
        # Permutasi HARUS memakai generator ber-seed: tanpa seed, p-value berubah
        # tiap run (0,003 -> 0,01) dan dokumen tidak bisa direproduksi.
        rng = np.random.default_rng(11)
        N_PERM = 2000
        null = []
        for _ in range(N_PERM):     # acak URUTAN gerakan dalam tiap klip
            perm = {c: (v[rng.permutation(len(v))], s) for c, (v, s) in V8.items()}
            null.append(efek_lag(perm)[0])
        null = np.array(null)
        pv = float((np.sum(np.abs(null) >= abs(obs)) + 1) / (N_PERM + 1))
        # fase: lag-4 = (i -> i+4). g4 (fase 3) adalah ekor panjang, jadi diuji terpisah.
        d4_no4, dc_no4 = [], []
        for clip, (VV, _) in V8.items():
            D = np.linalg.norm(VV[:, None, :] - VV[None, :, :], axis=2)
            for i in range(8):
                for j in range(i + 1, 8):
                    k = j - i
                    if i % 4 == 3:
                        continue
                    if k == 4:
                        d4_no4.append(D[i, j])
                    elif k in (2, 3, 5, 6, 7):
                        dc_no4.append(D[i, j])
        hasil["siklus4"] = {
            "n_klip": len(V8), "fitur": "lintasan pergelangan rel-bahu, K=24, +kecepatan, z",
            "d_lag4": round(m4, 3), "d_kontrol": round(mc, 3),
            "efek_persen": round(100 * obs, 1),
            "null_median_persen": round(100 * float(np.median(null)), 1),
            "null_p95_persen": round(100 * float(np.percentile(null, 95)), 1),
            "n_permutasi": N_PERM,
            "p_value": round(pv, 3),
            "g4_ekor_dibuang_efek_persen": round(
                100 * (np.median(d4_no4) / np.median(dc_no4) - 1), 1),
            "catatan_postur": "uji postur-rata-rata memberi efek +8% (lag-4 lebih jauh); "
                              "itu artefak posisi tubuh, bukan bentuk gerakan",
            "putusan": ("DIDUKUNG (lemah tapi nyata): gerakan sama satu siklus kemudian "
                        "lebih mirip daripada gerakan lain"
                        if obs < -0.03 and pv < 0.05 else "TIDAK didukung"),
        }
        print("siklus4 (lintasan): d(lag4) %.2f vs kontrol %.2f = %+.1f%%; null p95 %+.1f%%; p=%.3f; "
              "tanpa g4 %+.1f%%"
              % (m4, mc, 100 * obs, 100 * float(np.percentile(null, 95)), pv,
                 hasil["siklus4"]["g4_ekor_dibuang_efek_persen"]))
    else:
        hasil["siklus4"] = {"n_klip": 0}

    # ---- 6. keterpisahan kelas -------------------------------------------
    # Dua koreksi metodologis dibanding dokumen lama:
    #  a. Fitur LINTASAN (bentuk perpindahan tangan) lebih informatif dari postur rata-rata.
    #  b. leave-one-CLIP-out dan leave-one-SESI-out, bukan k-fold acak: klip satu sesi
    #     berbagi lokasi/kamera, jadi acak akan menggelembungkan akurasi.
    Fl = []
    for clip, lab, idx, nf in segs:
        g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
        # Ambil baris yang TEPAT, bukan yang pertama berlabel sama: klip 8 gerakan
        # punya g1..g4 dua kali, dan `next(...label==lab)` dulu mengambil yang
        # pertama sehingga siklus kedua memakai fitur siklus pertama (menggelembungkan
        # akurasi). `index` sudah tersimpan di segs untuk mencegah itu.
        r = next(x for x in by[clip] if x["index"] == idx)
        a = int(round(float(r["mulai_s"]) * FPS))
        e = int(round(float(r["selesai_s"]) * FPS))
        Fl.append(lintasan(g.iloc[a:e]))
    Fl = zz(Fl)
    lab12 = y
    idx4 = np.array([x.split("_")[1] for x in y])
    seri3 = np.array(["s" + x.split("_")[0][1] for x in y])
    clipv = np.array([s[0] for s in segs])
    sesv = np.array([s[0].split("_seri")[0] for s in segs])

    def lo(Feat, yv, grp, k=1):
        pred = [None] * len(yv)
        for g_ in sorted(set(grp)):
            te = np.where(grp == g_)[0]
            tr = np.where(grp != g_)[0]
            for i in te:
                d = np.linalg.norm(Feat[tr] - Feat[i], axis=1)
                nn = tr[np.argsort(d)[:k]]
                pred[i] = collections.Counter(yv[nn]).most_common(1)[0][0]
        return sum(a == b for a, b in zip(yv, pred)) / len(yv)

    def uji(nama, F, yv, grp, nnull=20):
        acc = lo(F, yv, grp)
        nc = len(set(yv))
        rng = np.random.default_rng(2)
        null = [lo(F, rng.permutation(yv), grp) for _ in range(nnull)]
        out = {"kelas": nc, "n": int(len(yv)), "acc": round(acc, 3),
               "peluang": round(1 / nc, 3), "lift": round(acc * nc, 2),
               "null_p95": round(float(np.percentile(null, 95)), 3)}
        print("  %-30s kelas %2d n %3d acc %.3f peluang %.3f lift %.2fx null_p95 %.3f"
              % (nama, nc, len(yv), acc, 1 / nc, acc * nc, out["null_p95"]))
        return nama, out

    n_seri = len(set(seri3))
    n_ger = len(set(lab12))
    print("keterpisahan kelas — fitur lintasan, k-NN k=1, leave-one-CLIP-out:")
    kc = dict([uji("4 indeks gerakan", Fl, idx4, clipv),
               uji("%d kategori seri" % n_seri, Fl, seri3, clipv),
               uji("%d gerakan" % n_ger, Fl, lab12, clipv)])
    print("keterpisahan kelas — fitur lintasan, k-NN k=1, leave-one-SESI-out:")
    ks = dict([uji("4 indeks gerakan", Fl, idx4, sesv),
               uji("%d kategori seri" % n_seri, Fl, seri3, sesv),
               uji("%d gerakan" % n_ger, Fl, lab12, sesv)])
    print("kontrol (durasi saja, tak informatif bagi identitas):")
    Lz = (np.array([s[3] for s in segs], float)[:, None])
    Lz = (Lz - Lz.mean()) / Lz.std()
    kk = dict([uji("durasi | %d gerakan" % n_ger, Lz, lab12, clipv),
               uji("durasi | 4 indeks", Lz, idx4, clipv)])
    hasil["keterpisahan"] = {"fitur": "lintasan rel-bahu K=24 + kecepatan, z",
                             "leave_one_clip": kc, "leave_one_sesi": ks, "kontrol_durasi": kk,
                             "postur_lama": {"catatan": "fitur postur rata-rata memberi akurasi "
                                                        "lebih rendah pada uji yang sama"}}

    # ---- 7. detektor vs batas manual -------------------------------------
    # Toleransi 14 f (bukan 9 f): IoU>=0,70 pada segmen MANUAL median 81 f
    # = 14 f = 0,47 s. 9 f dipakai pada segmen detektor 51 f yang lebih pendek,
    # jadi angka lama tidak boleh menjadi gerbang untuk batas manual.
    sapu = []
    for jm, rel in ((45, 0.30), (45, 0.20), (30, 0.30), (20, 0.25), (12, 0.30)):
        f1s, f1s14, deltas, ious, sama = [], [], [], [], 0
        for clip, rs in by.items():
            if clip not in c2p:
                continue
            pfx = "s" + seri_of[clip][-1]
            g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
            nf = len(g)
            pk = puncak(sinyal(g), jm, rel)
            det = [0] + [int(x) for x in pk] + [nf]
            ref = [int(round(float(r["mulai_s"]) * FPS)) for r in rs[1:]]
            f1s.append(f1_batas(det[1:-1], ref, 9))
            f1s14.append(f1_batas(det[1:-1], ref, 14))
            deltas += [min(abs(d - r) for d in det) for r in ref]
            sama += (len(det) == len(ref) + 1)
            mv = [r for r in rs if r["label"].startswith(pfx + "_g")]
            for r in mv:      # segmen manual mana pun -> IoU detektor terbaik
                a = int(round(float(r["mulai_s"]) * FPS))
                e = int(round(float(r["selesai_s"]) * FPS))
                best = 0.0
                for x, z in zip(det, det[1:]):
                    un = max(e, z) - min(a, x)
                    if un > 0:
                        best = max(best, (min(e, z) - max(a, x)) / un)
                ious.append(best)
        sapu.append({"jarak_min": jm, "ambang_rel": rel,
                     "F1_9f_median": round(float(np.median(f1s)), 3),
                     "F1_14f_median": round(float(np.median(f1s14)), 3),
                     "median_abs_delta_f": int(np.median(deltas)),
                     "frac_delta_le_9f": round(float(np.mean(np.array(deltas) <= 9)), 3),
                     "frac_delta_le_14f": round(float(np.mean(np.array(deltas) <= 14)), 3),
                     "iou_segmen_median": round(float(np.median(ious)), 3),
                     "klip_jumlah_segmen_sama": int(sama)})
        print("  detektor jm=%2d rel=%.2f: F1@9f %.3f F1@14f %.3f | |d| median %2d f | "
              "<=14f %.0f%% | IoU %.3f | jumlah sama %d"
              % (jm, rel, sapu[-1]["F1_9f_median"], sapu[-1]["F1_14f_median"],
                 sapu[-1]["median_abs_delta_f"],
                 100 * sapu[-1]["frac_delta_le_14f"], sapu[-1]["iou_segmen_median"],
                 sapu[-1]["klip_jumlah_segmen_sama"]))
    m14 = max(s["F1_14f_median"] for s in sapu)
    m9 = max(s["F1_9f_median"] for s in sapu)
    lulus = any(s["F1_14f_median"] >= 0.90 and s["median_abs_delta_f"] <= 14
                for s in sapu)
    hasil["detektor"] = {"sapuan": sapu,
                         "gerbang_dokumen": "median |d| <= 14 f dan F1@14f >= 0,90",
                         "F1_9f_terbaik": m9, "F1_14f_terbaik": m14,
                         "putusan": ("LULUS" if lulus else "GAGAL di semua parameter")}
    print("  gerbang (median |d| <= 14 f dan F1@14f >= 0,90): terbaik F1@14f %.3f -> %s"
          % (m14, hasil["detektor"]["putusan"]))

    # ---- 7b. cakupan & purity window dengan batas manual ------------------
    cov, kotor, purity = [], [], []
    for clip, rs in by.items():
        if clip not in c2p:
            continue
        pfx = "s" + seri_of[clip][-1]
        nf = len(pose[pose["clip"] == c2p[clip]])
        bb = sorted(int(round(float(r["mulai_s"]) * FPS)) for r in rs[1:])
        starts = list(range(0, max(1, nf - SEQ_LEN + 1), STRIDE))
        for r in rs:
            if not r["label"].startswith(pfx + "_g"):
                continue
            a = int(round(float(r["mulai_s"]) * FPS))
            e = int(round(float(r["selesai_s"]) * FPS))
            best = 0.0
            for s0 in starts:
                ov = max(0, min(s0 + SEQ_LEN, e) - max(s0, a))
                best = max(best, ov / (e - a))
            cov.append(best)
        for s0 in starts:
            e0 = min(s0 + SEQ_LEN, nf)
            dalam = [x for x in bb if s0 < x < e0]
            potong = [s0] + dalam + [e0]
            purity.append(max(np.diff(potong)) / (e0 - s0))
            kotor.append(len(dalam) >= 1)
    cov = np.array(cov)
    hasil["window"] = {
        "seq_len": SEQ_LEN, "stride": STRIDE, "n_window": len(purity),
        "cakupan_terbaik_median": round(float(np.median(cov)), 3),
        "cakupan_p10": round(float(np.percentile(cov, 10)), 3),
        "segmen_muat_penuh": round(float((cov >= 0.999).mean()), 3),
        "purity_median": round(float(np.median(purity)), 3),
        "purity_p10": round(float(np.percentile(purity, 10)), 3),
        "purity_ge_090": round(float((np.array(purity) >= 0.90).mean()), 3),
        "window_lintas_batas": round(float(np.mean(kotor)), 3),
        "bandingkan_dokumen": {"cakupan_median_lama": 0.923, "muat_penuh_lama": 0.408,
                                "window_lintas_batas_lama": 0.535},
    }
    print("window L=%d S=%d (%d window): cakupan terbaik median %.3f (dokumen lama 0.923), "
          "muat penuh %.1f%% (lama 40.8%%), lintas batas %.1f%% (lama 53.5%%)"
          % (SEQ_LEN, STRIDE, len(purity), np.median(cov), 100 * (cov >= 0.999).mean(),
             100 * np.mean(kotor)))

    # laju puncak di dalam vs luar gerakan
    pk_mv = pk_no = d_mv = d_no = 0.0
    for clip, rs in by.items():
        if clip not in c2p:
            continue
        pfx = "s" + seri_of[clip][-1]
        g = pose[pose["clip"] == c2p[clip]].sort_values("frame")
        pk = puncak(sinyal(g), 45, 0.30)
        for r in rs:
            a = int(round(float(r["mulai_s"]) * FPS))
            e = int(round(float(r["selesai_s"]) * FPS))
            n = int(((pk >= a) & (pk < e)).sum())
            if r["label"].startswith(pfx + "_g"):
                pk_mv += n
                d_mv += e - a
            else:
                pk_no += n
                d_no += e - a
    hasil["detektor"]["laju_puncak"] = {"dalam_gerak_per_s": round(pk_mv / (d_mv / FPS), 2),
                                        "luar_gerak_per_s": round(pk_no / (d_no / FPS), 2)}
    print("  laju puncak: %.2f/s di dalam gerakan vs %.2f/s di luar (persiapan/penutupan)"
          % (pk_mv / (d_mv / FPS), pk_no / (d_no / FPS)))

    # ---- 8. audio (opsional) ---------------------------------------------
    # Null yang dipakai: GESER-SIRKULAR satu offset per klip, bukan waktu acak.
    # Onset padat (~2/s), jadi waktu acak pun selalu punya onset dalam 0,3 s;
    # baseline acak membuat onset terlihat "lebih buruk dari acak" padahal
    # pertanyaannya beda. Geser-sirkular menjaga kepadatan dan durasi.
    if args.audio:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "onset", os.path.join(PROJ, "scripts", "uji_onset_audio.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        per_clip = {}
        for clip, rs in by.items():
            p = os.path.join(VIDEO, man[clip]["sesi"], man[clip]["file"])
            if not os.path.isfile(p):
                continue
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-map", "0:a", "-ac", "1",
                                  "-ar", "8000", "-f", "s16le", "-"],
                                 capture_output=True).stdout
            a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
            if len(a) < 8000:
                continue
            idx, _ = mod.onset(a, 97.0, 0.15, 10)
            if len(idx) == 0:
                continue
            ref = np.array([float(r["mulai_s"]) for r in rs if r["label"] not in NON_GERAK])
            if len(ref):
                per_clip[clip] = (ref, idx * 0.01, len(a) / 8000)
        if per_clip:
            obs = np.concatenate([[float(np.min(np.abs(on - t))) for t in ref]
                                  for ref, on, _ in per_clip.values()])
            rng = np.random.default_rng(19)
            med = []
            null_all = []      # simpan semua jarak null supaya porsi <=0,1/0,3 s bisa dicatat
            for _ in range(400):
                dd = []
                for ref, on, dur_c in per_clip.values():
                    sh = (ref + rng.uniform(0, dur_c)) % dur_c
                    dd += [float(np.min(np.abs(on - t))) for t in sh]
                null_all.append(dd)
                med.append(float(np.median(dd)))
            med = np.array(med)
            null_flat = np.concatenate(null_all)
            pv = float(np.mean(med <= float(np.median(obs))))
            laju = float(np.median([len(on) / d for _, on, d in per_clip.values()]))
            hasil["audio"] = {
                "onset_hop_ms": 10, "persentil": 97, "floor": 0.15,
                "kepadatan_onset_per_s": round(laju, 2), "n_klip": len(per_clip),
                "jarak_median_s": round(float(np.median(obs)), 3),
                "frac_le_0_1s": round(float(np.mean(obs <= 0.1)), 3),
                "frac_le_0_3s": round(float(np.mean(obs <= 0.3)), 3),
                "null_frac_le_0_1s": round(float(np.mean(null_flat <= 0.1)), 3),
                "null_frac_le_0_3s": round(float(np.mean(null_flat <= 0.3)), 3),
                "null_geser_sirkular_median_s": round(float(np.median(med)), 3),
                "null_p5_s": round(float(np.percentile(med, 5)), 3),
                "p_value": round(pv, 3),
                "putusan": ("tidak melokalisasi batas lebih baik dari pergeseran acak"
                            if pv > 0.05 else "melokalisasi batas"),
            }
            print("audio (%d klip, %.2f onset/s): jarak median %.3f s vs null geser %.3f s "
                  "(p5 %.3f); p=%.3f -> %s"
                  % (len(per_clip), laju, np.median(obs), np.median(med),
                     np.percentile(med, 5), pv, hasil["audio"]["putusan"]))

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(hasil, f, indent=1, ensure_ascii=False)
        print("json: %s" % args.json)
    return 0 if not galat else 1


if __name__ == "__main__":
    sys.exit(main())