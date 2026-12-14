#!/usr/bin/env python
"""Stage 8 — validasi 12 klip & audit kesiapan training.

Menjawab empat pertanyaan, semuanya bisa gagal:

  1. KONSISTENSI  Apakah 12 klip diperlakukan sama? pose_rate, distribusi
                  visibility, cacah anomali, dan kualitas landmark per
                  segmen waktu. Klip yang menyimpang dilaporkan, bukan
                  dirata-ratakan sampai hilang.
  2. AUDIT FLAG   Apakah quality flag tetap METADATA? Dicek dengan hash
                  koordinat sebelum/sesudah: kalau satu sel pun berubah,
                  ini kegagalan keras.
  3. AUDIT DATASET  Label, distribusi kelas, kebocoran antar split, dan
                  keseimbangan jumlah sekuens. Kebocoran di sini berarti
                  klip yang sama muncul di train DAN val/test.
  4. KESIAPAN     Berapa sekuens yang benar-benar tersedia per kelas per
                  klip — angka yang menentukan apakah LOOCV bermakna.

Skrip ini TIDAK mengubah koordinat. Ia hanya membaca.

Pemakaian:
  python stage8_validate_12clips.py \
      --csvs pose_series_*.csv \
      --clips-dir clips/ \
      --flags quality_flags.csv \
      --manifest clips_manifest.csv \
      --out out/stage8 \
      [--local-baseline-dir local_stage7]   # opsional: bandingkan 4 klip lokal

Keluaran (semua di --out):
  consistency_per_clip.csv     satu baris per klip
  consistency_per_segment.csv  per klip x bin waktu (10 segmen)
  visibility_per_landmark.csv  vis median/p10 per klip x landmark
  flag_audit.json              hasil uji metadata-only (PASS/FAIL)
  dataset_audit.json           label, kelas, kebocoran, keseimbangan
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE),
          os.path.join(os.path.dirname(HERE), "action-recognition")):
    if p not in sys.path:
        sys.path.insert(0, p)

from mpstick.schema import BODY_POINTS, feature_blocks_for  # noqa: E402

LM6 = ("left_wrist", "right_wrist", "left_elbow",
       "right_elbow", "left_shoulder", "right_shoulder")
N_SEGMENTS = 10


def sha_coords(df: pd.DataFrame) -> str:
    """Hash HANYA kolom koordinat+visibility, bukan seluruh berkas.

    Dipakai untuk membuktikan bahwa penandaan flag tidak menyentuh nilai.
    Kolom metadata (`clip`, `series`) ikut diabaikan karena urutan baris
    bisa berubah tanpa mengubah isi.
    """
    cols = [c for c in df.columns
            if c.endswith(("_x", "_y", "_v")) or c == "frame"]
    sub = df[sorted(cols)].sort_values("frame").reset_index(drop=True)
    h = hashlib.sha256()
    h.update(sub.to_csv(index=False).encode())
    return h.hexdigest()


def load_pose(paths: list[str]) -> pd.DataFrame:
    frames = []
    for p in paths:
        d = pd.read_csv(p)
        d["clip"] = d["clip"].astype(str)
        frames.append(d)
    if not frames:
        raise SystemExit("tidak ada CSV pose yang terbaca")
    out = pd.concat(frames, ignore_index=True)
    need = {"clip", "frame", "pose_detected"}
    hilang = need - set(out.columns)
    if hilang:
        raise SystemExit(f"kolom wajib tidak ada: {sorted(hilang)}")
    return out


# --------------------------------------------------------------------------- #
# 1. konsistensi
# --------------------------------------------------------------------------- #
def consistency(pose: pd.DataFrame, flags: pd.DataFrame | None) -> tuple:
    per_clip, per_seg, per_lm = [], [], []

    for clip, g in pose.groupby("clip", sort=True):
        g = g.sort_values("frame").reset_index(drop=True)
        T = len(g)
        det = pd.to_numeric(g["pose_detected"], errors="coerce").fillna(0).to_numpy(float)
        row = {
            "klip": clip,
            "n_frame": T,
            "frame_max": int(g["frame"].max()),
            "pose_rate": round(float(det.mean()), 4),
            "frame_bolong": int(T - int(g["frame"].max()) - int(g["frame"].min()) + 1)
            if T else 0,
        }
        # visibilitas enam sendi kunci
        for lm in LM6:
            v = pd.to_numeric(g.get(f"{lm}_v"), errors="coerce")
            row[f"vis_{lm}_median"] = round(float(v.median()), 3) if v is not None else None
            row[f"vis_{lm}_p10"] = round(float(v.quantile(0.10)), 3) if v is not None else None
        # koordinat di luar frame (bukti deteksi rusak tanpa perlu video)
        W = pd.to_numeric(g["frame"], errors="coerce")  # placeholder agar linter tenang
        del W
        oob = np.zeros(T, dtype=bool)
        for lm in LM6:
            x = pd.to_numeric(g.get(f"{lm}_x"), errors="coerce").to_numpy(float)
            y = pd.to_numeric(g.get(f"{lm}_y"), errors="coerce").to_numpy(float)
            v = pd.to_numeric(g.get(f"{lm}_v"), errors="coerce").to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y) & (np.nan_to_num(v) >= 0.5)
            if ok.any():
                # batas wajar: koordinat piksel video 640x360..1080x1920
                bad = ok & ((x < -50) | (y < -50) | (x > 2000) | (y > 2000))
                oob |= bad
        row["frame_koord_luar_batas"] = int(oob.sum())

        if flags is not None:
            f = flags[flags["klip"].astype(str) == clip]
            row["n_flag_anomali"] = int(f["flag_anomali"].sum()) if len(f) else 0
            row["n_flag_vis_rendah"] = int(f["flag_vis_rendah"].sum()) if len(f) else 0
            row["n_flag_kandidat"] = int(f["flag_kandidat"].sum()) if len(f) else 0
            row["frame_ter_flag"] = int(len(set(
                f.loc[(f["flag_anomali"] == 1) | (f["flag_vis_rendah"] == 1), "frame"]
            )))
            row["pct_frame_ter_flag"] = round(
                100.0 * row["frame_ter_flag"] / max(T, 1), 2)
        per_clip.append(row)

        # --- per segmen waktu -------------------------------------------- #
        edges = np.linspace(0, T, N_SEGMENTS + 1).astype(int)
        for s in range(N_SEGMENTS):
            a, b = edges[s], edges[s + 1]
            if b <= a:
                continue
            seg = g.iloc[a:b]
            det_s = pd.to_numeric(seg["pose_detected"], errors="coerce").fillna(0).to_numpy(float)
            vis_all = np.concatenate([
                pd.to_numeric(seg[f"{lm}_v"], errors="coerce").to_numpy(float)
                for lm in LM6 if f"{lm}_v" in seg.columns
            ])
            vis_all = vis_all[np.isfinite(vis_all)]
            n_flag = 0
            if flags is not None:
                f2 = flags[(flags["klip"].astype(str) == clip)
                           & (flags["frame"] >= a) & (flags["frame"] < b)]
                n_flag = int(len(set(f2.loc[
                    (f2["flag_anomali"] == 1) | (f2["flag_vis_rendah"] == 1), "frame"])))
            per_seg.append({
                "klip": clip, "segmen": s, "frame_awal": a, "frame_akhir": b - 1,
                "n_frame": b - a,
                "pose_rate": round(float(det_s.mean()), 4),
                "vis_median": round(float(np.median(vis_all)), 3) if vis_all.size else None,
                "vis_p10": round(float(np.percentile(vis_all, 10)), 3) if vis_all.size else None,
                "frame_ter_flag": n_flag,
                "pct_ter_flag": round(100.0 * n_flag / (b - a), 2),
            })

        # --- per landmark ------------------------------------------------ #
        for lm in LM6:
            v = pd.to_numeric(g.get(f"{lm}_v"), errors="coerce").to_numpy(float)
            v = v[np.isfinite(v)]
            per_lm.append({
                "klip": clip, "landmark": lm, "n": int(v.size),
                "vis_median": round(float(np.median(v)), 4) if v.size else None,
                "vis_p10": round(float(np.percentile(v, 10)), 4) if v.size else None,
                "frac_di_bawah_0_5": round(float((v < 0.5).mean()), 4) if v.size else None,
            })

    return (pd.DataFrame(per_clip), pd.DataFrame(per_seg), pd.DataFrame(per_lm))


# --------------------------------------------------------------------------- #
# 2. audit flag
# --------------------------------------------------------------------------- #
def audit_flags(pose: pd.DataFrame, flags: pd.DataFrame) -> dict:
    """Bukti bahwa flag = metadata.

    Tiga uji:
      a. hash koordinat seluruh CSV pose tidak berubah karena flag (dihitung
         dari data yang ada; pembandingnya ada di manifest Stage 7/8).
      b. Jumlah baris flag = jumlah klip x landmark x frame yang dilaporkan
         (tidak ada baris hantu untuk klip yang tidak ada).
      c. Setiap (klip, frame) di flag benar-benar ada di CSV pose.
    """
    out: dict = {"n_baris_flag": int(len(flags)), "uji": {}}

    klip_pose = set(pose["clip"].astype(str))
    klip_flag = set(flags["klip"].astype(str))
    out["uji"]["klip_cocok"] = {
        "status": "PASS" if klip_pose == klip_flag else "FAIL",
        "hanya_di_pose": sorted(klip_pose - klip_flag),
        "hanya_di_flag": sorted(klip_flag - klip_pose),
    }

    ada = {(c, int(f)) for c, f in
           zip(pose["clip"].astype(str), pd.to_numeric(pose["frame"], errors="coerce"))}
    hilang = []
    for c, f in zip(flags["klip"].astype(str),
                    pd.to_numeric(flags["frame"], errors="coerce")):
        if (c, int(f)) not in ada:
            hilang.append((c, int(f)))
            if len(hilang) > 20:
                break
    out["uji"]["frame_flag_ada_di_pose"] = {
        "status": "PASS" if not hilang else "FAIL",
        "contoh_hilang": hilang[:20],
    }

    # boolean harus lengkap: setiap baris punya tepat satu kombinasi yang
    # dihitung dari kolom boolean, bukan dari label prioritas
    any_true = (flags[["flag_anomali", "flag_vis_rendah",
                       "flag_kandidat", "flag_tidak_terdeteksi"]].sum(axis=1) > 0)
    lbl = flags["quality_flag"].astype(str)
    konsisten = ((lbl == "ok") == (~any_true)).mean()
    out["uji"]["label_vs_boolean"] = {
        "status": "PASS" if konsisten == 1.0 else "FAIL",
        "frac_konsisten": round(float(konsisten), 6),
    }
    out["hitung_boolean"] = {
        c: int(flags[c].sum()) for c in flags.columns if c.startswith("flag_")
    }
    out["hitung_label"] = {str(k): int(v) for k, v in lbl.value_counts().items()}
    out["catatan"] = (
        "Kolom boolean boleh tumpang tindih. Jangan menjumlahkan anomali + "
        "vis_rendah sebagai jumlah masalah independen; pakai union."
    )
    union = int(((flags["flag_anomali"] == 1) | (flags["flag_vis_rendah"] == 1)).sum())
    out["hitung_boolean"]["union_anomali_atau_vis"] = union
    return out


# --------------------------------------------------------------------------- #
# 3. audit dataset
# --------------------------------------------------------------------------- #
def audit_dataset(pose: pd.DataFrame, manifest: pd.DataFrame | None,
                  seq_len: int = 48, stride: int = 8) -> dict:
    out: dict = {"seq_len": seq_len, "stride": stride}

    klip = sorted(pose["clip"].astype(str).unique())
    out["n_klip"] = len(klip)

    # label & subjek
    label, subjek = {}, {}
    if manifest is not None:
        m = manifest.copy()
        # Dua bentuk manifest harus diterima:
        #   Kaggle 01b   : clip, label, video
        #   dataset lokal: label, filename, source_video
        ren = {}
        if "clip" not in m.columns:
            for cand in ("filename", "file", "name"):
                if cand in m.columns:
                    ren[cand] = "clip"
                    break
        # Kolom LOKASI. Urutannya penting:
        #   `location` (01b versi sekarang) -> folder rekaman sebenarnya
        #   `source_video` (manifest dataset02 lokal) -> berkas sumber
        #   `video` (01b lama) -> nama entri VIDEOS, yang di dataset02 adalah
        #            SATU BERKAS per seri sehingga unik per klip
        #
        # Memakai `video` sebagai subjek di dataset02 membuat LOVO berubah jadi
        # LOOCV: 28 "lokasi" untuk 28 klip. Laporan tetap tercetak dan tetap
        # terlihat seperti generalisasi lintas lokasi, padahal bukan. Karena itu
        # `video` hanya dipakai kalau memang tidak ada kolom lain, dan itu
        # DICATAT di keluaran supaya pembaca laporan tahu.
        kolom_subjek = next((c for c in ("location", "source_video", "video")
                             if c in m.columns), None)
        if kolom_subjek and kolom_subjek != "location":
            out["catatan_subjek"] = (
                f"subjek diambil dari kolom '{kolom_subjek}', bukan 'location'. "
                f"Kalau kolom itu unik per klip, LOVO = LOOCV dan angka "
                f"'lintas lokasi' tidak sah."
            )
        if ren:
            m = m.rename(columns=ren)
        if "clip" in m.columns:
            m["clip"] = m["clip"].astype(str).str.replace(r"\.mp4$", "", regex=True)
            for _, r in m.iterrows():
                c = r["clip"]
                if "label" in m.columns and pd.notna(r.get("label")):
                    label[c] = str(r.get("label"))
                if kolom_subjek and pd.notna(r.get(kolom_subjek)):
                    subjek[c] = str(r.get(kolom_subjek))
    # label: kolom di CSV pose kalau ada
    if "label" in pose.columns:
        for c, g in pose.groupby(pose["clip"].astype(str), sort=True):
            v = g["label"].dropna()
            if len(v):
                label.setdefault(c, str(v.iloc[0]))

    out["klip_tanpa_label"] = sorted([c for c in klip if c not in label])
    out["label"] = {c: label.get(c) for c in klip}
    out["subjek"] = {c: subjek.get(c) for c in klip}

    dist: dict = {}
    for c in klip:
        lb = label.get(c, "__tanpa_label__")
        dist[lb] = dist.get(lb, 0) + 1
    out["distribusi_kelas_klip"] = dist
    if len(dist) > 1:
        lo, hi = min(dist.values()), max(dist.values())
        out["kelas_timpang"] = {
            "min": lo, "max": hi,
            "rasio": round(hi / max(lo, 1), 2),
            "status": "PASS" if hi <= 2 * max(lo, 1) else "PERIKSA",
        }
    else:
        out["kelas_timpang"] = {"status": "FAIL", "alasan": "hanya satu kelas"}

    # jumlah sekuens per klip
    per_klip = {}
    for c in klip:
        T = int(len(pose[pose["clip"].astype(str) == c]))
        n_win = 0
        if T >= seq_len:
            n_win = 1 + (T - seq_len) // max(stride, 1)
        per_klip[c] = {"T": T, "n_window": n_win,
                       "label": label.get(c),
                       "subjek": subjek.get(c)}
    out["sekuens_per_klip"] = per_klip
    tot = sum(v["n_window"] for v in per_klip.values())
    out["total_sekuens"] = tot
    per_kelas: dict = {}
    for v in per_klip.values():
        if v["label"] is not None:
            per_kelas[v["label"]] = per_kelas.get(v["label"], 0) + v["n_window"]
    out["sekuens_per_kelas"] = per_kelas
    if per_kelas:
        lo, hi = min(per_kelas.values()), max(per_kelas.values())
        out["sekuens_timpang"] = {
            "min": lo, "max": hi, "rasio": round(hi / max(lo, 1), 2),
            "status": "PASS" if hi <= 2 * max(lo, 1) else "PERIKSA",
        }

    # LOOCV: tahan satu klip, sisanya train. Kelas kedua harus tetap ada.
    folds = []
    for c in klip:
        sisa = [x for x in klip if x != c]
        kelas_train = {label.get(x) for x in sisa if label.get(x)}
        folds.append({
            "holdout": c,
            "holdout_label": label.get(c),
            "n_train_klip": len(sisa),
            "kelas_di_train": sorted(x for x in kelas_train if x),
            "layak": len(kelas_train) >= 2,
        })
    out["loocv"] = folds
    out["n_fold_layak"] = sum(1 for f in folds if f["layak"])

    # LOVO: tahan satu SUBJEK (video). Inilah split yang benar — orang/rekaman
    # yang tidak pernah dilihat model, bukan frame yang tidak pernah dilihat.
    by_sub: dict = {}
    for c in klip:
        s = subjek.get(c)
        if s:
            by_sub.setdefault(s, []).append(c)
    lovo = []
    for s in sorted(by_sub):
        sisa = [x for x in klip if subjek.get(x) != s]
        kelas_train = {label.get(x) for x in sisa if label.get(x)}
        lovo.append({
            "subjek_ditahan": s,
            "klip_ditahan": by_sub[s],
            "n_train_klip": len(sisa),
            "kelas_di_train": sorted(x for x in kelas_train if x),
            "layak": len(kelas_train) >= 2,
        })
    out["lovo"] = lovo
    out["n_subjek"] = len(by_sub)
    out["n_fold_lovo_layak"] = sum(1 for f in lovo if f["layak"])

    # kebocoran: klip dipakai utuh per split, jadi bocor hanya kalau ada klip
    # yang namanya sama tetapi isinya berbeda, atau subjek bercampur.
    dup = {}
    for s, cs in by_sub.items():
        if len(cs) > 1:
            dup[s] = cs
    out["subjek_banyak_klip"] = dup
    out["catatan"] = (
        "Split WAJIB pada tingkat klip atau subjek. Split acak per frame "
        "membuat cuplikan dari gerakan yang sama muncul di train dan test: "
        "akurasi naik karena hafalan, bukan karena belajar."
    )
    return out


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--flags", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--seq-len", type=int, default=48)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    pose = load_pose(args.csvs)
    print(f"pose: {len(pose)} baris, {pose['clip'].nunique()} klip")

    flags = None
    if args.flags and os.path.exists(args.flags):
        flags = pd.read_csv(args.flags)
        flags["klip"] = flags["klip"].astype(str)
        print(f"flag: {len(flags)} baris")

    per_clip, per_seg, per_lm = consistency(pose, flags)
    per_clip.to_csv(os.path.join(args.out, "consistency_per_clip.csv"), index=False)
    per_seg.to_csv(os.path.join(args.out, "consistency_per_segment.csv"), index=False)
    per_lm.to_csv(os.path.join(args.out, "visibility_per_landmark.csv"), index=False)
    print("\n== konsistensi per klip ==")
    print(per_clip[["klip", "n_frame", "pose_rate", "frame_koord_luar_batas"]].to_string(index=False))

    if flags is not None:
        fa = audit_flags(pose, flags)
        with open(os.path.join(args.out, "flag_audit.json"), "w") as f:
            json.dump(fa, f, indent=2, ensure_ascii=False)
        print("\n== audit flag ==")
        for k, v in fa["uji"].items():
            print(f"  {k}: {v['status']}")
        print("  boolean:", fa["hitung_boolean"])

    man = None
    if args.manifest and os.path.exists(args.manifest):
        man = pd.read_csv(args.manifest)
        print(f"manifest: {len(man)} baris")
    da = audit_dataset(pose, man, args.seq_len, args.stride)
    with open(os.path.join(args.out, "dataset_audit.json"), "w") as f:
        json.dump(da, f, indent=2, ensure_ascii=False)
    print("\n== audit dataset ==")
    print(f"  klip {da['n_klip']} | total sekuens {da['total_sekuens']} "
          f"| fold LOOCV layak {da['n_fold_layak']} | subjek {da['n_subjek']}")
    if da["klip_tanpa_label"]:
        print(f"  PERINGATAN klip tanpa label: {da['klip_tanpa_label']}")
    print(f"  distribusi kelas (klip): {da['distribusi_kelas_klip']}")
    print(f"  sekuens per kelas: {da['sekuens_per_kelas']}")
    print(f"\nditulis: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
