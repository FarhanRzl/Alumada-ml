#!/usr/bin/env python
"""Stage 5 — quality flags per landmark (koordinat raw TIDAK diubah).

Prinsip (lanjutan Stage 3/4): raw dipertahankan. Cacat tidak diperbaiki
secara diam-diam (bukan filter, bukan interpolasi), melainkan DITANDAI agar
konsumen data (tahap fitur / model) bisa memutuskan: pakai, buang, atau
imputasi terkontrol.

Unit cacat = RUN (klaster kandidat berurutan pada satu klip x landmark),
bukan frame tunggal. Dasar terukur: anomali s03 left_elbow berbentuk satu run
35 frame (dev p50 12.8 px di dalam vs 0.9 px di luar, Stage 3). Frame dalam
run saling terkait — kalau satu anggota terbukti cacat di piksel, seluruh run
dicurigai dengan bobot yang sama.

Tingkat keyakinan sebagai KOLOM BOOLEAN terpisah (konsumen bisa membobot
sendiri). `quality_flag` hanya label ringkas dengan prioritas.

  tidak_terdeteksi  koordinat NaN / pose_detected != 1
  anomali           frame dalam run yang punya bukti PIKSEL keras:
                    minimal satu anggota run terbukti DI LUAR siluet
                    (validasi piksel Stage 3, candidate_pixel_validation.csv).
                    Verifikasi independen (stage5_verify_flags.py) memastikan
                    laju off-body di wilayah flag jauh di atas baseline.
  vis_rendah        visibility < 0.5 meski terdeteksi (tidak termasuk di atas)
  kandidat_lemah     kandidat Stage 3 tanpa bukti piksel (anggota run biasa)
  ok                sisanya

Semua ambang diambil dari keputusan terukur Stage 1-4; tidak ada ambang baru:
vis 0.5 = ambang laporan baseline; kandidat & run = spike_analysis Stage 3
(dev > max(6*sigma_MAD, 2 px), run_id/run_len per klip x landmark);
bukti piksel = candidate_pixel_validation.csv.

Pemakaian:
  python scripts/stage5_quality_flags.py \
    --csvs annotasi/exp/stage1_mode/pose_full_video.csv \
           annotasi/exp/stage1_mode/s01/pose_full_video.csv \
           annotasi/exp/stage1_mode/s03/pose_full_video.csv \
           annotasi/exp/stage1_mode/s04/pose_full_video.csv \
    --spikes annotasi/exp/stage3_temporal/spike_analysis.csv \
    --pixel annotasi/exp/stage3_temporal/candidate_pixel_validation.csv \
    --out annotasi/exp/stage5_flags
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

VIS_MIN = 0.5  # ambang visibility "dipercaya" (sama dgn laporan baseline)

# prioritas label (paling parah menang); kunci juga urutan kolom ringkasan
PRIORITY = ["tidak_terdeteksi", "anomali", "vis_rendah", "kandidat_lemah", "ok"]
BOOLS = ["flag_tidak_terdeteksi", "flag_anomali", "flag_vis_rendah", "flag_kandidat"]


def build_runs(sp, pv):
    """Per (klip, landmark, run_id): frame, ukuran, dan bukti keras.

    run_id Stage 3 dihitung PER klip x landmark sehingga TIDAK unik lintas
    klip — kunci wajib tiga kolom.
    """
    off_keys = set()
    if pv is not None and len(pv) and "di_dalam_siluet" in pv.columns:
        off = pv[~pv["di_dalam_siluet"].astype(bool)]
        off_keys = {(str(r.clip), r.landmark, int(r.frame)) for r in off.itertuples()}

    runs = {}
    for (clip, lm, rid), gg in sp.groupby([sp["klip"].astype(str), "landmark", "run_id"]):
        frames = sorted(int(f) for f in
                        pd.to_numeric(gg["frame"], errors="coerce").dropna())
        n_iso = int((gg["klasifikasi"] == "spike_terisolasi").sum())
        n_off = sum(1 for f in frames if (clip, lm, int(f)) in off_keys)
        # bukti keras WAJIB piksel. Keanggotaan kelas spike_terisolasi saja
        # TIDAK cukup: verifikasi independen (stage5_verify_flags.py)
        # menunjukkan wilayah flag berbasis kelas itu 0% off-body (mis.
        # s03 left_wrist f225-262: 0/37), sedangkan yang berbasis piksel
        # 20-34% vs kontrol <=5.7%.
        runs[(clip, lm, int(rid))] = dict(
            frames=frames, run_len=int(gg["run_len"].iloc[0]),
            n_iso=n_iso, n_off=n_off, keras=(n_off > 0))
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--spikes", required=True, help="spike_analysis.csv Stage 3")
    ap.add_argument("--pixel", default=None,
                    help="candidate_pixel_validation.csv Stage 3 (bukti piksel)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--landmarks", nargs="*",
                    default=["left_wrist", "right_wrist", "left_elbow",
                             "right_elbow", "left_shoulder", "right_shoulder"])
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    df = pd.concat([pd.read_csv(p) for p in args.csvs], ignore_index=True)
    df["clip"] = df["clip"].astype(str)

    sp = pd.read_csv(args.spikes)
    if "klip" not in sp.columns and "clip" in sp.columns:
        sp = sp.rename(columns={"clip": "klip"})
    sp["klip"] = sp["klip"].astype(str)

    pv = None
    if args.pixel and os.path.exists(args.pixel):
        pv = pd.read_csv(args.pixel)
        if "klip" in pv.columns:
            pv = pv.rename(columns={"klip": "clip"})
        pv["clip"] = pv["clip"].astype(str)
        if "klasifikasi" in pv.columns:  # buang baris baseline
            pv = pv[pv["klasifikasi"].notna()]

    runs = build_runs(sp, pv)
    frame_run = {}
    for (clip, lm, rid), r in runs.items():
        for f in r["frames"]:
            frame_run[(clip, lm, f)] = dict(
                run_id=rid, run_len=r["run_len"], n_off=r["n_off"],
                n_iso=r["n_iso"], keras=r["keras"])

    rows = []
    for clip, g in df.groupby("clip", sort=False):
        g = g.sort_values("frame").reset_index(drop=True)
        for lm in args.landmarks:
            if f"{lm}_x" not in g.columns:
                continue
            x = pd.to_numeric(g[f"{lm}_x"], errors="coerce").to_numpy(float)
            y = pd.to_numeric(g[f"{lm}_y"], errors="coerce").to_numpy(float)
            v = pd.to_numeric(g[f"{lm}_v"], errors="coerce").to_numpy(float)
            det = pd.to_numeric(g["pose_detected"], errors="coerce").to_numpy(float)
            for i in range(len(g)):
                f = int(g["frame"].iloc[i])
                detected = bool(det[i] == 1 and np.isfinite(x[i]) and np.isfinite(y[i]))
                vis_rendah = detected and not (np.isfinite(v[i]) and v[i] >= VIS_MIN)
                ri = frame_run.get((clip, lm, f))
                keras = bool(ri and ri["keras"])
                rec = {
                    "klip": clip, "landmark": lm, "frame": f,
                    "flag_tidak_terdeteksi": int(not detected),
                    "flag_anomali": int(keras),
                    "flag_vis_rendah": int(vis_rendah),
                    "flag_kandidat": int(ri is not None and not keras),
                    "run_id": ri["run_id"] if ri else 0,
                    "run_len": ri["run_len"] if ri else 0,
                    "run_n_offbody": ri["n_off"] if ri else 0,
                    "run_n_terisolasi": ri["n_iso"] if ri else 0,
                }
                for lab, b in zip(PRIORITY, BOOLS):
                    if rec[b]:
                        rec["quality_flag"] = lab
                        break
                else:
                    rec["quality_flag"] = "ok"
                rows.append(rec)

    fl = pd.DataFrame(rows)
    fl.to_csv(os.path.join(args.out, "quality_flags.csv"), index=False)

    summ = (fl.groupby(["klip", "landmark"])["quality_flag"]
              .value_counts().unstack(fill_value=0)
              .reindex(columns=PRIORITY, fill_value=0))
    summ.to_csv(os.path.join(args.out, "quality_summary.csv"))

    keras_runs = [
        {"klip": c, "landmark": l, "run_id": rid, "run_len": r["run_len"],
         "n_offbody": r["n_off"], "n_terisolasi": r["n_iso"],
         "frame_awal": r["frames"][0] if r["frames"] else None,
         "frame_akhir": r["frames"][-1] if r["frames"] else None}
        for (c, l, rid), r in sorted(runs.items()) if r["keras"]]

    with open(os.path.join(args.out, "quality_report.json"), "w") as f:
        json.dump({
            "ambang": {"vis_min": VIS_MIN},
            "sumber_bukti": [
                "kandidat & run: spike_analysis.csv Stage 3 (dev > max(6*sigma_MAD, 2 px))",
                "bukti piksel: candidate_pixel_validation.csv (kolom di_dalam_siluet)",
                "spike_terisolasi: kelas off-body 15.2% vs baseline <=1.1% (Stage 3)",
            ],
            "n_rows": len(fl),
            "label_counts": {k: int((fl["quality_flag"] == k).sum()) for k in PRIORITY},
            "label_pct": {k: round(100 * float((fl["quality_flag"] == k).mean()), 3)
                          for k in PRIORITY},
            "n_run_total": len(runs),
            "n_run_keras": len(keras_runs),
            "run_keras": keras_runs,
            "catatan": [
                "koordinat raw TIDAK diubah — hanya flag",
                "unit cacat = run (klaster); bukti keras dipropagasi ke seluruh run",
                "run_id dihitung per klip x landmark (tidak unik lintas klip)",
            ],
        }, f, indent=2, ensure_ascii=False)

    print("== ringkasan flag (frame x landmark) ==")
    print(summ.to_string())
    print("\nlabel (semua klip, %d baris):" % len(fl))
    for k in PRIORITY:
        n = int((fl["quality_flag"] == k).sum())
        print(f"  {k:18s} {n:6d}  ({100 * n / len(fl):.2f}%)")
    print(f"\nrun total {len(runs)} | run berbukti keras {len(keras_runs)}")
    for r in sorted(keras_runs, key=lambda r: -r["run_len"]):
        print(f"  {r['klip']} {r['landmark']:15s} run {r['run_id']:3d} "
              f"len {r['run_len']:3d} off {r['n_offbody']:2d} iso {r['n_terisolasi']:2d} "
              f"f{r['frame_awal']}-{r['frame_akhir']}")
    print("\nditulis:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
