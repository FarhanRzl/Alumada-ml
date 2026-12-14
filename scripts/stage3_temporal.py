#!/usr/bin/env python
"""Stage 3 — analisis temporal CSV pose (data mentah, tidak mengubah apa pun).

Membedakan empat fenomena pada lintasan landmark, bukan menggabungkannya
dalam satu angka "jitter":

  A. gerakan normal  — perubahan koordinat berkelanjutan
  B. gerakan cepat   — perpindahan besar dalam rangkaian yang masuk akal
  C. jitter          — perubahan kecil tak stabil saat landmark relatif diam
  D. spike/tracking  — lonjakan tak wajar pada satu titik lokal, bertentangan
                       dengan lintasan sekitarnya dan/atau visibility rendah

KONVENSI INDEKS (eksplisit — sumber bug di revisi pertama)
---------------------------------------------------------
Semua besaran LANGKAH (step) bersifat MAJU: step[i] = |p[i+1] - p[i]|.
Semua array panjang n = jumlah frame, NaN bila tak terdefinisi, berpusat pada
indeks FRAME (bukan indeks perbedaan), sehingga baris CSV untuk frame f selalu
memakai koordinat frame f:

    step[i] = |p[i+1] - p[i]|                          frame i -> i+1
    dt[i]   = t[i+1] - t[i]
    v[i]    = step[i] / dt[i]                           px/detik
    a[i]    = (v[i] - v[i-1]) / (0.5*(dt[i] + dt[i-1])) berpusat di frame i
    dev[i]  = |p[i+1] - 0.5*(p[i] + p[i+2])|            simpangan dari garis
                                                        lurus lokal
    net[i]  = |p[i+2] - p[i]|                           perpindahan bersih
    coh[i]  = cos sudut antara step i dan step i+1       berlanjut vs balik
    ret[i]  = net[i] / (step[i] + step[i+1])             ~1 lurus, ~0 balik
    vis_pair[i] = min(vis[i], vis[i+1])                  visibilitas berpasangan

`frame` = indeks FRAME AWAL langkah; `landing_frame` = frame i+1.

SKALA / AMBANG
--------------
    dev_sigma_scale = 1.4826 * MAD(dev) per klip x landmark (noise lokal)
    dev_sigma[i]    = dev[i] / dev_sigma_scale
    isolation[i]    = dev[i] / median_step   (rasio; TIDAK dibatasi 1.0)

Kandidat spike (kriteria keras):
    dev > --k-sigma * scale  DAN  dev > --abs-floor (px)
    DAN ret < --return-frac (benar-benar berbalik)
    DAN vis_pair >= --vis-threshold  DAN bukan pergeseran kaku seluruh tubuh

Pembeda pendukung (bukan syarat keras): koherensi, gerakan induk (elbow),
gerakan pinggul, jumlah landmark yang ikut melonjak, uji kekakuan.

CATATAN REVISI (bug yang diperbaiki dari revisi pertama)
--------------------------------------------------------
1. `isolation` lama = dev / (0.5*(step_i + step_{i+1})). Menurut ketaksamaan
   segitiga, |p_{i+1} - mid(p_i,p_{i+2})| = |step_i - step_{i+1}| / 2, sehingga
   rasio itu SELALU <= 1.0. Akibatnya kriteria keras (isolation > 1.0) TIDAK
   PERNAH menyala dan kesimpulan "tidak ada spike keras" adalah artefak rumus.
   Denom diganti median_step -> rasio bermakna (bisa > 1).
2. Koherensi/momen dihitung dari indeks diblet -> bergeser satu frame.
   Kini semua seri berpusat pada indeks frame.
3. Akselerasi lama memakai a[i-1] untuk seluruh (i, i+1) -> label salah 1 dan
   frame terakhir selalu kosong. Kini berpusat dan kronologis.
4. `monoton` dihitung tapi tak pernah dipakai; dt negatif menghasilkan
   kecepatan negatif tanpa peringatan. Kini divalidasi + fallback ke frame/fps.
5. `t` diasumsikan benar. Kini divergensi t vs frame/fps diukur & dilaporkan.
6. Visibility lama memakai vis[i] untuk langkah i->i+1 (bukan min). Kini
   vis_pair = min dua ujung; langkah ber-vis rendah DILAPORKAN, tidak dibuang.
7. Jitter lama punya ambang "diam" tanpa dasar noise absolut. Kini memakai
   rumus eksplisit (maks langkah tetangga <= faktor x median), plus
   noise_floor_px dari bahu (referensi landmark yang tidak di-drill).
8. Missing streak: durasi dari fps, tahan bila dt tidak tersedia.
9. `main()` memakai global `out_rows_metric` yang tak didefinisikan di scope
   modul — skrip crash. Kini semua state lokal/eksplisit.
10. Referensi pinggul/bahu memakai nan_to_num (missing -> 0) sehingga
    memalsukan "tubuh diam". Kini nan-aware.

Keluaran (direktori --out):
  temporal_metrics.csv        per frame: koordinat, step, v, a, dev, net, ret, coh
  velocity_analysis.csv       persentil velocity + konteks per klip x landmark
  acceleration_analysis.csv   persentil akselerasi per klip x landmark
  jitter_analysis.csv         jitter px + n_quiet + noise_floor per klip x landmark
  spike_analysis.csv          kandidat + seluruh bukti + klasifikasi
  spike_frames_for_review.csv daftar frame untuk validasi visual
  missing_streak_analysis.csv run frame tanpa koordinat per landmark
  visibility_vs_spike.csv     kandidat pada vis rendah atau tidak
  temporal_report.json        ringkasan + ambang + integritas timestamp
  plots/*.png                 velocity, akselerasi, lintasan, vis

Jalankan `--self-test` untuk memverifikasi detektor pada data sintetis.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

WATCH = ("left_wrist", "right_wrist", "left_elbow", "right_elbow",
         "left_shoulder", "right_shoulder")
REF_EXTRA = ("left_hip", "right_hip")
ALL_JOINTS = ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
              "left_wrist", "right_wrist", "left_hip", "right_hip",
              "left_knee", "right_knee", "left_ankle", "right_ankle")
PARENT = {"left_wrist": "left_elbow", "right_wrist": "right_elbow",
          "left_elbow": "left_shoulder", "right_elbow": "right_shoulder"}


# --------------------------------------------------------------------------- #
# util
# --------------------------------------------------------------------------- #
def _col(df, name):
    if f"{name}_x" not in df.columns:
        return None
    x = pd.to_numeric(df[f"{name}_x"], errors="coerce").to_numpy(float)
    y = pd.to_numeric(df[f"{name}_y"], errors="coerce").to_numpy(float)
    v = (pd.to_numeric(df[f"{name}_v"], errors="coerce").to_numpy(float)
         if f"{name}_v" in df.columns else np.full(len(df), np.nan))
    return x, y, v


def robust_sigma(a):
    """Skala noise tahan-outlier: 1.4826 * MAD."""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size < 3:
        return np.nan
    return 1.4826 * float(np.median(np.abs(a - np.median(a))))


def fmt(a, nd=2):
    try:
        return round(float(a), nd) if a is not None and np.isfinite(a) else None
    except (TypeError, ValueError):
        return None


def describe(arr, nd=2):
    arr = np.asarray(arr, float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0}
    return {"n": int(arr.size),
            "p50": round(float(np.percentile(arr, 50)), nd),
            "p90": round(float(np.percentile(arr, 90)), nd),
            "p95": round(float(np.percentile(arr, 95)), nd),
            "p99": round(float(np.percentile(arr, 99)), nd),
            "max": round(float(arr.max()), nd)}


def geometry(x, y):
    """Seri geometri panjang n, berpusat pada indeks frame (lihat docstring)."""
    n = len(x)
    nan = np.full(n, np.nan)
    step = nan.copy()
    if n > 1:
        step[:-1] = np.hypot(np.diff(x), np.diff(y))
    net = nan.copy()
    if n > 2:
        net[:-2] = np.hypot(x[2:] - x[:-2], y[2:] - y[:-2])
    dev = nan.copy()
    if n > 2:
        dev[:-2] = np.linalg.norm(
            np.c_[x[1:-1] - 0.5 * (x[:-2] + x[2:]),
                  y[1:-1] - 0.5 * (y[:-2] + y[2:])], axis=1)
    coh = nan.copy()
    if n > 2:
        v1 = np.c_[x[1:-1] - x[:-2], y[1:-1] - y[:-2]]
        v2 = np.c_[x[2:] - x[1:-1], y[2:] - y[1:-1]]
        n1 = np.linalg.norm(v1, axis=1)
        n2 = np.linalg.norm(v2, axis=1)
        ok = (n1 > 1e-6) & (n2 > 1e-6)
        c = np.full(len(n1), np.nan)
        c[ok] = (v1[ok] * v2[ok]).sum(1) / (n1[ok] * n2[ok])
        coh[:-2] = c
    return step, net, dev, coh


def parent_step(tracks, name, i):
    p = PARENT.get(name)
    if not p or p not in tracks:
        return np.nan
    x, y, _ = tracks[p]
    if i + 1 >= len(x) or not (np.isfinite(x[i]) and np.isfinite(x[i + 1])):
        return np.nan
    return float(np.hypot(x[i + 1] - x[i], y[i + 1] - y[i]))


# --------------------------------------------------------------------------- #
# integritas klip
# --------------------------------------------------------------------------- #
def clip_integrity(g, vis_threshold):
    fr = pd.to_numeric(g["frame"], errors="coerce").to_numpy(float)
    t = pd.to_numeric(g["t"], errors="coerce").to_numpy(float)
    n = len(g)

    frames_contig = bool(n > 1 and np.all(np.diff(fr) == 1))
    frame_starts_zero = bool(fr.size and fr[0] == 0)

    raw_dt = np.diff(t) if n > 1 else np.array([])
    dt_pos = raw_dt[raw_dt > 1e-4] if raw_dt.size else np.array([])
    t_monotonic = bool(raw_dt.size and np.all(raw_dt > 0))
    n_dt_nonpos = int((raw_dt <= 1e-4).sum()) if raw_dt.size else 0

    fps = float(1.0 / np.median(dt_pos)) if dt_pos.size else np.nan
    if not np.isfinite(fps) and n > 1:
        fps = 30.0  # fallback terakhir; ditandai di laporan

    t_dev_max = np.nan
    if np.isfinite(fps) and fps > 0:
        t_dev_max = float(np.nanmax(np.abs(t - fr / fps)))

    # dt final: pakai kolom t bila sehat; kalau tidak, turunkan dari frame/fps
    if n > 1 and t_monotonic and np.isfinite(dt_pos).all():
        dt = raw_dt.astype(float)
        dt_source = "kolom_t"
    else:
        dt = np.full(n - 1, 1.0 / fps)
        dt_source = "frame_fps"

    vis_ok = {}
    for name in WATCH:
        c = _col(g, name)
        if c is not None:
            vis_ok[name] = round(float(np.nanmean(np.nan_to_num(c[2], nan=0.0)
                                                  >= vis_threshold)), 4)

    info = {"n_frame": int(n), "frame_contiguous": frames_contig,
            "frame_starts_zero": frame_starts_zero, "t_monotonic": t_monotonic,
            "n_dt_nonpos": n_dt_nonpos, "fps": fmt(fps, 3), "dt_source": dt_source,
            "t_vs_frame_max_dev_s": fmt(t_dev_max, 5), "vis_ok_frac": vis_ok}
    return info, dt, fr, t


def rigidity_at(g, b_idx, joints, min_step):
    """Uji kekakuan lonjakan yang MASUK ke frame b_idx (yaitu p[b]-p[b-1]).

    Kembalikan (residual_maks_setelah_buang_translasi, n_landmark_bergerak).
    Residual kecil = semua landmark bergerak bersama (kaku / kamera-subjek);
    residual besar = satu landmark lepas dari yang lain (spike lokal)."""
    moves = []
    for j in joints:
        c = _col(g, j)
        if c is None:
            continue
        x, y = c[0], c[1]
        a, b = b_idx - 1, b_idx
        if a < 0 or b >= len(x):
            continue
        if not (np.isfinite(x[a]) and np.isfinite(x[b])):
            continue
        moves.append([x[b] - x[a], y[b] - y[a]])
    if not moves:
        return np.nan, 0
    mv = np.asarray(moves, float)
    mag = np.linalg.norm(mv, axis=1)
    n_friends = int((mag > min_step).sum())
    if n_friends == 0:
        return float(np.max(mag)), 0
    mean_v = mv[mag > min_step].mean(axis=0)
    return float(np.max(np.linalg.norm(mv - mean_v, axis=1))), n_friends


# --------------------------------------------------------------------------- #
# analisis satu klip
# --------------------------------------------------------------------------- #
def analyze_clip(g, clip, args, metrics_rows, summary_rows, spike_rows, streak_rows):
    n = len(g)
    frame_h = float(g["frame_h"].iloc[0])
    frame_w = float(g["frame_w"].iloc[0])
    info, dt, fr, t = clip_integrity(g, args.vis_threshold)

    names = set(WATCH) | set(REF_EXTRA) | set(ALL_JOINTS)
    tracks = {}
    for nm in names:
        c = _col(g, nm)
        if c is not None:
            tracks[nm] = c

    # --- gerakan tubuh (bahu) & pinggul, nan-aware -------------------------- #
    def mean_track(nms):
        ax = np.zeros(n); ay = np.zeros(n); cnt = np.zeros(n)
        for nm in nms:
            if nm not in tracks:
                continue
            x, y, _ = tracks[nm]
            ok = np.isfinite(x) & np.isfinite(y)
            ax[ok] += x[ok]; ay[ok] += y[ok]; cnt[ok] += 1
        with np.errstate(invalid="ignore"):
            return (np.where(cnt > 0, ax / np.maximum(cnt, 1), np.nan),
                    np.where(cnt > 0, ay / np.maximum(cnt, 1), np.nan))

    sh_x, sh_y = mean_track(("left_shoulder", "right_shoulder"))
    body_step = np.full(n, np.nan)
    body_step[:-1] = np.hypot(np.diff(sh_x), np.diff(sh_y))
    hip_step = np.full(n, np.nan)
    for h in ("left_hip", "right_hip"):
        if h in tracks:
            hx, hy, _ = tracks[h]
            s = np.full(n, np.nan)
            s[:-1] = np.hypot(np.diff(hx), np.diff(hy))
            hip_step = np.where(np.isfinite(hip_step), np.fmax(hip_step, s), s)

    # --- seri geometri per landmark ---------------------------------------- #
    geo = {}
    for name in WATCH:
        if name not in tracks:
            continue
        x, y, vis = tracks[name]
        step, net, dev, coh = geometry(x, y)
        vis_pair = np.full(n, np.nan)
        if n > 1:
            vis_pair[:-1] = np.fmin(vis[:-1], vis[1:])
        with np.errstate(invalid="ignore", divide="ignore"):
            ret = net / (step + np.append(step[1:], np.nan))
        med_step = float(np.nanmedian(step)) if np.isfinite(step).any() else np.nan
        scale = robust_sigma(dev)

        # langkah masuk & keluar per frame, untuk rumus "diam" eksplisit
        prev_step = np.full(n, np.inf); prev_step[1:] = np.nan_to_num(step[:-1], nan=np.inf)
        next_step = np.full(n, np.inf); next_step[:-1] = np.nan_to_num(step[1:], nan=np.inf)
        local_max = np.fmin(np.fmin(prev_step, np.nan_to_num(step, nan=np.inf)), next_step)
        quiet = (np.isfinite(dev) & np.isfinite(med_step) &
                 (local_max <= args.quiet_factor * med_step) &
                 (np.nan_to_num(vis_pair, nan=0.0) >= args.vis_threshold))

        with np.errstate(invalid="ignore", divide="ignore"):
            v = step[:-1] / dt if n > 1 else np.array([])
        vfull = np.full(n, np.nan)
        if v.size:
            vfull[:-1] = v
        afull = np.full(n, np.nan)
        if n > 2:
            dt_mid = 0.5 * (dt[1:] + dt[:-1])
            with np.errstate(invalid="ignore", divide="ignore"):
                afull[1:-1] = (v[1:] - v[:-1]) / dt_mid

        geo[name] = dict(x=x, y=y, vis=vis, step=step, net=net, dev=dev, coh=coh,
                         sharpness=np.where(step > 1e-6, dev / step, np.nan),
                         vis_pair=vis_pair, return_ratio=ret, median_step=med_step,
                         scale=scale, quiet=quiet,
                         jitter_px=(float(np.median(dev[quiet])) if quiet.any() else np.nan),
                         jitter_rms_px=(float(np.sqrt(np.mean(dev[quiet] ** 2)))
                                        if quiet.any() else np.nan),
                         n_quiet=int(quiet.sum()), v=vfull, a=afull)

    # noise floor: dev saat bahu diam (bahu tidak di-drill)
    nf = [float(np.median(geo[nm]["dev"][geo[nm]["quiet"]]))
          for nm in ("left_shoulder", "right_shoulder")
          if nm in geo and geo[nm]["quiet"].any()]
    noise_floor = float(np.median(nf)) if nf else np.nan

    # --- tabel metrik per frame -------------------------------------------- #
    for name, G in geo.items():
        for i in range(n - 1):
            metrics_rows.append({
                "klip": clip, "landmark": name, "frame": int(fr[i]),
                "landing_frame": int(fr[i + 1]), "t": round(float(t[i]), 4),
                "x": fmt(G["x"][i], 1), "y": fmt(G["y"][i], 1),
                "vis": fmt(G["vis"][i], 4), "vis_pair": fmt(G["vis_pair"][i], 4),
                "disp_px": fmt(G["step"][i], 3), "v_px_s": fmt(G["v"][i], 1),
                "a_px_s2": fmt(G["a"][i], 1), "dev_px": fmt(G["dev"][i], 3),
                "dev_sigma": fmt(G["dev"][i] / G["scale"]
                                 if np.isfinite(G["scale"]) and G["scale"] > 0 else np.nan, 2),
                "net_px": fmt(G["net"][i], 2),
                "return_ratio": fmt(G["return_ratio"][i], 3),
                "coherence": fmt(G["coh"][i], 3),
                "isolation": fmt(G["dev"][i] / G["median_step"]
                                 if np.isfinite(G["median_step"]) and G["median_step"] > 0 else np.nan, 3),
                "sharpness": fmt(G["sharpness"][i], 3),
                "quiet": bool(G["quiet"][i]),
            })

    # --- kandidat spike ----------------------------------------------------- #
    clip_spikes = []
    for name, G in geo.items():
        step, dev, coh = G["step"], G["dev"], G["coh"]
        ret, vis_pair, scale = G["return_ratio"], G["vis_pair"], G["scale"]
        thr = args.k_sigma * scale if np.isfinite(scale) and scale > 0 else np.inf
        for i in np.where(np.isfinite(dev) & (dev > np.fmax(thr, args.abs_floor)))[0]:
            vis_ok = bool(np.isfinite(vis_pair[i]) and vis_pair[i] >= args.vis_threshold)
            resid, n_friends = rigidity_at(g, int(i) + 1, ALL_JOINTS, args.abs_floor)
            rigid = bool(np.isfinite(resid) and resid <= args.rigid_residual and n_friends >= 8)
            xo, yo = G["x"][i + 1], G["y"][i + 1]
            oof = bool(np.isfinite(xo) and np.isfinite(yo) and
                       not (0 <= xo <= frame_w and 0 <= yo <= frame_h))
            sharp = G["sharpness"][i]

            if oof:
                kind = "spike_keluar_bingkai"
            elif rigid:
                kind = "gerakan_seluruh_tubuh"
            elif not vis_ok:
                kind = "kandidat_spike_vis_rendah"
            elif np.isfinite(sharp) and sharp < 0.35:
                # titik bergerak jauh tapi TETAP di garis lintasannya -> gerakan
                # asli yang cepat (dev besar hanya karena langkahnya besar).
                kind = "gerakan_cepat_berlanjut"
            elif np.isfinite(ret[i]) and ret[i] < args.return_frac:
                kind = "spike_berkelompok" if n_friends >= 3 else "spike_terisolasi"
            elif np.isfinite(coh[i]) and coh[i] > 0.5:
                kind = "gerakan_cepat_berlanjut"
            else:
                kind = "ambigu"

            # skor kecurigaan eksplisit (0..1): naik bila titik meninggalkan
            # lintasannya sendiri dan tidak didukung induk/visibilitas.
            s_sharp = float(np.clip((sharp - 0.35) / 0.65, 0, 1)) if np.isfinite(sharp) else 0.0
            s_ret = float(np.clip((1.0 - ret[i]) / 1.0, 0, 1)) if np.isfinite(ret[i]) else 0.0
            s_vis = float(np.clip((args.vis_threshold - vis_pair[i]) /
                                  max(args.vis_threshold, 1e-6), 0, 1)) \
                if np.isfinite(vis_pair[i]) else 0.0
            curiga = round(float(np.clip(0.45 * s_sharp + 0.35 * s_ret + 0.20 * s_vis, 0, 1)), 3)

            clip_spikes.append({
                "klip": clip, "landmark": name, "frame": int(fr[i]),
                "landing_frame": int(fr[i + 1]), "t": round(float(t[i]), 4),
                "x": fmt(G["x"][i], 1), "y": fmt(G["y"][i], 1),
                "disp_px": fmt(step[i], 2), "velocity_px_s": fmt(G["v"][i], 1),
                "visibility": fmt(G["vis"][i], 3), "visibility_pair": fmt(vis_pair[i], 3),
                "dev_px": fmt(dev[i], 2),
                "dev_sigma": fmt(dev[i] / scale if np.isfinite(scale) and scale > 0 else np.nan, 1),
                "isolation": fmt(dev[i] / G["median_step"]
                                 if np.isfinite(G["median_step"]) and G["median_step"] > 0 else np.nan, 3),
                "sharpness": fmt(sharp, 3),
                "net_px": fmt(G["net"][i], 2), "return_ratio": fmt(ret[i], 3),
                "coherence": fmt(coh[i], 3),
                "induk_move_px": fmt(parent_step(tracks, name, i), 2),
                "pinggul_move_px": fmt(hip_step[i], 2),
                "body_move_px": fmt(body_step[i], 2),
                "kekakuan_residual_px": fmt(resid, 2),
                "n_landmark_bergerak": int(n_friends),
                "skor_kecurigaan": curiga,
                "keluar_bingkai": oof, "klasifikasi": kind,
            })

    sp = pd.DataFrame(clip_spikes)
    if len(sp):
        sp = sp.sort_values(["landmark", "frame"]).reset_index(drop=True)
        run = np.zeros(len(sp), int)
        r, prev = 0, None
        for k, row in sp.iterrows():
            if prev is not None and row["landmark"] == prev[0] and row["frame"] - prev[1] <= args.cluster_gap:
                pass
            else:
                r += 1
            run[k] = r
            prev = (row["landmark"], row["frame"])
        sp["run_id"] = run
        sp["run_len"] = sp.groupby("run_id")["frame"].transform("size")
        spike_rows.extend(sp.to_dict("records"))

    # --- ringkasan per landmark -------------------------------------------- #
    for name, G in geo.items():
        sub = [r for r in clip_spikes if r["landmark"] == name]
        n_vis_low = int(np.nansum(np.isfinite(G["vis_pair"]) &
                                  (np.nan_to_num(G["vis_pair"], nan=0.0) < args.vis_threshold)))
        summary_rows.append({
            "klip": clip, "landmark": name,
            "median_dt_s": fmt(np.nanmedian(dt), 5),
            "fps": fmt(1.0 / np.nanmedian(dt), 2) if np.isfinite(np.nanmedian(dt)) else None,
            "median_disp_px": fmt(G["median_step"], 3),
            "n_step": int(np.isfinite(G["step"]).sum()),
            "n_step_vis_rendah": n_vis_low,
            "jitter_px": fmt(G["jitter_px"], 3),
            "jitter_rms_px": fmt(G["jitter_rms_px"], 3),
            "jitter_frac_h": fmt(G["jitter_px"] / frame_h, 6) if np.isfinite(G["jitter_px"]) else None,
            "noise_floor_px": fmt(noise_floor, 3),
            "n_quiet": G["n_quiet"],
            "dev_sigma_scale_px": fmt(G["scale"], 4),
            "n_kandidat": len(sub),
            "n_gerakan_cepat": sum(r["klasifikasi"].startswith("gerakan") for r in sub),
            "n_spike": sum(r["klasifikasi"].startswith("spike") for r in sub),
            "n_ambiguous": sum(r["klasifikasi"] == "ambigu" for r in sub),
            **{f"v_{k}": val for k, val in describe(G["v"]).items()},
            **{f"a_{k}": val for k, val in describe(G["a"]).items()},
        })

    # --- missing streak ----------------------------------------------------- #
    fps = info["fps"]
    for name in WATCH:
        if name not in tracks:
            continue
        x = tracks[name][0]
        miss = ~np.isfinite(x)
        run = 0
        for i, m in enumerate(miss):
            run = run + 1 if m else 0
            if m and (i + 1 == len(miss) or not miss[i + 1]):
                start = i - run + 1
                dur = (float(fr[i] - fr[start] + 1) / fps) if fps else None
                streak_rows.append({"klip": clip, "landmark": name,
                                    "mulai_frame": int(fr[start]),
                                    "panjang_frame": int(run),
                                    "durasi_s": round(dur, 3) if dur else None})
    return info


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #
def selftest():
    """Verifikasi INVARIAN yang diperbaiki (bukan satu keajaiban klasifikasi).

    Data sintetis minimal + cek matematis murni supaya bug lama pasti ketangkap:
      1. isolation lama (dev/(0.5*(step_in+step_out))) <= 1.0 SELALU -> kriteria
         keras isolation>1.0 mustahil. Uji: rasio lama <= 1, rasio baru bisa > 1.
      2. spike tunggal harus dideteksi oleh dev.
      3. deteksi tidak boleh hanyut: frame lurus-mulus (step besar, tetap di
         garis) -> dev/step (sharpness) kecil, jadi tidak diklasifikasi spike.
      4. dev harus 0 untuk lintasan lurus sempurna (sanity geometri).
    """
    print("[self-test] invarian & detektor")

    # (4) geometri: garis lurus -> dev ~ 0, ret = 1
    xs = 100 + 5.0 * np.arange(60)
    step, net, dev, coh = geometry(xs, np.full(60, 50.0))
    assert np.nanmax(dev) < 1e-9, f"dev garis lurus harus 0, dapat {np.nanmax(dev)}"
    ret = net / (step + np.append(step[1:], np.nan))
    assert abs(np.nanmedian(ret[1:-2]) - 1.0) < 1e-9, "ret garis lurus harus 1"

    # (1) isolation lama <= 1 SELALU; baru bisa > 1
    xs = 100 + 5.0 * np.arange(60); ys = np.full(60, 50.0)
    ys[30] += 40                                  # satu titik terlempar lalu balik
    step, net, dev, coh = geometry(xs, ys)
    iso_old = dev / (0.5 * (step + np.append(step[1:], np.nan)))
    iso_new = dev / np.nanmedian(step)
    i = 30
    assert iso_old[i] <= 1.0 + 1e-9, f"isolation lama harus <=1, dapat {iso_old[i]}"
    assert iso_new[i] > 1.0, f"isolation baru harus >1 pada spike, dapat {iso_new[i]}"
    print(f"[self-test] spike: iso_lama={iso_old[i]:.3f} (<=1 ok) iso_baru={iso_new[i]:.2f} (>1 ok)")

    # (2)+(3) detektor: gerak cepat mulus (C1, sinus out-and-back) TIDAK boleh
    # ditandai, sedangkan spike tunggal di atas gerak mulus HARUS terdeteksi.
    n = 200
    a, b = 80, 140
    s = np.linspace(0, 1, b - a + 1)
    bump = 260.0 * np.sin(np.pi * s) ** 2          # nilai & turunan 0 di ujung

    def build(with_spike):
        rng = np.random.default_rng(0)
        x = 500 + 0.2 * np.arange(n) + rng.normal(0, 0.1, n)
        x[a:b + 1] += bump
        if with_spike:
            x[110] += 70
        return x, np.full(n, 500.0)

    def flags(x, y):
        step, net, dev, coh = geometry(x, y)
        ret = net / (step + np.append(step[1:], np.nan))
        thr = max(6 * robust_sigma(dev), 2.0)
        sharp = np.where(step > 1e-6, dev / step, np.nan)
        over = [j for j in range(n) if np.isfinite(dev[j]) and dev[j] > thr]
        hard = [j for j in over
                if np.isfinite(sharp[j]) and sharp[j] >= 0.35 and ret[j] < 1.0]
        return over, hard

    over_smooth, hard_smooth = flags(*build(False))
    over_spike, hard_spike = flags(*build(True))

    print(f"[self-test] gerak mulus: {len(over_smooth)} di atas ambang, "
          f"{len(hard_smooth)} spike-like (harus 0)")
    print(f"[self-test] gerak mulus + spike@110: {len(hard_spike)} spike-like "
          f"pada {hard_spike}")
    assert len(hard_smooth) == 0, "GAGAL: gerakan mulus C1 ditandai spike"
    assert any(abs(j - 110) <= 1 for j in hard_spike), \
        "GAGAL: spike sintetis di atas gerak mulus tidak terdeteksi"
    print("[self-test] LOLOS")
    return 0


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="*", help="CSV pose (mis. pose_full_video.csv)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--vis-threshold", type=float, default=0.5)
    ap.add_argument("--k-sigma", type=float, default=6.0)
    ap.add_argument("--abs-floor", type=float, default=2.0)
    ap.add_argument("--return-frac", type=float, default=1.0)
    ap.add_argument("--quiet-factor", type=float, default=1.5)
    ap.add_argument("--rigid-residual", type=float, default=3.0)
    ap.add_argument("--cluster-gap", type=int, default=3)
    ap.add_argument("--review-top", type=int, default=12)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return selftest()
    if not args.csvs or not args.out:
        ap.error("butuh CSV dan --out (atau --self-test)")

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "plots"), exist_ok=True)

    df = pd.concat([pd.read_csv(p) for p in args.csvs], ignore_index=True)
    df["clip"] = df["clip"].astype(str)
    df = df.sort_values(["clip", "frame"]).reset_index(drop=True)

    metrics_rows, summary_rows, spike_rows, streak_rows = [], [], [], []
    integrity = {}

    for clip, g in df.groupby("clip", sort=False):
        g = g.reset_index(drop=True)
        integrity[clip] = analyze_clip(g, clip, args, metrics_rows, summary_rows,
                                       spike_rows, streak_rows)
        inf = integrity[clip]
        print(f"[{clip}] n={inf['n_frame']} kontigu={inf['frame_contiguous']} "
              f"monoton={inf['t_monotonic']} dt={inf['dt_source']} fps≈{inf['fps']}")

    met = pd.DataFrame(metrics_rows)
    vel = pd.DataFrame(summary_rows)
    sp = pd.DataFrame(spike_rows)
    st = pd.DataFrame(streak_rows)

    met.to_csv(os.path.join(args.out, "temporal_metrics.csv"), index=False)

    keep = ["klip", "landmark", "median_dt_s", "fps", "median_disp_px", "n_step",
            "n_step_vis_rendah", "jitter_px", "jitter_rms_px", "jitter_frac_h",
            "noise_floor_px", "n_quiet", "dev_sigma_scale_px", "n_kandidat",
            "n_gerakan_cepat", "n_spike", "n_ambiguous"]
    keep += [c for c in vel.columns if c.startswith("v_")]
    vel[keep].to_csv(os.path.join(args.out, "velocity_analysis.csv"), index=False)
    vel[["klip", "landmark"] + [c for c in vel.columns if c.startswith("a_")]].to_csv(
        os.path.join(args.out, "acceleration_analysis.csv"), index=False)
    vel[["klip", "landmark", "jitter_px", "jitter_rms_px", "jitter_frac_h",
         "noise_floor_px", "n_quiet", "median_disp_px", "dev_sigma_scale_px",
         "n_step", "n_step_vis_rendah"]].to_csv(
        os.path.join(args.out, "jitter_analysis.csv"), index=False)

    if len(sp):
        sp = sp.sort_values(["klip", "landmark", "frame"]).reset_index(drop=True)
    sp.to_csv(os.path.join(args.out, "spike_analysis.csv"), index=False)

    vis_cols = ["klip", "landmark", "frame", "landing_frame", "visibility",
                "visibility_pair", "dev_px", "dev_sigma", "return_ratio",
                "coherence", "klasifikasi"]
    if len(sp):
        vv = sp[vis_cols].copy()
        vv["vis_rendah"] = vv["visibility_pair"] < args.vis_threshold
    else:
        vv = pd.DataFrame(columns=vis_cols + ["vis_rendah"])
    vv.to_csv(os.path.join(args.out, "visibility_vs_spike.csv"), index=False)

    st.to_csv(os.path.join(args.out, "missing_streak_analysis.csv"), index=False)

    rev_cols = ["klip", "landmark", "frame", "landing_frame", "klasifikasi",
                "skor_kecurigaan", "dev_sigma", "dev_px", "sharpness",
                "return_ratio", "coherence", "visibility", "visibility_pair",
                "n_landmark_bergerak", "kekakuan_residual_px", "x", "y"]
    if len(sp):
        # buang frame tepi (dev/ret tidak terdefinisi penuh di ujung klip ->
        # artefak, bukan kandidat nyata)
        edge = 3
        cand = sp[sp["klasifikasi"].str.startswith(("spike", "ambigu", "kandidat"))].copy()
        cand = cand[(pd.to_numeric(cand["frame"], errors="coerce") >= edge)]
        # juga buang frame yang terlalu dekat akhir klip
        if {"klip", "frame"}.issubset(cand.columns):
            last = sp.groupby("klip")["frame"].transform("max")
            cand = cand[pd.to_numeric(cand["frame"], errors="coerce") <=
                        pd.to_numeric(last.loc[cand.index], errors="coerce") - edge]
        if len(cand):
            rev = (cand.sort_values(["klip", "skor_kecurigaan"], ascending=[True, False])
                   .groupby("klip").head(args.review_top)[rev_cols])
        else:
            rev = cand[rev_cols]
    else:
        rev = pd.DataFrame(columns=rev_cols)
    rev.to_csv(os.path.join(args.out, "spike_frames_for_review.csv"), index=False)

    kl = sp["klasifikasi"].value_counts().to_dict() if len(sp) else {}
    report = {
        "sumber": [os.path.abspath(p) for p in args.csvs],
        "n_klip": int(df["clip"].nunique()),
        "versi_logika": "stage3-v2 (isolation tak dibatasi 1.0; indeks/vis/timestamp diperbaiki)",
        "konvensi": {
            "step": "maju frame i -> i+1; baris.frame = frame awal langkah",
            "dev": "|p[i+1] - mid(p[i],p[i+2])| = simpangan dari garis lurus lokal",
            "isolation": "dev / median_step (rasio; bisa > 1)",
            "return_ratio": "net/(step_in+step_out); ~0 berbalik penuh, 1 lurus",
        },
        "ambang": {"vis": args.vis_threshold, "k_sigma": args.k_sigma,
                   "abs_floor": args.abs_floor, "return_frac": args.return_frac,
                   "quiet_factor": args.quiet_factor, "rigid_residual": args.rigid_residual},
        "catatan": [
            "kecepatan = |Δ(x,y)|/dt (px/detik), bukan kecepatan fisik tangan",
            "klasifikasi spike = KANDIDAT; vonis butuh pemeriksaan visual frame",
            "data raw tidak dimodifikasi; smoothing adalah urusan Stage 4",
            "isolation lama selalu <= 1.0 (artefak rumus) - lihat CATATAN REVISI",
        ],
        "integritas_klip": integrity,
        "spike_total": int(len(sp)),
        "spike_per_klasifikasi": {k: int(v) for k, v in kl.items()},
        "spike_vis_rendah": int((pd.to_numeric(sp.get("visibility_pair"), errors="coerce")
                                 < args.vis_threshold).sum()) if len(sp) else 0,
        "missing_streak_total": int(len(st)),
        "velocity_per_klip_landmark": summary_rows,
        "missing_streak": streak_rows[:200],
    }
    with open(os.path.join(args.out, "temporal_report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    if not args.no_plots and len(met):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            plt = None
            print("matplotlib tidak ada; plots dilewati")
        if plt is not None:
            wrist = met[met["landmark"].str.contains("wrist")].copy()
            for col in ("v_px_s", "a_px_s2", "x", "y"):
                wrist[col] = pd.to_numeric(wrist[col], errors="coerce")

            fig, ax = plt.subplots(figsize=(10, 4))
            for (clip, lm), gg in wrist.groupby(["klip", "landmark"]):
                ax.plot(gg["t"], gg["v_px_s"], label=f"{clip} {lm}", lw=0.8)
            if len(sp):
                sw = sp[sp["landmark"].str.contains("wrist")].copy()
                sw["velocity_px_s"] = pd.to_numeric(sw["velocity_px_s"], errors="coerce")
                for clip, gg in sw.groupby("klip"):
                    ax.scatter(gg["t"], gg["velocity_px_s"], s=14, marker="x",
                               label=f"{clip} kandidat")
            ax.set_xlabel("t (s)"); ax.set_ylabel("velocity (px/s)")
            ax.legend(fontsize=6); ax.set_title("Wrist velocity per frame (raw) + kandidat")
            fig.tight_layout(); fig.savefig(os.path.join(args.out, "plots", "wrist_velocity.png"), dpi=120)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(10, 4))
            for (clip, lm), gg in wrist.groupby(["klip", "landmark"]):
                ax.plot(gg["t"], gg["a_px_s2"], label=f"{clip} {lm}", lw=0.8)
            ax.set_xlabel("t (s)"); ax.set_ylabel("accel (px/s²)")
            ax.legend(fontsize=6); ax.set_title("Wrist acceleration (raw)")
            fig.tight_layout(); fig.savefig(os.path.join(args.out, "plots", "wrist_acceleration.png"), dpi=120)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(5, 8))
            for (clip, lm), gg in wrist.groupby(["klip", "landmark"]):
                ax.plot(gg["x"], gg["y"], label=f"{clip} {lm}", lw=0.7)
            if len(sp):
                swc = sp[sp["landmark"].str.contains("wrist")].copy()
                swc["x"] = pd.to_numeric(swc["x"], errors="coerce")
                swc["y"] = pd.to_numeric(swc["y"], errors="coerce")
                ax.scatter(swc["x"], swc["y"], s=18, marker="x", c="r", label="kandidat")
            ax.invert_yaxis(); ax.legend(fontsize=6); ax.set_title("Wrist trajectory")
            fig.tight_layout(); fig.savefig(os.path.join(args.out, "plots", "landmark_trajectory.png"), dpi=120)
            plt.close(fig)

            if len(sp):
                fig, ax = plt.subplots(figsize=(7, 4))
                vis_v = pd.to_numeric(sp["visibility_pair"], errors="coerce").dropna().to_numpy()
                ax.hist(vis_v, bins=20)
                ax.axvline(args.vis_threshold, color="r", ls="--", label=f"ambang {args.vis_threshold}")
                ax.set_xlabel("visibility_pair saat langkah kandidat")
                ax.set_ylabel("jumlah"); ax.legend()
                ax.set_title("Distribusi visibility saat kandidat")
                fig.tight_layout(); fig.savefig(os.path.join(args.out, "plots", "visibility_vs_spike.png"), dpi=120)
                plt.close(fig)

    print(f"\nkandidat: {len(sp)}")
    for k, c in kl.items():
        print(f"  {k:34s} {c}")
    print("ditulis:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
