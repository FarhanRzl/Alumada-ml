#!/usr/bin/env python
"""Stage 4 — perbandingan filter TERKONTROL pada klip paling menantang.

Prinsip: filter yang "menurunkan jitter" belum tentu bagus. Yang harus diukur:

  1. pengurangan noise      — jitter (dev saat diam) turun berapa
  2. PEAK SHIFT             — apakah puncak gerakan bergeser waktu/nilai
                              (filter kausal One Euro menunda; ini cacat nyata)
  3. RETENSI EVENT          — apakah titik balik arah (yang di Stage 3 terbukti
                              asli/berbalik) masih ada setelah filter
  4. DISTORSI GERAK CEPAT   — amplitudo puncak velocity: turun = gerakan hilang

Filter yang diuji:
  raw            — baseline
  oneeuro        — One Euro (1€), kausal, alpha adaptif; dua setelan
  savgol         — Savitzky-Golay, non-kausal, jendela ganjil

Catatan: Savitzky-Golay non-kausal tidak bisa dipakai realtime, tapi sah untuk
data offline (batch). One Euro kausal cocok untuk streaming.

Pemakaian:
  python scripts/stage4_filter_bench.py --csvs <pose csv...> --out <dir> \
      [--min-events 5] [--no-plots]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

WATCH = ("left_wrist", "right_wrist", "left_elbow", "right_elbow")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage3_temporal import geometry, robust_sigma  # noqa: E402


# --------------------------------------------------------------------------- #
# filter
# --------------------------------------------------------------------------- #
def one_euro(x, t, min_cutoff=1.0, beta=0.007, d_cutoff=1.0):
    """One Euro filter (Casiez et al. 2012) — kausal.

    min_cutoff kecil = lebih halus saat diam; beta besar = lebih responsif
    saat cepat. d_cutoff = cutoff turunan.
    """
    x = np.asarray(x, float)
    n = len(x)
    out = np.empty(n)
    out[0] = x[0]
    dx_prev = 0.0
    x_prev = x[0]
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        if not np.isfinite(dt) or dt <= 0:
            dt = 1.0 / 30.0
        dx = (x[i] - x_prev) / dt
        a_d = 1.0 / (1.0 + (1.0 / (2 * np.pi * d_cutoff)) / dt)
        dx_hat = a_d * dx + (1 - a_d) * dx_prev
        cutoff = min_cutoff + beta * abs(dx_hat)
        a = 1.0 / (1.0 + (1.0 / (2 * np.pi * cutoff)) / dt)
        out[i] = a * x[i] + (1 - a) * out[i - 1]
        x_prev, dx_prev = x[i], dx_hat
    return out


def savgol(y, window=7, order=3):
    """Savitzky-Golay tanpa scipy: fitting polinomial lokal (non-kausal)."""
    y = np.asarray(y, float)
    n = len(y)
    half = window // 2
    out = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        xs = np.arange(lo, hi) - i
        p = min(order, len(xs) - 1)
        if p < 1:
            out[i] = y[i]
            continue
        coef = np.polyfit(xs, y[lo:hi], p)
        out[i] = np.polyval(coef, 0)
    return out


FILTERS = {
    "oneeuro_mincut1.0_beta0.007": lambda x, t: one_euro(x, t, 1.0, 0.007),
    "oneeuro_mincut1.5_beta0.010": lambda x, t: one_euro(x, t, 1.5, 0.010),
    "savgol_w7_o3": lambda x, t: savgol(x, 7, 3),
    "savgol_w11_o3": lambda x, t: savgol(x, 11, 3),
}


# --------------------------------------------------------------------------- #
# metrik
# --------------------------------------------------------------------------- #
def metrics_for(x, y, t, quiet_mask):
    step, net, dev, coh = geometry(x, y)
    ret = net / (step + np.append(step[1:], np.nan))
    with np.errstate(invalid="ignore"):
        v = step[:-1] / np.diff(t) if len(x) > 1 else np.array([])
    jit = float(np.median(dev[quiet_mask])) if np.any(quiet_mask) else np.nan
    return dict(
        jitter=jit,
        v_p50=float(np.nanpercentile(v, 50)) if v.size else np.nan,
        v_p99=float(np.nanpercentile(v, 99)) if v.size else np.nan,
        v_max=float(np.nanmax(v)) if v.size else np.nan,
        dev_p99=float(np.nanpercentile(dev, 99)),
        _v=v, _dev=dev, _ret=ret,
    )


def retention(dev0, dev1, events, frac=0.5):
    """Fraksi event balik-arah yang amplitudo dev-nya masih >= frac * nilai raw.

    dev0 = dev RAW (panjang penuh), dev1 = dev setelah filter (panjang penuh).
    Dihitung pada indeks event yang sama, tanpa pemotongan.
    """
    if not events:
        return np.nan
    kept = n = 0
    for i in events:
        lo, hi = max(0, i - 1), min(len(dev0) - 1, i + 1)
        p0 = np.nanmax(dev0[lo:hi + 1])
        p1 = np.nanmax(dev1[lo:hi + 1])
        if np.isfinite(p0) and p0 > 0:
            n += 1
            if np.isfinite(p1) and p1 / p0 >= frac:
                kept += 1
    return kept / n if n else np.nan


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csvs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clips", nargs="*", default=None,
                    help="klip yang diuji (default: semua)")
    ap.add_argument("--landmarks", nargs="*", default=list(WATCH))
    ap.add_argument("--events-from", default=None,
                    help="spike_analysis.csv Stage 3 untuk event balik-arah")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    df = pd.concat([pd.read_csv(p) for p in args.csvs], ignore_index=True)
    df["clip"] = df["clip"].astype(str)

    ev = None
    if args.events_from and os.path.exists(args.events_from):
        ev = pd.read_csv(args.events_from)
        if "klip" in ev.columns:
            ev = ev.rename(columns={"klip": "clip"})

    rows = []
    plots = {}
    for clip, g in df.groupby("clip", sort=False):
        if args.clips and clip not in args.clips:
            continue
        g = g.sort_values("frame").reset_index(drop=True)
        t = pd.to_numeric(g["t"], errors="coerce").to_numpy(float)
        for lm in args.landmarks:
            if f"{lm}_x" not in g.columns:
                continue
            xg = pd.to_numeric(g[f"{lm}_x"], errors="coerce").to_numpy(float)
            yg = pd.to_numeric(g[f"{lm}_y"], errors="coerce").to_numpy(float)

            # set diam dari RAW (dipakai sama untuk semua filter -> adil)
            step0, _, dev0, _ = geometry(xg, yg)
            med0 = float(np.nanmedian(step0))
            prev = np.full(len(xg), np.inf); prev[1:] = np.nan_to_num(step0[:-1], nan=np.inf)
            nxt = np.full(len(xg), np.inf); nxt[:-1] = np.nan_to_num(step0[1:], nan=np.inf)
            lmax = np.fmin(np.fmin(prev, np.nan_to_num(step0, nan=np.inf)), nxt)
            quiet = np.isfinite(dev0) & (lmax <= 1.5 * med0)
            q_idx = np.where(quiet)[0]

            events = []
            if ev is not None:
                sub = ev[(ev["clip"] == clip) & (ev["landmark"] == lm)]
                if "return_ratio" in sub.columns:
                    sub = sub[pd.to_numeric(sub["return_ratio"], errors="coerce") < 1.0]
                events = [int(i) for i in pd.to_numeric(sub["frame"], errors="coerce").dropna()]

            base = metrics_for(xg, yg, t, quiet)
            rows.append({"klip": clip, "landmark": lm, "filter": "raw",
                         "jitter_px": round(base["jitter"], 3),
                         "v_p50": round(base["v_p50"], 1),
                         "v_p99": round(base["v_p99"], 1),
                         "v_max": round(base["v_max"], 1),
                         "jitter_ratio": 1.0, "peak_shift_px": 0.0,
                         "peak_amp_ratio": 1.0,
                         "event_retention": 1.0 if events else None,
                         "n_event": len(events)})
            plots[(clip, lm, "raw")] = (base["_v"], xg, yg)

            # posisi puncak velocity pada raw (untuk peak shift)
            v0 = base["_v"]
            a0 = np.nan_to_num(v0 - np.nanmean(v0))

            for fname, fn in FILTERS.items():
                xf = fn(xg, t)
                yf = fn(yg, t)
                m = metrics_for(xf, yf, t, quiet)
                vf = m["_v"]
                # peak shift dari LAG korelasi-silang (stabil; argmax tidak
                # karena banyak puncak hampir sama besar setelah smoothing)
                if v0.size and vf.size:
                    b0 = np.nan_to_num(vf - np.nanmean(vf))
                    cc = np.correlate(b0, a0, "full")
                    lag = int(np.argmax(cc) - (len(a0) - 1))
                    denom = np.linalg.norm(a0) * np.linalg.norm(b0)
                    corr = float(cc.max() / denom) if denom > 1e-9 else np.nan
                else:
                    lag, corr = 0, np.nan
                amp0 = float(np.nanmax(np.abs(v0))) if v0.size else np.nan
                amp1 = float(np.nanmax(np.abs(vf))) if vf.size else np.nan
                rows.append({
                    "klip": clip, "landmark": lm, "filter": fname,
                    "jitter_px": round(m["jitter"], 3),
                    "v_p50": round(m["v_p50"], 1),
                    "v_p99": round(m["v_p99"], 1),
                    "v_max": round(m["v_max"], 1),
                    "jitter_ratio": round(m["jitter"] / base["jitter"], 3)
                                   if base["jitter"] > 0 else None,
                    "peak_shift_frames": abs(lag),
                    "peak_shift_s": round(abs(lag) / 30.0, 3),
                    "shape_corr": round(corr, 3) if np.isfinite(corr) else None,
                    "peak_amp_ratio": round(amp1 / amp0, 3) if amp0 > 0 else None,
                    "event_retention": (round(retention(base["_dev"], m["_dev"], events), 3)
                                        if events else None),
                    "n_event": len(events),
                })
                plots[(clip, lm, fname)] = (vf, xf, yf)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(args.out, "filter_comparison.csv"), index=False)

    # ringkasan per filter (rata-rata lintas klip×landmark)
    agg = out.groupby("filter").agg(
        jitter_ratio=("jitter_ratio", "mean"),
        peak_shift_frames=("peak_shift_frames", "max"),
        shape_corr=("shape_corr", "mean"),
        peak_amp_ratio=("peak_amp_ratio", "mean"),
        event_retention=("event_retention", "mean"),
    ).round(3)
    agg.to_csv(os.path.join(args.out, "filter_summary.csv"))
    print("\n== ringkasan filter (rata-rata klip x landmark) ==")
    print(agg.to_string())
    print("\nBaca: jitter_ratio <1 bagus (noise turun); peak_shift_frames 0 bagus;")
    print("      shape_corr ~1 bagus (bentuk sinyal terjaga);")
    print("      peak_amp_ratio ~1 bagus (gerakan tidak dikecilkan);")
    print("      event_retention ~1 bagus (titik balik arah dipertahankan).")

    with open(os.path.join(args.out, "filter_report.json"), "w") as f:
        json.dump({"ringkasan": agg.reset_index().to_dict("records"),
                   "n_baris": len(out),
                   "catatan": [
                       "jitter diukur pada set diam RAW (adil antar filter)",
                       "One Euro kausal -> berpotensi peak shift",
                       "Savitzky-Golay non-kausal, hanya untuk batch offline",
                   ]}, f, indent=2, ensure_ascii=False)

    if not args.no_plots and plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib tidak ada; plots dilewati")
        else:
            keys = sorted({(c, l) for (c, l, _) in plots})
            for clip, lm in keys:
                fig, ax = plt.subplots(figsize=(10, 3.6))
                for fname in ["raw"] + list(FILTERS):
                    if (clip, lm, fname) not in plots:
                        continue
                    v, _, _ = plots[(clip, lm, fname)]
                    ax.plot(v, lw=0.8, label=fname,
                            alpha=1.0 if fname == "raw" else 0.8)
                ax.set_title(f"{clip} {lm} — velocity (px/frame) raw vs filter")
                ax.set_xlabel("langkah"); ax.set_ylabel("px/frame")
                ax.legend(fontsize=6)
                fig.tight_layout()
                fig.savefig(os.path.join(args.out, f"filter_{clip}_{lm}.png"), dpi=110)
                plt.close(fig)

    print("\nditulis:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
