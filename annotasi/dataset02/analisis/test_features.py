"""Uji pipeline fitur RESMI (mpstick.features) pada data BARU.

Pertanyaan: kalau 28 klip baru dimasukkan ke pipeline proyek
(extract_clip_pose -> load_clip -> build_clip_features -> window 48/8),
apakah semuanya lolos tanpa mengubah kode?

CATATAN: `clip` yang ditulis extract_clip_pose harus SAMA dengan argumen
`clip` yang diberikan ke load_clip, kalau tidak load_clip membuang semua
baris (r["clip"] != clip) dan melempar "tidak ada baris pose".
"""
from __future__ import annotations
import sys, json
from pathlib import Path
import numpy as np

P = "/home/farharzl/Alumada/Machine Learning Project"
sys.path.insert(0, P + "/pose-core")
sys.path.insert(0, P + "/action-recognition")
from mpstick.pose import PoseConfig, extract_clip_pose
from mpstick.features import build_clip_features, assemble_matrix, load_clip

W = Path("/home/farharzl/.hermes/cache/scratch/drillds")
ROOT = W / "Drill tongkat dataset"
SEQ, STR = 48, 8

cfg = PoseConfig(model_complexity=1, min_detection_confidence=0.5,
                 min_tracking_confidence=0.5, static_image_mode=False,
                 max_side=720, camera="auto", stride=1, roi_enabled=False)

clips = []
for d in sorted(ROOT.iterdir()):
    if not d.is_dir():
        continue
    n = int(d.name.split()[-1])
    if n == 6:
        continue
    for f in sorted(d.glob("*.mp4")):
        clips.append((n, int(f.stem.split()[-1]), f))
print(f"klip: {len(clips)}", flush=True)

res_rows, fails = [], []
for n, s, f in clips:
    tag = f"L{n}__{s}"
    key = str(f)          # dipakai sebagai `clip` di kedua fungsi
    try:
        rows, res = extract_clip_pose(key, cfg, clip_name=key, series=s)
        cf = load_clip(key, s, rows, None, res.fps_used)
        feats = build_clip_features(cf)
        out = assemble_matrix([feats], mode="body")
        X = out["clips"][0]["X"]          # dict: {"clips":[{"X":...}], "dim":...}
        assert X.shape[1] == out["dim"]
        T = X.shape[0]
        nwin = max(0, (T - SEQ) // STR + 1)
        nan = int(np.isnan(X).sum())
        res_rows.append(dict(tag=tag, pose=len(rows), T=T, nwin=nwin,
                             dim=int(X.shape[1]), nan=nan, fps=res.fps_used,
                             rate=res.frames_with_pose / max(res.frames_decoded, 1),
                             cam=res.camera_mode_used))
        print(f"  {tag}: pose={len(rows):5d} T={T:5d} win={nwin:4d} "
              f"dim={X.shape[1]:3d} NaN={nan:6d} fps={res.fps_used:.2f} "
              f"rate={res.frames_with_pose/max(res.frames_decoded,1):.3f}", flush=True)
    except Exception as e:
        fails.append((tag, f"{type(e).__name__}: {e}"))
        print(f"  {tag}: GAGAL {type(e).__name__}: {e}", flush=True)

print(f"\nberhasil: {len(res_rows)}/{len(clips)}", flush=True)
json.dump(dict(ok=res_rows, fail=fails), open(W / "features_check.json", "w"), indent=1)
if res_rows:
    tw = sum(r["nwin"] for r in res_rows)
    print(f"total window: {tw}")
    print(f"dimensi: {sorted({r['dim'] for r in res_rows})}")
    print(f"NaN/klip: min={min(r['nan'] for r in res_rows)} maks={max(r['nan'] for r in res_rows)}")
    print(f"win=0: {[r['tag'] for r in res_rows if r['nwin'] == 0]}")
    print(f"pose_rate min: {min(r['rate'] for r in res_rows):.3f}")
    print(f"camera_mode: {sorted({r['cam'] for r in res_rows})}")
if fails:
    print(f"gagal: {len(fails)}")
    for t, m in fails:
        print(f"  {t}: {m}")
print("-> features_check.json")
