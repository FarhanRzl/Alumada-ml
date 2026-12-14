#!/usr/bin/env python3
"""Probe ulang bersih: rotasi per klip + fps efektif (nb_frames/duration).

probe.json lama menyimpan field rot sebagai string multi-baris yang mencampur
keluaran beberapa stream -> hitungan '3 klip berotasi' tidak bisa dipercaya.
"""
import json, subprocess, shutil
from pathlib import Path

W = Path("/home/farharzl/.hermes/cache/scratch/drillds")
ROOT = W / "Drill tongkat dataset"
FF = "/home/farharzl/.hermes/tools/ffmpeg-9.0.1-linux-x64/bin/ffprobe"

clips = []
for d in sorted(ROOT.iterdir()):
    if not d.is_dir():
        continue
    n = int(d.name.split()[-1])
    for f in sorted(d.glob("*.mp4")):
        s = int(f.stem.split()[-1])
        clips.append((n, s, f))

out = []
for n, s, f in clips:
    j = json.loads(subprocess.run(
        [FF, "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,nb_frames,duration,r_frame_rate,avg_frame_rate:stream_side_data=rotation",
         "-of", "json", str(f)], capture_output=True, text=True).stdout)
    st = j["streams"][0]
    rot = 0
    for sd in st.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(sd["rotation"])
    w, h = st["width"], st["height"]
    nb = int(st.get("nb_frames") or 0)
    dur = float(st.get("duration") or 0)
    eff = nb / dur if dur else 0
    out.append(dict(folder=n, series=s, file=f.name, w=w, h=h, rot=rot,
                    nb=nb, dur=round(dur, 2), fps_eff=round(eff, 3),
                    fps_cont=st.get("r_frame_rate"), fps_avg=st.get("avg_frame_rate"),
                    disp=f"{w}x{h}" + (f" rot{rot}->{h}x{w}" if rot else "")))

print(f"{'folder':>6} {'seri':>4} {'rot':>4} {'nb':>6} {'dur':>7} {'fps_eff':>8} {'fps_avg':>10}  {'tampil':>12}")
for r in out:
    print(f"{r['folder']:>6} {r['series']:>4} {r['rot']:>4} {r['nb']:>6} {r['dur']:>7.2f} "
          f"{r['fps_eff']:>8.2f} {str(r['fps_avg']):>10}  {r['disp']:>12}")

rot_clips = [r for r in out if r["rot"] != 0]
print(f"\nklip ber-rotasi: {len(rot_clips)} dari {len(out)}")
for r in rot_clips:
    print(f"  L{r['folder']}__{r['series']}: rot={r['rot']} tersimpan {r['w']}x{r['h']}")
print(f"folder ber-rotasi (unik): {sorted({r['folder'] for r in rot_clips})}")

fps = [r["fps_eff"] for r in out]
print(f"\nfps efektif: min={min(fps):.2f} maks={max(fps):.2f} median={sorted(fps)[len(fps)//2]:.2f}")
print(f"  <29: {sum(1 for x in fps if x < 29)} | <28: {sum(1 for x in fps if x < 28)} | >=29.5: {sum(1 for x in fps if x >= 29.5)}")
uniq = sorted({round(x, 1) for x in fps})
print(f"  nilai (1 desimal): {uniq}")
print(f"\ntotal frame={sum(r['nb'] for r in out)}  total durasi={sum(r['dur'] for r in out):.0f}s")
print(f"window SEQ48/STR8 per klip (pakai frame aktual):", end=" ")
tw = 0
for r in out:
    w = max(0, (r["nb"] - 48) // 8 + 1)
    tw += w
print(f"total {tw}")
json.dump(out, open(W / "probe_clean.json", "w"), indent=1)
print("-> probe_clean.json")
