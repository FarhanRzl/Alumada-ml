"""posecore vs mpstick: apakah koordinat yang dihasilkan identik?

Menyalin kode bisa diam-diam mengubah perilaku. Tes ini menjalankan KEDUA
implementasi pada video yang sama dan membandingkan setiap sel numerik.
Selisih > 0.5 px dianggap beda (pembulatan piksel), bukan toleransi bebas.

Dijalankan sebagai subproses terpisah per implementasi supaya sys.path kedua
paket tidak saling menutupi.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import textwrap

BASE = pathlib.Path("/home/farharzl/Alumada/Machine Learning Project")
PY = str(BASE / ".venv/bin/python")
VIDEO = BASE / "annotasi/dataset01/clips/series_01.mp4"
N_FRAMES = 30

ANAK = textwrap.dedent(
    r'''
    import sys, json
    sys.path.insert(0, sys.argv[1])          # root paket
    modul = sys.argv[2]                      # "posecore" atau "mpstick"
    paket = __import__(modul)
    from importlib import import_module
    pose = import_module(modul + ".pose")

    cfg = pose.PoseConfig(max_frames=int(sys.argv[3]), stride=1)
    rows, res = pose.extract_clip_pose(sys.argv[4], cfg, clip_name="series_01", series=1)

    kolom = [c for c in rows[0].index] if hasattr(rows[0], "index") else list(rows[0])
    dat = [{c: (float(r[c]) if isinstance(r[c], (int, float)) else str(r[c]))
            for c in kolom} for r in rows]
    print("@@@" + json.dumps({"kolom": kolom, "baris": dat,
                              "pose_rate": float(res.pose_rate),
                              "klip": str(res.as_dict().get("clip"))}))
'''
)


def jalankan(root: str, modul: str) -> dict:
    skrip = pathlib.Path(f"/tmp/_banding_{modul}.py")
    skrip.write_text(ANAK, encoding="utf-8")
    r = subprocess.run(
        [PY, str(skrip), root, modul, str(N_FRAMES), str(VIDEO)],
        capture_output=True, text=True, cwd="/tmp",
        env={**os.environ, "PYTHONPATH": "/nonexistent"},
    )
    baris = [l for l in r.stdout.splitlines() if l.startswith("@@@")]
    if not baris:
        print(f"[{modul}] GAGAL:", r.stdout[-300:], r.stderr[-600:])
        return {}
    return json.loads(baris[0][3:])


def main() -> int:
    print(f"video: {VIDEO.name}  frame: {N_FRAMES}")
    a = jalankan(str(BASE / "pose-core"), "posecore")
    b = jalankan(str(BASE / "action-recognition"), "mpstick")
    if not a or not b:
        return 1

    print(f"  posecore : {len(a['baris'])} baris, {len(a['kolom'])} kolom, "
          f"pose_rate {a['pose_rate']:.4f}")
    print(f"  mpstick  : {len(b['baris'])} baris, {len(b['kolom'])} kolom, "
          f"pose_rate {b['pose_rate']:.4f}")

    kolom_a, kolom_b = a["kolom"], b["kolom"]
    if kolom_a != kolom_b:
        print("  KOLOM BEDA!")
        print("   hanya di posecore:", sorted(set(kolom_a) - set(kolom_b))[:10])
        print("   hanya di mpstick :", sorted(set(kolom_b) - set(kolom_a))[:10])
        return 1

    n = min(len(a["baris"]), len(b["baris"]))
    beda_txt, beda_num, maks = [], [], 0.0
    for i in range(n):
        for c in kolom_a:
            va, vb = a["baris"][i].get(c), b["baris"][i].get(c)
            if isinstance(va, str) or isinstance(vb, str):
                if va != vb:
                    beda_txt.append((i, c, va, vb))
            else:
                d = abs(float(va) - float(vb))
                maks = max(maks, d)
                if d > 0.5:
                    beda_num.append((i, c, va, vb, round(d, 3)))

    print()
    print(f"  baris dibandingkan : {n}")
    print(f"  sel teks beda      : {len(beda_txt)}")
    print(f"  sel angka beda>0.5 : {len(beda_num)}")
    print(f"  selisih maksimum   : {maks:.6f} px")
    for x in beda_txt[:5]:
        print("   teks:", x)
    for x in beda_num[:5]:
        print("   angka:", x)

    ok = len(beda_txt) == 0 and len(beda_num) == 0 and n == min(len(a["baris"]), len(b["baris"]))
    print()
    print("HASIL:", "IDENTIK — posecore menyalin perilaku mpstick" if ok
          else "BEDA — pemisahan mengubah perilaku, wajib diselidiki")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
