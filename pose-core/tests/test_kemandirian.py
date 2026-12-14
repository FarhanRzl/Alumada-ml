"""posecore tanpa tongkat, tanpa arn, tanpa torch.

Dijalankan di SUBPROSES bersih (PYTHONPATH dikosongkan) supaya modul lain di
repo tidak menutupi kebocoran impor. Satu impor saja ke mpstick/arn/torch
membuat tes ini gagal.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import textwrap

ROOT = pathlib.Path("/home/farharzl/Alumada/Machine Learning Project/pose-core")
PY = "/home/farharzl/Alumada/Machine Learning Project/.venv/bin/python"

ANAK = textwrap.dedent(
    r'''
    import sys, json, inspect, re

    sys.path.insert(0, sys.argv[1])
    awal = {m.split(".")[0] for m in sys.modules}
    import posecore
    from posecore import pose, schema
    akhir = {m.split(".")[0] for m in sys.modules}

    bocor = sorted(akhir & {"mpstick", "arn", "torch", "torchvision"})
    baru = sorted(akhir - awal)

    # Docstring boleh MENYEBUT bahwa tongkat tidak ada; yang dilarang adalah
    # kode/identifier yang bergantung padanya. Buang komentar + docstring dulu.
    teks = ""
    for _m in (pose, schema, posecore):
        _s = inspect.getsource(_m)
        _s = re.sub('"{3}(?:.|\\n)*?"{3}', "", _s)
        _s = re.sub("'{3}(?:.|\\n)*?'{3}", "", _s)
        _s = "\n".join(l for l in _s.splitlines()
                       if not l.lstrip().startswith("#"))
        teks += _s
    sisa = 0
    for kata in ("tongkat", "STICK_", "stick_"):
        sisa += teks.lower().count(kata.lower())

    hasil = {
        "versi": posecore.__version__,
        "body_points": len(schema.BODY_POINTS),
        "landmark": len(schema.POSE_LANDMARKS),
        "kolom_csv": len(schema.POSE_CSV_COLUMNS),
        "impor_bocor": bocor,
        "torch_tertarik": "torch" in akhir,
        "sisa_kata_tongkat": sisa,
        "modul_berat_baru": [m for m in baru
                             if m in ("torch", "pandas", "cv2", "arn")],
        "fungsi_pose": sorted(n for n in dir(pose)
                              if not n.startswith("_")
                              and callable(getattr(pose, n))),
    }
    print("@@@" + json.dumps(hasil))
'''
)


def main() -> int:
    skrip = pathlib.Path("/tmp/_anak_posetest.py")
    skrip.write_text(ANAK, encoding="utf-8")
    r = subprocess.run([PY, str(skrip), str(ROOT)], capture_output=True, text=True,
                       cwd="/tmp", env={**os.environ, "PYTHONPATH": "/nonexistent"})
    baris = [l for l in r.stdout.splitlines() if l.startswith("@@@")]
    if not baris:
        print("GAGAL:", r.stdout[-400:], r.stderr[-400:])
        return 1
    h = json.loads(baris[0][3:])

    print("=== posecore di proses bersih (tanpa PYTHONPATH) ===")
    print(f"  versi            : {h['versi']}")
    print(f"  BODY_POINTS      : {h['body_points']}   (harus 13)")
    print(f"  POSE_LANDMARKS   : {h['landmark']}   (harus 33)")
    print(f"  POSE_CSV_COLUMNS : {h['kolom_csv']}   (harus 49)")
    print(f"  impor bocor      : {h['impor_bocor'] or 'TIDAK ADA'}")
    print(f"  torch tertarik   : {h['torch_tertarik']}")
    print(f"  kata tongkat/kode: {h['sisa_kata_tongkat']}   (harus 0)")
    print(f"  modul berat baru : {h['modul_berat_baru'] or 'tidak ada'}")
    print()
    print("  fungsi publik pose.py:")
    for n in h["fungsi_pose"]:
        print(f"    {n}")

    ok = (not h["impor_bocor"] and not h["torch_tertarik"]
          and h["body_points"] == 13 and h["kolom_csv"] == 49
          and h["sisa_kata_tongkat"] == 0)
    print()
    print("HASIL:", "LULUS — posecore mandiri, tanpa tongkat, tanpa torch"
          if ok else "GAGAL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
