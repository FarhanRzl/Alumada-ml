"""Uji negatif validator rubrik: setiap mutasi HARUS membuat validator gagal.

Alasan berkas ini ada: validator yang tidak pernah bisa gagal terlihat sama
seperti validator yang bekerja. Karena itu setiap mutasi di bawah adalah
perubahan NYATA pada berkas rubrik, dan hasil yang diharapkan adalah exit 1.

Pemakaian:
    python implementation/00-tools/uji_validator.py

Exit 1 bila ada mutasi yang LOLOS (validator buta pada kasus itu).
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VALIDATOR = os.path.join(HERE, "validate_rubric.py")
CONTOH = os.path.join(ROOT, "03-rubric", "rubrics", "seri1.json")


def jalankan(path: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, VALIDATOR, "--rubric", path],
                          capture_output=True, text=True)


def main() -> int:
    if not os.path.isfile(CONTOH):
        print("rubrik contoh tidak ada:", CONTOH)
        return 2
    base = json.load(open(CONTOH, encoding="utf-8"))

    kasus = [
        ("bobot indikator != 1.0",
         lambda d: d["movements"][0]["indicators"][0].update(bobot=0.9), True),
        ("toleransi 900 derajat (salah ketik)",
         lambda d: d["movements"][0]["indicators"][0].update(toleransi=900.0), True),
        ("satuan tidak dikenal",
         lambda d: d["movements"][0]["indicators"][0].update(satuan="meter"), True),
        ("status_bila_lewat tidak dikenal",
         lambda d: d["movements"][0]["indicators"][0].update(
             status_bila_lewat="salah"), True),
        ("movement_id duplikat",
         lambda d: d["movements"][1].update(movement_id=1), True),
        ("hanya 3 gerakan",
         lambda d: d["movements"].pop(), True),
        ("bobot gerakan != 1.0",
         lambda d: d["movements"][0].update(bobot=0.5), True),
        ("coverage_minimum = 0",
         lambda d: d["ambang"].update(coverage_minimum=0), True),
        ("field wajib hilang (satuan)",
         lambda d: d["movements"][0]["indicators"][0].pop("satuan"), True),
        ("rubrik utuh (harus LULUS)", lambda d: None, False),
    ]

    gagal = 0
    for nama, mut, harus_gagal in kasus:
        d = copy.deepcopy(base)
        mut(d)
        fd, p = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        try:
            with open(p, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False)
            r = jalankan(p)
        finally:
            os.unlink(p)
        benaran_gagal = r.returncode != 0
        ok = benaran_gagal == harus_gagal
        print(("LULUS " if ok else "BOCOR ") + nama +
              f" -> exit {r.returncode}")
        if not ok:
            gagal += 1
            print("        " + " | ".join(r.stdout.strip().splitlines()[:3]))

    print()
    print(f"{len(kasus) - gagal}/{len(kasus)} kasus berperilaku benar")
    print("GAGAL" if gagal else "SEMUA LULUS")
    return 1 if gagal else 0


if __name__ == "__main__":
    sys.exit(main())