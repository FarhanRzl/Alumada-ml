"""Uji resolusi paket sel SETUP notebook 06 APA ADANYA di beberapa layout Kaggle.

Notebook 06 TIDAK menyapu /kaggle/input (beda dari 05b yang menyapu sampai
kedalaman 8) -- ia memakai daftar kandidat tetap plus fallback git clone.
Kalau nama dataset Kaggle-nya lain (mis. `actionrecognitionv2`, yang dipakai
salinan di Mediapipe-LSTM/), notebook berhenti ModuleNotFoundError walaupun
paketnya ada di disk.

Tiap layout diuji di PROSES TERPISAH: sys.modules membuat `mpstick` yang sudah
terimpor di skenario pertama membuat semua skenario berikutnya "lulus" tanpa
paket sama sekali. Itu persis bug harness yang pernah menyesatkan.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

AR = "/home/farharzl/Alumada/Machine Learning Project/action-recognition"
NB = os.path.join(AR, "kaggle", "06_train_lstm.ipynb")
BASE = "/home/farharzl/.hermes/cache/scratch/uji06pkg"

nb = json.load(open(NB))
sel = [c for c in nb["cells"] if c["cell_type"] == "code"]
setup = next("".join(c["source"]) for c in sel if "SETUP PAKET" in "".join(c["source"]))

# ---- harness anak: jalankan sel SETUP saja, laporkan hasil ----------------
ANAK = r'''
import json, os, sys
SRC = json.loads(sys.argv[1])
notebook_dir = sys.argv[2]
os.chdir(notebook_dir)
g = {"__name__": "__main__"}
try:
    exec(compile(SRC, "<setup>", "exec"), g)
    print("RESULT_OK " + str(g.get("pkg_parent")))
except BaseException as exc:
    print("RESULT_FAIL " + type(exc).__name__ + ": " + str(exc)[:150])
    sys.exit(3)
'''


def jalankan(root: str):
    src = setup.replace("/kaggle/input", os.path.join(root, "input"))
    src = src.replace("/kaggle/working", os.path.join(root, "working"))
    r = subprocess.run([sys.executable, "-c", ANAK, json.dumps(src), root],
                       capture_output=True, text=True, cwd=root)
    out = (r.stdout + r.stderr).strip()
    ok = "RESULT_OK" in out
    return ok, out[-400:]


def siapkan(nama, bentuk):
    """bentuk: 'mpstick-src' | 'datar' | 'v2' | 'v2_mother' | None"""
    root = os.path.join(BASE, nama)
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(root, "working"), exist_ok=True)
    if bentuk is None:
        return root
    if bentuk == "mpstick-src":
        d = os.path.join(root, "input", "mpstick-src", "action-recognition")
        os.makedirs(d, exist_ok=True)
        os.symlink(os.path.join(AR, "mpstick"), os.path.join(d, "mpstick"))
    elif bentuk == "datar":
        d = os.path.join(root, "input", "action-recognition", "action-recognition")
        os.makedirs(d, exist_ok=True)
        os.symlink(os.path.join(AR, "mpstick"), os.path.join(d, "mpstick"))
    elif bentuk == "v2":
        # layout yang dipakai salinan Mediapipe-LSTM/: paket LANGSUNG di slug
        d = os.path.join(root, "input", "datasets", "faruqfarhan", "actionrecognitionv2")
        os.makedirs(d, exist_ok=True)
        os.symlink(os.path.join(AR, "mpstick"), os.path.join(d, "mpstick"))
    elif bentuk == "v2_sub":
        # paket di subfolder action-recognition/ di dalam slug
        d = os.path.join(root, "input", "datasets", "faruqfarhan",
                         "actionrecognitionv2", "action-recognition")
        os.makedirs(d, exist_ok=True)
        os.symlink(os.path.join(AR, "mpstick"), os.path.join(d, "mpstick"))
    return root


cek = []
def c(n, ok, b=""):
    cek.append((n, ok, b)); print(f"  [{'OK ' if ok else 'GAGAL'}] {n:56s} {b}")


print("=== layout yang HARUS lulus ===")
for nama, bentuk in (("A_mpstick_src", "mpstick-src"),
                     ("B_datar", "datar")):
    root = siapkan(nama, bentuk)
    ok, out = jalankan(root)
    c(f"{nama}", ok, out.splitlines()[-1][:70] if out else "")

print("\n=== layout yang dipakai salinan upload (actionrecognitionv2) ===")
for nama, bentuk in (("C_v2_paket_langsung", "v2"),
                     ("D_v2_paket_di_subfolder", "v2_sub")):
    root = siapkan(nama, bentuk)
    ok, out = jalankan(root)
    c(f"{nama}", ok, out.splitlines()[-1][:90] if out else "")

bad = [x for x in cek if not x[1]]
print(f"\n{len(cek)-len(bad)}/{len(cek)} cek lulus")
sys.exit(1 if bad else 0)
