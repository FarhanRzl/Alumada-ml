"""Validasi bentuk dokumen rubrik tanpa dependensi eksternal.

Bukan `jsonschema`. Alasannya: venv proyek tidak punya `jsonschema`, dan
menambah dependensi untuk memeriksa empat berkas JSON adalah biaya yang tidak
sepadan. Skema di sini sengaja dibatasi pada yang benar-benar ditegakkan
`assessment_engine` nanti: tipe, rentang bobot, normalisasi bobot, dan nama
status yang dikenal.

Pemakaian:
    python implementation/00-tools/validate_rubric.py
    python implementation/00-tools/validate_rubric.py --rubric path/ke/seri1.json

Exit code 1 bila ada galat — jangan lanjut memuat rubrik ke engine.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

STATUS_SAH = {"compliant", "needs_improvement", "unobservable"}
STATUS_TOLAK = {"series_mismatch", "incomplete", "low_quality", "failed"}

# Rentang yang masuk akal untuk setiap satuan indikator. Nilai di luar rentang
# ini hampir selalu salah ketik (mis. toleransi 90 derajat untuk lutut).
SATUAN = {
    "derajat": (-180.0, 360.0),
    "torso": (-20.0, 20.0),
    "detik": (0.0, 30.0),
    "rasio": (0.0, 10.0),
    "persen": (0.0, 100.0),
}


def _cek_indikator(prefix: str, ind: dict, i: int) -> list[str]:
    g: list[str] = []
    tag = f"{prefix}.indicators[{i}]"
    for wajib in ("id", "nama", "satuan", "sumber", "bobot", "toleransi",
                  "arah", "status_bila_lewat"):
        if wajib not in ind:
            g.append(f"{tag}: field wajib '{wajib}' tidak ada")
    if g:
        return g
    if ind["satuan"] not in SATUAN:
        g.append(f"{tag}.satuan='{ind['satuan']}' tidak dikenal; "
                 f"pilih salah satu dari {sorted(SATUAN)}")
    else:
        lo, hi = SATUAN[ind["satuan"]]
        t = ind["toleransi"]
        if not isinstance(t, (int, float)):
            g.append(f"{tag}.toleransi harus angka, dapat {type(t).__name__}")
        elif not (lo <= float(t) <= hi):
            g.append(f"{tag}.toleransi={t} di luar rentang {lo}..{hi} untuk "
                     f"satuan '{ind['satuan']}' (salah ketik?)")
    b = ind["bobot"]
    if not isinstance(b, (int, float)) or not (0.0 < float(b) <= 1.0):
        g.append(f"{tag}.bobot harus angka 0 < w <= 1, dapat {b!r}")
    if ind["arah"] not in ("makin_besar_makin_baik", "makin_kecil_makin_baik",
                           "dua_arah"):
        g.append(f"{tag}.arah='{ind['arah']}' tidak dikenal")
    if ind["status_bila_lewat"] not in STATUS_SAH:
        g.append(f"{tag}.status_bila_lewat='{ind['status_bila_lewat']}' "
                 f"bukan status sah {sorted(STATUS_SAH)}")
    if ind["sumber"] not in ("body", "stick", "fusion"):
        g.append(f"{tag}.sumber='{ind['sumber']}' tidak dikenal "
                 "(body|stick|fusion)")
    return g


def cek(rub: dict) -> list[str]:
    g: list[str] = []
    for wajib in ("series", "versi", "status_pengesahan", "gerakan",
                  "movements", "ambang"):
        if wajib not in rub:
            g.append(f"top-level: field wajib '{wajib}' tidak ada")
    if g:
        return g

    if not isinstance(rub["movements"], list) or not rub["movements"]:
        g.append("movements harus list tidak kosong")
        return g
    if len(rub["movements"]) != 4:
        g.append(f"movements berisi {len(rub['movements'])} gerakan; "
                 "rancangan menetapkan 4 per seri")

    lam = [m.get("bobot") for m in rub["movements"]]
    if all(isinstance(x, (int, float)) for x in lam):
        s = sum(float(x) for x in lam)
        if abs(s - 1.0) > 1e-6:
            g.append(f"jumlah bobot movements = {s:.6f}, harus 1.0")

    ids = set()
    for mi, m in enumerate(rub["movements"]):
        tag = f"movements[{mi}]"
        for wajib in ("movement_id", "nama", "bobot", "indicators"):
            if wajib not in m:
                g.append(f"{tag}: field wajib '{wajib}' tidak ada")
                continue
        if m.get("movement_id") in ids:
            g.append(f"{tag}.movement_id={m.get('movement_id')} duplikat")
        ids.add(m.get("movement_id"))
        inds = m.get("indicators") or []
        if not inds:
            g.append(f"{tag}: tidak punya indikator sama sekali")
            continue
        s = sum(float(x["bobot"]) for x in inds
                if isinstance(x.get("bobot"), (int, float)))
        if abs(s - 1.0) > 1e-6:
            g.append(f"{tag}: jumlah bobot indicators = {s:.6f}, harus 1.0")
        for ii, ind in enumerate(inds):
            g.extend(_cek_indikator(tag, ind, ii))
        iid = [x.get("id") for x in inds]
        if len(set(iid)) != len(iid):
            g.append(f"{tag}: ada id indikator duplikat {iid}")

    amb = rub["ambang"]
    for wajib in ("coverage_minimum", "share_minimum_deklarasi"):
        if wajib not in amb:
            g.append(f"ambang.{wajib} tidak ada")
        elif not (0.0 < float(amb[wajib]) <= 1.0):
            g.append(f"ambang.{wajib}={amb[wajib]} harus 0 < x <= 1")

    if rub["status_pengesahan"] not in ("draf", "disahkan_instruktur"):
        g.append("status_pengesahan harus 'draf' atau 'disahkan_instruktur'")

    # Aturan yang mudah dilupakan: rubrik draf tidak boleh dipakai menghitung skor
    if rub["status_pengesahan"] != "disahkan_instruktur":
        g.append("PERINGATAN (bukan galat bentuk): status_pengesahan='draf' — "
                 "assessment_engine harus menolak menghasilkan technical_score "
                 "dengan rubrik yang belum disahkan")
    return g


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rubric", help="satu berkas; default semua rubrics/*.json")
    ap.add_argument("--dir", default=None,
                    help="folder rubrik; default implementation/03-rubric/rubrics")
    a = ap.parse_args(argv)

    if a.rubric:
        paths = [a.rubric]
    else:
        d = a.dir or os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "03-rubric", "rubrics")
        paths = sorted(glob.glob(os.path.join(d, "*.json")))
    if not paths:
        print("tidak ada berkas rubrik ditemukan")
        return 2

    total = 0
    for p in paths:
        try:
            rub = json.load(open(p, encoding="utf-8"))
        except Exception as exc:
            print(f"[GAGAL] {os.path.basename(p)}: JSON tidak terbaca: {exc}")
            total += 1
            continue
        g = cek(rub)
        galat = [x for x in g if not x.startswith("PERINGATAN")]
        peringatan = [x for x in g if x.startswith("PERINGATAN")]
        if galat:
            print(f"[GAGAL] {os.path.basename(p)} — {len(galat)} galat")
            for x in galat:
                print("   -", x)
            total += len(galat)
        else:
            print(f"[OK]    {os.path.basename(p)} — "
                  f"{len(rub['movements'])} gerakan, "
                  f"{sum(len(m['indicators']) for m in rub['movements'])} indikator")
        for x in peringatan:
            print("   !", x.replace("PERINGATAN (bukan galat bentuk): ", ""))

    print()
    print("GAGAL" if total else "SEMUA LULUS")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())