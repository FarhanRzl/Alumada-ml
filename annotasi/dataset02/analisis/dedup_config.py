#!/usr/bin/env python3
"""Buang folder duplikat (Drill tongkat 6 = md5 folder 3) dari videos_config.json.

Duplikat = kebocoran train/test: klip yang sama muncul di dua sisi split.
Folder 6 sudah diverifikasi identik md5 dengan folder 3 (probe.json).
"""
import json
from pathlib import Path

SRC = Path("/home/farharzl/.hermes/cache/scratch/drillds/segment_drill/videos_config.json")
DUP = "Drill tongkat 6"

c = json.load(open(SRC))
before = len(c["videos"])
kept = [e for e in c["videos"] if DUP not in e["path"]]
removed = [e for e in c["videos"] if DUP in e["path"]]
c["videos"] = kept
c["catatan"].append(
    f"Drill tongkat 6 dibuang: md5 identik dengan Drill tongkat 3 "
    f"({len(removed)} berkas duplikat, anti-kebocoran train/test)."
)
json.dump(c, open(SRC, "w"), indent=2, ensure_ascii=False)
print(f"sebelum: {before}  sesudah: {len(kept)}  dibuang: {len(removed)}")
for e in removed:
    print(f"  - {e['path']}")
# ringkas per kelas
from collections import Counter
cnt = Counter(e["segments"][0]["label"] for e in kept)
print("per kelas:", dict(cnt))
