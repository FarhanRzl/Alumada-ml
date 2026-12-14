#!/usr/bin/env bash
# Uji F4/F5 end-to-end: HTTP multipart -> Go -> sidecar -> blok movements.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
WEB="$(dirname "$HERE")"
PROJ="$(dirname "$WEB")"
PORT="${PORT:-8793}"
ADDR="127.0.0.1:$PORT"
BIN=/tmp/alumada-server
WORK="$(mktemp -d)"
LOG="$WORK/server.log"
PY="$PROJ/.venv/bin/python"
V="$PROJ/annotasi/dataset03/video/D01/Drill tongkat seri 1 (1).mp4"
BATAS_MANUSIA="$WORK/jobs/batas_manusia.csv"

mkdir -p "$WORK/jobs"
# Ganti `ai_draft` -> `farhan` (asesor manusia) supaya boundary_status naik
# ke "verified"; jangan FILTER baris, sebab seluruh klip D01 masih ai_draft.
awk -F, 'BEGIN{OFS=","} NR==1{print; next} $1=="D01_seri1"{$6="farhan"; print}' \
  "$PROJ/segment_out/batas.csv" > "$BATAS_MANUSIA"

"$BIN" --addr "$ADDR" --work "$WORK/jobs" --infer real \
  --infer-script "$WEB/sidecar/analyze.py" \
  --infer-model "$WEB/sidecar/model/lstm_body.pt" \
  --python "$PY" --samples "$HERE/internal/samples/data" >"$LOG" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
for _ in $(seq 1 60); do
  curl -fsS "http://$ADDR/healthz" >/dev/null 2>&1 && break
  kill -0 $SRV 2>/dev/null || { echo "FATAL server mati"; tail -20 "$LOG"; exit 2; }
  sleep 0.5
done
curl -fsS "http://$ADDR/healthz" >/dev/null || { echo "FATAL tidak siap"; tail -20 "$LOG"; exit 2; }

echo "== 1. off (perilaku lama, tanpa --segmentation)"
K=$(curl -sS -o "$WORK/r1.json" -w '%{http_code}' -X POST "http://$ADDR/api/v1/jobs" \
   -F "file=@$V" -F "declared_series=seri1")
echo "   HTTP $K"
"$PY" - "$WORK/r1.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print("   segmentation:", d.get("segmentation"))
print("   status:", d.get("segmentation_status"))
PY

echo "== 2. propose"
K=$(curl -sS -o "$WORK/r2.json" -w '%{http_code}' -X POST "http://$ADDR/api/v1/jobs" \
   -F "file=@$V" -F "declared_series=seri1" -F "segmentation=propose")
echo "   HTTP $K"
"$PY" - "$WORK/r2.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); s=d.get("segmentation")
if not s: print("   TIDAK ADA segmentation"); raise SystemExit
print("   method", s["method"], "source", s["boundary_source"], "n", len(s["movements"]))
print("   status:", d.get("segmentation_status"))
print("   warnings:", [w for w in d.get("warnings", []) if "segment" in w])
print("   movement[0]:", s["movements"][0])
PY

echo "== 3. manual + asesor manusia (verified)"
K=$(curl -sS -o "$WORK/r3.json" -w '%{http_code}' -X POST "http://$ADDR/api/v1/jobs" \
   -F "file=@$V" -F "declared_series=seri1" -F "segmentation=manual" -F "batas=$BATAS_MANUSIA")
echo "   HTTP $K"
"$PY" - "$WORK/r3.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1])); s=d.get("segmentation")
if not s: print("   TIDAK ADA segmentation:", d.get("message") or d); raise SystemExit
print("   method", s["method"], "source", s["boundary_source"], "n", len(s["movements"]))
print("   status:", repr(d.get("segmentation_status")))
print("   labels:", sorted(set(m["label"] for m in s["movements"])))
PY

echo "== 4. manual tanpa batas -> harus 400"
K=$(curl -sS -o "$WORK/r4.json" -w '%{http_code}' -X POST "http://$ADDR/api/v1/jobs" \
   -F "file=@$V" -F "declared_series=seri1" -F "segmentation=manual")
echo "   HTTP $K (harap 400)"
cat "$WORK/r4.json"; echo

echo "== 5. batas di luar workdir/server -> harus 400"
K=$(curl -sS -o "$WORK/r5.json" -w '%{http_code}' -X POST "http://$ADDR/api/v1/jobs" \
   -F "file=@$V" -F "declared_series=seri1" -F "segmentation=manual" -F "batas=/etc/passwd")
echo "   HTTP $K (harap 400)"
cat "$WORK/r5.json"; echo

echo "== 6. segmentation ngawur -> 400"
K=$(curl -sS -o "$WORK/r6.json" -w '%{http_code}' -X POST "http://$ADDR/api/v1/jobs" \
   -F "file=@$V" -F "declared_series=seri1" -F "segmentation=tebak")
echo "   HTTP $K (harap 400)"
cat "$WORK/r6.json"; echo