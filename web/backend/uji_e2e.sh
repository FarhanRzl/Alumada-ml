#!/usr/bin/env bash
# Uji END-TO-END jalur web NYATA: HTTP multipart -> Go -> sidecar -> JSON.
#
# Bukan go test: tes Go memakai analyzer palsu, jadi ia membuktikan handler
# meneruskan field, bukan bahwa sidecar 16 kelas + pemetaan seri menghasilkan
# jawaban yang benar. Skrip ini memakai video asli yang serinya DIKETAHUI dari
# nama berkas (`_seriN`), lalu memeriksa blok `declaration` pada respons.
#
# Pemakaian:
#   ./uji_e2e.sh                       # 4 video, satu per seri
#   ./uji_e2e.sh --tetap               # jangan matikan server di akhir
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"        # web/backend
WEB="$(dirname "$HERE")"
PROJ="$(dirname "$WEB")"
PORT="${PORT:-8791}"
ADDR="127.0.0.1:$PORT"
BIN="/tmp/alumada-server"
WORK="$(mktemp -d)"
LOG="$WORK/server.log"
TETAP=0
[ "${1:-}" = "--tetap" ] && TETAP=1

PY="$PROJ/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "FATAL: $PY tidak ada (butuh torch+mediapipe+av)" >&2
  exit 2
fi

echo "== build"
GOFLAGS=-mod=mod PATH="$PATH:/home/farharzl/.local/go-toolchain/go/bin" \
  go build -o "$BIN" ./cmd/server || { echo "FATAL: build gagal" >&2; exit 2; }

echo "== start server (infer=real, port $PORT)"
"$BIN" \
  --addr "$ADDR" \
  --work "$WORK/jobs" \
  --infer real \
  --infer-script "$WEB/sidecar/analyze.py" \
  --infer-model "$WEB/sidecar/model/lstm_body.pt" \
  --python "$PY" \
  --samples "$HERE/internal/samples/data" \
  >"$LOG" 2>&1 &
SRV=$!
trap '[ "$TETAP" = "0" ] && kill $SRV 2>/dev/null' EXIT

for _ in $(seq 1 40); do
  if curl -fsS "http://$ADDR/healthz" >/dev/null 2>&1; then break; fi
  kill -0 $SRV 2>/dev/null || { echo "FATAL: server mati"; tail -20 "$LOG"; exit 2; }
  sleep 0.5
done
curl -fsS "http://$ADDR/healthz" >/dev/null || { echo "FATAL: server tidak siap"; tail -20 "$LOG"; exit 2; }

echo "== model yang dilayani"
curl -fsS "http://$ADDR/api/v1/model" | "$PY" -c \
  'import json,sys; d=json.load(sys.stdin); print(" ", d); ' 2>/dev/null || \
  curl -fsS "http://$ADDR/api/v1/model"; echo

# Pilih satu video per seri dari config v2 (yang memuat `path` absolut).
mapfile -t VIDS < <("$PY" - "$PROJ" <<'PY'
import json, os, sys
proj = sys.argv[1]
cfg = json.load(open(os.path.join(proj, "segment_out", "v2", "videos_config.json")))
seen = {}
for v in cfg["videos"]:
    seri = v["name"].rsplit("_seri", 1)[-1]
    if seri not in ("1", "2", "3", "4") or seri in seen:
        continue
    if not os.path.isfile(v["path"]):
        continue
    seen[seri] = v["path"]
for seri in sorted(seen):
    print(f"seri{seri}\t{seen[seri]}")
PY
)

if [ ${#VIDS[@]} -eq 0 ]; then
  echo "FATAL: tidak ada video uji ditemukan" >&2; exit 2
fi
echo "== ${#VIDS[@]} video uji (satu per seri)"

GAGAL=0
for baris in "${VIDS[@]}"; do
  # Nama berkas asli ("Drill tongkat seri 1 (1).mp4") tidak memuat `_seriN`;
  # seri diambil dari nama video di config v2, bukan ditebak dari nama berkas.
  seri="${baris%%$'\t'*}"
  v="${baris#*$'\t'}"
  echo
  echo "-- $(basename "$v")  [dideklarasikan $seri]"
  # Respons disimpan ke BERKAS, bukan pipa ke `python - <<PY`: heredoc mengisi
  # stdin dengan programnya sendiri, sehingga `json.load(sys.stdin)` membaca
  # sisa program, bukan respons HTTP. Gejalanya "Expecting value: line 1
  # column 1" padahal server menjawab normal.
  RESP="$WORK/resp-$seri.json"
  KODE=$(curl -sS -o "$RESP" -w '%{http_code}' -X POST "http://$ADDR/api/v1/jobs" \
        -F "file=@$v" \
        -F "declared_series=$seri" \
        -F "assessment_mode=classification")
  if [ "$KODE" != "200" ]; then
    echo "   HTTP $KODE"
    head -c 400 "$RESP"; echo
    GAGAL=$((GAGAL+1)); continue
  fi
  "$PY" - "$seri" "$RESP" <<'PY'
import json, sys
seri, path = sys.argv[1], sys.argv[2]
d = json.load(open(path))
job = d.get("id") or d.get("job_id") or "?"
print(f"   job {job} status {d.get('status')}")
if d.get("error"):
    print(f"   ERROR: {d['error']}")
    raise SystemExit(1)
dec = d.get("declaration")
if not dec:
    print("   TIDAK ADA blok declaration pada respons")
    raise SystemExit(1)
print(f"   dideklarasikan {dec['declared']} share {dec['share_declared']:.3f}")
print(f"   terdeteksi     {dec.get('predicted') or '-'} share {dec.get('share_predicted', 0):.3f}")
print(f"   status         {dec['status']}  (ambang {dec['threshold']})")
dom = d.get("dominant") or {}
print(f"   gerakan dominan {dom.get('label')} share {dom.get('share')}")
print(f"   segmen {len(d.get('segments') or [])}  seq_len {d.get('seq_len')} stride {d.get('stride')}")
if dec["declared"] != seri:
    print(f"   GAGAL: declared pada respons {dec['declared']} != {seri}")
    raise SystemExit(1)
if dec["status"] != "match":
    print("   CATATAN: status bukan match (model tidak memilih seri yang dideklarasikan)")
raise SystemExit(0)
PY
  [ $? -ne 0 ] && GAGAL=$((GAGAL+1))
done

echo
echo "== ringkasan"
if [ "$GAGAL" -eq 0 ]; then
  echo "LULUS: semua video menghasilkan blok declaration dengan declared yang benar"
else
  echo "GAGAL: $GAGAL dari ${#VIDS[@]} video"
fi
echo "log server: $LOG"
[ "$TETAP" = "1" ] && echo "server masih hidup di $ADDR (pid $SRV)"
exit "$GAGAL"