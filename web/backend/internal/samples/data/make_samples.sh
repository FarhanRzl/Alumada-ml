#!/usr/bin/env bash
# Membuat 6 klip contoh untuk galeri + thumbnail-nya.
#
# Klip dibuat sendiri dengan ffmpeg (bukan diunduh) supaya repo tidak membawa
# video berhak cipta. Isinya pola gerakan sederhana: figur bergerak naik-turun
# seperti latihan stik, dengan fase aktif dan fase jeda — cukup untuk menguji
# timeline dan pemutar, bukan untuk mengklaim apa pun soal model.
#
# Pakai:  ./make_samples.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MEDIA="$HERE/media"
THUMB="$HERE/thumb"
FFMPEG="${FFMPEG:-ffmpeg}"

mkdir -p "$MEDIA" "$THUMB"

# nama|durasi|warna-latar|fps|label-benar|catatan
CLIPS=(
  "series_01.mp4|24|0x101820|30|dribble|Fase aktif panjang, satu jeda pendek"
  "series_02.mp4|18|0x121a24|30|dribble|Dua jeda, ritme cepat"
  "series_03.mp4|32|0x0e1c18|25|rest|Jeda dominan, gerakan sedikit (klip yang tertukar di LOOCV)"
  "series_04.mp4|15|0x141018|30|dribble|Klip pendek, transisi tidak tegas"
  "series_05.mp4|28|0x1a1410|30|rest|Banyak gerakan tapi label jeda (klip yang tertukar di LOOCV)"
  "series_06.mp4|21|0x0f1520|24|dribble|Video 24 fps, menguji perbedaan frame rate"
)

for row in "${CLIPS[@]}"; do
  IFS='|' read -r name dur color fps label note <<< "$row"
  out="$MEDIA/$name"
  echo "membuat $name  (${dur}s, ${fps}fps, label=$label)"

  # Satu objek bergerak: kotak yang naik-turun + teks waktu, plus penanda
  # 'AKTIF'/'JEDA' yang berkedip menurut fase. Pemisahan fase inilah yang
  # dibaca manusia saat mencocokkan segmen timeline dengan isi video.
  "$FFMPEG" -y -v error \
    -f lavfi -i "color=c=$color:s=640x360:r=$fps:d=$dur" \
    -f lavfi -i "color=c=0xE8B923:s=64x64:r=$fps:d=$dur" \
    -filter_complex "\
      [1:v]format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='255'[ball];\
      [0:v][ball]overlay=x='(W-w)/2+120*sin(t*1.6)':y='(H-h)/2-90*abs(sin(t*0.9))'[base];\
      [base]drawtext=text='SERI ${name:7:2}  %{pts\\:hms}':fontcolor=0xD8DEE6:fontsize=22:x=20:y=20,\
      drawtext=text='FASE\\: %{eif\\:mod(floor(t/5)\\,2)\\:d}':fontcolor=0x6EE7B7:fontsize=18:x=20:y=52,\
      drawtext=text='label=$label':fontcolor=0x8A93A0:fontsize=16:x=w-tw-20:y=h-32[out]" \
    -map "[out]" -c:v libx264 -pix_fmt yuv420p -preset veryfast -crf 30 -movflags +faststart \
    "$out"

  "$FFMPEG" -y -v error -ss "$(awk "BEGIN{print $dur/2}")" -i "$out" -frames:v 1 \
    -vf "scale=480:-2" "$THUMB/${name%.mp4}.jpg"
done

# index.json: metadata galeri. label_benar dipakai halaman galeri untuk
# membandingkan prediksi dengan kenyataan — kolom itu sengaja ada.
python3 - "$MEDIA" <<'PY'
import json, os, subprocess, sys
media = sys.argv[1]
rows = [
    ("series_01", "series_01.mp4", "dribble", "Fase aktif panjang, satu jeda pendek"),
    ("series_02", "series_02.mp4", "dribble", "Dua jeda, ritme cepat"),
    ("series_03", "series_03.mp4", "rest", "Jeda dominan; klip ini tertukar di LOOCV"),
    ("series_04", "series_04.mp4", "dribble", "Klip pendek, transisi tidak tegas"),
    ("series_05", "series_05.mp4", "rest", "Banyak gerakan tapi label jeda; tertukar di LOOCV"),
    ("series_06", "series_06.mp4", "dribble", "24 fps, menguji perbedaan frame rate"),
]
items = []
for cid, fname, label, note in rows:
    path = os.path.join(media, fname)
    dur = float(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1", path], text=True).strip())
    items.append({
        "id": cid,
        "title": f"Seri {cid[-2:]}",
        "file_name": fname,
        "duration": round(dur, 3),
        "true_label": label,
        "note": note,
        "video_url": f"/api/v1/samples/{cid}/video",
        "thumb_url": f"/api/v1/samples/{cid}/thumb",
    })
out = os.path.join(os.path.dirname(media.rstrip('/')), "index.json")
with open(out, "w") as fh:
    json.dump(items, fh, indent=2)
print("index:", out, len(items), "klip")
PY

echo "selesai. ukuran total:"; du -sh "$MEDIA"
