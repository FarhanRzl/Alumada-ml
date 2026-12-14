"""Tahap 2 — anotasi manual dua ujung tongkat.

Kenapa server HTTP kecil dan bukan GUI desktop: notebook Kaggle tidak punya
display, dan anotasi harus bisa dilakukan di mesin yang sama dengan video
berada. Satu file HTML yang disajikan server stdlib bisa dibuka di browser
mana pun yang menjangkau port itu (localhost saat di laptop; SSH tunnel atau
Kaggle's proxy saat di Kaggle).

Alur yang dipaksakan oleh alat ini, dan alasannya:

    klik ujung A -> klik ujung B -> [Enter] simpan -> frame maju

Urutannya penting. Kalau urutan dua ujung bebas, sudut tongkat bisa berbeda
180 derajat antar frame dan fitur `angle_deg` jadi sampah. Alat ini menolak
menyimpan kalau kedua ujung berimpit (< 8 px) karena itu hampir pasti salah
klik, bukan tongkat sependek itu.

Format simpan: satu CSV anotasi per klip dengan kolom = STICK_CSV_COLUMNS
subset (`frame`, `t`, `a_x`, `a_y`, `b_x`, `b_y`, `length_px`, `angle_deg`,
`frame_w`, `frame_h`). Notebook 03 mengubahnya menjadi label YOLO-pose.
"""

from __future__ import annotations

import csv
import json
import math
import os
import threading
import time
from dataclasses import dataclass, asdict, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from .schema import STICK_CSV_COLUMNS

# Kolom yang ditulis alat anotasi. `stick_source` diisi "manual" supaya
# notebook 03 bisa membedakan anotasi manusia dari hasil tracking.
ANNOTATION_COLUMNS: tuple[str, ...] = (
    "clip",
    "series",
    "frame",
    "t",
    "stick_source",
    "a_x",
    "a_y",
    "a_conf",
    "b_x",
    "b_y",
    "b_conf",
    "length_px",
    "angle_deg",
    "frame_w",
    "frame_h",
)

MIN_STICK_LENGTH_PX = 8.0


# --------------------------------------------------------------------------- #
# Geometri tongkat
# --------------------------------------------------------------------------- #


def stick_geometry(
    a: tuple[float, float], b: tuple[float, float]
) -> tuple[float, float]:
    """Kembalikan (length_px, angle_deg).

    Sudut 0..180 terhadap sumbu-x gambar, diukur dari ujung A ke ujung B.
    Rentang 0..180 (bukan -180..180) karena tongkat adalah segmen tak
    berarah: tongkat yang sama dipegang terbalik harus menghasilkan sudut yang
    sama, bukan selisih 180 derajat yang akan mengacaukan LSTM.
    """
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return 0.0, 0.0
    ang = math.degrees(math.atan2(dy, dx))
    if ang < 0:
        ang += 180.0
    if ang >= 180.0:
        ang -= 180.0
    return length, ang


def validate_annotation(
    a: tuple[float, float],
    b: tuple[float, float],
    frame_w: int,
    frame_h: int,
    min_length: float = MIN_STICK_LENGTH_PX,
) -> str | None:
    """Kembalikan pesan kesalahan, atau None kalau anotasi sah."""
    length, _ = stick_geometry(a, b)
    if length < min_length:
        return (
            f"kedua ujung hanya {length:.1f} px terpisah "
            f"(minimum {min_length:.0f} px) — hampir pasti salah klik"
        )
    for name, (x, y) in (("A", a), ("B", b)):
        if not (0 <= x <= frame_w and 0 <= y <= frame_h):
            return f"ujung {name} di luar frame ({x:.0f},{y:.0f}) vs {frame_w}x{frame_h}"
    return None


# --------------------------------------------------------------------------- #
# Penyimpanan anotasi
# --------------------------------------------------------------------------- #


@dataclass
class Annotation:
    clip: str
    series: int
    frame: int
    t: float
    ax: float
    ay: float
    bx: float
    by: float
    frame_w: int
    frame_h: int

    @property
    def length_px(self) -> float:
        return stick_geometry((self.ax, self.ay), (self.bx, self.by))[0]

    @property
    def angle_deg(self) -> float:
        return stick_geometry((self.ax, self.ay), (self.bx, self.by))[1]

    def as_row(self) -> dict:
        return {
            "clip": self.clip,
            "series": self.series,
            "frame": self.frame,
            "t": round(self.t, 4),
            "stick_source": "manual",
            "a_x": round(self.ax, 2),
            "a_y": round(self.ay, 2),
            "a_conf": 1.0,
            "b_x": round(self.bx, 2),
            "b_y": round(self.by, 2),
            "b_conf": 1.0,
            "length_px": round(self.length_px, 2),
            "angle_deg": round(self.angle_deg, 2),
            "frame_w": self.frame_w,
            "frame_h": self.frame_h,
        }


class AnnotationStore:
    """Penyimpanan anotasi per klip, tahan crash.

    Setiap kali `save()` dipanggil, seluruh CSV klip itu ditulis ulang. CSV
    kecil (satu baris per frame teranotasi, ratusan baris), jadi penulisan
    ulang penuh lebih aman daripada append: tidak ada baris duplikat saat
    anotator memperbaiki frame yang sama.

    Thread lock dipakai karena server HTTP-nya threaded — request simpan bisa
    datang bersamaan dengan request status dari tab yang sama.
    """

    def __init__(self, out_dir: str, clip: str, series: int):
        self.out_dir = out_dir
        self.clip = clip
        self.series = series
        self._lock = threading.Lock()
        self._items: dict[int, Annotation] = {}
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, f"{clip}_stick_annotations.csv")
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    a = Annotation(
                        clip=r.get("clip") or self.clip,
                        series=int(float(r.get("series") or self.series)),
                        frame=int(float(r["frame"])),
                        t=float(r["t"]),
                        ax=float(r["a_x"]),
                        ay=float(r["a_y"]),
                        bx=float(r["b_x"]),
                        by=float(r["b_y"]),
                        frame_w=int(float(r["frame_w"])),
                        frame_h=int(float(r["frame_h"])),
                    )
                except (KeyError, TypeError, ValueError):
                    continue
                self._items[a.frame] = a

    @property
    def count(self) -> int:
        return len(self._items)

    def frames(self) -> list[int]:
        return sorted(self._items)

    def get(self, frame: int) -> Annotation | None:
        return self._items.get(frame)

    def save(self, ann: Annotation) -> None:
        err = validate_annotation(
            (ann.ax, ann.ay), (ann.bx, ann.by), ann.frame_w, ann.frame_h
        )
        if err:
            raise ValueError(err)
        with self._lock:
            self._items[ann.frame] = ann
            self._flush()

    def delete(self, frame: int) -> bool:
        with self._lock:
            if frame not in self._items:
                return False
            del self._items[frame]
            self._flush()
            return True

    def _flush(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ANNOTATION_COLUMNS), extrasaction="ignore")
            w.writeheader()
            for fr in sorted(self._items):
                w.writerow(self._items[fr].as_row())
        os.replace(tmp, self.path)

    def to_dict(self) -> dict:
        return {str(fr): asdict(self._items[fr]) for fr in sorted(self._items)}


# --------------------------------------------------------------------------- #
# Server anotasi
# --------------------------------------------------------------------------- #

_HTML = r"""<!doctype html>
<meta charset="utf-8">
<title>Anotasi tongkat — __CLIP__</title>
<style>
  :root{--bg:#111;--fg:#eee;--acc:#4ea8ff;--acc2:#ff9f4e;--ok:#39d353;--bad:#ff5f56}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--fg);
       font:14px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;display:flex;
       flex-direction:column;height:100vh}
  header{padding:8px 12px;border-bottom:1px solid #262626;display:flex;gap:14px;
         align-items:center;flex-wrap:wrap}
  header b{color:var(--acc)}
  main{flex:1;position:relative;overflow:hidden;display:flex;
       align-items:center;justify-content:center;background:#000}
  canvas{max-width:100%;max-height:100%;cursor:crosshair}
  footer{padding:8px 12px;border-top:1px solid #262626;display:flex;gap:8px;
         align-items:center;flex-wrap:wrap}
  input[type=number]{width:80px;background:#1b1b1b;color:var(--fg);
                     border:1px solid #333;padding:3px 6px;border-radius:3px}
  button{background:#1f1f1f;color:var(--fg);border:1px solid #3a3a3a;
         padding:5px 11px;border-radius:3px;cursor:pointer;font:inherit}
  button:hover{background:#2a2a2a;border-color:#555}
  button.primary{border-color:var(--ok);color:var(--ok)}
  button.danger{border-color:var(--bad);color:var(--bad)}
  .pill{padding:2px 8px;border-radius:999px;background:#1c1c1c;border:1px solid #333}
  .ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--acc2)}
  #msg{min-height:1.4em}
</style>
<header>
  <span>klip <b>__CLIP__</b> (seri __SERIES__)</span>
  <span class="pill">frame <b id="fnum">0</b>/<span id="ftot">?</span></span>
  <span class="pill">t = <b id="fsec">0.000</b> s</span>
  <span class="pill">teranotasi <b id="fcount">0</b></span>
  <span class="pill" id="state">—</span>
</header>
<main><canvas id="cv"></canvas></main>
<footer>
  <button id="prev">◀ ←</button>
  <button id="next">→ ▶</button>
  <label>±<input id="step" type="number" value="1" min="1" max="120"></label>
  <button id="a10">−10</button>
  <button id="p10">+10</button>
  <label>lompat <input id="jump" type="number" value="0" min="0"></label>
  <button id="gojump">go</button>
  <span style="flex:1"></span>
  <button id="undo">batalkan 2 titik</button>
  <button id="del" class="danger">hapus anotasi</button>
  <button id="save" class="primary">simpan (Enter)</button>
</footer>
<div id="msg" style="padding:0 12px 8px"></div>
<script>
const CLIP = "__CLIP__", SERIES = __SERIES__;
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
let meta=null, points=[], current=0, total=0, annotated=new Set();
let img = new Image();

function say(t, cls){ const m=document.getElementById('msg'); m.textContent=t; m.className=cls||''; }

async function loadMeta(){
  const r = await fetch('/api/meta'); meta = await r.json();
  total = meta.frames; current = meta.resume_frame;
  annotated = new Set(meta.annotated_frames);
  document.getElementById('ftot').textContent = total-1;
  await showFrame(current);
}

async function showFrame(i){
  current = Math.max(0, Math.min(i, total-1));
  img = new Image();
  img.onload = ()=>{ cv.width=img.naturalWidth; cv.height=img.naturalHeight; draw(); };
  img.src = '/api/frame?i='+current+'&t='+Date.now();
  const prev = await (await fetch('/api/annotation?i='+current)).json();
  if (prev && prev.a_x !== undefined && prev.a_x !== null){
    points = [[prev.a_x,prev.a_y],[prev.b_x,prev.b_y]];
    say('frame ini sudah dianotasi (dimuat ulang)', 'warn');
  } else { points = []; }
  if (meta.frame_w && img.naturalWidth && Math.abs(img.naturalWidth-meta.frame_w)>2){
    meta.frame_w = img.naturalWidth; meta.frame_h = img.naturalHeight;
  }
  document.getElementById('fnum').textContent = current;
  document.getElementById('fsec').textContent = (current/meta.fps).toFixed(3);
  document.getElementById('fcount').textContent = annotated.size;
  draw();
}

function draw(){
  if (!img.naturalWidth) return;
  ctx.drawImage(img,0,0);
  const sx = cv.width/img.naturalWidth, sy = cv.height/img.naturalHeight;
  if (points.length>=1){
    ctx.strokeStyle='#4ea8ff'; ctx.fillStyle='#4ea8ff';
    ctx.beginPath(); ctx.arc(points[0][0]*sx,points[0][1]*sy,7,0,7); ctx.fill();
  }
  if (points.length===2){
    ctx.strokeStyle='#39d353'; ctx.lineWidth=3;
    ctx.beginPath(); ctx.moveTo(points[0][0]*sx,points[0][1]*sy);
    ctx.lineTo(points[1][0]*sx,points[1][1]*sy); ctx.stroke();
    ctx.fillStyle='#ff9f4e';
    ctx.beginPath(); ctx.arc(points[1][0]*sx,points[1][1]*sy,7,0,7); ctx.fill();
    const dx=points[1][0]-points[0][0], dy=points[1][1]-points[0][1];
    let ang = Math.atan2(dy,dx)*180/Math.PI; if (ang<0) ang+=180; if (ang>=180) ang-=180;
    say('panjang '+Math.hypot(dx,dy).toFixed(1)+' px | sudut '+ang.toFixed(1)+'°','ok');
  } else if (points.length===1){
    say('klik ujung B','warn');
  } else {
    say('klik ujung A', '');
  }
  document.getElementById('state').textContent = annotated.has(current) ? '✔ tersimpan' : '○ belum';
  document.getElementById('state').className = 'pill ' + (annotated.has(current)?'ok':'');
}

cv.addEventListener('click', ev=>{
  const r = cv.getBoundingClientRect();
  const x = (ev.clientX-r.left)*cv.width/r.width  * (img.naturalWidth/cv.width);
  const y = (ev.clientY-r.top )*cv.height/r.height* (img.naturalHeight/cv.height);
  if (points.length===2) points=[];
  points.push([x,y]);
  draw();
});

async function save(){
  if (points.length!==2){ say('butuh dua titik dulu','bad'); return; }
  const body = {clip:CLIP, series:SERIES, frame:current, t:current/meta.fps,
                ax:points[0][0], ay:points[0][1], bx:points[1][0], by:points[1][1],
                frame_w:cv.width, frame_h:cv.height};
  const r = await fetch('/api/save',{method:'POST',headers:{'Content-Type':'application/json'},
                                     body:JSON.stringify(body)});
  const j = await r.json();
  if (!j.ok){ say('DITOLAK: '+j.error,'bad'); return; }
  annotated.add(current);
  document.getElementById('fcount').textContent = annotated.size;
  say('tersimpan frame '+current+' ('+annotated.size+' total)','ok');
  await showFrame(current + parseInt(document.getElementById('step').value||1));
}

async function del(){
  const r = await fetch('/api/delete?i='+current,{method:'POST'});
  const j = await r.json();
  if (j.ok){ annotated.delete(current); say('anotasi frame '+current+' dihapus','warn'); }
  else { say('tidak ada anotasi di frame ini','bad'); }
  points=[]; draw();
}

document.getElementById('save').onclick = save;
document.getElementById('del').onclick  = del;
document.getElementById('undo').onclick = ()=>{ points=[]; draw(); };
document.getElementById('prev').onclick = ()=> showFrame(current-1);
document.getElementById('next').onclick = ()=> showFrame(current+1);
document.getElementById('a10').onclick  = ()=> showFrame(current-10);
document.getElementById('p10').onclick  = ()=> showFrame(current+10);
document.getElementById('gojump').onclick=()=> showFrame(parseInt(document.getElementById('jump').value||0));

document.addEventListener('keydown', e=>{
  const tag = (e.target.tagName||'').toLowerCase();
  if (tag==='input'){ if (e.key==='Enter'){ e.target.blur(); showFrame(current);} return; }
  const step = parseInt(document.getElementById('step').value||1);
  if (e.key==='ArrowLeft'){ e.preventDefault(); showFrame(current-step); }
  else if (e.key==='ArrowRight'){ e.preventDefault(); showFrame(current+step); }
  else if (e.key==='Enter'){ e.preventDefault(); save(); }
  else if (e.key==='Backspace'){ e.preventDefault(); del(); }
  else if (e.key==='Escape'){ points=[]; draw(); }
});

loadMeta();
</script>
"""


@dataclass
class AnnotationSession:
    """Konfigurasi sesi anotasi satu klip."""

    clip: str
    video_path: str
    series: int = 1
    out_dir: str = "."
    port: int = 8765
    host: str = "127.0.0.1"
    fps_override: float | None = None
    jpeg_quality: int = 88
    max_side: int = 1280
    extra: dict = field(default_factory=dict)


class _FrameCache:
    """Cache frame JPEG sederhana dengan jendela bergerak.

    Anotasi bergerak maju lalu kadang mundur untuk memperbaiki. Membuka ulang
    video dan seek per request akan membuat UI tersendat; menyimpan semua
    frame akan memakan GB. Jendela 256 frame di sekitar posisi terakhir cukup:

    frame 1280x720 JPEG q88 ~= 130 KB, 256 frame ~= 33 MB. Aman.
    """

    def __init__(self, src: str, fps: float, quality: int, max_side: int, window: int = 256):
        self.src = src
        self.fps = fps
        self.quality = quality
        self.max_side = max_side
        self.window = window
        self._cache: dict[int, bytes] = {}
        self._order: list[int] = []
        self._lock = threading.Lock()
        self._decoder = None
        self._next_index = 0

    def _open(self):
        from arn.io import iter_frames  # noqa: PLC0415

        self._decoder = iter_frames(self.src, stride=1)
        self._next_index = 0

    def get(self, index: int) -> bytes | None:
        from .pose import _resize_keep  # noqa: PLC0415

        with self._lock:
            if index in self._cache:
                return self._cache[index]
            if self._decoder is None:
                self._open()
            if index < self._next_index:
                # mundur: buka ulang dari awal (klip pendek, biayanya kecil)
                self._open()
            while self._next_index <= index:
                try:
                    frame = next(self._decoder)
                except StopIteration:
                    return None
                frame = frame[0] if isinstance(frame, tuple) else frame
                if self._next_index == index:
                    resized, _ = _resize_keep(frame, self.max_side)
                    data = _encode_jpeg(resized, self.quality)
                    self._cache[index] = data
                    self._order.append(index)
                    while len(self._order) > self.window:
                        drop = self._order.pop(0)
                        self._cache.pop(drop, None)
                    self._next_index += 1
                    return data
                self._next_index += 1
            return self._cache.get(index)


def _encode_jpeg(frame_rgb, quality: int) -> bytes:
    """Encode JPEG. Pillow dipakai kalau ada; kalau tidak, gagal dengan pesan jelas."""
    try:
        from PIL import Image  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "Pillow dibutuhkan untuk server anotasi (encode JPEG). Jalankan: pip install pillow"
        ) from exc
    import io  # noqa: PLC0415

    buf = io.BytesIO()
    Image.fromarray(frame_rgb).save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def _make_handler(session: AnnotationSession, store: AnnotationStore, cache: _FrameCache, total_frames: int, fps: float):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # senyap: jangan banjiri notebook
            pass

        def _send(self, code: int, body: bytes, ctype: str = "text/plain"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200):
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/":
                html = (_HTML
                        .replace("__CLIP__", session.clip)
                        .replace("__SERIES__", str(session.series)))
                return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            if u.path == "/api/meta":
                return self._json({
                    "clip": session.clip, "series": session.series,
                    "frames": total_frames, "fps": fps,
                    "annotated_frames": store.frames(),
                    "resume_frame": _resume_frame(store, total_frames),
                    "frame_w": None, "frame_h": None,
                })
            if u.path == "/api/frame":
                i = int(float(q.get("i", ["0"])[0]))
                data = cache.get(i)
                if data is None:
                    return self._send(404, b"frame tidak ada")
                return self._send(200, data, "image/jpeg")
            if u.path == "/api/annotation":
                i = int(float(q.get("i", ["0"])[0]))
                a = store.get(i)
                if a is None:
                    return self._json({})
                return self._json(asdict(a))
            return self._send(404, b"tidak ada")

        def do_POST(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path == "/api/save":
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                try:
                    payload = json.loads(raw)
                    ann = Annotation(
                        clip=str(payload["clip"]),
                        series=int(payload["series"]),
                        frame=int(payload["frame"]),
                        t=float(payload["t"]),
                        ax=float(payload["ax"]), ay=float(payload["ay"]),
                        bx=float(payload["bx"]), by=float(payload["by"]),
                        frame_w=int(payload["frame_w"]), frame_h=int(payload["frame_h"]),
                    )
                    store.save(ann)
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    return self._json({"ok": False, "error": str(exc)}, 400)
                return self._json({"ok": True, "count": store.count, "path": store.path})
            if u.path == "/api/delete":
                i = int(float(q.get("i", ["0"])[0]))
                return self._json({"ok": store.delete(i)})
            return self._send(404, b"tidak ada")

    return Handler


def _resume_frame(store: AnnotationStore, total: int) -> int:
    """Frame yang paling masuk akal dibuka pertama kali.

    Kalau sudah ada anotasi, buka frame terakhir + 1 (melanjutkan kerja).
    Kalau belum, buka frame 0.
    """
    if store.count == 0:
        return 0
    last = max(store.frames())
    return min(last + 1, max(total - 1, 0))


def serve_annotation(session: AnnotationSession, block: bool = True, timeout_s: float | None = None):
    """Jalankan server anotasi.

    `block=True` menahan sampai Ctrl-C (dipakai di notebook dengan sel terakhir).
    `block=False` mengembalikan (server, thread) supaya bisa dites tanpa
    menggantung proses.
    """
    from arn.io import probe as av_probe  # noqa: PLC0415

    meta = av_probe(session.video_path)
    fps = session.fps_override or meta.fps
    if not fps or fps <= 0:
        raise RuntimeError(f"fps tidak terbaca dari {session.video_path}; set fps_override")
    total = int(round(meta.duration * fps)) if meta.duration else (meta.n_frames_est or 0)
    if total <= 0:
        raise RuntimeError(f"jumlah frame tidak terbaca dari {session.video_path}")

    store = AnnotationStore(session.out_dir, session.clip, session.series)
    cache = _FrameCache(session.video_path, fps, session.jpeg_quality, session.max_side)
    handler = _make_handler(session, store, cache, total, fps)
    httpd = ThreadingHTTPServer((session.host, session.port), handler)
    httpd.daemon_threads = True

    print(f"Anotasi '{session.clip}': {total} frame @ {fps:.2f} fps")
    print(f"  buka  http://{session.host}:{session.port}/")
    print(f"  sudah ada {store.count} anotasi -> {store.path}")
    print("  Ctrl-C untuk berhenti.")

    if not block:
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        return httpd, th

    t0 = time.time()
    try:
        if timeout_s:
            threading.Timer(timeout_s, httpd.shutdown).start()
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\ndihentikan.")
    finally:
        httpd.server_close()
    print(f"selesai; {store.count} anotasi tersimpan di {store.path}")
    return httpd, None


# --------------------------------------------------------------------------- #
# Konversi anotasi -> label YOLO-pose (dipakai notebook 03)
# --------------------------------------------------------------------------- #


def annotations_to_yolo_pose(
    csv_path: str,
    clip_width: int | None = None,
    clip_height: int | None = None,
) -> list[str]:
    """Ubah CSV anotasi menjadi baris label YOLO-pose (format ultralytics).

    Format YOLO-pose untuk 2 keypoint (satu instans per baris):

        class cx cy w h  x1 y1 v1  x2 y2 v2

    di mana cx,cy,w,h dan x,y TERNORMALISASI 0..1 terhadap ukuran gambar, dan
    v = 2 berarti "visible dan terlabel".

    Bbox diturunkan dari dua ujung dengan sedikit padding, karena tongkat
    adalah segmen: bbox yang menempel persis di garis akan menghasilkan
    tinggi/lebar nol untuk tongkat yang vertikal atau horizontal, dan YOLO
    tidak bisa dilatih dengan bbox berluas nol.
    """
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                ax, ay = float(r["a_x"]), float(r["a_y"])
                bx, by = float(r["b_x"]), float(r["b_y"])
                fw = clip_width or int(float(r["frame_w"]))
                fh = clip_height or int(float(r["frame_h"]))
            except (KeyError, TypeError, ValueError):
                continue
            if fw <= 0 or fh <= 0:
                continue
            x0, x1 = min(ax, bx), max(ax, bx)
            y0, y1 = min(ay, by), max(ay, by)
            # padding minimal 2% sisi terpanjang supaya bbox tidak degenerate
            pad = max(max(x1 - x0, y1 - y0) * 0.5, 2.0)
            x0, x1 = max(0.0, x0 - pad), min(float(fw), x1 + pad)
            y0, y1 = max(0.0, y0 - pad), min(float(fh), y1 + pad)
            w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
            cx, cy = (x0 + x1) / 2 / fw, (y0 + y1) / 2 / fh
            rows.append(
                "0 "
                f"{cx:.6f} {cy:.6f} {w / fw:.6f} {h / fh:.6f} "
                f"{ax / fw:.6f} {ay / fh:.6f} 2 "
                f"{bx / fw:.6f} {by / fh:.6f} 2"
            )
    return rows


def annotation_csv_to_dataframe(csv_path: str):
    """Baca anotasi ke pandas DataFrame. Pandas opsional (hanya untuk analisis)."""
    import pandas as pd  # noqa: PLC0415

    df = pd.read_csv(csv_path)
    missing = [c for c in ANNOTATION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path}: kolom hilang {missing}")
    return df
