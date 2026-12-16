#!/usr/bin/env python3
"""Sidecar inferensi: video -> segmen + probabilitas, JSON ke stdout.

Dipakai server Go (`internal/infer/pytorch.go`) sebagai satu kali proses per
job: `os/exec` memanggil skrip ini, membaca stdout, dan menerjemahkan JSON ke
`JobResult`. Satu proses per job, bukan server HTTP yang menganggur.

KENAPA SUBPROSES, BUKAN HTTP LOKAL (PRD §W6 menulis "HTTP lokal"):
  Server HTTP lokal menambah tiga hal yang harus dijaga — port (bentrok kalau
  dua sesi), lifecycle (proses yatim setelah server Go mati), dan state
  (model yang tetap terisi memori). Untuk satu permintaan per job, subproses
  memberi isolasi yang sama tanpa satu pun dari ketiganya. Biayanya ~2-4 s
  muat torch + MediaPipe, diukur di mesin ini.

ALUR
  video --PyAV--> frame --MediaPipe Pose Landmarker--> 13 titik
        --> mpstick.features (normalisasi torso, imputasi, sudut)
        --> window seq_len/stride DARI ARTEFAK --> LSTM -> probabilitas/window
        --> digabung jadi segmen waktu --> JSON

Geometri window TIDAK dipilih di sini. Model seri 4 kelas memakai 48/8, model
gerakan 16 kelas memakai 128/16; memakai angka yang salah menghasilkan label
salah TANPA error (terukur pada klip `s1_g1`: 48/8 -> `s2_g1`). Nilai dibaca
dari paket model, dan output JSON mencantumkan yang benar-benar dipakai.

Yang TIDAK dilakukan di sini: memilih ambang kualitas. Ambang `ok/low/unsure`
milik `internal/infer/client.go` supaya UI dan sidecar tidak punya dua definisi.
Sidecar mengirim `confidence` mentah; Go yang memberi cap.

Pemakaian:
    python analyze.py --video clip.mp4 --model model/lstm_body.pt
    python analyze.py --video clip.mp4 --model model/lstm_body.pt --json-errors
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
AR = os.environ.get("MPSTICK_SRC") or os.path.normpath(
    os.path.join(HERE, "..", "..", "action-recognition"))
if AR not in sys.path:
    sys.path.insert(0, AR)
if HERE not in sys.path:
    # `assessment` adalah paket di direktori ini. Tanpa entri ini, pemanggilan
    # lewat path absolut dari proses lain (Go) gagal import meski berkasnya ada.
    sys.path.insert(0, HERE)


def fail(kind: str, message: str, code: int = 3) -> "NoReturn":  # noqa: F821
    """Kegagalan yang bisa ditindaklanjuti, bukan traceback."""
    json.dump({"error": {"kind": kind, "message": message}}, sys.stdout)
    sys.stdout.write("\n")
    sys.stdout.flush()
    raise SystemExit(code)


def muat_model(path: str):
    import torch
    from mpstick.lstm import TrainConfig, build_model

    if not os.path.isfile(path):
        fail("not_ready", f"artefak model tidak ada: {path}")
    pak = torch.load(path, map_location="cpu", weights_only=False)
    cfg = TrainConfig(**{k: v for k, v in pak.get("cfg", {}).items()
                         if k in TrainConfig.__dataclass_fields__})
    cfg.device = "cpu"
    model = build_model(int(pak["dim"]), int(pak["n_classes"]), cfg)
    model.load_state_dict(pak["state_dict"])
    model.eval()
    return model, pak, cfg


def model_version(path: str, pak: dict, seq_len: int, stride: int) -> str:
    """Versi model yang berasal dari ISI artefak, bukan dari nama berkas.

    Mengapa bukan sekadar nama berkas: dua `lstm_body.pt` dengan bobot berbeda
    akan tampak sama di manifest, dan hasil lama jadi mustahil dipisahkan dari
    hasil baru. Rangkaian ini memuat hal-hal yang benar-benar mengubah prediksi
    -- jumlah kelas, geometri window, epoch terbaik -- sehingga perbedaan
    sekecil apa pun terbaca.

    `best_epoch` boleh kosong (artefak lama); jangan diganti angka karangan.
    """
    return (f"{os.path.basename(path)}:n{int(pak.get('n_classes') or 0)}"
            f":dim{int(pak.get('dim') or 0)}:{int(pak.get('seq_len') or seq_len)}"
            f"/{int(pak.get('stride') or stride)}:ep{pak.get('best_epoch')}")


def ekstrak_pose(video: str):
    from mpstick.pose import PoseConfig, extract_clip_pose

    cfg = PoseConfig(
        camera="static",          # job web: rekaman ponsel diam di tripod
        roi_enabled=False,        # diukur: ROI memotong tongkat, 58% frame recheck
        max_side=720,
        model_complexity=1,
    )
    rows, res = extract_clip_pose(video, cfg, clip_name="upload", series=0,
                                  progress_every=0)  # 0 = jangan cetak progres:
    # stdout adalah kanal JSON. Satu baris "  [upload] 300 frame | ..." akan
    # membuat json.loads di Go gagal, dan pesannya tidak akan menunjuk ini.
    return rows, res


def normalisasi_orientasi(video: str) -> tuple[str, bool]:
    """Samakan berkas dengan yang dilihat model saat latih: rotasi DAN fps.

    Dua alasan, keduanya terukur -- bukan kehati-hatian umum.

    (1) ROTASI. Dua pembaca di rantai ini bersikap berbeda terhadap metadata
    rotasi: ffmpeg MENERAPKANnya, PyAV (yang dipakai `iter_frames`)
    MENGABAIKANnya. Akibatnya, video ponsel tegak (rotation=-90) masuk
    MediaPipe sebagai frame miring: pose TETAP terdeteksi sehingga tidak ada
    galat, tetapi koordinat tertranspos (korelasi x_mentah~y_potong +0.918 pada
    klip yang diukur -- docs/CATATAN-ORIENTASI-VIDEO.md).

    (2) FPS. Tahap 4 pipeline latih menormalkan SEMUA klip ke 30 fps CFR
    sebelum pose diekstrak. `seq_len` adalah satuan FRAME: pada sumber 59.9 fps
    window 128 frame = 2.14 s, bukan 4.27 s. Diukur pada 5 berkas >30 fps
    (uji_fps.py): label GERAKAN berubah pada 3 dari 5 berkas ketika fps
    sumber dipertahankan dibanding dinormalkan ke 30 -- `s1_g1` menjadi
    `s3_g1`, `s4_g4` menjadi `s2_g4`, `s1_g1` menjadi `s4_g4`. Seri tetap sama
    pada 5/5 (semua gerakan satu berkas berasal dari seri yang sama), jadi
    tanpa normalisasi pemeriksaan deklarasi masih benar tetapi label gerakan
    yang ditampilkan ke pengguna salah.

    Berkas yang SUDAH 30 fps CFR tanpa rotasi TIDAK ditranskode: diukur pada 8
    berkas (uji_transkode_30.py), reencode dengan argumen Tahap 4 netral 8/8.
    Jadi biaya transkode hanya dibayar oleh unggahan yang memang berbeda dari
    distribusi latih.

    Kembalikan (path_yang_dipakai, diubah). Pemanggil WAJIB menghapus berkas
    sementara bila `diubah` benar.
    """
    import json as _json
    import shutil
    import subprocess
    import tempfile

    if not shutil.which("ffprobe"):
        # Tanpa ffprobe kita tidak bisa tahu rotasi/fps. Menebak "tidak perlu
        # normalisasi" akan menghasilkan koordinat tertranspos tanpa tanda;
        # lebih baik gagal dengan pesan yang bisa ditindaklanjuti.
        raise RuntimeError(
            "ffprobe tidak ada: rotasi dan fps berkas tidak bisa diperiksa, "
            "sehingga normalisasi tidak bisa dipastikan. Pasang ffmpeg/ffprobe.")

    rot = 0
    # ffprobe, BUKAN arn.io.probe: `_rotation_of` di sana membaca
    # stream.metadata["side_data"/"rotate"] yang tidak pernah diisi PyAV,
    # jadi ia SELALU melaporkan 0 (lihat docs/CATATAN-ORIENTASI-VIDEO.md).
    # Diukur pada klip rot=-90: arn.io.probe -> 0, ffprobe -> -90.
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=avg_frame_rate:stream_side_data=rotation",
         "-of", "json", video], capture_output=True, text=True)
    fps = 0.0
    try:
        data = _json.loads(out.stdout or "{}")
        st = (data.get("streams") or [{}])[0]
        for sd in st.get("side_data_list") or []:
            if sd.get("rotation") is not None:
                rot = int(sd["rotation"])
                break
        rate = st.get("avg_frame_rate") or ""
        if "/" in rate:
            a_, b_ = rate.split("/")[:2]
            fps = float(a_) / float(b_) if float(b_) else 0.0
    except Exception:
        rot, fps = 0, 0.0

    butuh_rotasi = rot % 360 != 0
    # Toleransi 0.5 fps: 29.87 dan 30.0 diperlakukan sama. Lebih ketat dari ini
    # akan mentranskode berkas yang praktis CFR 30 tanpa manfaat.
    # fps == 0 berarti laju TIDAK TERBACA, bukan "sudah 30": menormalkan adalah
    # pilihan yang aman dan murah, sedangkan melewati normalisasi bisa membuat
    # window 128 frame membaca rentang waktu yang salah tanpa satu pun tanda.
    butuh_fps = fps <= 0 or abs(fps - 30.0) > 0.5
    if not (butuh_rotasi or butuh_fps):
        return video, False
    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            f"video butuh normalisasi (rotasi {rot} derajat, fps {fps:.2f}) "
            "tetapi ffmpeg tidak ada; tanpa ffmpeg koordinat pose bisa "
            "tertranspos atau window membaca rentang waktu yang salah")

    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False,
                                      dir=os.environ.get("TMPDIR") or None)
    tmp.close()
    # Argumen sama dengan `cut()` Tahap 4: fps CFR + pad genap + crf 18.
    # `scale=720:720` TIDAK dipakai -- `cut()` juga tidak memakainya, dan
    # menambahkannya mengubah piksel di luar perbedaan yang diuji. (Versi awal
    # skrip uji memakai scale dan menyimpulkan hal yang salah karenanya.)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", video,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart",
           "-vf", "fps=30,pad=ceil(iw/2)*2:ceil(ih/2)*2", "-an", tmp.name]
    if subprocess.run(cmd, capture_output=True).returncode != 0:
        os.unlink(tmp.name)
        raise RuntimeError(
            f"gagal menormalkan video (rotasi {rot} derajat, fps {fps:.2f}) "
            "ke 30 fps")
    return tmp.name, True


def bangun_fitur(rows, fps: float):
    from mpstick.features import (assemble_matrix, build_clip_features,
                                  load_clip)

    cf = load_clip("upload", 0, rows, None, fps=fps)
    feats = [build_clip_features(cf, smooth_window=5, gap_fill=10, despike=True)]
    mx = assemble_matrix(feats, "body")
    return mx["clips"][0]["X"], mx["block_slices"], feats[0].report


def segmen_dari_vote(probs, spans, fps, label_names, n_frames, smooth_frames=15):
    """Segmen dari VOTING PER FRAME, bukan dari batas window.

    KENAPA: window bertumpang tindih (stride 8, panjang 48), jadi segmen yang
    memakai `start`/`end` window akan saling menimpa — terukur pada klip
    series_01: segmen pertama 0.000-3.467 s dan segmen kedua 2.133-9.067 s,
    tumpang tindih 1.3 detik. Timeline yang tumpang tindih tidak bisa dipakai
    untuk seek ("t=3.0 masuk segmen mana?") dan `dominant.share` jadi >1.

    Setiap window memberi satu suara ke SETIAP frame yang ditutupinya. Frame
    yang sama bisa disurvei beberapa window; suara terbanyak menang. Hasilnya
    satu label per frame.

    PENGHALUS: label mentah per frame bisa berkedip, dan timeline 16 potongan
    untuk klip 24 detik tidak berguna bagi asesor. Karena itu label mentah
    dilewatkan mayoritas bergerak (`smooth_frames`, ~0.5 s pada 30 fps)
    sebelum digabung menjadi segmen. DIUKUR pada series_02 (773 frame, drill
    nyata): penghalusan 15 frame TIDAK mengubah satu pun label (segmen tetap
    16, `frame_agreement` 1.0) — jadi 16 potongan itu keputusan model yang
    konsisten antar-window, bukan kedipan. Penghalusan tetap ada karena murah
    dan mencegah kedipan pada klip lain; kalau ia bekerja,
    `frame_agreement` akan < 1.0 dan jumlah segmen turun. Angka itu yang
    dilaporkan ke Go sebagai `frame_agreement`, sehingga kedipan yang
    dihapus tetap terlihat, tidak hilang diam-diam.
    """
    import numpy as np

    if n_frames <= 0 or len(probs) == 0:
        return [], [], 0.0

    votes = np.zeros((n_frames, len(label_names)), dtype="float32")
    score = np.zeros((n_frames, len(label_names)), dtype="float32")
    hit = np.zeros(n_frames, dtype="int32")
    for p, (a, b) in zip(probs, spans):
        i = int(p.argmax())
        b = min(b, n_frames)
        votes[a:b, i] += 1.0
        score[a:b] += p[None, :]
        hit[a:b] += 1

    if np.any(hit == 0):
        # jaga-jaga: tidak terjadi dengan window yang selalu menutup ekor
        votes[hit == 0] = votes[hit > 0][-1] if np.any(hit > 0) else 0

    raw = votes.argmax(axis=1)
    mean_p = score / np.maximum(hit, 1)[:, None]

    lab = raw
    if smooth_frames and smooth_frames > 1 and n_frames > smooth_frames:
        ones = np.zeros((n_frames, len(label_names)), dtype="float32")
        ones[np.arange(n_frames), raw] = 1.0
        csum = np.vstack([np.zeros((1, len(label_names)), "float32"),
                          np.cumsum(ones, axis=0)])
        half = smooth_frames // 2
        sm = np.empty_like(raw)
        for f in range(n_frames):
            lo, hi = max(0, f - half), min(n_frames, f + half + 1)
            # jumlah suara per kelas dalam jendela = selisih cumsum
            sm[f] = (csum[hi] - csum[lo]).argmax()
        lab = sm

    flicker = float(np.mean(raw == lab))

    segmen, cur = [], None
    for f in range(n_frames):
        i = int(lab[f])
        if cur is not None and cur["label_index"] == i:
            cur["_f1"] = f + 1
            cur["_p"].append(mean_p[f])
        else:
            if cur is not None:
                segmen.append(cur)
            cur = {"label": label_names[i], "label_index": i,
                   "_f0": f, "_f1": f + 1, "_p": [mean_p[f]]}
    if cur is not None:
        segmen.append(cur)

    out = []
    for s in segmen:
        m = np.mean(s.pop("_p"), axis=0)
        f0, f1 = s["_f0"], s["_f1"]
        # porsi frame yang label MENTAH-nya sudah sama dengan label halus.
        # Nilai < 1.0 berarti segmen ini mengandung kedipan yang dihaluskan;
        # UI menampilkannya sebagai keraguan, bukan menyembunyikannya.
        sepakat = float(np.mean(raw[f0:f1] == s["label_index"]))
        out.append({
            "start": round(f0 / fps, 3),
            "end": round(min(f1 / fps, n_frames / fps), 3),
            "label": s["label"], "label_index": s["label_index"],
            "confidence": round(float(m.max()), 4),
            "probabilities": {label_names[k]: round(float(v), 4)
                             for k, v in enumerate(m)},
            "window_agreement": round(sepakat, 4),
        })
    return out, lab.tolist(), flicker


def windows(X, seq_len: int, stride: int):
    """(n, L, D) + daftar (start, stop) per window, termasuk ekor klip."""
    import numpy as np

    T = int(X.shape[0])
    if T <= 0:
        return np.zeros((0, seq_len, X.shape[1]), "float32"), []
    if T <= seq_len:
        pad = np.zeros((seq_len, X.shape[1]), "float32")
        pad[:T] = X
        return pad[None, ...], [(0, T)]
    spans = [(i, i + seq_len) for i in range(0, T - seq_len + 1, max(1, stride))]
    if spans and spans[-1][1] != T:
        spans.append((T - seq_len, T))
    return np.stack([X[a:b] for a, b in spans]), spans


HALUS = 5
JARAK_MIN = 45
AMBANG_REL = 0.30


def sinyal_gerak(rows, halus: int = HALUS) -> "np.ndarray":
    """Sinyal kecepatan pergelangan, sama seperti `sensus_segmen.py` Tahap 4.

    Detektor batas "propose" memakai sinyal ini, BUKAN label LSTM: label
    berganti karena tempo, bukan pergantian gerakan (AUDIT-RANCANGAN §5).
    """
    import numpy as np

    def kolom(nama: str) -> np.ndarray:
        out = []
        for r in rows:
            v = r.get(nama, "")
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                out.append(np.nan)
        return np.array(out, float)

    v = np.zeros(len(rows))
    for j in ("left_wrist", "right_wrist"):
        x = kolom(f"{j}_x")
        y = kolom(f"{j}_y")
        if not np.isfinite(x).any():
            continue
        x = np.nan_to_num(x, nan=np.nanmedian(x))
        y = np.nan_to_num(y, nan=np.nanmedian(y))
        v = np.maximum(v, np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0])))
    return np.convolve(v, np.ones(halus) / halus, mode="same")


def puncak_gerak(v, jarak_min: int = JARAK_MIN, ambang_rel: float = AMBANG_REL):
    """Puncak detektor terkalibrasi (jarak_min=45, ambang_rel=0,30).

    F1@14f detektor ini **0,327** vs gerbang 0,90 (HASIL-INTEGRASI §8) --
    karena itu `boundary_status` dari mode propose SELALU "proposed", tidak
    pernah "verified". Skor teknik tidak boleh terbit dari mode ini.
    """
    import numpy as np

    lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
    if hi <= lo:
        return np.array([], int)
    amb = lo + ambang_rel * (hi - lo)
    out, last = [], -10 ** 9
    for i in range(1, len(v) - 1):
        if v[i] < amb:
            continue
        if v[i] >= v[i - 1] and v[i] > v[i + 1] and i - last >= jarak_min:
            out.append(i)
            last = i
    return np.array(out, int)


def movability(rows) -> "np.ndarray":
    """True per frame bila SEMUA landmark yang dibutuhkan ber-vis >= 0.5.

    Dipakai untuk `observability` per gerakan (KEBUTUHAN-SEGMENTASI §5.5).
    `purity` tidak dipakai: segmen gerakan selalu murni terhadap dirinya
    sendiri (selalu 1,0, tidak mengukur apa pun).
    """
    import numpy as np

    pts = ["left_shoulder", "right_shoulder", "left_hip", "right_hip",
           "left_wrist", "right_wrist", "left_elbow", "right_elbow"]
    ok = np.ones(len(rows), bool)
    for p in pts:
        vis = np.array([float(r.get(f"{p}_v") or 0.0) for r in rows])
        ok &= (vis >= 0.5)
    return ok


def batas_propose(rows, n_frames: int) -> list[int]:
    """Batas dari detektor sinyal gerak: [0] + puncak + [n]."""
    p = [int(i) for i in puncak_gerak(sinyal_gerak(rows))]
    p = [i for i in p if 0 < i < n_frames]
    return [0] + p + [n_frames]


def batas_manual(path: str, fps: float, n_frames: int) -> tuple[list[dict], bool]:
    """Batas dari berkas reviewer.

    Kembalian (movements, ada_asesor_manusia). `ada_asesor_manusia` False
    berarti berkas tidak membawa kolom `asesor` atau isinya `ai_draft` —
    itu keluaran DETEKTOR yang disimpan dengan nama lain, dan menandainya
    "verified" akan mengubah tebakan menjadi bukti tanpa ada yang memeriksa.
    """
    if not os.path.isfile(path):
        fail("bad_input", f"berkas batas tidak ditemukan: {path}")
    out = []
    manusia = False
    if path.endswith(".csv"):
        import csv
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                s = float(r.get("mulai_s") or r.get("start") or 0)
                e = float(r.get("selesai_s") or r.get("end") or 0)
                asr = (r.get("asesor") or "").strip().lower()
                if asr and asr not in ("ai_draft", "ai", "draft", "proposed"):
                    manusia = True
                if e > s:
                    out.append({"start": s, "end": e,
                                "label": (r.get("label") or "").strip()})
    else:
        obj = json.load(open(path))
        if isinstance(obj, dict):
            if "movements" in obj:
                obj = obj["movements"]
            elif "segmentation" in obj:
                seg = obj["segmentation"]
                if seg.get("boundary_source") == "verified":
                    manusia = True
                obj = seg.get("movements", [])
            elif "segments" in obj:
                obj = obj["segments"]
        for r in obj:
            s, e = float(r.get("start", 0)), float(r.get("end", 0))
            if (r.get("boundary_status") == "verified") or (r.get("asesor") or "").lower() not in ("", "ai_draft", "draft"):
                manusia = True
            if e > s:
                out.append({"start": s, "end": e,
                            "label": (r.get("label") or "").strip()})
    out.sort(key=lambda m: m["start"])
    return out, manusia


def label_pada(segmen, t0: float, t1: float) -> str:
    """Label LSTM yang menutup bagian terbesar [t0,t1); "" kalau tidak ada."""
    best, luas = "", 0.0
    for s in segmen:
        lo, hi = max(s["start"], t0), min(s["end"], t1)
        if hi - lo > luas:
            best, luas = s["label"], hi - lo
    return best


def blok_movements(segmen, rows, fps: float, durasi: float, n_frames: int,
                   metode: str, params: dict | None) -> dict:
    """Blok `segmentation` per KEBUTUHAN-SEGMENTASI-PER-GERAKAN §5.5.

    Batas TIDAK dari LSTM. `propose` memakai detektor sinyal gerak
    (F1 0,327 -> boundary_status "proposed", tidak pernah boleh berskor);
    `manual` memakai batas reviewer -> "verified", satu-satunya jalur
    menuju skor teknik (verifikasi adalah keputusan manusia).

    Definisi `edge_margin_f` -- DIKOREKSI dari dokumen, dengan alasan terukur:
    dokumen (KEBUTUHAN-SEGMENTASI §5.5) mendefinisikannya sebagai "jarak ke
    batas tetangga terdekat". Pada blok ini segmen **kontigu** (batas satu =
    batas berikutnya), jadi jarak ke tetangga SELALU 0 f dan aturan "< 3 f"
    akan membatalkan observability setiap gerakan -- terukur pada 33/33
    movements klip D01_seri1. Definisi yang benar-benar mengukur hal yang
    dimaksud (berapa jauh batas boleh bergeser sebelum segmen rusak) adalah
    PANJANG segmen itu sendiri dalam frame: segmen 2 f tidak selamat dari
    geser 3 f, segmen 141 f selamat.
    """
    import numpy as np

    if metode == "manual":
        mv_in, asessor_manusia = batas_manual(params["batas"], fps, n_frames) if params and params.get("batas") else ([], False)
        if not mv_in:
            fail("bad_input", "--segmentation manual butuh --batas yang berisi movements")
        sumber = "verified" if asessor_manusia else "proposed"
        kandidat = mv_in
    else:
        b = batas_propose(rows, n_frames)
        kandidat = [{"start": b[i] / fps, "end": b[i + 1] / fps, "label": ""}
                    for i in range(len(b) - 1)]
        sumber = "proposed"

    ok = movability(rows)
    out = []
    for i, m in enumerate(kandidat, start=1):
        s, e = float(m["start"]), float(m["end"])
        f0, f1 = int(round(s * fps)), int(round(e * fps))
        f0, f1 = max(0, min(f0, n_frames)), max(0, min(f1, n_frames))
        n_f = max(0, f1 - f0)
        obs = float(np.mean(ok[f0:f1])) if n_f > 0 else 0.0
        lab = m.get("label") or label_pada(segmen, s, e)
        out.append({
            "movement_id": i,
            "start": round(s, 3), "end": round(e, 3),
            "label": lab,
            "observability": round(obs, 4),
            "edge_margin_f": n_f,
            "confidence": next((x.get("confidence") for x in segmen
                                if x["start"] <= (s + e) / 2 < x["end"]), None),
            "boundary_status": sumber,
        })
    # < 3 f -> observability null, bukan 0: batas terlalu dekat tetangga.
    for mv in out:
        if mv["edge_margin_f"] < 3:
            mv["observability"] = None

    return {
        "unit": "gerakan",
        "method": metode,
        "boundary_source": sumber,
        "params": params or {},
        "movements": out,
    }


def _urai_label(label: str) -> tuple[str, int | None]:
    """Urai label model `sN_gM` menjadi (seri, nomor gerakan).

    Bentuk ini adalah kontrak artefak model 16 kelas. Prefix `sN` dinormalkan
    ke `seriN` karena itulah yang dipakai rubrik: membandingkan `s4` dengan
    `seri4` secara literal akan mengecualikan SEMUA segmen (terbukti saat uji).

    Label di luar bentuk itu (mis. "persiapan", "") mengembalikan (label, None)
    supaya pemanggil bisa mencatatnya sebagai dikecualikan alih-alih menebak
    nomor gerakan.
    """
    a = label.split("_")
    if len(a) != 2 or not a[0].startswith("s") or not a[1].startswith("g"):
        return label, None
    try:
        return "seri" + a[0][1:], int(a[1][1:])
    except ValueError:
        return label, None


def _id_gerakan(rubric) -> set[int]:
    """Id gerakan yang ada di rubrik (`movement_id`, 1-based)."""
    return {m.movement_id for m in rubric.movements}


def blok_penilaian(rows, segmentation: dict | None, fps: float,
                   rubric_dir: str, series: str, job_id: str | None) -> dict | None:
    """Jalankan engine penilaian pada baris pose yang SUDAH diekstrak.

    Kenapa di sini, bukan di backend LSP: engine butuh baris pose (satu baris
    per frame, 33 landmark). Baris itu hanya ada di proses ini dan tidak pernah
    dikirim keluar -- mengirimnya berarti memindahkan ~879 baris x 100 kolom per
    job lewat HTTP, dan LSP tidak punya torch/MediaPipe untuk menghitungnya
    sendiri.

    Kegagalan penilaian TIDAK menggagalkan analisis. Klasifikasi sudah berhasil
    dan hasilnya sah; yang gagal adalah satu lapisan tambahan. Karena itu galat
    dikembalikan sebagai blok `assessment_error`, bukan `fail(...)`: job tetap
    selesai, dan backend LSP mencatat alasan penilaian tidak terbit.

    Mengembalikan None bila segmentasi tidak diminta -- tidak ada segmen, tidak
    ada yang dinilai. Mengembalikan dict berisi `error` bila engine menolak.
    """
    if segmentation is None:
        return None

    mv = segmentation.get("movements") or []
    if not mv:
        return {"error": {
            "kind": "no_segments",
            "message": "segmentasi tidak menghasilkan gerakan; tidak ada yang dinilai",
        }}

    rubric_path = os.path.join(rubric_dir, f"{series}.json")
    try:
        from assessment import (  # noqa: PLC0415
            AssessmentError,
            MovementSegment,
            RubricRejected,
            assess_from_pose,
            muat_rubrik,
        )
        from assessment.cli import laporan_lsp, ENGINE_VERSION  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        return {"error": {
            "kind": "engine_unavailable",
            "message": f"paket assessment tidak bisa dimuat: {exc}",
        }}

    try:
        rubric = muat_rubrik(rubric_path)
    except RubricRejected as exc:
        return {"error": {"kind": "rubric_rejected", "message": str(exc)}}

    # Segmen dibangun dari blok movements yang SUDAH dihitung, bukan dihitung
    # ulang: batas harus sama persis dengan yang dikirim ke LSP, kalau tidak
    # bukti (rentang frame) menunjuk segmen yang berbeda dari yang ditampilkan.
    #
    # PEMETAAN movement_id (ditemukan lewat uji nyata, bukan diasumsikan):
    # `movement_id` pada blok segmentation adalah NOMOR URUT SEGMEN (1..N),
    # bukan id gerakan rubrik. Rubrik hanya punya 4 gerakan, detektor
    # menghasilkan belasan segmen, jadi memakai nilai itu apa adanya membuat
    # engine menolak dengan "movement_id 5 tidak ada di rubrik seri4".
    # Id gerakan yang benar ada di LABEL: `sN_gM` -> gerakan ke-M pada seri N.
    #
    # Segmen yang serinya berbeda dari rubrik TIDAK dinilai. Menilainya berarti
    # mengukur gerakan seri lain dengan ambang seri ini -- persis kekeliruan
    # yang hendak dicegah gerbang G7. Segmen seperti itu dikembalikan terpisah
    # di `dikecualikan` supaya terlihat, bukan dibuang diam-diam.
    segmen = []
    dikecualikan = []
    for m in mv:
        label = str(m.get("label") or "")
        seri_label, gerakan_ke = _urai_label(label)
        if gerakan_ke is None:
            dikecualikan.append({
                "movement_id": m.get("movement_id"),
                "label": label,
                "alasan": "label tidak berbentuk sN_gM; tidak bisa dipetakan ke gerakan rubrik",
            })
            continue
        if seri_label != rubric.series:
            dikecualikan.append({
                "movement_id": m.get("movement_id"),
                "label": label,
                "alasan": (
                    f"label milik {seri_label}, sedangkan rubrik yang dipakai "
                    f"{rubric.series}; gerakan seri lain tidak dinilai dengan "
                    "ambang seri ini"
                ),
            })
            continue
        if gerakan_ke not in _id_gerakan(rubric):
            dikecualikan.append({
                "movement_id": m.get("movement_id"),
                "label": label,
                "alasan": (
                    f"gerakan ke-{gerakan_ke} tidak ada di rubrik {rubric.series} "
                    f"(gerakan tersedia: {sorted(_id_gerakan(rubric))})"
                ),
            })
            continue
        f0 = int(round(float(m["start"]) * fps))
        f1 = int(round(float(m["end"]) * fps))
        segmen.append(
            MovementSegment(
                movement_id=gerakan_ke,
                start=float(m["start"]),
                end=float(m["end"]),
                boundary_source=str(m.get("boundary_status") or "proposed"),
                frame_start=f0,
                frame_end=f1,
            )
        )

    if not segmen:
        return {"error": {
            "kind": "no_scorable_segments",
            "message": (
                f"tidak ada segmen yang gerakannya ada di rubrik {rubric.series}; "
                f"{len(dikecualikan)} segmen dikecualikan"
            ),
            "dikecualikan": dikecualikan,
        }}

    # Satu gerakan bisa muncul beberapa kali (detektor memecah rangkaian jadi
    # segmen pendek). Engine menolak movement_id duplikat, dan itu benar: satu
    # gerakan = satu rentang. Segmen terpanjang per gerakan dipakai karena
    # pengukuran atas rentang yang lebih utuh lebih sedikit terpengaruh tepi
    # segmen; sisanya dicatat sebagai dikecualikan supaya tidak hilang.
    terpilih: dict[int, MovementSegment] = {}
    for s in segmen:
        lama = terpilih.get(s.movement_id)
        if lama is None or (s.end - s.start) > (lama.end - lama.start):
            if lama is not None:
                dikecualikan.append({
                    "movement_id": lama.movement_id,
                    "label": f"gerakan_{lama.movement_id}",
                    "alasan": (
                        f"segmen {lama.start:.2f}-{lama.end:.2f}s digantikan segmen "
                        f"{s.start:.2f}-{s.end:.2f}s untuk gerakan yang sama"
                    ),
                })
            terpilih[s.movement_id] = s
        else:
            dikecualikan.append({
                "movement_id": s.movement_id,
                "label": f"gerakan_{s.movement_id}",
                "alasan": (
                    f"segmen {s.start:.2f}-{s.end:.2f}s lebih pendek daripada segmen "
                    "lain untuk gerakan yang sama"
                ),
            })
    segmen = sorted(terpilih.values(), key=lambda s: s.start)

    # Label per gerakan disimpan supaya hasil `laporan_lsp` bisa diisi
    # `movement_id` yang NYATA (`sN_gM`). Tanpa ini laporan hanya membawa nomor
    # gerakan 1..4, dan backend tidak punya cara memetakan hasil ke rubrik yang
    # harus disahkan -- gerbang rubrik akan selalu menolak.
    label_per_gerakan: dict[int, str] = {}
    for m in mv:
        seri_label, gerakan_ke = _urai_label(str(m.get("label") or ""))
        if gerakan_ke is not None and seri_label == rubric.series:
            label_per_gerakan.setdefault(gerakan_ke, str(m.get("label")))

    try:
        report = assess_from_pose(
            rubric=rubric,
            segments=segmen,
            pose_rows=rows,
            fps=fps,
            clip_prefix=job_id,
        )
    except RubricRejected as exc:
        return {"error": {"kind": "rubric_rejected", "message": str(exc)}}
    except AssessmentError as exc:
        return {"error": {"kind": "measurement_rejected", "message": str(exc)}}
    except Exception as exc:  # noqa: BLE001
        # Traceback mentah ke stderr tidak terbaca sebagai penyebab oleh
        # pemanggil; jenis galat dan pesannya harus ikut supaya tidak menebak.
        return {"error": {
            "kind": "engine_failed",
            "message": f"{type(exc).__name__}: {exc}",
        }}

    laporan = laporan_lsp(
        report, job_id=job_id, rubric=rubric, engine_version=ENGINE_VERSION
    )
    # Isi `movement_id` dari label model. `laporan_lsp` sengaja tidak tahu
    # label (ia bekerja dari rubrik); pemetaan label -> gerakan hanya ada di
    # sini karena di sinilah label itu dibaca.
    for mv_out in laporan.get("movements", []):
        idx = mv_out.get("idx")
        mv_out["movement_id"] = label_per_gerakan.get(int(idx)) if idx is not None else None
    laporan["dikecualikan"] = dikecualikan
    laporan["movement_id_sumber"] = (
        "label model sN_gM dipetakan ke gerakan rubrik; movement_id pada blok "
        "segmentation adalah nomor urut segmen, bukan id gerakan"
    )
    return laporan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", default=os.path.join(HERE, "model", "lstm_body.pt"))
    # seq_len/stride diambil dari ARTEFAK, bukan dari nilai bawaan di sini.
    # Diukur pada model gerakan 16 kelas ini: klip series_01 (label `s1_g1`)
    # dipotong 48/8 menghasilkan dominan `s2_g1` (salah), sedangkan 128/16 --
    # nilai yang tersimpan di paket -- menghasilkan `s1_g1` (benar). Nilai
    # bawaan 48/8 adalah warisan model seri 4 kelas; membiarkannya berarti
    # setiap pemanggil yang lupa mengisi argumen mendapat prediksi yang salah
    # tanpa satu pun tanda.
    ap.add_argument("--seq-len", type=int, default=0,
                    help="0 = pakai seq_len dari artefak model")
    ap.add_argument("--stride", type=int, default=0,
                    help="0 = pakai stride dari artefak model")
    ap.add_argument("--smooth", type=int, default=15,
                    help="lebar mayoritas bergerak untuk label per frame "
                         "(0 = matikan; 15 frame ~0.5 s pada 30 fps)")
    ap.add_argument("--segmentation", choices=["off", "propose", "manual"],
                    default="off",
                    help="off = tanpa blok movements (perilaku lama); "
                         "propose = detektor sinyal gerak (boundary_status "
                         "proposed, tidak boleh berskor); manual = butuh --batas "
                         "(boundary_status verified)")
    ap.add_argument("--batas", default="",
                    help="berkas batas reviewer (CSV idx,mulai_s,selesai_s,label "
                         "atau JSON {movements:[...]}) untuk --segmentation manual")
    ap.add_argument("--declared-series", default="",
                    help="seri yang dideklarasikan (seri1..seri4). Wajib untuk "
                         "--assessment: engine dinilai dengan rubrik seri ini.")
    ap.add_argument("--assessment", action="store_true",
                    help="jalankan engine penilaian pada segmen yang dihasilkan "
                         "dan sertakan blok `assessment` di JSON. Butuh "
                         "--segmentation != off dan --declared-series.")
    ap.add_argument("--rubrics", default=os.path.normpath(
                        os.path.join(HERE, "..", "..", "implementation",
                                     "03-rubric", "rubrics")),
                    help="direktori rubrik seri*.json untuk --assessment")
    a = ap.parse_args()
    if a.assessment:
        if a.segmentation == "off":
            ap.error("--assessment butuh --segmentation propose|manual")
        if not a.declared_series:
            ap.error("--assessment butuh --declared-series (seri1..seri4)")

    t0 = time.time()
    if not os.path.isfile(a.video):
        fail("bad_input", f"berkas tidak ditemukan: {a.video}")

    import numpy as np

    model, pak, cfg = muat_model(a.model)
    label_names = list(pak.get("label_names") or [])
    if not label_names:
        fail("not_ready", "artefak model tidak menyimpan label_names")

    # seq_len/stride WAJIB sama seperti saat latih. Nilai dari artefak kalau
    # pemanggil tidak mengisi; nilai yang berbeda menggeser distribusi window
    # tanpa error apa pun (terukur: 48/8 -> dominan salah, 128/16 -> benar).
    seq_len = int(a.seq_len) or int(pak.get("seq_len") or 0)
    stride = int(a.stride) or int(pak.get("stride") or 0)
    if seq_len <= 0 or stride <= 0:
        fail("not_ready",
             "artefak model tidak menyimpan seq_len/stride; isi --seq-len dan "
             "--stride secara eksplisit supaya window sama seperti saat latih")

    # Normalisasi WAJIB sebelum satu frame pun didekode; lihat
    # normalisasi_orientasi untuk alasan dan angka yang diukur.
    try:
        src, dinormalkan = normalisasi_orientasi(a.video)
    except Exception as exc:
        fail("not_usable", str(exc))
    try:
        rows, pres = ekstrak_pose(src)
    except SystemExit:
        raise
    except Exception as exc:  # traceback ke stderr tidak terbaca Go
        fail("not_usable", f"ekstraksi pose gagal: {exc}")
    finally:
        if dinormalkan:
            try:
                os.unlink(src)
            except OSError:
                pass
    if not rows:
        fail("not_usable", "tidak ada frame yang terbaca dari video ini")
    n_det = sum(int(r.get("pose_detected") or 0) for r in rows)
    if n_det == 0:
        fail("not_usable",
             f"{len(rows)} frame terbaca tetapi pose tidak terdeteksi satu pun. "
             "Periksa: subjek terlihat penuh?, pencahayaan cukup?, bukan video sintetis/animasi?")

    X, slices, rep = bangun_fitur(rows, pres.fps_used)
    seqs, spans = windows(X, seq_len, stride)
    if len(seqs) == 0:
        fail("not_usable",
             f"klip terlalu pendek: {len(rows)} frame, butuh minimal {seq_len} "
             f"({seq_len / max(pres.fps_used, 1):.1f} detik)")

    import torch

    with torch.no_grad():
        logits = model(torch.as_tensor(seqs), torch.as_tensor(
            np.array([b - a_ for a_, b in spans], dtype="int32")))
        probs = torch.softmax(logits, 1).numpy()

    # Segmen dari voting per frame (lihat segmen_dari_vote): window bergeser
    # 8 frame, jadi memakai start/end window membuat segmen saling menimpa.
    segmen, _lab, flicker = segmen_dari_vote(probs, spans, pres.fps_used,
                                             label_names, len(rows),
                                             smooth_frames=a.smooth)

    durasi = float(rows[-1]["t"]) if rows else 0.0
    # `n_frames/fps` bisa sedikit melebihi waktu frame terakhir yang sebenarnya
    # (879/30 = 29.30 vs 29.267). Segmen terakhir dipotong ke durasi nyata
    # supaya timeline tidak menunjuk detik yang tidak ada di video.
    if segmen and durasi > 0:
        segmen[-1]["end"] = round(min(segmen[-1]["end"], durasi), 3)
    total = sum(s["end"] - s["start"] for s in segmen) or 1.0
    per_label = {}
    for s in segmen:
        per_label[s["label"]] = per_label.get(s["label"], 0.0) + (s["end"] - s["start"])
    dom_label = max(per_label, key=per_label.get)
    dom_conf = float(np.mean([s["confidence"] for s in segmen
                              if s["label"] == dom_label]))

    # Blok movements (F4). off = tanpa blok (perilaku lama, kompatibel).
    segmentation = None
    if a.segmentation != "off":
        if a.segmentation == "manual" and not a.batas:
            fail("bad_input", "--segmentation manual membutuhkan --batas")
        params = {"jarak_min": JARAK_MIN, "ambang_rel": AMBANG_REL,
                  "halus": HALUS, "fps": round(float(pres.fps_used), 3)}
        if a.batas:
            params["batas"] = a.batas
        segmentation = blok_movements(segmen, rows, pres.fps_used, durasi,
                                      len(rows), a.segmentation, params)

    # Penilaian dijalankan pada baris pose yang sama, setelah segmen final
    # ditetapkan. `assessment` None bila segmentasi off; berisi `error` bila
    # engine menolak -- analisis tetap berhasil dan job tetap selesai.
    assessment = None
    if a.assessment:
        assessment = blok_penilaian(rows, segmentation, pres.fps_used,
                                    a.rubrics, a.declared_series, None)

    json.dump({
        "duration": round(durasi, 3),
        "fps": round(float(pres.fps_used), 3),
        "width": int(rows[0].get("frame_w") or 0),
        "height": int(rows[0].get("frame_h") or 0),
        "mode": str(pak.get("mode") or "body"),
        "classes": label_names,
        # seq_len/stride yang BENAR-BENAR dipakai ikut dikirim: tanpa ini, dua
        # hasil dengan geometri window berbeda tidak bisa dibedakan dari JSON-nya.
        "seq_len": int(seq_len),
        "stride": int(stride),
        "n_classes": int(pak.get("n_classes") or len(label_names)),
        "best_epoch": pak.get("best_epoch"),
        # model_version dirangkai dari ISI artefak, bukan dari nama berkas:
        # dua .pt dengan nama sama dan bobot berbeda harus bisa dibedakan di
        # manifest job. Terbaca manusia sekaligus bisa dibandingkan apa adanya.
        "model_version": model_version(a.model, pak, seq_len, stride),
        "dominant": {"label": dom_label,
                     "label_index": label_names.index(dom_label),
                     "share": round(per_label[dom_label] / total, 4),
                     "confidence": round(dom_conf, 4)},
        "segments": segmen,
        # Blok movements hanya ada kalau --segmentation != off. Kunci
        # "segmentation" tidak ditulis sama sekali saat off supaya konsumen
        # lama (Go sebelum F5) tidak melihat field baru yang kosong.
        **({"segmentation": segmentation} if segmentation else {}),
        # Blok penilaian hanya ada bila diminta (--assessment). Tanpa permintaan,
        # kunci tidak ditulis sama sekali -- konsumen lama tidak melihat field
        # baru yang kosong, sama seperti perlakuan blok segmentation.
        **({"assessment": assessment} if a.assessment else {}),
        "frames": len(rows),
        "frames_with_pose": n_det,
        "n_windows": len(spans),
        "frame_agreement": round(flicker, 4),
        "rotated": bool(dinormalkan),
        "normalized": bool(dinormalkan),
        "feature_report": {k: rep.get(k) for k in
                           ("body_cells_imputed", "body_cells_unresolved")},
        "elapsed_ms": int((time.time() - t0) * 1000),
    }, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())