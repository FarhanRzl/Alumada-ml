"""Lapisan pengukuran: baris pose -> `Measurement` per indikator rubrik.

Kenapa lapisan ini terpisah dari `criterion_evaluator`:

- Evaluator menjawab "indikator ini menyimpang atau tidak". Ia tidak tahu
  landmark, torso, atau fps.
- Pengukur menjawab "berapa nilainya", dan hanya itu. Ia tidak tahu toleransi,
  bobot, atau status rubrik.

Pemisahan ini penting karena dua kesalahan berbeda harus bisa dibedakan di
laporan: "nilainya 22 derajat, di luar toleransi" (evaluator) versus "nilainya
tidak bisa dihitung karena pergelangan kaki kiri hilang di 61% frame"
(pengukur). Menggabungkan keduanya membuat keduanya terbaca sebagai satu angka.

Aturan keras yang ditegakkan di sini:

1. **Tidak ada nilai pengganti.** Indikator yang landmark-nya tidak cukup
   menghasilkan `value=None` dan alasan yang menyebut landmark serta persen
   frame. Tidak ada 0, tidak ada rata-rata dari frame yang tersisa bila yang
   tersisa di bawah ambang.
2. **`observability` per indikator**, bukan per segmen: proporsi frame segmen di
   mana SELURUH landmark yang dibutuhkan indikator itu punya
   `visibility >= MIN_VISIBILITY`. Indikator yang butuh bahu DAN pinggul lebih
   ketat daripada yang butuh satu titik, dan itu memang seharusnya.
3. **Rubrik yang `definisi_ukur`-nya kosong tidak diukur.** `stabilitas_
   pergelangan_kaki` hari ini begitu. Menebak definisi berarti mengarang
   indikator yang tidak pernah disahkan instruktur.
4. **Indikator yang sisi/kaki acuannya belum ditetapkan SOP** dilaporkan
   unobservable, bukan dipilih diam-diam. Memilih "lengan kanan" karena
   kebetulan lebih mudah dilihat menghasilkan angka yang tidak bisa dipertanggung
   jawabkan ke rubrik.

Semua besaran panjang dibagi panjang torso per frame, sesuai aturan proyek:
tidak ada piksel dan tidak ada meter di rubrik, karena klip yang sama berpindah
kelas antara 720x1280 dan 540x960.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .contract import (
    LANDMARK_BODY,
    Measurement,
    MeasurementRejected,
    MovementSegment,
    Rubric,
)

# Ambang visibilitas landmark. Sama dengan implementation/03-rubric: landmark
# dengan visibility di bawah ini tidak dianggap terlihat.
MIN_VISIBILITY = 0.5

# Segmen butuh minimal sekian frame teramati agar statistik (median, std,
# turunan ketiga) punya arti. Di bawah ini nilainya dilaporkan unobservable.
MIN_FRAMES_TERAMATI = 5

# Jendela penghalusan untuk sinyal kecepatan (detik), sesuai definisi rubrik.
JENDELA_HALUS_S = 0.25


@dataclass(frozen=True)
class Titik:
    """Satu landmark pada satu frame. `vis` adalah visibility MediaPipe."""

    x: float
    y: float
    vis: float

    @property
    def terlihat(self) -> bool:
        return self.vis >= MIN_VISIBILITY


def _titik(row: dict, nama: str) -> Titik | None:
    """Ambil satu landmark dari baris pose; None bila tidak terdeteksi.

    Baris pose memakai skema CSV mpstick: `<nama>_x`, `<nama>_y`, `<nama>_v`,
    dan sel kosong untuk frame tanpa pose.
    """
    x = row.get(f"{nama}_x")
    y = row.get(f"{nama}_y")
    if x in (None, "") or y in (None, ""):
        return None
    v = row.get(f"{nama}_v")
    try:
        vis = float(v) if v not in (None, "") else 0.0
        return Titik(float(x), float(y), vis)
    except (TypeError, ValueError):
        return None


def _mid(a: Titik, b: Titik) -> tuple[float, float]:
    return (a.x + b.x) / 2.0, (a.y + b.y) / 2.0


def _jarak(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _sudut(a: Titik, b: Titik, c: Titik) -> float:
    """Sudut ABC di B, derajat. 180 = lurus."""
    v1 = (a.x - b.x, a.y - b.y)
    v2 = (c.x - b.x, c.y - b.y)
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 <= 1e-9 or n2 <= 1e-9:
        raise ValueError("vektor sudut berpanjang nol")
    kos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, kos))))


def _median(nilai: Sequence[float]) -> float:
    s = sorted(nilai)
    n = len(s)
    if n == 0:
        raise ValueError("median dari daftar kosong")
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2.0


def _std(nilai: Sequence[float]) -> float:
    n = len(nilai)
    if n < 2:
        return 0.0
    m = sum(nilai) / n
    return math.sqrt(sum((v - m) ** 2 for v in nilai) / (n - 1))


def _halus(nilai: Sequence[float], lebar: int) -> list[float]:
    """Rata-rata bergerak simetris. `lebar` = jumlah frame jendela."""
    if lebar <= 1 or len(nilai) < 2:
        return list(nilai)
    keluar: list[float] = []
    for i in range(len(nilai)):
        lo = max(0, i - lebar // 2)
        hi = min(len(nilai), i + lebar // 2 + 1)
        jendela = nilai[lo:hi]
        keluar.append(sum(jendela) / len(jendela))
    return keluar


def _turunan2(nilai: Sequence[float], fps: float) -> list[float]:
    """Turunan kedua (per detik^2) dengan selisih tengah."""
    if len(nilai) < 3:
        return []
    keluar: list[float] = []
    for i in range(1, len(nilai) - 1):
        keluar.append((nilai[i + 1] - 2 * nilai[i] + nilai[i - 1]) * fps * fps)
    return keluar


def _turunan3(nilai: Sequence[float], fps: float) -> list[float]:
    """Turunan ketiga (per detik^3) dengan selisih tengah.

    Dipakai `kelancaran_segmen`: turunan ketiga besar berarti ada sentakan.
    """
    if len(nilai) < 4:
        return []
    keluar: list[float] = []
    for i in range(2, len(nilai) - 1):
        keluar.append(
            (nilai[i + 1] - 3 * nilai[i] + 3 * nilai[i - 1] - nilai[i - 2]) * fps ** 3
        )
    return keluar


def _puncak_indeks(nilai: Sequence[float]) -> int:
    return max(range(len(nilai)), key=lambda i: nilai[i])


def _torso_frame(row: dict) -> float | None:
    """Panjang torso: jarak bahu-tengah ke pinggul-tengah, piksel.

    Dipakai sebagai satuan panjang, bukan lebar bahu: lebar bahu menyusut sampai
    0.3 px saat subjek menoleh, sedangkan panjang torso hampir tegak lurus arah
    pandang (lihat mpstick.features.body_scale_ex untuk angka terukurnya).
    """
    ls, rs = _titik(row, "left_shoulder"), _titik(row, "right_shoulder")
    lh, rh = _titik(row, "left_hip"), _titik(row, "right_hip")
    if not all(t is not None and t.terlihat for t in (ls, rs, lh, rh)):
        return None
    sh = _mid(ls, rs)  # type: ignore[arg-type]
    hip = _mid(lh, rh)  # type: ignore[arg-type]
    d = _jarak(sh, hip)
    return d if d > 1e-6 else None


def _potong(rows: Sequence[dict], segmen: MovementSegment, fps: float) -> list[dict]:
    """Ambil baris pose yang berada di dalam segmen.

    Memakai rentang frame bila ada (deterministik), selain itu memakai waktu.
    Menggunakan waktu saja berbahaya: pada 30 fps, segmen 2.4 detik mencakup
    frame 72, dan pembulatan `round` bisa memilih 71 atau 72 tergantung detik
    yang dibulatkan engine lain.
    """
    if segmen.frame_start is not None and segmen.frame_end is not None:
        return list(rows[segmen.frame_start : segmen.frame_end])
    if fps <= 0:
        raise MeasurementRejected(
            "segmen tanpa rentang frame dan tanpa fps: tidak bisa memilih frame"
        )
    f0 = int(round(segmen.start * fps))
    f1 = int(round(segmen.end * fps))
    return list(rows[f0:f1])


class _Kontek:
    """Landmark yang sudah dipotong untuk satu segmen, beserta cache torso."""

    def __init__(self, rows: Sequence[dict], fps: float):
        if fps <= 0:
            raise MeasurementRejected("fps harus > 0 untuk mengukur dengan satuan detik")
        self.rows = list(rows)
        self.fps = fps
        self.n_total = len(self.rows)
        self._torso: list[float | None] = [_torso_frame(r) for r in self.rows]

    def titik(self, nama: str) -> list[Titik | None]:
        return [_titik(r, nama) for r in self.rows]

    def observability(self, nama_landmark: Iterable[str]) -> float:
        """Proporsi frame di mana SEMUA landmark yang dibutuhkan terlihat."""
        nama = list(nama_landmark)
        if self.n_total == 0:
            return 0.0
        if not nama:
            return 0.0
        kolom = [(n, self.titik(n)) for n in nama]
        terlihat = 0
        for i in range(self.n_total):
            if all(kol[i] is not None and kol[i].terlihat for _, kol in kolom):  # type: ignore[union-attr]
                terlihat += 1
        return terlihat / self.n_total

    def n_terlihat(self, nama_landmark: Iterable[str]) -> int:
        nama = list(nama_landmark)
        kolom = [(n, self.titik(n)) for n in nama]
        hitung = 0
        for i in range(self.n_total):
            if all(kol[i] is not None and kol[i].terlihat for _, kol in kolom):  # type: ignore[union-attr]
                hitung += 1
        return hitung

    def torso(self) -> list[float | None]:
        return self._torso

    def torso_median(self) -> float | None:
        nilai = [t for t in self._torso if t is not None]
        return _median(nilai) if nilai else None


# --------------------------------------------------------------------------- #
# Pengukuran per indikator
#
# Setiap fungsi menerima (ctx, ) dan mengembalikan (nilai, alasan_tak_terukur).
# Nilai None WAJIB disertai alasan yang lolos pemeriksaan kontrak.
# --------------------------------------------------------------------------- #


def _dibutuhkan(nama: Sequence[str]) -> list[str]:
    return [n for n in nama if n in LANDMARK_BODY]


def _ukur_postur_torso_tegak(ctx: _Kontek) -> tuple[float | None, str | None]:
    """Sudut vektor bahu-tengah -> pinggul-tengah terhadap sumbu vertikal.

    Dihitung per frame lalu dirata-rata. Vertikal = sumbu y gambar, jadi sudut 0
    berarti torso tegak di bidang gambar.
    """
    butuh = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
    nilai: list[float] = []
    for row in ctx.rows:
        ls, rs = _titik(row, "left_shoulder"), _titik(row, "right_shoulder")
        lh, rh = _titik(row, "left_hip"), _titik(row, "right_hip")
        if not all(t is not None and t.terlihat for t in (ls, rs, lh, rh)):
            continue
        sh = _mid(ls, rs)  # type: ignore[arg-type]
        hip = _mid(lh, rh)  # type: ignore[arg-type]
        dx = sh[0] - hip[0]
        dy = sh[1] - hip[1]
        if math.hypot(dx, dy) <= 1e-6:
            continue
        # atan2(dx, -dy): 0 derajat = bahu tepat di atas pinggul pada gambar.
        nilai.append(abs(math.degrees(math.atan2(dx, -dy))))
    if len(nilai) < MIN_FRAMES_TERAMATI:
        n = ctx.n_terlihat(butuh)
        return None, (
            f"landmark {'/'.join(butuh)} hanya lengkap di {n} dari "
            f"{ctx.n_total} frame segmen ({100.0 * n / max(ctx.n_total, 1):.0f}%), "
            f"minimal {MIN_FRAMES_TERAMATI} frame"
        )
    return sum(nilai) / len(nilai), None


def _ukur_kedalaman_kuda_kuda(ctx: _Kontek) -> tuple[float | None, str | None]:
    """|x_tumit_kanan - x_tumit_kiri| / torso, median frame.

    Tumit tidak diekstrak mpstick (`BODY_POINTS` berhenti di ankle), jadi
    indikator ini dilaporkan unobservable dengan alasan yang menyebut titik yang
    hilang — bukan diganti dengan pergelangan kaki secara diam-diam.
    """
    butuh = ["left_heel", "right_heel"]
    n = ctx.n_terlihat(butuh)
    if n == 0:
        return None, (
            "landmark left_heel/right_heel tidak diekstrak oleh pipeline pose "
            f"(BODY_POINTS berhenti di ankle): 0 dari {ctx.n_total} frame punya kedua tumit"
        )
    nilai: list[float] = []
    for i, row in enumerate(ctx.rows):
        lh = _titik(row, "left_heel")
        rh = _titik(row, "right_heel")
        skala = ctx.torso()[i]
        if lh is None or rh is None or skala is None:
            continue
        if not (lh.terlihat and rh.terlihat):
            continue
        nilai.append(abs(lh.x - rh.x) / skala)
    if len(nilai) < MIN_FRAMES_TERAMATI:
        return None, (
            f"left_heel/right_heel terlihat bersama di {len(nilai)} dari {ctx.n_total} "
            "frame (di bawah minimum)"
        )
    return _median(nilai), None


def _ukur_sudut_siku(ctx: _Kontek, sisi: str | None) -> tuple[float | None, str | None]:
    """Sudut bahu-siku-pergelangan pada satu lengan, median frame.

    `sisi=None` berarti rubrik belum menetapkan lengan acuan. Itu dilaporkan
    unobservable: memilih sisi sendiri berarti mengarang indikator.
    """
    if sisi is None:
        n_l = ctx.n_terlihat(["left_shoulder", "left_elbow", "left_wrist"])
        n_r = ctx.n_terlihat(["right_shoulder", "right_elbow", "right_wrist"])
        return None, (
            "rubrik belum menetapkan lengan acuan (field 'lengan_acuan' menunggu SOP); "
            f"left_shoulder/left_elbow/left_wrist lengkap di {n_l} frame dan "
            f"right_shoulder/right_elbow/right_wrist di {n_r} frame dari {ctx.n_total} — "
            "kedua sisi kandidat, jadi tidak ada satu angka yang sah"
        )
    butuh = [f"{sisi}_shoulder", f"{sisi}_elbow", f"{sisi}_wrist"]
    nilai: list[float] = []
    for row in ctx.rows:
        a, b, c = (_titik(row, n_) for n_ in butuh)
        if not all(t is not None and t.terlihat for t in (a, b, c)):
            continue
        try:
            nilai.append(_sudut(a, b, c))  # type: ignore[arg-type]
        except ValueError:
            continue
    if len(nilai) < MIN_FRAMES_TERAMATI:
        return None, (
            f"landmark {'/'.join(butuh)} lengkap di {len(nilai)} dari {ctx.n_total} frame"
        )
    return _median(nilai), None


def _ukur_perpindahan_kaki(ctx: _Kontek) -> tuple[float | None, str | None]:
    """Jarak bersih pergelangan kaki awal->akhir segmen / torso."""
    hasil: list[float] = []
    for sisi in ("left_ankle", "right_ankle"):
        titik = ctx.titik(sisi)
        skala = ctx.torso_median()
        if skala is None:
            continue
        indeks = [i for i, t in enumerate(titik) if t is not None and t.terlihat]
        if len(indeks) < MIN_FRAMES_TERAMATI:
            continue
        a = titik[indeks[0]]
        b = titik[indeks[-1]]
        hasil.append(_jarak((a.x, a.y), (b.x, b.y)) / skala)  # type: ignore[union-attr]
    if not hasil:
        n = ctx.n_terlihat(["left_ankle", "right_ankle"])
        return None, (
            "left_ankle/right_ankle tidak cukup terlihat "
            f"({n} dari {ctx.n_total} frame) atau skala torso tidak terukur"
        )
    return max(hasil), None


def _ukur_stabilitas_pinggul(ctx: _Kontek) -> tuple[float | None, str | None]:
    """Std posisi pinggul-tengah (ternormalisasi torso) atas frame segmen."""
    skala = ctx.torso_median()
    xs: list[float] = []
    ys: list[float] = []
    for i, row in enumerate(ctx.rows):
        lh, rh = _titik(row, "left_hip"), _titik(row, "right_hip")
        t = ctx.torso()[i]
        if lh is None or rh is None or t is None:
            continue
        if not (lh.terlihat and rh.terlihat):
            continue
        mid = _mid(lh, rh)
        xs.append(mid[0] / t)
        ys.append(mid[1] / t)
    if len(xs) < MIN_FRAMES_TERAMATI:
        return None, (
            f"left_hip/right_hip terlihat di {len(xs)} dari {ctx.n_total} frame"
        )
    # Simpangan total pada bidang gambar, bukan per sumbu: gerakan diagonal
    # akan terlihat kecil bila kedua sumbu dilaporkan terpisah.
    return math.hypot(_std(xs), _std(ys)), None


def _ukur_sudut_lutut(ctx: _Kontek) -> tuple[float | None, str | None]:
    """Sudut pinggul-lutut-pergelangan pada kaki depan.

    "Kaki depan" belum ditetapkan rubrik, jadi dilaporkan unobservable. Memilih
    kaki yang lututnya lebih kecil bisa membalik hasil hanya karena subjek
    berdiri menyamping.
    """
    n_l = ctx.n_terlihat(["left_hip", "left_knee", "left_ankle"])
    n_r = ctx.n_terlihat(["right_hip", "right_knee", "right_ankle"])
    return None, (
        "rubrik menyebut 'kaki depan' tanpa menetapkan sisi mana; "
        f"left_hip/left_knee/left_ankle lengkap di {n_l} frame dan "
        f"right_hip/right_knee/right_ankle di {n_r} frame dari {ctx.n_total}, "
        "jadi keduanya kandidat dan tidak ada satu angka yang sah"
    )


def _kecepatan_pergelangan(ctx: _Kontek, sisi: str) -> list[float] | None:
    """Kecepatan pergelangan (torso/detik) per frame segmen, setelah dihaluskan.

    Kecepatan dihitung dari posisi ternormalisasi torso, lalu dihaluskan 0.25 s
    sesuai definisi rubrik. Frame yang landmark-nya hilang diisi interpolasi
    linear di antara tetangga terdekat; bila celahnya lebih dari separuh segmen,
    None (tidak ada sinyal yang bisa dipakai).
    """
    titik = ctx.titik(f"{sisi}_wrist")
    skala = ctx.torso_median()
    if skala is None or skala <= 0:
        return None
    idx_valid = [i for i, t in enumerate(titik) if t is not None and t.terlihat]
    if len(idx_valid) < MIN_FRAMES_TERAMATI:
        return None
    xs = [titik[i].x / skala for i in idx_valid]  # type: ignore[union-attr]
    ys = [titik[i].y / skala for i in idx_valid]  # type: ignore[union-attr]
    # Celah antar frame valid: bila terlalu besar, kecepatan menjadi artefak
    # interpolasi, bukan gerakan.
    celah_maks = max(b - a for a, b in zip(idx_valid, idx_valid[1:])) if len(idx_valid) > 1 else 0
    if celah_maks > max(MIN_FRAMES_TERAMATI, len(idx_valid)):
        return None
    fps_eff = ctx.fps * len(idx_valid) / max(ctx.n_total, 1)
    if fps_eff <= 0:
        return None
    vx = [(b - a) * fps_eff for a, b in zip(xs, xs[1:])]
    vy = [(b - a) * fps_eff for a, b in zip(ys, ys[1:])]
    v = [math.hypot(a, b) for a, b in zip(vx, vy)]
    if len(v) < 3:
        return None
    lebar = max(1, int(round(JENDELA_HALUS_S * fps_eff)))
    return _halus(v, lebar)


def _ukur_sinkronisasi_tangan_kaki(ctx: _Kontek) -> tuple[float | None, str | None]:
    """|t_puncak v_tangan - t_puncak v_pergelangan_kaki|, detik."""
    hasil: list[float] = []
    for tangan, kaki in (("left", "left"), ("right", "right")):
        vt = _kecepatan_pergelangan(ctx, tangan)
        vk = _kecepatan_pergelangan(ctx, kaki)
        if vt is None or vk is None:
            continue
        n = min(len(vt), len(vk))
        if n < 3:
            continue
        fps_eff = ctx.fps
        hasil.append(abs(_puncak_indeks(vt[:n]) - _puncak_indeks(vk[:n])) / fps_eff)
    if not hasil:
        return None, (
            "kecepatan pergelangan tangan/kaki tidak bisa dihitung: landmark "
            "left_wrist/right_wrist/left_ankle/right_ankle tidak cukup terlihat "
            f"di segmen {ctx.n_total} frame"
        )
    return min(hasil), None


def _ukur_kelancaran(ctx: _Kontek) -> tuple[float | None, str | None]:
    """Rata-rata |turunan ketiga posisi pergelangan| / kecepatan rata-rata.

    Nilai besar = gerakan tersendat. Rasio dipakai supaya tidak bergantung pada
    seberapa cepat gerakan itu secara keseluruhan.
    """
    rasio: list[float] = []
    for sisi in ("left", "right"):
        titik = ctx.titik(f"{sisi}_wrist")
        skala = ctx.torso_median()
        if skala is None:
            continue
        idx_valid = [i for i, t in enumerate(titik) if t is not None and t.terlihat]
        if len(idx_valid) < 6:
            continue
        xs = [titik[i].x / skala for i in idx_valid]  # type: ignore[union-attr]
        ys = [titik[i].y / skala for i in idx_valid]  # type: ignore[union-attr]
        fps_eff = ctx.fps * len(idx_valid) / max(ctx.n_total, 1)
        d3x = _turunan3(xs, fps_eff)
        d3y = _turunan3(ys, fps_eff)
        if not d3x or not d3y:
            continue
        rata3 = sum(math.hypot(a, b) for a, b in zip(d3x, d3y)) / len(d3x)
        vx = [(b - a) * fps_eff for a, b in zip(xs, xs[1:])]
        vy = [(b - a) * fps_eff for a, b in zip(ys, ys[1:])]
        if not vx:
            continue
        rata_v = sum(math.hypot(a, b) for a, b in zip(vx, vy)) / len(vx)
        if rata_v <= 1e-9:
            continue
        rasio.append(rata3 / rata_v)
    if not rasio:
        return None, (
            "posisi left_wrist/right_wrist tidak cukup terlihat untuk menghitung "
            f"turunan ketiga (butuh >= 6 frame, segmen {ctx.n_total} frame)"
        )
    return max(rasio), None


def _ukur_kembali_ke_posisi_awal(ctx: _Kontek) -> tuple[float | None, str | None]:
    """Jarak pergelangan tangan (dan pinggul) frame terakhir vs pertama / torso."""
    skala = ctx.torso_median()
    if skala is None:
        return None, "skala torso tidak terukur: left_shoulder/right_shoulder/left_hip/right_hip tidak lengkap"
    jarak: list[float] = []
    for nama in ("left_wrist", "right_wrist"):
        titik = ctx.titik(nama)
        idx = [i for i, t in enumerate(titik) if t is not None and t.terlihat]
        if len(idx) < 2:
            continue
        a = titik[idx[0]]
        b = titik[idx[-1]]
        jarak.append(_jarak((a.x, a.y), (b.x, b.y)) / skala)  # type: ignore[union-attr]
    if not jarak:
        return None, (
            "left_wrist/right_wrist tidak punya dua frame terlihat di segmen "
            f"{ctx.n_total} frame, jadi perpindahan awal->akhir tidak terdefinisi"
        )
    return max(jarak), None


def _ukur_rasio_lebar_bahu(ctx: _Kontek) -> tuple[float | None, str | None]:
    """lebar bahu minimum / maksimum dalam segmen.

    Dipakai `rotasi_torso` dan `perubahan_orientasi`. Proksi ini lemah dan
    rubrik sudah menyebutnya; nilai tetap dilaporkan karena yang diminta adalah
    rasionya, bukan sudut putaran.
    """
    butuh = ["left_shoulder", "right_shoulder"]
    lebar: list[float] = []
    for row in ctx.rows:
        ls, rs = _titik(row, "left_shoulder"), _titik(row, "right_shoulder")
        if ls is None or rs is None or not (ls.terlihat and rs.terlihat):
            continue
        lebar.append(_jarak((ls.x, ls.y), (rs.x, rs.y)))
    if len(lebar) < MIN_FRAMES_TERAMATI:
        return None, (
            f"left_shoulder/right_shoulder terlihat bersama di {len(lebar)} dari "
            f"{ctx.n_total} frame"
        )
    maks = max(lebar)
    if maks <= 1e-6:
        return None, "lebar bahu maksimum nol piksel: skala tidak masuk akal"
    return min(lebar) / maks, None


def _ukur_kecepatan_puncak_tangan(ctx: _Kontek) -> tuple[float | None, str | None]:
    """Puncak kecepatan pergelangan tangan (torso/detik)."""
    puncak: list[float] = []
    for sisi in ("left", "right"):
        v = _kecepatan_pergelangan(ctx, sisi)
        if v:
            puncak.append(max(v))
    if not puncak:
        return None, (
            "kecepatan left_wrist/right_wrist tidak bisa dihitung: landmark tidak "
            f"cukup terlihat di segmen {ctx.n_total} frame"
        )
    return max(puncak), None


def _ukur_jarak_kedua_tangan(ctx: _Kontek) -> tuple[float | None, str | None]:
    """||wrist_L - wrist_R|| / torso, median frame."""
    skala = ctx.torso_median()
    if skala is None:
        return None, "skala torso tidak terukur: landmark bahu/pinggul tidak lengkap"
    nilai: list[float] = []
    for row in ctx.rows:
        lw, rw = _titik(row, "left_wrist"), _titik(row, "right_wrist")
        if lw is None or rw is None or not (lw.terlihat and rw.terlihat):
            continue
        nilai.append(_jarak((lw.x, lw.y), (rw.x, rw.y)) / skala)
    if len(nilai) < MIN_FRAMES_TERAMATI:
        return None, (
            f"left_wrist/right_wrist terlihat bersama di {len(nilai)} dari "
            f"{ctx.n_total} frame"
        )
    return _median(nilai), None


def _ukur_stabilitas_jarak_tangan(ctx: _Kontek) -> tuple[float | None, str | None]:
    """Std jarak kedua pergelangan (ternormalisasi torso)."""
    skala = ctx.torso_median()
    if skala is None:
        return None, "skala torso tidak terukur: landmark bahu/pinggul tidak lengkap"
    nilai: list[float] = []
    for row in ctx.rows:
        lw, rw = _titik(row, "left_wrist"), _titik(row, "right_wrist")
        if lw is None or rw is None or not (lw.terlihat and rw.terlihat):
            continue
        nilai.append(_jarak((lw.x, lw.y), (rw.x, rw.y)) / skala)
    if len(nilai) < MIN_FRAMES_TERAMATI:
        return None, (
            f"left_wrist/right_wrist terlihat bersama di {len(nilai)} dari "
            f"{ctx.n_total} frame"
        )
    return _std(nilai), None


def _ukur_sudut_siku_dua_lengan(ctx: _Kontek) -> tuple[float | None, str | None]:
    """Median sudut siku kedua lengan, digabung."""
    nilai: list[float] = []
    for sisi in ("left", "right"):
        hasil, _ = _ukur_sudut_siku(ctx, sisi)
        if hasil is not None:
            nilai.append(hasil)
    if not nilai:
        n_l = ctx.n_terlihat(["left_shoulder", "left_elbow", "left_wrist"])
        n_r = ctx.n_terlihat(["right_shoulder", "right_elbow", "right_wrist"])
        return None, (
            "sudut siku tidak terukur pada kedua lengan: "
            f"left_shoulder/left_elbow/left_wrist lengkap {n_l} frame, "
            f"right_shoulder/right_elbow/right_wrist {n_r} frame dari {ctx.n_total}"
        )
    return _median(nilai), None


def _ukur_tinggi_loncatan(ctx: _Kontek) -> tuple[float | None, str | None]:
    """(max y_pinggul - min y_pinggul) / torso.

    Konvensi y gambar ke bawah, jadi pinggul naik berarti y mengecil; selisih
    max-min dilaporkan positif agar "naik" tidak terbaca sebagai negatif.
    """
    skala = ctx.torso_median()
    if skala is None:
        return None, "skala torso tidak terukur: landmark bahu/pinggul tidak lengkap"
    ys: list[float] = []
    for row in ctx.rows:
        lh, rh = _titik(row, "left_hip"), _titik(row, "right_hip")
        if lh is None or rh is None or not (lh.terlihat and rh.terlihat):
            continue
        ys.append(_mid(lh, rh)[1])
    if len(ys) < MIN_FRAMES_TERAMATI:
        return None, (
            f"left_hip/right_hip terlihat bersama di {len(ys)} dari {ctx.n_total} frame"
        )
    return (max(ys) - min(ys)) / skala, None


def _ukur_keseimbangan_pasca_mendarat(ctx: _Kontek) -> tuple[float | None, str | None]:
    """Std posisi pinggul 0.5 s setelah frame pinggul terendah (y maksimum)."""
    skala = ctx.torso_median()
    if skala is None:
        return None, "skala torso tidak terukur: landmark bahu/pinggul tidak lengkap"
    ys: list[tuple[int, float, float]] = []
    for i, (row, t) in enumerate(zip(ctx.rows, ctx.torso())):
        lh, rh = _titik(row, "left_hip"), _titik(row, "right_hip")
        if lh is None or rh is None or t is None or not (lh.terlihat and rh.terlihat):
            continue
        mid = _mid(lh, rh)
        ys.append((i, mid[0] / t, mid[1] / t))
    if len(ys) < MIN_FRAMES_TERAMATI:
        return None, (
            f"left_hip/right_hip terlihat bersama di {len(ys)} dari {ctx.n_total} frame"
        )
    i_terendah = max(ys, key=lambda r: r[2])[0]
    lebar = max(1, int(round(0.5 * ctx.fps)))
    jendela = [r for r in ys if i_terendah < r[0] <= i_terendah + lebar]
    if len(jendela) < 3:
        return None, (
            f"jendela 0.5 s setelah frame pinggul terendah hanya berisi {len(jendela)} "
            "frame terlihat; minimal 3"
        )
    return math.hypot(
        _std([r[1] for r in jendela]), _std([r[2] for r in jendela])
    ), None


# Pemetaan indikator -> pengukur. Indikator yang tidak ada di sini TIDAK
# diukur: ditolak dengan alasan, bukan dilewati (dilewati = coverage palsu).
#
# Indikator bersisi acuan (`sudut_siku_tangan_tangkis`, `sudut_siku_pukulan`)
# tetap masuk lewat cabang khusus di `ukur_indikator`, karena pengukurnya butuh
# parameter `sisi` yang berasal dari rubrik. Tanpa sisi, pengukur itu sendiri
# yang melaporkan unobservable — bukan daftar di bawah, supaya menetapkan
# `lengan_acuan` di rubrik benar-benar cukup untuk mengaktifkannya.
PENGUKUR = {
    "postur_torso_tegak": _ukur_postur_torso_tegak,
    "kedalaman_kuda_kuda": _ukur_kedalaman_kuda_kuda,
    "perpindahan_kaki": _ukur_perpindahan_kaki,
    "stabilitas_pinggul": _ukur_stabilitas_pinggul,
    "sinkronisasi_tangan_kaki": _ukur_sinkronisasi_tangan_kaki,
    "koordinasi_tangan_kaki": _ukur_sinkronisasi_tangan_kaki,
    "kelancaran_segmen": _ukur_kelancaran,
    "kembali_ke_posisi_awal": _ukur_kembali_ke_posisi_awal,
    "kecepatan_puncak_tangan": _ukur_kecepatan_puncak_tangan,
    "jarak_kedua_tangan": _ukur_jarak_kedua_tangan,
    "stabilitas_jarak_tangan": _ukur_stabilitas_jarak_tangan,
    "sudut_siku_dua_lengan": _ukur_sudut_siku_dua_lengan,
    "sudut_lutut_depan": _ukur_sudut_lutut,
    "tinggi_loncatan": _ukur_tinggi_loncatan,
    "keseimbangan_pasca_mendarat": _ukur_keseimbangan_pasca_mendarat,
    "rotasi_torso": _ukur_rasio_lebar_bahu,
    "perubahan_orientasi": _ukur_rasio_lebar_bahu,
}

# Indikator yang sengaja TIDAK punya pengukur sama sekali, beserta sebabnya.
# Dipisah dari PENGUKUR supaya alasan penolakannya eksplisit dan bisa diuji,
# bukan tersembunyi di cabang `if`.
TANPA_PENGUKUR = {
    "orientasi_tongkat": (
        "sumber 'stick': modul deteksi tongkat belum ada di repo, jadi "
        "orientasi_tongkat tidak bisa diukur sampai modul itu dibuat"
    ),
    "stabilitas_pergelangan_kaki": "definisi_ukur kosong di rubrik",
}

# Indikator yang pengukurnya butuh sisi acuan dari rubrik.
BERSISI_ACUAN = {
    "sudut_siku_tangan_tangkis": "lengan",
    "sudut_siku_pukulan": "lengan",
}


def _landmark_dibutuhkan(ind_id: str) -> list[str]:
    """Landmark yang wajib terlihat agar indikator bisa dinilai.

    Dipakai untuk observability. Untuk indikator tanpa pengukur, daftar ini
    hanya informatif — hasilnya tetap unobservable.
    """
    peta = {
        "postur_torso_tegak": ["left_shoulder", "right_shoulder", "left_hip", "right_hip"],
        "kedalaman_kuda_kuda": ["left_heel", "right_heel"],
        "perpindahan_kaki": ["left_ankle", "right_ankle"],
        "stabilitas_pinggul": ["left_hip", "right_hip"],
        "sinkronisasi_tangan_kaki": [
            "left_wrist", "right_wrist", "left_ankle", "right_ankle",
        ],
        "koordinasi_tangan_kaki": [
            "left_wrist", "right_wrist", "left_ankle", "right_ankle",
        ],
        "kelancaran_segmen": ["left_wrist", "right_wrist"],
        "kembali_ke_posisi_awal": ["left_wrist", "right_wrist"],
        "kecepatan_puncak_tangan": ["left_wrist", "right_wrist"],
        "jarak_kedua_tangan": ["left_wrist", "right_wrist"],
        "stabilitas_jarak_tangan": ["left_wrist", "right_wrist"],
        "sudut_siku_dua_lengan": [
            "left_shoulder", "left_elbow", "left_wrist",
            "right_shoulder", "right_elbow", "right_wrist",
        ],
        "tinggi_loncatan": ["left_hip", "right_hip"],
        "keseimbangan_pasca_mendarat": ["left_hip", "right_hip"],
        "rotasi_torso": ["left_shoulder", "right_shoulder"],
        "perubahan_orientasi": ["left_shoulder", "right_shoulder"],
    }
    return _dibutuhkan(peta.get(ind_id, []))


def ukur_indikator(
    *,
    indikator_id: str,
    definisi_ukur: str | None,
    sisi_acuan: str | None,
    ctx: _Kontek,
) -> Measurement:
    """Ukur satu indikator pada satu segmen. Selalu mengembalikan `Measurement`.

    `Measurement.value=None` berarti tidak terukur, dan `alasan_unavailable`
    diisi. Kontrak memeriksa bahwa alasannya konkret; pengukur ini tidak pernah
    mengirim 0 sebagai pengganti.
    """
    observability = ctx.observability(_landmark_dibutuhkan(indikator_id))
    n_obs = ctx.n_terlihat(_landmark_dibutuhkan(indikator_id))

    def tak_terukur(alasan: str) -> Measurement:
        return Measurement(
            indicator_id=indikator_id,
            value=None,
            observability=observability,
            source_available=False,
            n_frames_total=ctx.n_total,
            n_frames_observed=n_obs,
            missing_landmarks=tuple(_landmark_dibutuhkan(indikator_id)),
            alasan_unavailable=alasan,
        )

    # 1. Rubrik yang definisi ukurnya kosong tidak boleh diukur: menebak
    #    definisi berarti mengarang indikator.
    #
    #    Pesannya menyebut NAMA FIELD dan panjang isinya. Sebelumnya pesan ini
    #    berbunyi "rubrik tidak memuat 'definisi_ukur', jadi tidak ada cara sah
    #    menghitung nilainya" -- dan ditolak oleh `periksa_alasan_unobservable`
    #    kontrak ini sendiri, karena tidak memuat angka, landmark, atau kata
    #    "modul". Alasan yang tidak lolos syarat konkret miliknya sendiri adalah
    #    bug: instruktur membaca pesan itu dan tidak tahu apa yang harus diisi.
    if not definisi_ukur or not definisi_ukur.strip():
        panjang = len((definisi_ukur or "").strip())
        return tak_terukur(
            f"indikator {indikator_id}: rubrik tidak memuat 'definisi_ukur' "
            f"(field kosong, {panjang} karakter). Pengukur tidak mengarang "
            "definisi; isi field itu di rubrik supaya indikator bisa dihitung."
        )

    # 2. Indikator yang sengaja tidak punya pengukur.
    if indikator_id in TANPA_PENGUKUR:
        return tak_terukur(TANPA_PENGUKUR[indikator_id])

    # 3. Indikator bersisi acuan: pengukurnya butuh `sisi` dari rubrik. Diperiksa
    #    SEBELUM lookup PENGUKUR karena pengukur ini memang tidak terdaftar di
    #    sana (menerimanya butuh parameter tambahan). Tanpa sisi, pengukurnya
    #    sendiri yang melaporkan unobservable beserta hitungan frame, sehingga
    #    menetapkan `lengan_acuan` di rubrik benar-benar mengaktifkannya.
    if indikator_id in BERSISI_ACUAN:
        nilai, alasan = _ukur_sudut_siku(ctx, _sisi_dari_rubrik(sisi_acuan))
    else:
        pengukur = PENGUKUR.get(indikator_id)
        if pengukur is None:
            return tak_terukur(
                f"indikator {indikator_id}: belum ada pengukur di measurement.py; "
                "menambahkan nilai default akan menghasilkan skor tanpa dasar"
            )
        nilai, alasan = pengukur(ctx)

    if nilai is None:
        return tak_terukur(alasan or f"indikator {indikator_id}: pengukuran gagal tanpa alasan")
    return Measurement(
        indicator_id=indikator_id,
        value=nilai,
        observability=observability,
        source_available=True,
        n_frames_total=ctx.n_total,
        n_frames_observed=n_obs,
    )


def _sisi_dari_rubrik(acuan: str | None) -> str | None:
    """Terjemahkan `lengan_acuan` rubrik menjadi 'left'/'right', atau None.

    Rubrik hari ini berisi "menunggu SOP", jadi hasilnya None dan indikator
    dilaporkan unobservable. Fungsi ini sengaja tidak punya nilai bawaan.
    """
    if not acuan:
        return None
    teks = acuan.strip().lower()
    if teks in ("kiri", "left"):
        return "left"
    if teks in ("kanan", "right"):
        return "right"
    return None


def ukur_gerakan(
    *,
    rubric: Rubric,
    segmen: MovementSegment,
    rows: Sequence[dict],
    fps: float,
) -> dict[str, Measurement]:
    """Ukur seluruh indikator satu gerakan pada satu segmen.

    Mengembalikan satu entri per indikator rubrik — termasuk yang unobservable.
    Tanpa entri lengkap, `criterion_evaluator` akan menolak (dan itu memang
    disengaja: indikator yang hilang dari input berarti lapisan pengukuran lupa,
    bukan indikator yang tidak penting).
    """
    potongan = _potong(rows, segmen, fps)
    if not potongan:
        raise MeasurementRejected(
            f"segmen {segmen.movement_id}: tidak ada baris pose di "
            f"{segmen.start}-{segmen.end} s"
        )
    ctx = _Kontek(potongan, fps)
    gerakan = rubric.gerakan(segmen.movement_id)

    keluar: dict[str, Measurement] = {}
    for ind in gerakan.indicators:
        keluar[ind.id] = ukur_indikator(
            indikator_id=ind.id,
            definisi_ukur=ind.definisi_ukur,
            sisi_acuan=getattr(ind, "lengan_acuan", None),
            ctx=ctx,
        )
    return keluar


def ukur_semua_gerakan(
    *,
    rubric: Rubric,
    segments: Iterable[MovementSegment],
    rows: Sequence[dict],
    fps: float,
) -> dict[int, dict[str, Measurement]]:
    """Ukur seluruh segmen. Kunci = movement_id."""
    keluar: dict[int, dict[str, Measurement]] = {}
    for segmen in segments:
        keluar[segmen.movement_id] = ukur_gerakan(
            rubric=rubric, segmen=segmen, rows=rows, fps=fps
        )
    return keluar
