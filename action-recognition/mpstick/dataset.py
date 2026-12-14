"""Tahap 6a — penyusunan sequence untuk LSTM.

Modul ini mengubah matriks fitur per klip (keluaran `features.assemble_matrix`)
menjadi sequence (batch, time, dim) yang siap masuk LSTM, dengan keputusan
penting yang dieksplisitkan:

1. **Kunci sampel = clip_id, bukan (clip, window).** Semua window dari satu
   klip harus berada di split yang sama. Kalau window dari klip yang sama
   tersebar ke train dan test, model bisa "mengingat" klip itu dan akurasi
   test jadi palsu — 30 fps berarti frame bersebelahan hampir identik.

2. **Panjang sequence tetap.** LSTM/GRU bisa menerima panjang variabel, tapi
   batch berukuran > 1 butuh bentuk seragam. Di sini sequence dipotong atau
   di-pad ke `seq_len` yang sama, dan topeng (`length`) disimpan agar model
   bisa mengabaikan langkah padding. Padding dengan nol TANPA topeng akan
   membuat model belajar bahwa "ekor nol = kelas tertentu".

3. **Tidak ada shuffle window di dalam klip.** Window diambil dengan langkah
   `stride` berurutan, bukan sampling acak. Sampling acak di dalam satu klip
   membuat dua window train yang tumpang tindih berat dianggap independen
   (mereka tidak), dan itu melebih-lebihkan jumlah data efektif.

4. **Mode fitur dipilih di sini** (`body` / `stick` / `both`) lewat
   `schema.FEATURE_SETS`, sehingga perbandingan tiga varian memakai matriks
   fitur yang identik — bukan hasil ekstraksi ulang yang bisa berbeda.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from .schema import FEATURE_SETS  # noqa: F401  (dipakai consumer, mis. notebook)

from . import schema

# --------------------------------------------------------------------------- #
# konfigurasi
# --------------------------------------------------------------------------- #

DEFAULT_SEQ_LEN = 48        # ~1.6 detik pada 30 fps: cukup untuk satu gerakan drill
DEFAULT_STRIDE = 8          # tumpang tindih 5/6 antar window berurutan
DEFAULT_VAL_FRAC = 0.25     # dari jumlah KLIP, bukan dari jumlah window
DEFAULT_TEST_FRAC = 0.25
MIN_SEQ_LEN = 8             # klip lebih pendek dari ini tidak bisa jadi sequence


@dataclass
class SequenceConfig:
    """Parameter pembentukan sequence.

    `label_key` sengaja berupa string bebas (bukan enum) karena skema label
    belum final — satu video berisi 4 seri hanya cukup untuk pipeline proof,
    bukan untuk klasifikasi kelas gerakan yang bermakna.
    """

    seq_len: int = DEFAULT_SEQ_LEN
    stride: int = DEFAULT_STRIDE
    mode: str = "both"
    label_key: str = "label"
    # Pembagian berdasarkan klip. Untuk satu video, isi dengan satu klip saja
    # dan set `val_frac=test_frac=0.0` — kalau tidak, akan ada pembagian yang
    # terlihat meyakinkan padahal tidak ada klip lain untuk divalidasi.
    val_frac: float = DEFAULT_VAL_FRAC
    test_frac: float = DEFAULT_TEST_FRAC
    # Leave-one-clip-out. Isi dengan nama klip yang DITAHAN untuk fold ini;
    # semua klip lain masuk train, val/test dikosongkan terlepas dari fraksi.
    #
    # Kenapa perlu: dengan 6 klip/kelas, split 8/2/2 menghasilkan 1 klip val
    # per kelas, dan satu angka akurasi dari 1 klip tidak bisa dibedakan dari
    # keberuntungan. LOOCV memberi 12 angka (satu per klip) sehingga variansi
    # antar fold terlihat. Tanpa variansi, "model membaik" tidak bisa dibedakan
    # dari noise — lihat `loocv_folds()`.
    loocv_holdout: str | None = None
    # Leave-one-LOKASI-out (LOVO). Isi dengan nama SUBJEK (= folder/video
    # rekaman) yang ditahan; SEMUA klip dari subjek itu masuk val.
    #
    # Kenapa perlu hal berbeda dari LOOCV: pada dataset 28 klip / 7 lokasi,
    # setiap kelas hanya muncul di kondisi rekamnya sendiri (7 klip per kelas,
    # 7 lokasi). Menahan satu KLIP masih menyisakan 6 klip kelas yang sama dari
    # lokasi LAIN di train, jadi model bisa mengenali latar lokasi itu — angka
    # LOOCV lalu mengukur hafalan ruangan. LOVO menahan seluruh lokasi sehingga
    # yang diuji benar-benar generalisasi ke tempat yang belum pernah dilihat.
    # Terukur (docs/HASIL-DATASET02-4KELAS.md): LSTM 4 kelas LOVO 0.750 vs
    # peluang 0.250.
    lovo_holdout: str | None = None
    center_pad: bool = False
    seed: int = 42


# --------------------------------------------------------------------------- #
# struktur data
# --------------------------------------------------------------------------- #

@dataclass
class ClipSample:
    """Satu klip siap-jendela: matriks fitur + metadata."""

    clip: str
    series: int
    fps: float
    X: np.ndarray                 # (T, D) float32
    label: int | None = None
    label_name: str | None = None
    subject: str | None = None    # untuk split per subjek bila tersedia
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def T(self) -> int:
        return int(self.X.shape[0])


@dataclass
class SequenceBatch:
    """Tensor sequence siap masuk model.

    `length[i]` = jumlah langkah sah untuk sampel i (sisanya padding).
    `clip_id[i]` = asal klip, dipakai untuk split dan untuk deteksi kebocoran.
    """

    X: np.ndarray                 # (N, L, D) float32
    y: np.ndarray                 # (N,) int64  (-1 kalau label tidak diketahui)
    length: np.ndarray            # (N,) int32
    clip_id: np.ndarray           # (N,) <U... atau object
    mode: str = "both"
    dim: int = 0
    seq_len: int = 0
    block_slices: dict[str, tuple[int, int]] = field(default_factory=dict)
    columns: list[str] = field(default_factory=list)
    label_names: list[str] = field(default_factory=list)
    # `start[i]` = indeks baris awal window i di dalam deret klipnya.
    #
    # WAJIB untuk memuat kembali batch: tanpa ini, memuat .npz lalu menumpuk
    # ulang X menghasilkan potongan waktu yang melompat (tail window ke-k
    # disambung ke head window ke-k+1), dan setiap window yang dibangun ulang
    # dari tumpukan itu 86.5% palsu. Boleh None hanya untuk file lama.
    start: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def masked_mean(self, x: np.ndarray | None = None) -> np.ndarray:
        """Rata-rata yang mengabaikan langkah padding.

        Dipakai evaluator untuk memastikan padding benar-benar diabaikan:
        kalau rata-rata fitur pada langkah padding bukan nol, `length` tidak
        dipatuhi di suatu tempat.
        """
        arr = self.X if x is None else x
        m = (np.arange(arr.shape[1])[None, :] < self.length[:, None]).astype(np.float32)
        return (arr * m[:, :, None]).sum(axis=(0, 1)) / np.maximum(m.sum(), 1.0)

    def subset(self, idx: np.ndarray) -> "SequenceBatch":
        return SequenceBatch(
            X=self.X[idx], y=self.y[idx], length=self.length[idx],
            clip_id=self.clip_id[idx], mode=self.mode, dim=self.dim,
            seq_len=self.seq_len, block_slices=dict(self.block_slices),
            columns=list(self.columns), label_names=list(self.label_names),
            # `start` WAJIB ikut. Menjatuhkannya membuat subset tidak bisa
            # dipulihkan lewat rebuild_clip_samples(), dan satu-satunya jalan
            # yang tersisa adalah menumpuk X — pola yang menghasilkan 86.5%
            # window palsu.
            start=(None if self.start is None else self.start[idx]),
        )


# --------------------------------------------------------------------------- #
# dari ClipFeatures -> ClipSample
# --------------------------------------------------------------------------- #

def samples_from_features(
    feats: Sequence[Any],
    mode: str = "both",
    labels: dict[str, Any] | None = None,
    subjects: dict[str, str] | None = None,
) -> list[ClipSample]:
    """Ubah daftar `features.ClipFeatures` menjadi `ClipSample` per klip.

    `labels` memetakan clip -> kelas. Kalau tidak diberikan, label = None dan
    batch hanya bisa dipakai untuk inferensi/analisis.

    `feats` boleh berisi klip dengan urutan apa pun; urutannya dinormalkan
    (diurutkan per (series, clip)) supaya hasil split deterministik walaupun
    daftar masukan berasal dari glob yang urutannya bergantung sistem berkas.
    """
    blocks = FEATURE_SETS.get(mode)
    if blocks is None:
        raise ValueError(f"mode tidak dikenal: {mode}")
    labels = labels or {}
    subjects = subjects or {}

    out: list[ClipSample] = []
    for f in sorted(feats, key=lambda z: (int(getattr(z, "series", 0)), str(getattr(z, "clip", "")))):
        parts: list[np.ndarray] = []
        for b in blocks:
            if b not in f.blocks:
                raise ValueError(
                    f"klip {f.clip}: blok '{b}' hilang, mode '{mode}' memerlukannya. "
                    f"tersedia: {sorted(f.blocks)}"
                )
            arr = np.asarray(f.blocks[b], dtype=np.float32)
            flat = arr.reshape(arr.shape[0], -1)
            if flat.shape[0] != f.blocks[blocks[0]].shape[0]:
                raise ValueError(f"klip {f.clip}: panjang blok '{b}' tidak konsisten")
            parts.append(flat)
        X = np.concatenate(parts, axis=1) if parts else np.zeros((0, 0), np.float32)
        if not np.isfinite(X).all():
            raise ValueError(
                f"klip {f.clip}: ada NaN/inf pada mode '{mode}'. "
                f"Periksa laporan build_clip_features (body_cells_unresolved, "
                f"stick_frames_missing_after)."
            )
        raw_label = labels.get(f.clip)
        if isinstance(raw_label, str):
            label_name, label = raw_label, None
        else:
            label_name, label = (None, None) if raw_label is None else (None, int(raw_label))
        out.append(ClipSample(
            clip=f.clip, series=int(f.series), fps=float(f.fps), X=X,
            label=label, label_name=label_name,
            subject=subjects.get(f.clip),
            extra={"fps_note": getattr(f, "report", {}).get("smoothing")},
        ))
    return out


# --------------------------------------------------------------------------- #
# split
# --------------------------------------------------------------------------- #

def split_clips(
    samples: Sequence[ClipSample],
    cfg: SequenceConfig,
    labels: dict[str, Any] | None = None,
) -> dict[str, list[ClipSample]]:
    """Bagi KLIP ke train/val/test — bukan window.

    Tiga hal yang harus dipegang di sini:

    * Window dari satu klip tidak boleh tersebar. Karena itu split dilakukan
      pada tingkat klip, sebelum window dibentuk.
    * Kalau jumlah klip < 3, val/test tidak bisa dibentuk secara jujur. Fungsi
      ini mengosongkan val dan test alih-alih memaksa pembagian yang membuat
      "akurasi validasi" terlihat berarti padahal tidak. Nilainya dilaporkan
      lewat `split_report`.
    * Pengelompokan per subjek diutamakan bila `subject` tersedia: definisi
      split yang benar adalah "orang yang tidak pernah dilihat model", bukan
      "frame yang tidak pernah dilihat model".

    Kembalikan dict {"train": [...], "val": [...], "test": [...]} dan simpan
    laporan di `cfg.__dict__["_report"]`? Tidak — laporan dikembalikan terpisah
    lewat `split_report()` supaya struktur dataclass tetap bersih.
    """
    items = list(samples)
    if not items:
        return {"train": [], "val": [], "test": []}

    # ---- LOOCV: tahan tepat satu klip, sisanya train ----
    #
    # Ditaruh paling depan supaya tidak ada jalur stratifikasi di bawahnya yang
    # bisa menambah klip ke val/test dan membuat fold ini bukan LOOCV lagi.
    if cfg.loocv_holdout is not None:
        held = cfg.loocv_holdout
        ada = {s.clip for s in items}
        if held not in ada:
            raise ValueError(
                f"loocv_holdout={held!r} tidak ada di data; tersedia: {sorted(ada)[:8]}"
            )
        return {
            "train": [s for s in items if s.clip != held],
            "val": [s for s in items if s.clip == held],
            "test": [],
        }

    # ---- LOVO: tahan SEMUA klip dari satu subjek/lokasi ----
    #
    # Ditaruh di depan stratifikasi dengan alasan yang sama seperti LOOCV: satu
    # baris pun yang ditambahkan stratifier ke val/test membuat fold ini bukan
    # LOVO lagi, dan itu langsung mengembalikan kebocoran lokasi yang justru
    # ingin diukur.
    #
    # `held` dicocokkan ke `subject`, BUKAN ke `clip`. Kalau tidak ada satu pun
    # sampel yang subject-nya cocok, itu kesalahan pemanggil (subjek tidak
    # diteruskan ke samples_from_features) dan harus berhenti di sini — bukan
    # diam-diam jatuh ke perilaku "train == semua, val == kosong".
    if cfg.lovo_holdout is not None:
        held = cfg.lovo_holdout
        tanpa = [s.clip for s in items if s.subject is None]
        if tanpa:
            raise ValueError(
                f"lovo_holdout diisi tetapi {len(tanpa)} klip tidak punya `subject`: "
                f"{sorted(tanpa)[:8]}. Teruskan `subjects=` ke samples_from_features() "
                f"untuk SEMUA klip — klip tanpa subjek akan hilang dari train diam-diam "
                f"dan angkanya tidak bisa dibandingkan dengan fold lain."
            )
        ada = sorted({str(s.subject) for s in items})
        if held not in ada:
            raise ValueError(
                f"lovo_holdout={held!r} tidak ada di data; subjek tersedia: {ada}"
            )
        return {
            "train": [s for s in items if str(s.subject) != held],
            "val": [s for s in items if str(s.subject) == held],
            "test": [],
        }

    # `labels` di sini memetakan clip -> nama kelas, sama bentuknya dengan yang
    # diterima `samples_from_features`. Dipakai kalau `ClipSample.label_name`
    # kosong, supaya pemanggil tidak harus meneruskan label dua kali.
    if labels:
        for s in items:
            kalau = labels.get(s.clip)
            if kalau is not None and getattr(s, "label_name", None) is None:
                s.label_name = kalau

    rng = np.random.default_rng(cfg.seed)
    groups: dict[str, list[ClipSample]] = {}
    for s in items:
        groups.setdefault(s.subject or s.clip, []).append(s)
    group_keys = sorted(groups)

    # Kelas tiap grup: label mayoritas (grup normalnya satu klip = satu label).
    def label_of(key: str) -> str:
        ls = [s.label_name for s in groups[key] if s.label_name is not None]
        if not ls:
            return "__tanpa_label__"
        return max(set(ls), key=ls.count)

    labels = {k: label_of(k) for k in group_keys}
    punya_label = any(v != "__tanpa_label__" for v in labels.values())

    def bagi(keys: list[str]) -> tuple[set[str], set[str], set[str]]:
        """Bagi satu kumpulan grup jadi (test, val, train) menurut fraksi cfg.

        Alokasi memakai `max(1, ...)` saat fraksi > 0 dan grup >= 2: dengan
        `int(round(n * frac))`, dua grup per kelas menghasilkan
        round(0.5) == 0 (banker's rounding) sehingga val DAN test sama-sama
        kosong tanpa peringatan. Efeknya split terlihat sah padahal semua klip
        masuk train — akurasi 1.0 dari hafalan.
        """
        ks = sorted(keys)
        rng.shuffle(ks)
        m = len(ks)
        n_test = max(1, int(m * cfg.test_frac)) if (cfg.test_frac > 0 and m >= 2) else 0
        n_val = max(1, int(m * cfg.val_frac)) if (cfg.val_frac > 0 and m >= 2) else 0
        # train selalu menyisakan minimal satu grup
        while n_test + n_val >= m:
            if n_test >= n_val and n_test > 0:
                n_test -= 1
            elif n_val > 0:
                n_val -= 1
            else:
                break
        return set(ks[:n_test]), set(ks[n_test:n_test + n_val]), set(ks[n_test + n_val:])

    if not punya_label:
        # Tanpa label: perilaku lama, acak global.
        te, va, tr = bagi(group_keys)
    else:
        # Stratifikasi per KELAS. Tanpa ini, pengacakan global bisa menaruh
        # SEMUA klip satu kelas ke val/test sehingga kelas itu lenyap dari
        # train — model lalu "belajar" dari satu kelas saja dan akurasinya
        # tidak bermakna. Sudah terukur: 8 klip, 40 seed -> eff min 0.
        per_kelas: dict[str, list[str]] = {}
        for k in group_keys:
            per_kelas.setdefault(labels[k], []).append(k)

        te, va, tr = set(), set(), set()
        for lab in sorted(per_kelas):
            t, v, r = bagi(per_kelas[lab])
            te |= t
            va |= v
            tr |= r

    def take(keys: set[str]) -> list[ClipSample]:
        return [s for k in sorted(keys) for s in groups[k]]

    return {"train": take(tr), "val": take(va), "test": take(te)}


def split_locations(
    samples: Sequence[ClipSample],
    cfg: SequenceConfig,
) -> dict[str, list[ClipSample]]:
    """Bagi KLIP ke train/val/test dengan mengelompokkan per SUBJEK (lokasi).

    Kenapa berbeda dari `split_clips`: `split_clips` mengelompokkan per subjek
    tapi MENSTRATIFIKASI per kelas dari label mayoritas grup. Itu benar kalau
    satu subjek = satu orang dengan satu kelas. Pada dataset lapangan 28 klip /
    7 lokasi / 4 seri, SATU lokasi memuat KEEMPAT kelas sekaligus, sehingga
    label mayoritas grup tidak bermakna dan urutan stratifikasi menghasilkan
    kelompok yang tidak bisa dibandingkan.

    Yang benar untuk desain itu: lokasi adalah unit yang dibagi. Model dilatih
    pada lokasi 1..5 dan diuji pada lokasi 6..7 — pertanyaan yang sebenarnya
    ingin dijawab ("apakah gerakan dikenali di tempat yang belum pernah
    dilihat") dan satu-satunya split yang tidak membocorkan latar.

    Butuh `subject` pada SEMUA klip. Kalau tidak ada, pemanggil harus memakai
    `split_clips` — di sini error, bukan diam-diam membagi per klip.
    """
    items = [s for s in samples]
    if not items:
        return {"train": [], "val": [], "test": []}
    kurang = [str(s.clip) for s in items if s.subject is None]
    if kurang:
        raise ValueError(
            f"{len(kurang)} klip tidak punya `subject`: {sorted(kurang)[:8]}. "
            f"split_locations membagi LOKASI; tanpa subjek tidak ada yang bisa dibagi. "
            f"Pakai split_clips() kalau memang ingin membagi per klip."
        )

    groups: dict[str, list[ClipSample]] = {}
    for s in items:
        groups.setdefault(str(s.subject), []).append(s)
    keys = sorted(groups)
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(keys)

    m = len(keys)
    # Alokasi per LOKASI. `max(1, ...)` dengan m >= 2: tanpa itu dua lokasi
    # menghasilkan round(0.5)==0 dan val serta test sama-sama kosong.
    n_test = max(1, int(m * cfg.test_frac)) if (cfg.test_frac > 0 and m >= 2) else 0
    n_val = max(1, int(m * cfg.val_frac)) if (cfg.val_frac > 0 and m >= 2) else 0
    while n_test + n_val >= m:
        if n_test >= n_val and n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            break
    te, va, tr = set(keys[:n_test]), set(keys[n_test:n_test + n_val]), set(
        keys[n_test + n_val:])

    return {
        "train": [s for k in sorted(tr) for s in groups[k]],
        "val": [s for k in sorted(va) for s in groups[k]],
        "test": [s for k in sorted(te) for s in groups[k]],
    }


def split_report(split: dict[str, list[ClipSample]], cfg: SequenceConfig) -> dict:
    """Ringkasan split + peringatan jujur soal keterbatasan data.

    Peringatan ini penting: ia mencegah notebook menampilkan kurva validasi
    yang terlihat meyakinkan padahal val-nya kosong atau berasal dari klip yang
    sama dengan train.
    """
    counts = {k: len(v) for k, v in split.items()}
    n_clips = sum(counts.values())
    # Jumlah KLIP, bukan jumlah sampel. Satu klip bisa menghasilkan banyak
    # window, jadi `counts` (yang menghitung sampel) menyesatkan untuk split
    # yang dikelompokkan per klip.
    per_part = {k: len({s.clip for s in v}) for k, v in split.items()}
    warn: list[str] = []
    if n_clips < 3:
        warn.append(
            f"hanya ada {n_clips} sampel klip; val/test dikosongkan. Dengan satu video "
            f"berisi empat seri, ini batas feasibility — bukan bug. Untuk akurasi yang "
            f"berarti, tambah rekaman dari sesi/subjek lain."
        )
    if counts.get("train", 0) == 0:
        warn.append("train kosong: periksa val_frac/test_frac terhadap jumlah klip")
    # Held-out kosong = tidak ada bukti generalisasi sama sekali. Ini kesalahan
    # senyap: training tetap jalan, akurasi tetap 1.0, laporan terlihat normal.
    for part in ("val", "test"):
        if per_part.get(part, 0) == 0 and per_part.get("train", 0) > 0:
            warn.append(
                f"{part} kosong: akurasi di partisi ini tidak ada, dan akurasi train "
                f"tidak mengukur generalisasi. Tambah klip atau turunkan fraksi."
            )
    # Kelas yang hilang dari train: model tidak bisa mempelajarinya sama sekali.
    kelas_train = {s.label_name for s in split.get("train", []) if s.label_name}
    kelas_semua = {s.label_name for v in split.values() for s in v if s.label_name}
    hilang = kelas_semua - kelas_train
    if hilang:
        warn.append(
            f"kelas tidak ada di train: {sorted(hilang)}. Model tidak akan pernah "
            f"memprediksi kelas itu; akurasinya mengukur bias, bukan pengenalan."
        )
    train_ids = {s.clip for s in split.get("train", [])}
    for part in ("val", "test"):
        ids = {s.clip for s in split.get(part, [])}
        leak = train_ids & ids
        if leak:
            warn.append(f"kebocoran klip antara train dan {part}: {sorted(leak)}")
    return {"counts": counts, "clips_per_part": per_part, "n_clips": n_clips,
            "warnings": warn,
            "grouping": "subject" if any(s.subject for s in split.get("train", [])) else "clip",
            # Lokasi per partisi. Pada dataset lapangan inilah angka yang
            # menentukan sah-tidaknya evaluasi: kalau satu lokasi muncul di
            # train DAN val, akurasinya mengukur hafalan latar.
            "locations_per_part": {
                k: sorted({str(s.subject) for s in v if s.subject is not None})
                for k, v in split.items()},
            "n_locations": len({str(s.subject) for v in split.values()
                                for s in v if s.subject is not None})}


# --------------------------------------------------------------------------- #
# windowing
# --------------------------------------------------------------------------- #

def _windows_for_clip(X: np.ndarray, seq_len: int, stride: int) -> list[tuple[int, int]]:
    """Rentang [start, stop) window untuk satu klip.

    Klip yang lebih pendek dari `seq_len` tetap menghasilkan SATU window yang
    nanti di-pad; mengembalikan daftar kosong akan membuang seluruh klip
    pendek tanpa jejak, dan itu kesalahan yang sulit terlihat.
    """
    T = int(X.shape[0])
    if T <= 0:
        return []
    if T <= seq_len:
        return [(0, T)]
    spans = [(i, i + seq_len) for i in range(0, T - seq_len + 1, max(1, stride))]
    # pastikan ekor klip terpakai: window terakhir mentok di T
    if spans and spans[-1][1] != T:
        spans.append((T - seq_len, T))
    return spans


def build_sequences(
    samples: Sequence[ClipSample],
    cfg: SequenceConfig,
) -> SequenceBatch:
    """Bentuk tensor (N, L, D) dari daftar klip.

    Padding: nilai nol + `length` per sampel. Perhatikan bahwa nol di sini
    BUKAN nilai netral untuk semua fitur (`stick_available` memang 0 saat
    hilang), jadi topeng `length` wajib dipakai model/evaluator; topeng itu
    yang membedakan "padding" dari "tongkat tidak terdeteksi".
    """
    if not samples:
        raise ValueError("tidak ada sampel; periksa hasil split")

    D = int(samples[0].X.shape[1])
    for s in samples:
        if s.X.shape[1] != D:
            raise ValueError(
                f"klip {s.clip} punya {s.X.shape[1]} kolom, klip {samples[0].clip} punya {D}. "
                f"Semua klip harus diekstraksi dengan mode dan BODY_POINTS yang sama."
            )

    L = int(cfg.seq_len)
    if L < MIN_SEQ_LEN:
        raise ValueError(f"seq_len={L} terlalu pendek (minimum {MIN_SEQ_LEN})")

    spans_per_clip: list[tuple[ClipSample, list[tuple[int, int]]]] = []
    for s in samples:
        spans = _windows_for_clip(s.X, L, cfg.stride)
        if spans:
            spans_per_clip.append((s, spans))

    n = sum(len(sp) for _, sp in spans_per_clip)
    if n == 0:
        raise ValueError("tidak ada window yang terbentuk; periksa seq_len dan panjang klip")

    X = np.zeros((n, L, D), dtype=np.float32)
    y = np.full(n, -1, dtype=np.int64)
    length = np.zeros(n, dtype=np.int32)
    start = np.zeros(n, dtype=np.int64)
    clip_id = np.empty(n, dtype=object)
    label_names = sorted({s.label_name for s in samples if s.label_name})

    r = 0
    for s, spans in spans_per_clip:
        for (a, b) in spans:
            seg = s.X[a:b]
            m = int(seg.shape[0])
            if m > L:
                seg, m = seg[:L], L
            if cfg.center_pad:
                off = (L - m) // 2
            else:
                off = 0
            X[r, off:off + m, :] = seg
            length[r] = m
            start[r] = a
            clip_id[r] = s.clip
            if s.label is not None:
                y[r] = s.label
            elif s.label_name is not None and s.label_name in label_names:
                y[r] = label_names.index(s.label_name)
            r += 1

    # Mode harus konsisten antara config dan dimensi data. Tanpa cek ini,
    # `SequenceConfig(mode="both")` yang diberi matriks stick-only akan
    # menghasilkan batch berlabel "both" dengan 13 kolom — dan file yang
    # disimpan akan menyesatkan siapa pun yang memuatnya.
    dim_mode = schema.mode_width(cfg.mode)
    if D != dim_mode:
        raise ValueError(
            f"mode '{cfg.mode}' seharusnya punya {dim_mode} kolom, tapi data punya {D}. "
            f"Pastikan `samples_from_features` dan `build_sequences` memakai mode yang sama."
        )

    return SequenceBatch(
        X=X, y=y, length=length, clip_id=clip_id, mode=cfg.mode, dim=D, seq_len=L,
        label_names=label_names, start=start,
        block_slices=schema.block_slices_for_mode(cfg.mode),
        columns=schema.column_names_for_mode(cfg.mode),
    )


# --------------------------------------------------------------------------- #
# penyimpanan
# --------------------------------------------------------------------------- #

def save_sequences(batch: SequenceBatch, path: str, meta: dict | None = None) -> str:
    """Simpan batch ke .npz + metadata JSON berdampingan.

    Metadata dipisah dari array supaya bisa dibaca tanpa numpy (mis. untuk
    memeriksa `dim`/`mode` dari laptop yang tidak punya numpy), dan supaya
    kontrak `block_slices` tetap terbaca ketika file .npz besar.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    # `start` disimpan supaya batch bisa dipulihkan menjadi deret per klip.
    # Tanpa ini, satu-satunya cara memuat ulang adalah menumpuk X — dan
    # tumpukan itu menyambung ekor window ke kepala window berikutnya, bukan
    # deret waktu aslinya.
    _extra = {}
    if batch.start is not None:
        _extra["start"] = np.asarray(batch.start, dtype=np.int64)
    np.savez_compressed(
        path, X=batch.X, y=batch.y, length=batch.length,
        clip_id=np.asarray(batch.clip_id, dtype=object),
        # mode & dim disimpan DI DALAM npz juga, bukan hanya di JSON: konsumen
        # yang memuat .npz tanpa membaca sidecar tidak boleh menebak mode
        # (default "both" akan membuat matriks stick terbaca sebagai both).
        mode=np.asarray(batch.mode), dim=np.asarray(int(batch.dim)),
        **_extra,
    )
    meta_path = os.path.splitext(path)[0] + ".meta.json"
    payload = {
        "mode": batch.mode, "dim": int(batch.dim), "seq_len": int(batch.seq_len),
        "n": len(batch), "label_names": list(batch.label_names),
        "block_slices": {k: list(v) for k, v in batch.block_slices.items()},
        "columns": list(batch.columns),
        "clips": sorted({str(c) for c in batch.clip_id}),
    }
    if meta:
        payload.update(meta)
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    return path


def load_sequences(path: str) -> tuple[SequenceBatch, dict]:
    """Muat kembali batch + metadata."""
    meta_path = os.path.splitext(path)[0] + ".meta.json"
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    z = np.load(path, allow_pickle=True)
    # `dim`/`mode` diambil dari npz bila ada; JSON hanya dipakai sebagai
    # cadangan untuk file yang dibuat versi sebelumnya.
    mode = str(z["mode"]) if "mode" in z.files else meta["mode"]
    dim = int(z["dim"]) if "dim" in z.files else int(meta["dim"])
    if dim != int(z["X"].shape[2]):
        raise ValueError(
            f"metadata tidak konsisten: dim={dim} tapi X punya {z['X'].shape[2]} kolom"
        )
    batch = SequenceBatch(
        X=z["X"].astype(np.float32), y=z["y"].astype(np.int64),
        length=z["length"].astype(np.int32), clip_id=z["clip_id"],
        mode=mode, dim=dim, seq_len=int(meta["seq_len"]),
        block_slices={k: tuple(v) for k, v in meta.get("block_slices", {}).items()},
        columns=list(meta.get("columns", [])), label_names=list(meta.get("label_names", [])),
        start=(z["start"].astype(np.int64) if "start" in z.files else None),
    )
    return batch, meta


def rebuild_clip_samples(
    batch: SequenceBatch,
    label_name_of: dict[str, str] | None = None,
    fps: float = 30.0,
    subject_of: dict[str, str] | None = None,
) -> list[ClipSample]:
    """Pulihkan satu `ClipSample` siap-jendela per klip dari batch tersimpan.

    INI SATU-SATUNYA CARA YANG BENAR untuk memuat ulang .npz menjadi sampel.

    Kenapa: `X` adalah kumpulan window dengan `stride`, bukan deret waktu.
    Menumpuk `X` per klip lalu memotongnya ulang —— pola yang dipakai notebook
    06 sebelum fungsi ini ada —— menyambung 8 frame ekor window ke-k dengan 40
    frame kepala window ke-(k+1), sehingga potongan waktu MELOMPAT. Pada 12
    klip / 890 window terukur: 5231 window terbentuk (5.88x inflasi) dan
    86.5% di antaranya bukan potongan waktu yang sah — 13.4% train, 15.4% val,
    8.6% test yang benar. Model tetap melatih dan akurasi tetap tercetak,
    jadi kerusakan ini tidak terlihat dari angka.

    Rekonstruksi memakai `start[i]`: window pertama tiap klip memberi ekor
    deretnya, window berikutnya mengisi rentang `[start, start+length)`. Baris
    yang datang dari dua window berbeda harus identik; kalau tidak, batch itu
    memang tidak konsisten dan `ValueError` dilempar alih-alih menebak.

    `label_name_of` memetakan clip -> nama kelas. Bila tidak diberikan, nama
    diambil dari `label_names[y]` sehingga stratifikasi tetap aktif.
    """
    if batch.start is None:
        raise ValueError(
            "batch tidak punya `start` (file dibuat versi lama). Bangun ulang "
            "sequence dari fitur, atau simpan ulang dengan save_sequences() "
            "versi sekarang. Jangan menumpuk X: hasilnya 86.5% window palsu."
        )
    cid = np.array([str(c) for c in batch.clip_id])
    out: list[ClipSample] = []
    for clip in sorted(set(cid)):
        idxs = np.where(cid == clip)[0]
        idxs = idxs[np.argsort(batch.start[idxs], kind="stable")]
        lo = int(batch.start[idxs].min())
        hi = int((batch.start[idxs] + batch.length[idxs]).max())
        D = int(batch.dim)
        deret = np.full((hi - lo, D), np.nan, dtype=np.float32)
        for j in idxs:
            a = int(batch.start[j]) - lo
            m = int(batch.length[j])
            seg = batch.X[j, :m]
            lama = deret[a:a + m]
            baru = np.isnan(lama).all(axis=1)
            if not baru.all():
                # baris yang sudah terisi harus sama persis
                sama = np.isnan(lama[~baru]).all(axis=1) | np.all(
                    np.isclose(lama[~baru], seg[~baru], rtol=0, atol=1e-6), axis=1
                )
                if not sama.all():
                    raise ValueError(
                        f"klip {clip}: window bertumpang-tindih tidak konsisten "
                        f"pada {int((~sama).sum())} baris. Batch rusak."
                    )
            deret[a:a + m][baru] = seg[baru]
        if np.isnan(deret).any():
            raise ValueError(f"klip {clip}: {int(np.isnan(deret[:, 0]).sum())} baris "
                             f"tidak tertutup window mana pun; `start`/`length` tidak lengkap")
        yv = batch.y[idxs]
        lab = int(yv[0]) if (yv >= 0).all() else None
        if label_name_of is not None:
            nama = label_name_of.get(clip)
        elif lab is not None and lab < len(batch.label_names):
            nama = batch.label_names[lab]
        else:
            nama = None
        out.append(ClipSample(clip=clip, series=0, fps=float(fps), X=deret,
                              label=lab, label_name=nama,
                              # Subjek ikut dipulihkan supaya LOVO bisa
                              # dijalankan dari batch tersimpan, bukan hanya
                              # dari fitur asli. Tanpa ini jalur partisi
                              # tersimpan tidak punya lokasi sama sekali.
                              subject=(subject_of or {}).get(clip)))
    return out


# --------------------------------------------------------------------------- #
# util
# --------------------------------------------------------------------------- #

def assert_no_clip_leak(train: SequenceBatch, other: SequenceBatch, name: str = "val") -> None:
    """Pastikan tidak ada klip yang muncul di dua split.

    Dipanggil tepat sebelum training. Kebocoran di sini adalah kesalahan
    evaluasi yang paling sering terjadi dan paling sulit dilihat dari angka:
    loss validasi akan turun manis walaupun model tidak menggeneralisasi.
    """
    a = set(str(c) for c in train.clip_id)
    b = set(str(c) for c in other.clip_id)
    leak = a & b
    if leak:
        raise AssertionError(
            f"kebocoran klip train<->{name}: {sorted(leak)}. "
            f"Split harus dilakukan per klip, bukan per window."
        )


def class_balance(y: np.ndarray, label_names: Sequence[str] | None = None) -> dict:
    """Hitung jumlah sampel per kelas (termasuk -1 = tanpa label).

    Dikembalikan sebagai dict supaya notebook bisa langsung mencetaknya; untuk
    dataset 4 sampel ini akan menunjukkan langsung kenapa akurasi tidak berarti.
    """
    vals, counts = np.unique(y, return_counts=True)
    names = list(label_names or [])
    out = {}
    for v, c in zip(vals.tolist(), counts.tolist()):
        key = "unlabeled" if v < 0 else (names[v] if v < len(names) else str(v))
        out[key] = int(c)
    return out


# --------------------------------------------------------------------------- #
# LOOCV
# --------------------------------------------------------------------------- #

def loocv_folds(samples: Sequence[ClipSample], cfg: SequenceConfig) -> list[str]:
    """Daftar klip yang layak ditahan, satu per fold.

    Urutannya deterministik (diurutkan) supaya dua pemanggilan menghasilkan fold
    yang sama persis — tanpa itu, membandingkan dua konfigurasi model berarti
    membandingkan dua split berbeda, dan perbedaannya tidak bisa disimpulkan.

    Klip yang ditahan tidak difilter berdasarkan kelas. Dengan 2 kelas dan 6
    klip/kelas, setiap fold pasti masih punya kedua kelas di train; kalau suatu
    saat ada kelas dengan 1 klip saja, fold untuk klip itu akan kehilangan kelas
    tersebut di train dan itu WAJAR dilaporkan — bukan didiamkan.
    """
    return sorted({s.clip for s in samples})


def lovo_folds(samples: Sequence[ClipSample], cfg: SequenceConfig | None = None) -> list[str]:
    """Daftar SUBJEK (lokasi rekaman) yang layak ditahan, satu per fold.

    Ini pasangan `loocv_folds` untuk dataset yang berkelompok per lokasi. Pada
    28 klip / 7 lokasi / 4 kelas, satu kelas = satu lokasi, jadi LOOCV (tahan 1
    klip) masih meninggalkan 6 klip kelas yang sama dari lokasi lain di train
    dan angkanya mengukur hafalan ruangan. LOVO menahan seluruh lokasi.

    Beda satu-satunya dengan `loocv_folds`: kunci yang dikembalikan adalah
    `subject`, bukan `clip`. Klip tanpa subjek DILEWATI, bukan diberi subjek
    sintetis -- subjek karangan akan tampak seperti fold yang sah padahal satu
    klip saja tidak bisa menahan apa pun.
    """
    subj = sorted({str(s.subject) for s in samples if s.subject is not None})
    kurang = [s.clip for s in samples if s.subject is None]
    if kurang:
        raise ValueError(
            f"{len(kurang)} klip tidak punya `subject`: {sorted(kurang)[:8]}. "
            f"LOVO butuh subjek untuk SEMUA klip; sisanya akan hilang dari setiap "
            f"fold dan rata-ratanya tidak sah."
        )
    return subj


def loocv_report(folds: Sequence[dict], n_classes: int | None = None) -> dict:
    """Ringkas hasil LOOCV: rata-rata, sebaran, dan jumlah benar.

    Yang dilaporkan sengaja bukan hanya mean. Dengan 12 fold yang semuanya
    gagal, mean 0.5 bisa berasal dari 6 fold sempurna + 6 fold hancur, dan itu
    dua masalah yang berbeda. `min`, `max`, dan `n_fold_salah` membedakan
    keduanya.

    Fold yang dilewati (train hanya satu kelas) TIDAK dihitung sebagai fold
    gagal dan tidak masuk rata-rata — ia tidak punya acc_window. Jumlahnya
    dilaporkan terpisah di `n_fold_dilewati` supaya penyusutan sampel tidak
    tersembunyi.

    `n_classes` menentukan PELUANG TEBAK. Ini bukan hiasan: versi sebelumnya
    memakai 0.5 tetap, sehingga pada skema 4 kelas (peluang 0.250) akurasi
    0.30 dilaporkan sebagai "di bawah tebak acak" padahal itu 1.2x di atas
    peluang, dan akurasi 0.60 tampak "jauh di atas" padahal lift-nya hanya
    2.4x. Tanpa peluang yang benar, angka mentah tidak bisa dibaca. Kalau
    `n_classes` tidak diberikan, peluang dihitung dari label yang benar-benar
    muncul di fold (bukan ditebak 2).
    """
    dilewati = [f for f in folds if f.get("acc_window") is None]
    dipakai = [f for f in folds if f.get("acc_window") is not None]
    acc = [float(f["acc_window"]) for f in dipakai]
    if not acc:
        return {"n_fold": len(folds), "n_fold_dilewati": len(dilewati),
                "catatan": "tidak ada fold dengan acc_window"}

    # Peluang tebak: 1/k. Sumber k, berurutan: argumen, lalu jumlah kelas yang
    # benar-benar dinilai di fold (label unik dari y_true/asli), lalu 2 sebagai
    # cadangan supaya pemanggil lama tidak pecah.
    k = int(n_classes) if n_classes else 0
    if not k:
        nama = {f.get("asli") for f in dipakai if f.get("asli") is not None}
        k = len(nama) if len(nama) >= 2 else 2
    peluang = 1.0 / k

    arr = np.asarray(acc, dtype=float)
    return {
        "n_fold": len(folds),
        "n_fold_dipakai": len(dipakai),
        "n_fold_dilewati": len(dilewati),
        "n_kelas": k,
        "peluang_tebak": round(peluang, 4),
        "lift_vs_peluang": round(float(arr.mean()) / peluang, 3),
        "acc_mean": round(float(arr.mean()), 4),
        "acc_std": round(float(arr.std(ddof=0)), 4),
        "acc_min": round(float(arr.min()), 4),
        "acc_max": round(float(arr.max()), 4),
        "acc_median": round(float(np.median(arr)), 4),
        # Berapa fold yang benar-benar menebak kelas klip yang ditahan.
        # None (bukan False) kalau prediksi per klip tidak tersedia.
        "n_fold_benar": int(sum(1 for f in dipakai if f.get("benar") is True)),
        "n_fold_salah": int(sum(1 for f in dipakai if f.get("benar") is False)),
        "n_fold_tanpa_benar": int(sum(1 for f in dipakai if f.get("benar") is None)),
        # Nama klip, bukan cuma jumlahnya. `acc_min 0.07` memberi tahu ADA yang
        # hancur; daftar ini memberi tahu klip MANA yang hancur — satu-satunya
        # bentuk yang bisa ditindaklanjuti (klip itu rusak, labelnya salah,
        # atau gerakannya memang ambigu).
        "klip_salah": [f["held"] for f in dipakai if f.get("benar") is False],
        "klip_benar": [f["held"] for f in dipakai if f.get("benar") is True],
        # Berapa fold yang jatuh DI BAWAH peluang tebak. Dengan 4 kelas, model
        # yang menebak satu kelas favorit terus-menerus bisa mendapat 0.4 dan
        # itu masih di atas 0.25 — jadi ambang 0.5 yang lama menyembunyikan
        # model yang sama sekali tidak belajar.
        "di_bawah_tebak_acak": round(float(len(dipakai) * peluang), 2),
        "verdict": _loocv_verdict(len(dipakai), float(arr.mean()),
                                  float(arr.std(ddof=0)), peluang),
    }


def _loocv_verdict(n: int, mean: float, std: float, peluang: float = 0.5) -> str:
    """Verdict kualitatif; sengaja konservatif.

    Ambang dinyatakan sebagai LIPATAN terhadap peluang tebak, bukan angka mati.
    Ambang lama (0.90 / 0.75) di-hardcode untuk 2 kelas (peluang 0.5), sehingga
    pada 4 kelas (peluang 0.25) akurasi 0.75 — yang menurut
    docs/HASIL-DATASET02-4KELAS.md adalah hasil LOVO nyata dan 3x peluang —
    hanya diberi "INDIKATIF: ada sinyal". Lipatan membuat satu aturan berlaku
    untuk skema 2 maupun 4 kelas.

    Ambang: >= 1.8x peluang dan konsisten -> LAYAK; >= 1.5x -> INDIKATIF.
    Untuk 2 kelas keduanya berarti 0.90 dan 0.75, persis ambang lama.
    """
    if n < 5:
        return f"INDIKATIF SAJA: hanya {n} fold (efektif < 5)"
    layak = 1.8 * peluang
    sinyal = 1.5 * peluang
    if mean >= layak and std <= 0.10:
        return "LAYAK: konsisten tinggi"
    if mean >= layak:
        return f"TIDAK KONSISTEN: mean {mean:.2f} tetapi std {std:.2f} — ada fold hancur"
    if mean >= sinyal:
        return "INDIKATIF: ada sinyal, belum layak sertifikasi"
    return f"TIDAK BERMAKNA: mean {mean:.2f} dekat tebakan acak ({peluang:.3f})"
