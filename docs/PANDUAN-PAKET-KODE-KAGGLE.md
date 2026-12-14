# Paket Kode untuk Kaggle — Tanpa git clone

Repo GitHub `FarhanRzl/Visary-project` **belum di-push**. Notebook 02–06 dulu
mencoba `git clone` ketika paket `mpstick` tidak ditemukan, dengan `check=True`,
sehingga notebook mati dengan:

```
CalledProcessError: Command '['git', 'clone', ...]' returned non-zero exit status 128
```

Jalur git sudah **dihapus dari semua notebook**. Paket sekarang dicari di
`/kaggle/input` saja.

## Yang harus dilakukan sekali

```bash
cd "/home/farharzl/Alumada/Machine Learning Project"
.venv/bin/python action-recognition/kaggle/siapkan_paket_kode.py
```

Menghasilkan `dist/mpstick-src/` berisi:

```
mpstick-src/
    mpstick/        9 berkas .py
    arn/           12 berkas .py
    pyproject.toml
    VERSI.txt       sidik isi + versi, untuk memastikan dataset yang
                    ter-attach adalah versi yang benar
```

Lalu zip dan unggah:

```bash
cd dist && zip -r mpstick-src.zip mpstick-src/
```

`~/Downloads/mpstick-src.zip` (113 KB, 23 entri) sudah dibuat.

1. kaggle.com/datasets -> New Dataset -> unggah `mpstick-src.zip`
   (Private boleh; Anda tetap bisa Add Input ke notebook sendiri)
2. Tiap notebook: panel kanan -> **Add Input** -> pilih dataset itu
3. Dataset KLIP VIDEO harus ter-attach **bersamaan** — keduanya dibutuhkan

## Yang diverifikasi

Sel setup dijalankan sungguhan di `/kaggle/input` nyata (dibuat lalu dihapus):

| skenario | hasil |
|---|---|
| `/kaggle/input/mpstick-src/` | OK, `asal=path kandidat`, mpstick 0.2.0 + arn 0.1.0 |
| `/kaggle/input/datasets/<user>/<slug>/` + dataset klip | OK, `asal=disapu dari ...` |
| hanya dataset klip, tanpa paket | **SystemExit** dengan instruksi; `CalledProcessError` tidak muncul |

Skiap paket juga diuji impornya (`import mpstick, arn`) sebelum dinyatakan siap.

`verify_notebooks.py`: **165 pemeriksaan LULUS**.
`subprocess.run(["git"...])` di notebook: **nol**.

## Kalau paket berubah

`siapkan_paket_kode.py` menulis `VERSI.txt` berisi sidik SHA-256 isi paket.
Notebook mencetak isi berkas itu saat setup. Kalau sidik di Kaggle berbeda dari
yang tercetak di laptop, berarti dataset yang ter-attach masih versi lama —
**unggah ulang**, jangan latih model di atas kode yang berbeda dari yang diuji.

## Catatan struktur Kaggle

`/kaggle/input` tidak selalu datar. Struktur nyata bisa berbentuk:

```
/kaggle/input/datasets/<user>/<slug>/<isi dataset>
```

itu menambah 3 level sebelum isi dataset mulai. Penelusuran pakai batas
kedalaman 8, dan mengembalikan path seperti apa adanya (tidak di-translate)
supaya `len(top)` saat menghitung kedalaman tidak salah.

Folder yang dilewati saat menelusuri: `__pycache__`, `.git`, `node_modules`.

## Notebook yang disentuh

| notebook | perubahan |
|---|---|
| 02, 03, 04, 05, 05b, 06 | sel 2 diganti "SETUP PAKET" — cari `mpstick`/`arn` di `/kaggle/input`, tanpa git |
| preprocess_series | sel 4: `REPO_URL`/`REPO_SUBDIR` dihapus; sel 6: jalur git dicabut |
| 01b, 01c | tidak pernah punya git — bersih sejak awal |
| 08_validate_and_lstm | memakai dataset lain (`stage8_kit`), tidak pernah punya git |

Sel setup di 02–06 **identik byte-per-byte** (sha256 `88fb7a1ca2e6`).
Backup sebelum perubahan: `*.ipynb.gitdrop-20261127-*.bak`.

## 08 tetap berbeda

`08_validate_and_lstm.ipynb` mencari `stage8_kit`, **bukan** `mpstick-src`.
Kalau nanti menjalankannya, dataset itu harus di-attach terpisah.
