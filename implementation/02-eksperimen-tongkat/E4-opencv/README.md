# E4 — baseline OpenCV klasik

Tujuan: mengukur seberapa jauh metode non-deep-learning bisa mengukur tongkat
sebelum anotasi keypoint dibayar. Lihat `../RENCANA.md` §"E4".

## Bahan yang sudah ada di repo

| berkas | isi |
|---|---|
| `annotasi/stick_hough.py` | deteksi garis Hough — titik mula |
| `annotasi/stick_dark.py` | ambang kegelapan; tongkat biasanya gelap terhadap latar |
| `scripts/latar_cluster.py` | pemisahan latar, bisa dipakai sebagai pra-proses |

Ketiganya ditulis untuk 4 klip lokal dan **belum** diukur pada 40 klip. Jangan
menganggapnya baseline yang tervalidasi.

## Yang harus dihasilkan sebelum E3 diputuskan

```
hasil/E4_<kondisi>.json    recall_ada_tongkat, precision, orientation_MAE_deg,
                           length_error_rel, fraksi_frame_hilang
hasil/E4_per_frame.csv     clip, frame, sudut, panjang, confidence, terdeteksi
```

`orientation_MAE_deg` butuh anotasi sudut pada subset kecil (>= 5 klip, sebaran
frame). Tanpa itu, E4 bisa mengukur recall tapi tidak bisa memutuskan apakah E3
perlu. **Anotasi 5 klip untuk E4 jauh lebih murah daripada anotasi 40 klip untuk
E3** — itulah alasan urutannya begitu.

## Enam kondisi wajib

Lihat `../RENCANA.md` tabel kondisi. Ringkas: kontras cukup, oklusi tangan,
motion blur, dekat batas frame, dua orang/tongkat, latar bertekstur.

## Jangan ulangi kesalahan yang sudah terukur

Lucas-Kanade **gagal pada gerak besar**: pada lompatan 41.7 px, LK melaporkan
15.8 px (saturasi). Kalau tracking E4 memakai optical flow, uji dulu pada
lompatan > 30 px/frame. Lihat `docs/HASIL-STAGE3-TEMPORAL.md`.

Template matching global juga gagal: terkonfundasi tekstur, dan pola berulang
tongkat ditandai di tempat salah. Jangan dipakai sebagai pembanding utama.
