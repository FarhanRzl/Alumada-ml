# pose-core — ekstraksi pose saja

Paket terpisah untuk **deteksi pose**. Tidak ada klasifikasi, tidak ada fitur,
tidak ada model, tidak ada objek yang dipegang. Tujuannya satu: video masuk,
CSV landmark keluar.

Kode bertongkat tetap di `action-recognition/mpstick/`. Kedua folder tidak
saling mengimpor.

## Isi

```
pose-core/
  pyproject.toml          name = "posecore"
  ekstrak_pose.py         CLI mandiri
  posecore/
    schema.py             kontrak kolom CSV + 33 landmark + 13 titik tubuh
    pose.py               ekstraksi MediaPipe (PoseLandmarker tasks API)
    _video/io.py          probe() + iter_frames() (vendored, tak diubah)
    cli.py                entry point `posecore-ekstrak`
  tests/
    test_kemandirian.py   tanpa impor ke paket lama, tanpa torch
    test_identik.py       angka identik dengan mpstick pada video yang sama
```

## Pakai

```bash
cd pose-core
python ekstrak_pose.py ../annotasi/dataset01/clips/series_01.mp4 \
    --keluar out --nama series_01 --series 1 --max-frames 60
```

Atau sebagai paket:

```python
from posecore import POSE_CSV_COLUMNS
from posecore.pose import PoseConfig, extract_clip_pose, write_pose_csv

rows, hasil = extract_clip_pose("klip.mp4", PoseConfig(), clip_name="klip", series=1)
write_pose_csv(rows, "out/pose_all.csv")
print(hasil.pose_rate)
```

## Bukti pemisahan tidak merusak apa pun

```
tests/test_kemandirian.py   LULUS   impor bocor: TIDAK ADA | torch: False
tests/test_identik.py       IDENTIK 30 baris x 49 kolom, selisih maks 0.000000 px
```

`test_identik.py` menjalankan `posecore` dan `mpstick` di dua subproses terpisah
pada video yang sama, lalu membandingkan setiap sel numerik. Bukan toleransi
bebas — selisih > 0.5 px dihitung beda.

## Kontrak yang tidak boleh berubah

- `POSE_CSV_COLUMNS` = 49 kolom. Mengubah nama kolom memutus CSV yang sudah ada.
- `BODY_POINTS` = 13 titik. Menambah titik berarti menjalankan ulang ekstraksi,
  bukan sekadar menambah nama di tuple.
- Koordinat disimpan dalam **piksel** frame asli, bukan ternormalisasi.
- Nama env model: `POSECORE_POSE_MODEL`. Nama env warisan `MPSTICK_POSE_MODEL`
  masih dibaca supaya image yang sudah dikonfigurasi tidak pecah.

## Dependensi

`numpy`, `pandas`, `av`, `mediapipe`. Tidak ada `torch`, tidak ada `scikit-learn`.

## Catatan untuk server web

`_download_pose_model()` mengunduh `pose_landmarker_full.task` saat pertama
dipakai. Di server, **vendor file itu ke dalam image** dan setel
`POSECORE_POSE_MODEL=/opt/models/pose_landmarker_full.task`. Jangan biarkan
request pertama yang membayar unduhannya.
