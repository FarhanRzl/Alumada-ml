# Panduan Kaggle — Stage 8 & 9 dari input sampai output

Urutan lengkap: apa yang masuk, apa yang dijalankan, apa yang keluar, dan
gerbang berhenti di tiap langkah. Semua path ditulis apa adanya.

================================================================================
BAGIAN 0 — RINGKASAN ALIRAN
================================================================================

  INPUT                        LANGKAH                    OUTPUT
  ---------------------------------------------------------------------------
  stage8_kit (ZIP)        ->   notebook 08 sel 1      ->   sys.path + torch info
  12 x series_XX.mp4      ->   notebook 08 sel 2      ->   12 x pose_series_XX.csv
  12 x pose_series_XX.csv ->   notebook 08 sel 3      ->   temporal/ pixel/ flags/
                            ->   notebook 08 sel 4 (8A) ->   validasi/
                            ->   notebook 08 sel 5      ->   montase/*.png
  clips_manifest.csv      ->   notebook 08 sel 6      ->   labels{} + subjects{}
                            ->   notebook 08 sel 7 (8B) ->   features/
                            ->   notebook 08 sel 8 (8C/8D)->  lstm/
                            ->   notebook 08 sel 10     ->   stage8_hasil.zip
  rubrik terisi (asesor)  ->   stage9_*.py            ->   human_validation.json

================================================================================
BAGIAN 1 — INPUT YANG HARUS DISIAPKAN (3 dataset Kaggle)
================================================================================

1A. Dataset `stage8-kit`
    Sumber: /home/farharzl/Alumada/Machine Learning Project/dist/stage8_kit.zip
    Isi setelah diekstrak: folder `stage8_kit/`
    Cara: kaggle.com -> Datasets -> New Dataset -> unggah ZIP (jangan diekstrak
    di lokal) -> setelah dibuat, buka tab Files -> ekstrak di sisi Kaggle
    Hasil yang dicari notebook: /kaggle/input/*/stage8_kit

1B. Dataset klip video (12 buah)
    Sumber: notebook 01b (`01b_batch_videos.ipynb`) — output-nya `/kaggle/working/output_batch`
    Struktur yang wajib ada:
        output_batch/clips/series_01.mp4 ... series_12.mp4
        output_batch/metadata/clips_manifest.csv
    Cara: jalankan 01b di sesi Kaggle, lalu "Save Version" -> output tersimpan
    sebagai dataset, ATAU unduh dan unggah manual.
    Kalau belum ada 12 klip: notebook 08 BERHENTI di sel 2 dengan pesan jelas.

1C. (Opsional) Dataset `pose-csv-lokal`
    Sumber: folder `pose_csv_lokal/` di dalam kit (4 CSV hasil ekstraksi LOKAL)
    Kegunaan: cek determinisme lintas mesin di sel 10. Tanpa ini, sel 10
    hanya mencetak "dilewati".

1D. (Hanya untuk Stage 9) Rubrik terisi asesor
    Sumber: docs/RUBRIK-TEMPLATE-12KLIP.csv (ada di dalam kit)
    Kolom: clip, label_asesor, skor_asesor, catatan
    WAJIB diisi MANUSIA. label_asesor = penangkis/pemukul;
    skor_asesor = 1..5 (5 = sesuai kriteria penuh).

================================================================================
BAGIAN 1B — KALAU VIDEO BARU SUDAH TERPOTONG PER SERI
================================================================================

Video yang datang sudah terpotong TETAP harus lewat 01b. Alasan dan caranya:

KENAPA TIDAK BOLEH LANGSUNG KE EKSTRAKSI POSE
1. 01b-lah yang menormalkan fps ke 30 (TARGET_FPS). Rekaman ponsel bisa
   59,08 fps (contoh: drill_03). Tanpa normalisasi, seq_len=48 berarti durasi
   detik yang berbeda dan kecepatan sendi terbaca ~0,51x dari sebenarnya.
2. 01b memotong lewat ffmpeg, dan ffmpeg MENERAPKAN display-matrix rotasi
   secara otomatis. PyAV (yang dipakai posecore) MENGABAIKANNYA. Video ponsel
   yang membawa rotation=-90 akan menghasilkan koordinat landmark TERTRANSPOS
   bila diekstraksi langsung — dan pose tetap terdeteksi, jadi tidak ada error.
   Bukti: korelasi x_mentah ~ y_potong = +0,918; jarak landmark 0,2202.
   Lihat docs/CATATAN-ORIENTASI-VIDEO.md.
3. Nomor seri global (series_01..NN) hanya dibuat oleh 01b. Menamai berkas
   sendiri menyebabkan tabrakan nama.

CARA MENDAFTARKAN POTONGAN DI 01b
Tambahkan tiap berkas sebagai satu entri VIDEOS. Gerbang expect_seconds WAJIB
diisi supaya berkas tertukar terdeteksi, bukan diproses diam-diam:

    {
        "name": "sesi_baru_01",
        "path": "/kaggle/input/<nama-dataset>/WhatsApp Video ....mp4",
        "path_glob": "/kaggle/input/**/WhatsApp Video ....mp4",
        "expect_seconds": 44.03,          # WAJIB: dari ffprobe berkas itu
        "segments": [
            {"start": 0.0, "end": 44.03, "label": "penangkis"},
        ],
    },

- satu berkas = satu entri = satu segmen (mulai 0 sampai durasi penuh)
- label ditulis MANUSIA; label di luar CLASSES ditolak keras
- urutan entri = urutan nomor seri global
- AUTO_DISCOVER=True menambahkan video yang belum terdaftar dengan
  segments=[] (tidak ikut dipotong sampai diisi) — berguna sebagai pemanggil,
  tetapi labelnya tetap harus Anda isi

SEBELUM MENDAFTARKAN: JALANKAN PREFLIGHT ORIENTASI
    python stage8_kit/scripts/stage8_guard_orientation.py \
        --dir /kaggle/input/<dataset-video-baru> --json orientasi.json

Baca kolom rot_display. Nilai != 0 berarti berkas membawa display-matrix:
aman SETELAH lewat 01b, BERBAHAYA kalau diekstraksi langsung.

JEBAKAN: folder clips harus bersih sebelum potong ulang
01b tidak menghapus clips/ lama (os.makedirs exist_ok=True). Klip lama akan
tertinggal dan ikut terdeteksi. Sebelum menjalankan sel potong pada run ulang:
    import shutil, os
    shutil.rmtree(os.path.join(OUTPUT_DIR, "clips"), ignore_errors=True)

Setelah potong: periksa hasil preflight di notebook 08 sel 2.
Kalau ada display-matrix tersisa di klip, notebook BERHENTI.

YANG IKUT BERUBAH SETELAH VIDEO BARU
- jumlah klip: assert len(clips) == 12 di sel 2 harus disesuaikan
- n_fold_layak bertambah; verdict LOOCV butuh >=5 klip/kelas agar LAYAK
- labels{} dan subjects{} di sel 6 dibaca dari manifest baru
- FROZEN_CONFIG.json TIDAK berubah (hash 2da6d04e... harus sama)

================================================================================
BAGIAN 2 — SESI 1: NOTEBOOK 08 (8A + 8B + 8C + 8D)
================================================================================

Cara membuat sesi:
  Kaggle -> New Notebook -> Add Input: `stage8-kit` + dataset klip (+ pose-csv-lokal)
  Settings: Internet ON (untuk pip mediapipe/av)
  Accelerator: GPU T4 x2 lebih cepat; CPU juga jalan (~40 menit untuk ekstraksi)
  Salin-tempel isi `08_validate_and_lstm.ipynb` ke 11 sel notebook, sebagai alternatif
  pasang kit sebagai notebook via "New Notebook from Dataset"

--------------------------------------------------------------------------------
SEL 1 — SETUP
--------------------------------------------------------------------------------
Butuh : stage8_kit, pip install mediapipe + av
Kerja : cari KIT, tambahkan pose-core/ dan action-recognition/ ke sys.path,
        muat stage7/FROZEN_CONFIG.json
Keluar: cetakan "kit:", versi torch + status cuda, dan config_sha256

GERBANG: config_sha256 harus 2da6d04e407037adc03e7625d4fdaedbbd483e88f5aab73d9a190a62e7660c0b
         Kalau berbeda -> konfigurasi beku tersentuh, JANGAN lanjut.

--------------------------------------------------------------------------------
SEL 2 — EKSTRAKSI 12 KLIP  (ini yang paling lama)
--------------------------------------------------------------------------------
Butuh : 12 x series_XX.mp4
Kerja : cari CLIP_DIR (/kaggle/input/*/output_batch/clips atau /kaggle/input/*/clips),
        bangun PoseConfig dari konfigurasi BEKU
        (model_variant=full, running_mode=VIDEO, max_side=720, stride=1,
         max_frames=None, camera=static, roi_enabled=False),
        ekstrak setiap klip durasi penuh
Keluar: /kaggle/working/stage8/pose_series_01..12.csv
        /kaggle/working/stage8/extract_manifest.json

GERBANG: assert len(clips) == 12. Notebook BERHENTI kalau bukan 12.
         Kalau CSV sudah ada dari run sebelumnya, klip itu DILEWATI
         (jadi menjalankan ulang tidak menghabiskan waktu).
         Waktu: ~30 fps CPU -> 12 klip (~10.700 frame) ~6 menit GPU / ~40 menit CPU

--------------------------------------------------------------------------------
SEL 3 — RANTAI STAGE 3 + VALIDASI PIKSEl + STAGE 5
--------------------------------------------------------------------------------
Butuh : 12 x pose_series_XX.csv + video klip (untuk validasi piksel)
Kerja : tiga skrip dijalankan berurutan lewat helper run() (berhenti kalau exit != 0)
        1. stage3_temporal.py    -> metrik temporal, kandidat spike
        2. stage3_validate_frames.py -> uji kandidat terhadap PIKsel video asli
        3. stage5_quality_flags.py   -> flag per frame x landmark
Keluar: stage8/temporal/{temporal_metrics,spike_analysis,candidate_pixel_validation}.csv
        stage8/pixel/ (hasil validasi piksel)
        stage8/flags/quality_flags.csv  <-- INI yang dipakai sel berikutnya
        stage8/flags/{quality_summary.csv, quality_report.json}

Catatan: koordinat TIDAK diubah di tahap mana pun. Flag = metadata.

--------------------------------------------------------------------------------
SEL 4 — 8A: VALIDASI 12 KLIP + AUDIT FLAG + AUDIT DATASET
--------------------------------------------------------------------------------
Butuh : 12 x pose CSV, quality_flags.csv, clips_manifest.csv
Kerja : stage8_validate_12clips.py menjalankan tiga pemeriksaan
        a. konsistensi per klip (pose_rate, visibility 6 sendi, koordinat luar batas,
           flag per klip dan per 10 segmen waktu)
        b. audit flag  -> klip cocok? frame flag ada di pose? label vs boolean?
        c. audit dataset -> label, distribusi kelas, LOOCV per klip, LOVO per subjek,
           jumlah sekuens per klip & per kelas
Keluar: stage8/validasi/consistency_per_clip.csv
        stage8/validasi/consistency_per_segment.csv
        stage8/validasi/visibility_per_landmark.csv
        stage8/validasi/flag_audit.json
        stage8/validasi/dataset_audit.json

GERBANG: flag_audit.json -> semua uji harus PASS.
         FAIL = flag menyentuh koordinat -> BERHENTI, jangan lanjut ke training.
         Lihat juga dataset_audit.json -> n_fold_layak harus 12.

--------------------------------------------------------------------------------
SEL 5 — VALIDASI ANATOMIS MANUAL (montase)
--------------------------------------------------------------------------------
Butuh : quality_flags.csv + video klip
Kerja : stage6_manual_montage.py membuat montase frame ter-flag vs kontrol,
        prioritas kasus campuran s03 left_elbow
Keluar: stage8/montase/*.png

PENTING: status tetap "BELUM DIVALIDASI". Anda harus membuka PNG-nya dan
         memeriksa sendiri. Verdict anatomis tidak datang dari skrip.

--------------------------------------------------------------------------------
SEL 6 — LABEL & SUBJEK
--------------------------------------------------------------------------------
Butuh : clips_manifest.csv
Kerja : baca kolom clip/label/video -> labels{} dan subjects{}
Keluar: cetakan labels dan subjects (dipakai sel 8)

Fallback: kalau manifest tidak ada, hanya 4 klip lokal yang berlabel dan
          notebook mencetak PERINGATAN. 8C akan memakai 4 klip itu saja.

--------------------------------------------------------------------------------
SEL 7 — 8B: BEDAH FITUR RAW vs FLAG_MASK
--------------------------------------------------------------------------------
Butuh : 12 x pose CSV + quality_flags.csv
Kerja : stage8b_feature_diff.py mengukur empat komponen TERPISAH
        1. body_xy       -> harus TETAP (0 sel berubah)
        2. body_vis      -> harus berubah tepat 1:1 dengan sel ter-flag
        3. body_angles   -> sel yang kehilangan informasi karena masking
        4. angle_available -> kanal yang BELUM ADA di mpstick
Keluar: stage8/features/feature_diff_summary.csv
        stage8/features/feature_diff_per_landmark.csv
        stage8/features/angle_availability.csv
        stage8/features/feature_diff.json

GERBANG: total_xy_sel_berubah harus 0. Notebook BERHENTI (RuntimeError) kalau > 0
         karena itu berarti normalisasi ikut bergeser oleh masking.

--------------------------------------------------------------------------------
SEL 8 — 8C + 8D: LSTM ANTI-KEBOCORAN + GENERALISASI
--------------------------------------------------------------------------------
Butuh : 12 x pose CSV, quality_flags.csv, labels{}, subjects{}
Kerja : stage8c_lstm_full.py
        8C: RAW vs FLAG_MASK x LOOCV per klip (12 fold) + LOVO per subjek
            anti-kebocoran 3 lapis; AssertionError kalau klip bocor
        8D: generalisasi dua tingkat -> acc_window (per cuplikan),
            acc_clip (per video, mendekati pemakaian), LOVO acc_clip
Keluar: stage8/lstm/lstm_full_results.json
        stage8/lstm/leakage_report.json
        stage8/lstm/perbandingan.csv

GERBANG: kebocoran FAIL harus 0. Notebook BERHENTI kalau ada.
         Verdict dengan 12 fold: LAYAK kalau mean>=0.90 dan std<=0.10.
         Baca verdict, JANGAN baca angka mentah.

Waktu: 12 fold x 2 varian x 2 skenario (LOOCV+LOVO) x 60 epoch
       ~20-40 menit di T4; CPU bisa berjam-jam.

--------------------------------------------------------------------------------
SEL 9 — BACA VERDICT (markdown, tidak dijalankan)
--------------------------------------------------------------------------------
Petunjuk membaca: tiga sumber kebenaran (validasi/, flag_audit.json,
lstm_full_results.json) dan daftar hal yang TIDAK boleh diklaim.

--------------------------------------------------------------------------------
SEL 10 — 8D LANJUTAN: PAKET HASIL + DETERMINISME LINTAS MESIN
--------------------------------------------------------------------------------
Butuh : seluruh folder stage8/ + (opsional) pose_csv_lokal/
Kerja : zip seluruh stage8/ ; bandingkan 4 klip lokal vs hasil Kaggle
Keluar: /kaggle/working/stage8_hasil.zip
        cetakan "selisih maks lokal-vs-Kaggle (4 klip): X px"

Bacaan: X < 0.01 px -> determinisme lintas mesin OK.
        X > 0.01 px -> versi mediapipe berbeda, bukan bug pipeline.
        Selisih 0.000 px adalah yang kita dapat di mesin lokal (baseline Stage 7).

--------------------------------------------------------------------------------
UNDUH
--------------------------------------------------------------------------------
Panel Output Kaggle -> unduh `stage8_hasil.zip` -> simpan sebagai dataset
untuk sesi berikutnya, dan ekstrak montase untuk pemeriksaan mata.

================================================================================
BAGIAN 3 — SESI 2: STAGE 9 (VALIDASI MODEL VS ASESOR)
================================================================================

Prasyarat MUTLAK: rubrik sudah diisi manusia. Tanpa itu Stage 9 tidak bisa
dijalankan, dan itu memang disengaja.

Langkah:
1. Unduh docs/RUBRIK-TEMPLATE-12KLIP.csv dari kit
2. Asesor membuka tiap klip di stage8_hasil.zip -> isi:
     label_asesor  : penangkis atau pemukul
     skor_asesor   : 1..5
     catatan       : bebas
   Baris dengan label/skor di luar ketentuan akan DIBUANG dan dihitung
   berapa yang dibuang (bukan diam-diam dipakai).
3. Unggah sebagai dataset `rubrik-asesor`
4. Notebook baru, Add Input: stage8_hasil + stage8-kit + rubrik-asesor
5. Jalankan:

   !python /kaggle/input/*/stage8_kit/scripts/stage9_human_validation.py \
       --csvs /kaggle/input/*/stage8/pose_series_*.csv \
       --labels '{"series_01":"penangkis","series_02":"pemukul",...}' \
       --rubrik /kaggle/input/rubrik-asesor/RUBRIK-TERISI.csv \
       --out /kaggle/working/stage9

Keluaran: stage9/human_validation.json
          stage9/human_validation.csv

Isi laporan: tiga uji
  1. uji_sepakat_label   -> acc per KLIP (bukan per window)
  2. uji_kohren_skor     -> Spearman confidence model vs skor asesor
  3. uji_distribusi      -> kalau satu kelas untuk semua klip = WASPADA bias kelas
  verdict: BELUM DAPAT DINILAI (<5 klip) / SEJALAN / PERLU TINJAUAN

PENTING: prediksi memakai LOOCV -> setiap klip dinilai model yang tidak pernah
melihatnya. Prediksi in-sample DILARANG karena hanya mengukur hafalan.

================================================================================
BAGIAN 4 — TABEL GERBANG BERHENTI
================================================================================

  Langkah                  Uji                          Kalau gagal
  ---------------------------------------------------------------------------
  sel 1   config_sha256 == 2da6d04e...                 konfig tersentuh -> stop
  sel 2   len(clips) == 12                             klip kurang -> stop
  sel 3   exit code tiap skrip = 0                     run() melempar -> stop
  sel 4   flag_audit semua PASS                         flag sentuh koordinat -> stop
  sel 4   n_fold_layak == 12                            label hilang -> periksa
  sel 7   total_xy_sel_berubah == 0                     normalisasi geser -> stop
  sel 8   kebocoran FAIL == 0                           split bocor -> stop
  sel 10  selisih lokal-vs-Kaggle < 0.01 px             versi library beda -> periksa
  Stage 9 rubrik terisi asesor                          tidak ada rubrik -> tidak jalan

================================================================================
BAGIAN 5 — YANG TIDAK BOLEH DIKLAIM WALAU SEMUA GERBANG PASS
================================================================================

- "akurasi naik karena quality flag" — 8C mengukur PERBEDAAN; selisih kecil
  di dalam simpangan bukan bukti
- "generalisasi terbukti" dari LOVO bila subjek <= 2
- "validasi anatomis selesai" — montase menunggu mata manusia
- "model menilai gerakan" — Stage 9 menguji kecocokan label & skor terhadap
  rubrik asesor; ia bukan rubrik penjurian resmi
- vis_rendah sebagai bukti independen: ia tautologis (ambang 0.5 dipakai di
  kedua sisi). Kontribusi non-sirkular hanya flag anomali.
