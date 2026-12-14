# Alumada — Action Recognition & Penilaian Drill Tongkat

Pipeline machine learning + web untuk mengenali dan menilai gerakan Drill Tongkat
Polri dari video. Ditujukan sebagai dasar sistem penilaian gerakan untuk LSP.

## Isi repo

| folder | isi |
|---|---|
| `action-recognition/arn` | pipeline action recognition umum (PyAV I/O, window temporal, 6 backend) |
| `action-recognition/mpstick` | pipeline drill tongkat: pose, fitur, LSTM |
| `pose-core/posecore` | ekstraksi pose mandiri untuk server (tanpa torch) |
| `web/backend` | Go API + job manager + validasi invariant |
| `web/sidecar` | proses Python per job: pose → fitur → LSTM → segmen |
| `web/frontend` | React + Vite |
| `implementation/` | rencana kerja bertahap, validator rubrik, kontrak asesor |
| `docs/` | hasil pengukuran, audit rancangan, panduan Kaggle |

## Yang tidak di-commit

Video mentah (`annotasi/*/video/`, ~750 MB), arsip dataset, `.venv`,
`node_modules`, dan `action-recognition/repo/` (clone Visary-project, punya
git sendiri). Semua bisa direproduksi dari skrip di repo.

## Status terukur

Lihat `docs/RANGKUMAN-PROGRESS.md`, `docs/HASIL-MODEL-PER-GERAKAN.md`, dan
`implementation/README.md`. Angka kunci:

- Model 16 kelas gerakan, 368 gerakan / 68 berkas / 14 ruangan
- LOBO-14 `acc_clip_mean` **0.765** (std 0.155, peluang 0.062)
- Uji kebocoran latar **lulus** (0.070 vs 0.071)
- Penilaian teknik (`technical_quality`) **belum aktif** — rubrik masih draf

## Menjalankan

```bash
# backend
cd web/backend && GOFLAGS=-mod=mod go test ./...

# sidecar
cd web && ../.venv/bin/python sidecar/analyze.py --video <berkas> --segmentation manual --batas <csv>

# validator rubrik
cd implementation && python 00-tools/validate_rubric.py
```
