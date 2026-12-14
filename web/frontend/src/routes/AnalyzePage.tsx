import { useCallback, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "../api/client";
import type { JobResult } from "../api/client";
import { Uploader } from "../components/Uploader";
import { VideoPlayer } from "../components/VideoPlayer";
import { TimelineCtl, ResultPanel } from "../components/ResultPanel";
import { ModelStamp } from "../components/ModelStamp";
import { MovementTimeline } from "../components/MovementTimeline";
import { MovementPanel } from "../components/MovementPanel";

/**
 * Halaman analisis: upload → proses → hasil + timeline.
 *
 * Bentuk layar mengikuti permukaan "Operate/Monitor", bukan landing page:
 * video dan timeline menempati kolom lebar, panel hasil di sebelahnya, tidak
 * ada hero dan tidak ada grid kartu.
 */
export function AnalyzePage() {
  const [result, setResult] = useState<JobResult | null>(null);
  const [videoURL, setVideoURL] = useState<string | null>(null);
  const [current, setCurrent] = useState(0);
  const [progress, setProgress] = useState<number | null>(null);
  const [mode, setMode] = useState("body");
  const [declared, setDeclared] = useState<string | null>(null);
  const seekRef = useRef<((t: number) => void) | null>(null);
  const objectURL = useRef<string | null>(null);

  const job = useMutation({
    mutationFn: (file: File) => {
      setProgress(0);
      // declared tidak mungkin null di sini: Uploader mematikan tombolnya
      // selama belum dipilih. Non-null assertion disengaja, bukan asumsi --
      // kalau jalur lain memanggil ini tanpa deklarasi, backend tetap menolak
      // dengan 400, jadi tidak ada permit yang diam-diam lolos.
      return api.createJob(file, mode, declared!, setProgress);
    },
    onSuccess: (res) => {
      setResult(res);
      setProgress(null);
    },
    onError: () => setProgress(null),
  });

  const handleFile = useCallback(
    (file: File) => {
      if (objectURL.current) URL.revokeObjectURL(objectURL.current);
      const url = URL.createObjectURL(file);
      objectURL.current = url;
      setVideoURL(url);
      setResult(null);
      setCurrent(0);
      job.mutate(file);
    },
    [job],
  );

  const seek = useCallback((t: number) => {
    seekRef.current?.(t);
    setCurrent(t);
  }, []);

  const onSeekReady = useCallback((fn: (t: number) => void) => {
    seekRef.current = fn;
  }, []);

  return (
    <div className="page">
      <div className="cols">
        <div className="stack">
          <div className="panel">
            <div className="panel-head">
              <h1>Analisis gerakan</h1>
              <div className="spacer" />
              <label className="row small muted" style={{ gap: 6 }}>
                fitur
                <select
                  value={mode}
                  onChange={(e) => setMode(e.target.value)}
                  disabled={job.isPending}
                  style={{
                    background: "var(--surface-3)",
                    color: "var(--ink)",
                    border: "1px solid var(--border-strong)",
                    borderRadius: 6,
                    padding: "4px 6px",
                    fontSize: 12,
                  }}
                >
                  <option value="body">body</option>
                  <option value="stick">stick</option>
                  <option value="both">both</option>
                </select>
              </label>
            </div>

            {!videoURL && (
              <div className="panel-body">
                <Uploader
                  onFile={handleFile}
                  onSample={() => {
                    window.location.href = "#/gallery";
                  }}
                  disabled={job.isPending}
                  declared={declared}
                  onDeclared={setDeclared}
                />
              </div>
            )}

            {videoURL && (
              <>
                <div className="player-wrap-outer">
                  <VideoPlayer
                    src={videoURL}
                    current={current}
                    onTime={setCurrent}
                    onSeekReady={onSeekReady}
                  />
                </div>
                <TimelineCtl
                  result={result}
                  current={current}
                  duration={result?.duration ?? 0}
                  onSeek={seek}
                />
                {result?.segmentation && (
                  <MovementTimeline
                    segmentation={result.segmentation}
                    current={current}
                    duration={result.duration}
                    onSeek={seek}
                  />
                )}
              </>
            )}

            {progress != null && (
              <div className="panel-body" style={{ paddingTop: 0 }}>
                <div className="progress">
                  <i style={{ width: `${progress}%` }} />
                </div>
                <p className="small dim" style={{ margin: "6px 0 0" }}>
                  mengunggah {progress}%…
                </p>
              </div>
            )}

            {job.isPending && progress === 100 && (
              <div className="panel-body" style={{ paddingTop: 0 }}>
                <p className="small dim" style={{ margin: 0 }}>
                  berkas diterima, menjalankan pipeline…
                </p>
              </div>
            )}

            {job.error && (
              <div className="err">
                <strong style={{ fontWeight: 600 }}>Gagal: </strong>
                {(job.error as Error).message}
              </div>
            )}

            {job.isSuccess && (
              <div className="panel-body" style={{ borderTop: "1px solid var(--border)" }}>
                <Uploader
                  onFile={handleFile}
                  onSample={() => {
                    window.location.href = "#/gallery";
                  }}
                  disabled={job.isPending}
                  declared={declared}
                  onDeclared={setDeclared}
                />
              </div>
            )}
          </div>

          {!result && !job.isPending && (
            <div className="panel">
              <div className="panel-body">
                <p className="small muted" style={{ margin: 0 }}>
                  Halaman ini menyajikan keluaran dua tahap: <b>apa</b> yang
                  ditebak (label dominan + keyakinan) dan <b>kapan</b> tebakan
                  itu berlaku (segmen). Kolom kanan memperlihatkan probabilitas
                  pada segmen aktif — geser waktu di video atau klik segmen.
                </p>
              </div>
            </div>
          )}
        </div>

        <div className="stack">
          {result ? (
            <>
              <ResultPanel result={result} current={current} onSeek={seek} />
              {result.segmentation && (
                <MovementPanel
                  segmentation={result.segmentation}
                  current={current}
                  onSeek={seek}
                />
              )}
            </>
          ) : (
            <div className="panel">
              <div className="panel-head">
                <h2>Hasil</h2>
              </div>
              <div className="empty">
                Belum ada hasil.
                <br />
                Unggah video atau buka galeri klip contoh.
              </div>
            </div>
          )}
          <div className="panel">
            <div className="panel-body small muted" style={{ lineHeight: 1.6 }}>
              <div className="row" style={{ marginBottom: 8 }}>
                <ModelStamp />
              </div>
              Angka keyakinan memakai tiga tingkat: <b>yakin</b> ≥ 70%,{" "}
              <b>rendah</b> 40–70%, <b>ragu</b> &lt; 40%. Tiap segmen membawa
              tingkatnya sendiri; segmen yang ragu tidak boleh dibaca sebagai
              hasil.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
