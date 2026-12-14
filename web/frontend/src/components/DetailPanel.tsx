import { useCallback, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { api } from "../api/client";
import type { JobResult, SampleItem } from "../api/client";
import { fmtTime } from "../lib/format";
import { VideoPlayer } from "./VideoPlayer";
import { ResultPanel, TimelineCtl } from "./ResultPanel";

/**
 * Panel detail klip galeri: memutar klip contoh, menjalankan mock pada berkas
 * itu, lalu menampilkan hasil yang sama persis seperti halaman analisis.
 *
 * Kenapa memanggil ulang ke server, bukan memakai hasil tersimpan saja:
 * permintaan T7 di PRD (galeri konsisten antar sesi) diuji justru di jalur ini —
 * kalau mock mengembalikan hasil berbeda, panel ini menunjukkannya.
 */
export function DetailPanel({ item, onClose }: { item: SampleItem; onClose: () => void }) {
  const [result, setResult] = useState<JobResult | null>(null);
  const [current, setCurrent] = useState(0);
  const seekRef = useRef<((t: number) => void) | null>(null);

  const job = useMutation({
    mutationFn: async () => {
      const res = await fetch(item.video_url);
      if (!res.ok) throw new Error("klip contoh tidak bisa diunduh dari server");
      const blob = await res.blob();
      const file = new File([blob], item.file_name, { type: blob.type || "video/mp4" });
      // Seri dideklarasikan dari label benar galeri (item.true_label) — klip
      // contoh memang labelnya diketahui. "body" tetap mode default.
      return api.createJob(file, "body", item.true_label);
    },
    onSuccess: setResult,
  });

  const seek = useCallback((t: number) => {
    seekRef.current?.(t);
    setCurrent(t);
  }, []);

  const onSeekReady = useCallback((fn: (t: number) => void) => {
    seekRef.current = fn;
  }, []);

  const match = result ? result.dominant.label === item.true_label : null;

  return (
    <div className="panel">
      <div className="panel-head">
        <h2>{item.title}</h2>
        <span className="tag">{fmtTime(item.duration)}</span>
        <span className="spacer" />
        <button type="button" className="btn btn-sm" onClick={onClose}>
          tutup
        </button>
      </div>

      <div className="cols cols-wide">
        <div>
          <VideoPlayer
            src={item.video_url}
            current={current}
            onTime={setCurrent}
            onSeekReady={onSeekReady}
          />
          <TimelineCtl
            result={result}
            current={current}
            duration={item.duration}
            onSeek={seek}
          />
          <div className="panel-body">
            <div className="row" style={{ gap: 10, marginBottom: 10 }}>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => job.mutate()}
                disabled={job.isPending}
              >
                {job.isPending ? "menganalisis…" : "Analisis klip ini"}
              </button>
              {result && match != null && (
                <span className="small muted">
                  label benar <span className="tag">{item.true_label}</span> ·{" "}
                  prediksi{" "}
                  <span className="tag">{result.dominant.label}</span> ·{" "}
                  <b style={{ color: match ? "var(--ok)" : "var(--unsure)" }}>
                    {match ? "cocok" : "tidak cocok"}
                  </b>
                </span>
              )}
            </div>
            {item.note && <p className="small dim" style={{ margin: 0 }}>{item.note}</p>}
            {job.error && (
              <div className="err" style={{ marginTop: 10, borderRadius: 8 }}>
                {(job.error as Error).message}
              </div>
            )}
          </div>
        </div>

        <div>
          {result ? (
            <ResultPanel result={result} current={current} onSeek={seek} />
          ) : (
            <div className="panel">
              <div className="panel-head">
                <h2>Hasil</h2>
              </div>
              <div className="empty">
                Tekan “Analisis klip ini” untuk menjalankan pipeline pada klip
                contoh. Hasilnya memakai jalur yang sama dengan unggahan manual.
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
