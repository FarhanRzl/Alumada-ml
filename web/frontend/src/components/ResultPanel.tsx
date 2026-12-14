import { useState } from "react";
import type { DeclarationMatch, JobResult } from "../api/client";
import { fmtClock, pct, qualityLabel, segmentAt, summarize } from "../lib/format";
import { Timeline } from "./Timeline";

interface Props {
  result: JobResult;
  current: number;
  onSeek: (t: number) => void;
}

export function ResultPanel({ result, current, onSeek }: Props) {
  const active = segmentAt(result.segments, current);
  const d = result.dominant;

  return (
    <div className="panel">
      <div className="verdict">
        <div className="verdict-main">
          <div className="label">{d.label}</div>
          <div className="sub">
            dominan · {pct(d.share)} durasi · keyakinan {pct(d.confidence)}
          </div>
        </div>
        <div className="spacer" style={{ flex: 1 }} />
        {result.is_demo && <div className="demo-flag">demo</div>}
      </div>

      <div className="panel-body">
        {result.declaration && <DeclarationRow m={result.declaration} />}

        <p className="small muted" style={{ margin: "0 0 12px" }}>
          {summarize(result)}
        </p>

        <h2 style={{ marginBottom: 8 }}>Kelas</h2>
        <div className="bars">
          {result.classes.map((c) => {
            const v = active?.probabilities[c] ?? 0;
            return (
              <div className="bar-row" key={c}>
                <div className="name" title={c}>
                  {c}
                </div>
                <div className="bar-track">
                  <i style={{ width: `${Math.max(1.5, v * 100)}%` }} />
                </div>
                <div className="val">{pct(v, 1)}</div>
              </div>
            );
          })}
        </div>
        <p className="small dim" style={{ margin: "8px 0 0" }}>
          probabilitas pada segmen aktif ({fmtClock(active?.start ?? 0)})
        </p>

        <h2 style={{ margin: "16px 0 8px" }}>Keterangan</h2>
        <dl className="kv">
          <dt>berkas</dt>
          <dd title={result.file_name}>{shortName(result.file_name)}</dd>
          <dt>durasi / fps</dt>
          <dd>
            {result.duration.toFixed(1)} s · {result.fps.toFixed(0)}
          </dd>
          <dt>resolusi</dt>
          <dd>
            {result.width}×{result.height}
          </dd>
          <dt>mode fitur</dt>
          <dd>{result.mode}</dd>
          <dt>window</dt>
          <dd>
            {result.seq_len > 0
              ? `${result.seq_len} frame / langkah ${result.stride}`
              : "tidak dilaporkan"}
          </dd>
          <dt>segmen</dt>
          <dd>{result.segments.length}</dd>
          <dt>waktu proses</dt>
          <dd>{result.elapsed_ms} ms</dd>
          <dt>model</dt>
          <dd>{result.model.name}</dd>
        </dl>
      </div>

      <div className="panel-head" style={{ borderTop: "1px solid var(--border)" }}>
        <h2>Segmen</h2>
        <div className="spacer" />
        <span className="small dim">{result.segments.length} potongan</span>
      </div>
      <div className="seg-list">
        {result.segments.map((s, i) => (
          <button
            type="button"
            className="seg-row"
            key={`${s.start}-${i}`}
            data-active={active === s}
            onClick={() => onSeek(s.start + 0.01)}
          >
            <span className="t">
              {fmtClock(s.start)}–{fmtClock(s.end)}
            </span>
            <span className="l">
              <span>{s.label}</span>
              <span className="pill" data-q={s.quality}>
                {qualityLabel[s.quality]}
              </span>
            </span>
            <span className="val mono" style={{ textAlign: "right" }}>
              {pct(s.confidence)}
            </span>
          </button>
        ))}
      </div>

      {result.warnings?.map((w) => (
        <div className="warn" key={w}>
          <span>{w}</span>
        </div>
      ))}
    </div>
  );
}

function shortName(n: string): string {
  return n.length > 26 ? `${n.slice(0, 12)}…${n.slice(-11)}` : n;
}

/**
 * Deklarasi vs model.
 *
 * `predicted` adalah SERI agregat (durasi terbesar), bukan `dominant.label`
 * yang berupa gerakan (`s2_g3`). Menampilkan label gerakan di sini akan
 * terlihat seperti model membantah seri yang benar.
 *
 * "ambiguous" sengaja tidak disebut "cocok" meski share-nya lolos ambang:
 * pada model 16 kelas, share seri deklarasi bisa 0.476 sementara seri lain
 * 0.478 -- keduanya di bawah ambang, dan menyebutnya cocok berarti menutupi
 * bahwa mayoritas durasi ada di seri lain.
 */
function DeclarationRow({ m }: { m: DeclarationMatch }) {
  const teks: Record<DeclarationMatch["status"], string> = {
    match: "sesuai deklarasi",
    mismatch: "tidak sesuai deklarasi",
    ambiguous: "deklarasi lemah",
  };
  return (
    <div className="decl" data-status={m.status}>
      <div className="decl-head">
        <span className="decl-status">{teks[m.status]}</span>
        <span className="small dim">
          {m.declared} · ambang {pct(m.threshold, 0)}
        </span>
      </div>
      <div className="decl-grid">
        <span className="small dim">dideklarasikan</span>
        <span className="mono">
          {m.declared} · {pct(m.share_declared)}
        </span>
        <span className="small dim">seri terdeteksi</span>
        <span className="mono">
          {m.predicted || "—"} · {pct(m.share_predicted)}
        </span>
      </div>
    </div>
  );
}

export function TimelineCtl({
  result,
  current,
  duration,
  onSeek,
}: {
  result: JobResult | null;
  current: number;
  duration: number;
  onSeek: (t: number) => void;
}) {
  const [hover, setHover] = useState<number | null>(null);
  return (
    <Timeline
      segments={result?.segments ?? []}
      current={current}
      duration={duration || result?.duration || 0}
      hover={hover}
      onHover={setHover}
      onSeek={onSeek}
    />
  );
}
