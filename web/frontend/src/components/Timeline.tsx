import type { Segment } from "../api/client";
import { fmtClock, qualityLabel, segmentAt } from "../lib/format";

interface Props {
  segments: Segment[];
  current: number;
  duration: number;
  hover: number | null;
  onHover: (t: number | null) => void;
  onSeek: (t: number) => void;
}

/**
 * Timeline segmen. Waktu adalah sumbu utama, jadi batas segmen dipetakan
 * langsung dari `start`/`end` ke lebar piksel — tanpa penyamaan lebar per
 * segmen, karena dua segmen berdurasi 1 s dan 12 s tidak boleh tampak sama.
 */
export function Timeline({ segments, current, duration, hover, onHover, onSeek }: Props) {
  const total = duration > 0 ? duration : 1;
  const active = segmentAt(segments, current);
  const hoverSeg = hover != null ? segmentAt(segments, hover) : null;

  return (
    <div className="tl">
      <div
        className="tl-track"
        role="slider"
        tabIndex={0}
        aria-label="Posisi waktu"
        aria-valuemin={0}
        aria-valuemax={Math.round(total)}
        aria-valuenow={Math.round(current)}
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          onHover(((e.clientX - r.left) / r.width) * total);
        }}
        onPointerLeave={() => onHover(null)}
        onClick={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          onSeek(((e.clientX - r.left) / r.width) * total);
        }}
        onKeyDown={(e) => {
          const step = e.shiftKey ? 1 : 5;
          if (e.key === "ArrowRight") onSeek(Math.min(total, current + step));
          if (e.key === "ArrowLeft") onSeek(Math.max(0, current - step));
        }}
      >
        {segments.map((s, i) => {
          const left = (s.start / total) * 100;
          const width = ((s.end - s.start) / total) * 100;
          const narrow = width < 7;
          return (
            <div
              className="tl-seg"
              key={`${s.start}-${i}`}
              data-label={s.label_index % 4}
              data-quality={s.quality}
              data-active={active === s}
              style={{ left: `${left}%`, width: `${width}%` }}
              title={`${s.label} · ${fmtClock(s.start)}–${fmtClock(s.end)} · ${qualityLabel[s.quality]} ${(s.confidence * 100).toFixed(0)}%`}
            >
              {!narrow && <span>{s.label}</span>}
            </div>
          );
        })}
        <div className="tl-head" style={{ left: `${(current / total) * 100}%` }} />
      </div>

      <div className="tl-axis">
        <span>0:00</span>
        <span>{fmtClock(total / 2)}</span>
        <span>{fmtClock(total)}</span>
      </div>

      <div className="tl-legend">
        <span className="mono">{fmtClock(current)}</span>
        {hoverSeg && hover != null && (
          <span>
            → {hoverSeg.label} · {qualityLabel[hoverSeg.quality]}{" "}
            {(hoverSeg.confidence * 100).toFixed(0)}%
          </span>
        )}
        <span className="dim" style={{ marginLeft: "auto" }}>
          klik atau panah kiri/kanan untuk berpindah
        </span>
      </div>
    </div>
  );
}
