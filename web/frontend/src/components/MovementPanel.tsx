import type { Segmentation } from "../api/client";
import { fmtClock } from "../lib/format";
import { isNonGerakan } from "./MovementTimeline";

interface Props {
  segmentation: Segmentation;
  current: number;
  onSeek: (t: number) => void;
}

/**
 * Panel daftar gerakan (F4). Tiap baris = satu movement; klik → seek.
 *
 * `observability` null ditampilkan sebagai N/A (bukan 0), karena nilai 0
 * akan dibaca sebagai "gerakan jelek" padahal artinya "tidak terukur".
 *
 * Baris non-gerakan (persiapan/transisi/penutupan) tetap ditampilkan tetapi
 * redup, karena asesor perlu tahu ada bagian video di luar gerakan yang dinilai.
 */
export function MovementPanel({ segmentation, current, onSeek }: Props) {
  const { movements, boundary_source: src } = segmentation;
  const verified = src === "verified";

  return (
    <div className="mv-panel">
      <div className="row small" style={{ gap: 8, marginBottom: 6, flexWrap: "wrap" }}>
        <span className="muted">gerakan ({movements.length})</span>
        {!verified && (
          <span className="tag" data-status="proposed" title="Skor teknik tidak boleh terbit dari batas detektor (F1 0,327). Verifikasi batas lewat editor reviewer.">
            belum diverifikasi
          </span>
        )}
        {verified && (
          <span className="tag" data-status="verified" title="Batas telah diperiksa manusia.">
            verified
          </span>
        )}
      </div>
      <div className="mv-list">
        {movements.map((m) => {
          const active = current >= m.start && current < m.end;
          const non = isNonGerakan(m.label);
          return (
            <button
              key={m.movement_id}
              className="mv-row"
              data-active={active}
              data-non={non}
              data-na={m.observability == null}
              onClick={() => onSeek(m.start)}
            >
              <span className="mv-id">{m.movement_id}</span>
              <span className="mv-label">{m.label || "(tanpa label)"}</span>
              <span className="mv-time mono">
                {fmtClock(m.start)}–{fmtClock(m.end)}
              </span>
              <span className="mv-obs">
                {m.observability == null
                  ? "N/A"
                  : `${(m.observability * 100).toFixed(0)}%`}
              </span>
              <span className="mv-marg dim">{m.edge_margin_f}f</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
