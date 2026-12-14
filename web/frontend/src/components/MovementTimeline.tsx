import type { Movement, Segmentation } from "../api/client";
import { fmtClock } from "../lib/format";

interface Props {
  segmentation: Segmentation;
  current: number;
  duration: number;
  onSeek: (t: number) => void;
}

/**
 * Lapis kedua timeline: batas GERAKAN (F4), di bawah lapis label model.
 *
 * KENAPA LAYER TERPISAH, BUKAN DIGABUNG:
 * label model berganti karena tempo (share dominan 0,42-0,62), batas gerakan
 * datang dari sinyal gerak + manusia. Menggabungkannya akan menggambar satu
 * rentang dengan dua sumber kebenaran yang berbeda — pengguna tidak bisa
 * melihat di mana keduanya TIDAK sepakat, dan justru di situ letak
 * ketidakpastiannya.
 */
export function MovementTimeline({ segmentation, current, duration, onSeek }: Props) {
  const total = duration > 0 ? duration : 1;
  const { movements, boundary_source: src, method } = segmentation;
  const gerakan = movements.filter((m) => !isNonGerakan(m.label));
  const pendek = movements.filter((m) => m.edge_margin_f < 3).length;

  return (
    <div className="tl">
      <div className="row small" style={{ gap: 8, marginBottom: 4, flexWrap: "wrap" }}>
        <span className="muted">
          batas gerakan · {movements.length} potongan ({gerakan.length} gerakan)
        </span>
        <span
          className="tag"
          data-status={src}
          title={
            src === "verified"
              ? "Batas telah diperiksa manusia — boleh dinilai rubrik."
              : "Batas dari detektor sinyal gerak (F1@14f 0,327 vs gerbang 0,90) — TIDAK boleh menghasilkan skor teknik."
          }
        >
          {src === "verified" ? "verified" : "proposed"}
        </span>
        <span className="dim">metode: {method}</span>
        {pendek > 0 && (
          <span className="dim">· {pendek} potongan &lt; 3 f (observability N/A)</span>
        )}
      </div>

      <div
        className="tl-track mv-track"
        role="slider"
        tabIndex={0}
        aria-label="Batas gerakan"
        aria-valuemin={0}
        aria-valuemax={Math.round(total)}
        aria-valuenow={Math.round(current)}
        onPointerDown={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          onSeek(((e.clientX - r.left) / r.width) * total);
        }}
        onKeyDown={(e) => {
          if (e.key === "ArrowRight") onSeek(Math.min(total, current + 1));
          if (e.key === "ArrowLeft") onSeek(Math.max(0, current - 1));
        }}
      >
        {movements.map((m) => {
          const left = (m.start / total) * 100;
          const width = ((m.end - m.start) / total) * 100;
          const non = isNonGerakan(m.label);
          const active = current >= m.start && current < m.end;
          return (
            <div
              className="mv-seg"
              key={m.movement_id}
              data-non={non}
              data-status={m.boundary_status}
              data-active={active}
              data-na={m.observability == null}
              style={{ left: `${left}%`, width: `${width}%` }}
              title={tooltip(m)}
            >
              {width >= 9 && <span>{m.label || "?"}</span>}
              {width >= 5 && m.observability != null && (
                <span className="mv-obs">{(m.observability * 100).toFixed(0)}%</span>
              )}
            </div>
          );
        })}
        <div className="tl-head" style={{ left: `${(current / total) * 100}%` }} />
      </div>
    </div>
  );
}

function tooltip(m: Movement): string {
  const obs =
    m.observability == null
      ? "N/A (potongan terlalu pendek / batas terlalu dekat tetangga)"
      : `${(m.observability * 100).toFixed(0)}% frame teramati penuh`;
  const conf = m.confidence != null ? `keyakinan model ${(m.confidence * 100).toFixed(0)}%` : "tanpa keyakinan model";
  return [
    `#${m.movement_id} ${m.label || "(tanpa label)"}`,
    `${fmtClock(m.start)}–${fmtClock(m.end)} (${m.edge_margin_f} f)`,
    obs,
    conf,
    `batas: ${m.boundary_status}`,
  ].join(" · ");
}

/**
 * Label non-gerakan tidak dinilai rubrik; memakai gaya visual berbeda
 * supaya pengguna bisa membedakan gerakan dari persiapan/transisi/penutupan
 * tanpa membaca angka.
 */
export function isNonGerakan(label: string): boolean {
  return label === "persiapan" || label === "transisi" || label === "penutupan" || label === "";
}
