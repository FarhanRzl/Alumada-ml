import type { JobResult, Quality, Segment } from "../api/client";

/** Format detik menjadi "12.4 s" atau "1:05.2". */
export function fmtTime(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "—";
  if (sec < 60) return `${sec.toFixed(1)} s`;
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${m}:${s.toFixed(0).padStart(2, "0")}`;
}

/** "0:07.2" — dipakai di sumbu timeline, selalu sama lebarnya. */
export function fmtClock(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00.0";
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}

export function pct(v: number, digits = 0): string {
  if (!Number.isFinite(v)) return "—";
  return `${(v * 100).toFixed(digits)}%`;
}

/**
 * Segmen mana yang menutupi waktu `t`.
 *
 * Batas kanan diperlakukan inklusif untuk segmen terakhir: pemutar kerap
 * berhenti tepat di durasi, dan pada saat itu tidak boleh ada "tidak ada
 * segmen" yang membuat panel hasil kosong di akhir video.
 */
export function segmentAt(segments: Segment[], t: number): Segment | null {
  if (segments.length === 0) return null;
  for (let i = 0; i < segments.length; i++) {
    const s = segments[i]!;
    const isLast = i === segments.length - 1;
    if (t >= s.start && (t < s.end || (isLast && t <= s.end + 0.05))) return s;
  }
  return t < segments[0]!.start ? segments[0]! : segments[segments.length - 1]!;
}

export const qualityLabel: Record<Quality, string> = {
  ok: "yakin",
  low: "rendah",
  unsure: "ragu",
};

export const qualityTone: Record<Quality, string> = {
  ok: "ok",
  low: "low",
  unsure: "unsure",
};

/** Ringkasan satu kalimat untuk panel atas. Sengaja menyebut ketidakpastian. */
export function summarize(r: JobResult): string {
  const d = r.dominant;
  const parts: string[] = [
    `${pct(d.share)} durasi diberi label "${d.label}"`,
  ];
  const unsure = r.segments.filter((s) => s.quality === "unsure").length;
  if (unsure > 0) {
    parts.push(`${unsure} dari ${r.segments.length} segmen ragu`);
  }
  if (r.is_demo) {
    parts.push("angka contoh, model belum tersambung");
  }
  return parts.join("; ") + ".";
}
