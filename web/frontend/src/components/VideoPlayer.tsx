import { useEffect, useRef } from "react";

interface Props {
  src: string | null;
  current: number;
  onTime: (t: number) => void;
  onSeekReady: (fn: (t: number) => void) => void;
}

/**
 * Pembungkus <video>. Sumber kebenaran waktu adalah elemen video itu sendiri
 * (timeupdate), bukan timer React — kalau memakai timer, penanda timeline akan
 * melenceng dari gambar setelah video di-pause atau buffering.
 */
export function VideoPlayer({ src, current, onTime, onSeekReady }: Props) {
  const ref = useRef<HTMLVideoElement | null>(null);
  const lastSeek = useRef(0);

  useEffect(() => {
    onSeekReady((t: number) => {
      const v = ref.current;
      if (!v) return;
      lastSeek.current = t;
      v.currentTime = t;
      onTime(t);
    });
  }, [onSeekReady, onTime]);

  // Seek dari luar (klik segmen / timeline). Ditahan kalau selisih < 0.25 s
  // supaya tidak memicu seek balik-balik saat video sedang diputar.
  useEffect(() => {
    const v = ref.current;
    if (!v) return;
    if (Math.abs(v.currentTime - current) > 0.25) {
      v.currentTime = Math.min(current, (v.duration || current + 1) - 0.05);
    }
  }, [current]);

  if (!src) {
    return (
      <div className="player-wrap">
        <p className="player-empty">
          Unggah video, atau pilih klip dari galeri. Setelah hasil keluar,
          timeline di bawah video menunjukkan segmen yang ditebak model.
        </p>
      </div>
    );
  }

  return (
    <div className="player-wrap">
      <video
        ref={ref}
        src={src}
        controls
        playsInline
        preload="metadata"
        onTimeUpdate={(e) => onTime(e.currentTarget.currentTime)}
        onLoadedMetadata={(e) => onTime(e.currentTarget.currentTime)}
      />
    </div>
  );
}
