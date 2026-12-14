import { useRef, useState } from "react";

interface Props {
  onFile: (f: File) => void;
  onSample: () => void;
  disabled?: boolean;
  /** Seri yang dideklarasikan pengguna; null = belum dipilih. */
  declared: string | null;
  onDeclared: (seri: string) => void;
}

export function Uploader({ onFile, onSample, disabled, declared, onDeclared }: Props) {
  const input = useRef<HTMLInputElement | null>(null);
  const [over, setOver] = useState(false);
  const [name, setName] = useState<string | null>(null);

  // Seri WAJIB dipilih sebelum unggah. Tombol berkas sengaja dimatikan, bukan
  // hanya diberi peringatan: backend menolak 400 dan pengguna akan menunggu
  // 30 detik unggah hanya untuk mendapat error.
  const belumPilih = !declared;

  return (
    <>
      <div className="row" style={{ gap: 6, marginBottom: 10, flexWrap: "wrap" }}>
        <span className="small muted">Seri yang direkam:</span>
        {["seri1", "seri2", "seri3", "seri4"].map((s) => (
          <button
            key={s}
            type="button"
            className={declared === s ? "btn btn-primary btn-sm" : "btn btn-sm"}
            disabled={disabled}
            aria-pressed={declared === s}
            onClick={() => onDeclared(s)}
          >
            {s}
          </button>
        ))}
        {belumPilih && (
          <span className="small dim">
            pilih dulu — sistem membandingkan hasil model dengan seri ini
          </span>
        )}
      </div>
      <div
        className="drop"
        data-over={over}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          if (belumPilih) return;
          const f = e.dataTransfer.files?.[0];
          if (f) {
            setName(f.name);
            onFile(f);
          }
        }}
      >
        <strong>{name ?? "Tarik video ke sini"}</strong>
        <span className="hint">
          mp4, webm, mov, mkv, avi · maksimum 100 MB dan 180 detik. Video dibaca
          lewat ffprobe, jadi format apa pun yang bisa didekode ffmpeg diterima.
        </span>
        <div className="row" style={{ marginTop: 4 }}>
          <button
            type="button"
            className="btn btn-primary"
            disabled={disabled || belumPilih}
            onClick={() => input.current?.click()}
          >
            Pilih berkas
          </button>
          <button type="button" className="btn" disabled={disabled} onClick={onSample}>
            Pakai klip contoh
          </button>
        </div>
        <input
          ref={input}
          type="file"
          accept="video/*,.mkv,.ts,.avi,.m2ts,.3gp,.ogv,.flv,.wmv"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f && !belumPilih) {
              setName(f.name);
              onFile(f);
            }
            e.target.value = "";
          }}
        />
      </div>
    </>
  );
}
