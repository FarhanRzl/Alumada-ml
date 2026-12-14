import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import type { SampleItem } from "../api/client";
import { fmtTime } from "../lib/format";
import { DetailPanel } from "../components/DetailPanel";

/**
 * Galeri: permukaan "Explore". Tujuan tunggalnya adalah membandingkan prediksi
 * dengan label yang diketahui, jadi setiap kartu menampilkan keduanya dan
 * catatan kenapa klip itu dipilih.
 */
export function GalleryPage() {
  const samples = useQuery({ queryKey: ["samples"], queryFn: api.samples });
  // Filter dibangun dari label yang benar-benar ada di galeri, bukan daftar
  // tetap: dulu di sini tertulis "dribble"/"rest" dari era 12 klip, dan
  // tombolnya tidak pernah cocok dengan klip 4 kelas.
  const labels = Array.from(new Set((samples.data?.items ?? []).map((s) => s.true_label)));
  const [filter, setFilter] = useState<string>("all");
  const [openId, setOpenId] = useState<string | null>(null);

  const items = (samples.data?.items ?? []).filter(
    (s) => filter === "all" || s.true_label === filter,
  );
  const open = openId ? (samples.data?.items ?? []).find((s) => s.id === openId) : null;

  return (
    <div className="page">
      <div className="stack">
        <div className="row" style={{ gap: 12 }}>
          <h1>Klip contoh</h1>
          <span className="dim small">
            {samples.data?.items.length ?? 0} klip drill asli · label per seri
          </span>
          <div className="spacer" style={{ flex: 1 }} />
          <div className="row" style={{ gap: 4 }}>
            {(["all", ...labels] as const).map((f) => (
              <button
                type="button"
                key={f}
                className={`btn btn-sm ${filter === f ? "" : "btn-ghost"}`}
                onClick={() => setFilter(f)}
              >
                {f === "all" ? "semua" : f}
              </button>
            ))}
          </div>
        </div>

        {samples.isLoading && <div className="panel empty">memuat galeri…</div>}

        {samples.isError && (
          <div className="panel">
            <div className="err">Gagal memuat galeri: {(samples.error as Error).message}</div>
          </div>
        )}

        {samples.isSuccess && items.length === 0 && (
          <div className="panel empty">
            Tidak ada klip untuk filter ini.
            <br />
            <span className="dim small">
              Jalankan <code>backend/internal/samples/data/make_samples.sh</code> untuk
              membuat klip contoh.
            </span>
          </div>
        )}

        <div className="gal">
          {items.map((s) => (
            <SampleCard key={s.id} item={s} onOpen={() => setOpenId(s.id)} />
          ))}
        </div>

        {open && <DetailPanel item={open} onClose={() => setOpenId(null)} />}
      </div>
    </div>
  );
}

function SampleCard({ item, onOpen }: { item: SampleItem; onOpen: () => void }) {
  const [failed, setFailed] = useState(false);
  return (
    <button type="button" className="card" onClick={onOpen}>
      <div className="thumb">
        {failed ? (
          <span>tanpa pratinjau</span>
        ) : (
          <img
            src={item.thumb_url}
            alt=""
            onError={() => setFailed(true)}
            style={{ width: "100%", height: "100%", objectFit: "cover" }}
          />
        )}
      </div>
      <div className="meta">
        <div className="t">
          <strong>{item.title}</strong>
          <span className="tag">{fmtTime(item.duration)}</span>
        </div>
        <div className="row small" style={{ gap: 6 }}>
          <span className="dim">label benar</span>
          <span className="tag">{item.true_label}</span>
        </div>
        {item.note && <div className="note">{item.note}</div>}
      </div>
    </button>
  );
}
