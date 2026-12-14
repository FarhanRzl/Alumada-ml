import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { pct } from "../lib/format";

/**
 * Halaman evaluasi: permukaan "Compare/Learn".
 *
 * Aturan halaman ini satu: jangan pernah menampilkan satu angka akurasi tanpa
 * pendampingnya (fold terburuk, jumlah fold, dan kalimat verdict). Angka 0,66
 * sendirian terbaca sebagai "lumayan"; 0,66 dengan fold terburuk 0,07 terbaca
 * sebagai "belum belajar apa-apa", dan yang kedua itulah kenyataannya.
 */
export function EvaluationPage() {
  const ev = useQuery({ queryKey: ["evaluation"], queryFn: api.evaluation });

  if (ev.isLoading) {
    return <div className="page"><div className="panel empty">memuat angka evaluasi…</div></div>;
  }
  if (ev.isError) {
    return (
      <div className="page">
        <div className="panel"><div className="err">{(ev.error as Error).message}</div></div>
      </div>
    );
  }

  const data = ev.data!;
  const modes = Object.entries(data.reports);
  // Pembanding dibaca dari laporan, bukan ditulis tetap: 4 kelas -> 0.25.
  const first = modes[0]?.[1] as Record<string, unknown> | undefined;
  const nKelas = Number(first?.n_kelas ?? 2);
  const peluang = Number(first?.peluang_tebak ?? 1 / nKelas);

  return (
    <div className="page">
      <div className="stack">
        <div className="row" style={{ gap: 12 }}>
          <h1>Evaluasi model</h1>
          <span className="dim small">sumber: {data.source}</span>
        </div>

        <div className="callout">
          <strong>Cara membaca halaman ini.</strong> Semua angka berasal dari
          <b> split lokasi tersimpan</b> — 8 klip uji dari lokasi 5 dan 6, tidak
          pernah dilihat model saat latihan. Dengan {nKelas} kelas seimbang,
          menebak acak sudah menghasilkan {peluang.toFixed(2)} — jadi angka
          mendekati {peluang.toFixed(2)} berarti model belum memisahkan gerakan,
          bukan “hampir benar”. 8 fold adalah jumlah minimum untuk indikasi,
          bukan bukti; LOVO 10 fold (acc 0.825) ada di
          <code>docs/HASIL-LOVO-40KLIP.md</code>.
        </div>

        {!data.available && (
          <div className="panel">
            <div className="empty">
              Angka evaluasi belum tersedia.
              <br />
              <span className="dim small">{data.note}</span>
            </div>
          </div>
        )}

        {modes.map(([mode, rep]) => {
          const n = Number(rep.n_fold ?? 0);
          const used = Number(rep.n_fold_dipakai ?? n);
          const mean = Number(rep.acc_mean ?? 0);
          const std = Number(rep.acc_std ?? 0);
          const min = Number(rep.acc_min ?? 0);
          const max = Number(rep.acc_max ?? 1);
          const median = Number(rep.acc_median ?? 0);
          const wrong = Array.isArray(rep.klip_salah) ? (rep.klip_salah as string[]) : [];
          const right = Array.isArray(rep.klip_benar) ? (rep.klip_benar as string[]) : [];
          const verdict = String(rep.verdict ?? "");
          const verdictLong = String(rep.verdict_long ?? "");

          return (
            <div className="panel" key={mode}>
              <div className="panel-head">
                <h2>mode {mode}</h2>
                <span className="spacer" />
                <span className="tag">{n} fold</span>
                {used !== n && <span className="tag">{used} dipakai</span>}
              </div>

              <div className="panel-body">
                <div className="cols cols-wide" style={{ gap: 20 }}>
                  <div>
                    <h2 style={{ marginBottom: 8 }}>Sebaran akurasi per fold</h2>
                    <Spread min={min} max={max} mean={mean} median={median} chance={peluang} points={[min, max]} />
                    <dl className="kv" style={{ marginTop: 12 }}>
                      <dt>rata-rata</dt>
                      <dd>{mean.toFixed(3)}</dd>
                      <dt>median</dt>
                      <dd>{median.toFixed(3)}</dd>
                      <dt>simpangan baku</dt>
                      <dd>{std.toFixed(3)}</dd>
                      <dt>fold terburuk</dt>
                      <dd style={{ color: min < peluang ? "var(--unsure)" : undefined }}>
                        {min.toFixed(3)}
                      </dd>
                      <dt>fold terbaik</dt>
                      <dd>{max.toFixed(3)}</dd>
                      <dt>tebakan acak ({nKelas} kelas)</dt>
                      <dd>{pct(peluang)}</dd>
                    </dl>
                  </div>

                  <div>
                    <h2 style={{ marginBottom: 8 }}>Klip yang tertukar</h2>
                    {wrong.length === 0 ? (
                      <p className="small muted" style={{ margin: 0 }}>
                        Tidak ada klip yang salah di fold mana pun.
                      </p>
                    ) : (
                      <ul className="small" style={{ margin: 0, paddingLeft: 18 }}>
                        {wrong.map((k) => (
                          <li key={k} className="mono">
                            {k}
                          </li>
                        ))}
                      </ul>
                    )}
                    <p className="small dim" style={{ marginTop: 10 }}>
                      {right.length > 0 && (
                        <>
                          Benar pada {right.length} klip:{" "}
                          <span className="mono">{right.join(", ")}</span>
                        </>
                      )}
                    </p>
                  </div>
                </div>
              </div>

              <div className="panel-body" style={{ borderTop: "1px solid var(--border)" }}>
                <p style={{ margin: 0 }}>
                  <b>Verdict:</b> {verdict}
                </p>
                {verdictLong && (
                  <p className="small muted" style={{ margin: "6px 0 0" }}>
                    {verdictLong}
                  </p>
                )}
              </div>
            </div>
          );
        })}

        {modes.length > 0 && (
          <div className="panel">
            <div className="panel-head">
              <h2>Angka mentah</h2>
              <span className="spacer" />
              <span className="small dim">
                dari out/loocv_report.json notebook 06
              </span>
            </div>
            <div className="panel-body flush">
              <table className="table">
                <thead>
                  <tr>
                    <th>kunci</th>
                    {modes.map(([m]) => (
                      <th key={m}>{m}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {keysOf(data.reports).map((k) => (
                    <tr key={k}>
                      <td className="plain">{k}</td>
                      {modes.map(([m, rep]) => (
                        <td key={m}>{cell(rep[k])}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function keysOf(reports: Record<string, Record<string, unknown>>): string[] {
  const set = new Set<string>();
  for (const rep of Object.values(reports)) {
    for (const k of Object.keys(rep)) set.add(k);
  }
  return [...set].sort();
}

function cell(v: unknown): string {
  if (v == null) return "—";
  if (Array.isArray(v)) return v.length === 0 ? "[]" : v.join(", ");
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(4);
  return String(v);
}

/**
 * Sebaran fold: satu garis 0..1 dengan penanda min dan max.
 * Sengaja bukan grafik batang — dua angka (terburuk dan terbaik) lebih jujur
 * ditampilkan sebagai rentang, karena mean saja menyembunyikan fold yang hancur.
 */
function Spread({
  min,
  max,
  mean,
  median,
  chance,
}: {
  min: number;
  max: number;
  mean: number;
  median: number;
  chance: number;
  points: number[];
}) {
  const pos = (v: number) => `${Math.max(0, Math.min(1, v)) * 100}%`;
  return (
    <>
      <div className="spread">
        <div className="spread-axis" />
        <div className="spread-mid" style={{ left: pos(chance) }} title={`tebakan acak ${chance.toFixed(2)}`} />
        <div
          className="spread-tick"
          style={{ left: pos(min) }}
          data-ok={min >= chance}
          title={`fold terburuk ${min.toFixed(3)}`}
        />
        <div
          className="spread-tick"
          style={{ left: pos(max) }}
          data-ok
          title={`fold terbaik ${max.toFixed(3)}`}
        />
        <div
          className="spread-mid"
          style={{ left: pos(mean), background: "var(--accent)", opacity: 1 }}
          title={`rata-rata ${mean.toFixed(3)}`}
        />
        <div
          className="spread-mid"
          style={{ left: pos(median), background: "var(--ink)", opacity: 0.9 }}
          title={`median ${median.toFixed(3)}`}
        />
      </div>
      <div className="spread-labels">
        <span>0.00</span>
        <span>0.50 acak</span>
        <span>1.00</span>
      </div>
      <div className="tl-legend" style={{ marginTop: 8 }}>
        <span>
          <i style={{ background: "var(--unsure)" }} />
          fold terburuk / terbaik
        </span>
        <span>
          <i style={{ background: "var(--accent)" }} />
          rata-rata
        </span>
        <span>
          <i style={{ background: "var(--ink)" }} />
          median
        </span>
      </div>
    </>
  );
}
