// Bentuk data dari server. Kunci disamakan dengan JSON backend (snake_case)
// supaya tidak ada lapisan penerjemah yang bisa salah diam-diam.

export type Quality = "ok" | "low" | "unsure";

export interface ModelInfo {
  name: string;
  ready: boolean;
  source: "mock" | "pytorch";
  trained_on: string;
  loocv_acc: number;
  verdict: string;
}

export interface Segment {
  start: number;
  end: number;
  label: string;
  label_index: number;
  confidence: number;
  quality: Quality;
  probabilities: Record<string, number>;
  window_agreement: number;
}

export interface Dominant {
  label: string;
  label_index: number;
  share: number;
  confidence: number;
}

/**
 * Perbandingan seri yang dideklarasikan pengguna dengan keluaran model.
 *
 * `status` punya tiga nilai, dan `ambiguous` bukan hiasan: share dominan
 * terukur 0.267-0.715 pada 16 klip, jadi ada klip yang deklarasinya didukung
 * hampir separuh durasi sementara model memilih label lain. Menampilkannya
 * sebagai "salah" akan menuduh pengguna; sebagai "benar" akan menipu.
 */
export interface DeclarationMatch {
  declared: string;
  /** Seri dengan durasi gerakan terbesar -- BUKAN label gerakan dominan. */
  predicted: string;
  share_declared: number;
  share_predicted: number;
  match: boolean;
  status: "match" | "mismatch" | "ambiguous";
  threshold: number;
}

/**
 * Satu gerakan hasil segmentasi (blok F4 sidecar).
 *
 * `observability` null = TIDAK BOLEH DINILAI (edge_margin_f < 3): batas
 * terlalu dekat tetangga. UI wajib menampilkan N/A, bukan 0 -- nilai 0
 * akan dibaca sebagai "gerakan jelek", padahal artinya "tidak terukur".
 */
export interface Movement {
  movement_id: number;
  start: number;
  end: number;
  label: string;
  observability: number | null;
  edge_margin_f: number;
  confidence: number | null;
  boundary_status: "proposed" | "verified";
}

/**
 * Blok movements. boundary_source "proposed" berarti batas dari detektor
 * (F1@14f 0,327) dan tidak boleh menghasilkan skor teknik.
 */
export interface Segmentation {
  unit: "gerakan";
  method: "propose" | "manual";
  boundary_source: "proposed" | "verified";
  params: Record<string, unknown>;
  movements: Movement[];
}

export interface JobResult {
  job_id: string;
  file_name: string;
  duration: number;
  fps: number;
  width: number;
  height: number;
  mode: string;
  /** Geometri window yang dipakai sidecar; 0 bila tidak dilaporkan. */
  seq_len: number;
  stride: number;
  dominant: Dominant;
  declaration?: DeclarationMatch;
  segments: Segment[];
  /** Blok movements; hanya ada bila unggahan meminta segmentation != off. */
  segmentation?: Segmentation;
  /** unverified = batas belum dicek manusia; failed = segmen rusak. */
  segmentation_status?: "segmentation_unverified" | "segmentation_failed";
  classes: string[];
  warnings?: string[];
  model: ModelInfo;
  is_demo: boolean;
  elapsed_ms: number;
}

export interface SampleItem {
  id: string;
  title: string;
  file_name: string;
  duration: number;
  true_label: string;
  note?: string;
  video_url: string;
  thumb_url: string;
}

export interface Evaluation {
  available: boolean;
  source: string;
  note?: string;
  reports: Record<string, Record<string, unknown>>;
}

const BASE = "/api/v1";

async function asJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `permintaan gagal (${res.status})`;
    try {
      const body = (await res.json()) as { error?: string };
      if (body.error) msg = body.error;
    } catch {
      /* respons bukan JSON: pakai pesan bawaan */
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export const api = {
  model: () => fetch(`${BASE}/model`).then((r) => asJson<ModelInfo>(r)),

  samples: () =>
    fetch(`${BASE}/samples`).then((r) => asJson<{ items: SampleItem[] }>(r)),

  evaluation: () => fetch(`${BASE}/evaluation`).then((r) => asJson<Evaluation>(r)),

  createJob: (
    file: File,
    mode: string,
    declaredSeries: string,
    onProgress?: (pct: number) => void,
    /** "off" = perilaku lama; "propose" = detektor sinyal gerak (skor ditolak). */
    segmentation: "off" | "propose" | "manual" = "propose",
  ) =>
    new Promise<JobResult>((resolve, reject) => {
      const form = new FormData();
      form.append("file", file);
      form.append("mode", mode);
      // WAJIB: backend menolak 400 tanpa field ini. Dikirim eksplisit, bukan
      // dibiarkan kosong dan diisi server -- kalau server punya nilai bawaan,
      // pengguna bisa "berhasil" mengunggah tanpa pernah memilih seri, dan
      // penilaiannya membandingkan terhadap seri yang tidak pernah ia deklarasikan.
      form.append("declared_series", declaredSeries);
      form.append("assessment_mode", "classification");
      // Segmentasi per gerakan (F4). Dikirim eksplisit supaya hasil memuat
      // blok movements; tanpa ini backend memakai "off" dan UI tidak punya
      // batas gerakan untuk digambar.
      form.append("segmentation", segmentation);

      // XHR, bukan fetch: fetch tidak memberi progres unggah, dan progres itu
      // yang membuat presentasi tidak terasa menggantung saat video 30 MB.
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${BASE}/jobs`);
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable && onProgress) {
          onProgress(Math.round((e.loaded / e.total) * 100));
        }
      };
      xhr.onload = () => {
        let body: unknown = null;
        try {
          body = JSON.parse(xhr.responseText);
        } catch {
          /* biarkan null */
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(body as JobResult);
        } else {
          const msg =
            (body as { error?: string } | null)?.error ??
            `permintaan gagal (${xhr.status})`;
          reject(new Error(msg));
        }
      };
      xhr.onerror = () => reject(new Error("sambungan ke server terputus"));
      xhr.send(form);
    }),
};
