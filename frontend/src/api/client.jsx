const API_BASE = "/api";

export async function apiRequest(path, options = {}) {
  const isFormData = options.body instanceof FormData;
  const headers = {
    ...(isFormData ? {} : { "Content-Type": "application/json" }),
    ...(options.headers || {}),
  };

  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
    credentials: "include",
  });

  if (!res.ok) {
    let msg = `Terjadi kesalahan (HTTP ${res.status})`;
    try {
      const errJson = await res.json();
      msg = errJson?.error?.message || errJson?.detail || msg;
    } catch {
      // ignore non-json
    }
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }

  const ct = res.headers.get("content-type") || "";
  if (ct.includes("application/json")) {
    return res.json();
  }
  return res;
}

export const TZ_LABELS = {
  "Asia/Jakarta": "WIB",
  "Asia/Makassar": "WITA",
  "Asia/Jayapura": "WIT",
};

export function formatDateTime(isoStr, zonaWaktu = "Asia/Jakarta") {
  if (!isoStr) return "-";
  const d = new Date(isoStr);
  const formatted = new Intl.DateTimeFormat("id-ID", {
    timeZone: zonaWaktu,
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(d);
  return `${formatted} ${TZ_LABELS[zonaWaktu] || "WIB"}`;
}

export function RiskBadge({ level }) {
  if (!level) return <span className="badge badge-neutral">Belum Triase</span>;
  const labels = {
    rendah: "Rendah",
    sedang: "Sedang",
    darurat: "Darurat",
  };
  return <span className={`badge badge-${level}`}>{labels[level] || level}</span>;
}

export function StatusBadge({ status }) {
  const map = {
    draft: { label: "Draft", cls: "badge-neutral" },
    menunggu_dokter: { label: "Menunggu Dokter", cls: "badge-sedang" },
    selesai: { label: "Selesai", cls: "badge-rendah" },
  };
  const info = map[status] || { label: status, cls: "badge-neutral" };
  return <span className={`badge ${info.cls}`}>{info.label}</span>;
}
