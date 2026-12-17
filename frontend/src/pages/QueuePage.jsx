import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, Download, PlusCircle } from "lucide-react";
import { apiRequest, formatDateTime, RiskBadge, StatusBadge } from "../api/client";

export default function QueuePage({ user, faskes }) {
  const [data, setData] = useState({ items: [], total: 0, page: 1, page_size: 10, summary: {} });
  const [q, setQ] = useState("");
  const [triase, setTriase] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [dateFrom, setDateFrom] = useState("");
  const [dateTo, setDateTo] = useState("");
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadQueue(targetPage = page) {
    setLoading(true);
    setError("");
    try {
      const params = new URLSearchParams({ page: String(targetPage), page_size: "10" });
      if (q.trim()) params.set("q", q.trim());
      if (triase) params.set("triase", triase);
      if (statusFilter) params.set("status", statusFilter);
      if (dateFrom) params.set("date_from", dateFrom);
      if (dateTo) params.set("date_to", dateTo);
      const res = await apiRequest(`/screenings?${params.toString()}`);
      setData(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadQueue(page);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page]);

  function handleFilterSubmit(e) {
    e.preventDefault();
    setPage(1);
    loadQueue(1);
  }

  function handleExportCsv() {
    const params = new URLSearchParams();
    if (q.trim()) params.set("q", q.trim());
    if (triase) params.set("triase", triase);
    if (statusFilter) params.set("status", statusFilter);
    if (dateFrom) params.set("date_from", dateFrom);
    if (dateTo) params.set("date_to", dateTo);
    window.open(`/api/screenings/export.csv?${params.toString()}`, "_blank");
  }

  const totalPages = Math.max(1, Math.ceil((data.total || 0) / 10));
  const zona = faskes?.zona_waktu || "Asia/Jakarta";

  return (
    <div style={{ display: "grid", gap: 18 }}>
      <div className="grid-3">
        <div className="card">
          <div style={{ fontSize: 12, fontWeight: 700, color: "var(--muted)", textTransform: "uppercase" }}>
            Perlu Tindakan Klinis
          </div>
          <div style={{ fontSize: 28, fontWeight: 700, marginTop: 4 }}>{data.summary?.menunggu_dokter ?? 0} Pasien</div>
          <div style={{ fontSize: 13, color: "var(--muted)" }}>Menunggu verifikasi dokter</div>
        </div>

        <div className="card" style={{ borderColor: (data.summary?.darurat_menunggu ?? 0) > 0 ? "#fca5a5" : "var(--border)" }}>
          <div style={{ fontSize: 12, fontWeight: 700, color: "var(--danger)", textTransform: "uppercase", display: "flex", alignItems: "center", gap: 6 }}>
            <AlertTriangle size={14} /> Segera Tangani / Rujuk
          </div>
          <div style={{ fontSize: 28, fontWeight: 700, color: "var(--danger)", marginTop: 4 }}>
            {data.summary?.darurat_menunggu ?? 0} Pasien
          </div>
          <div style={{ fontSize: 13, color: "var(--muted)" }}>Kasus darurat menunggu</div>
        </div>

        <div className="card">
          <div style={{ fontSize: 12, fontWeight: 700, color: "var(--primary)", textTransform: "uppercase" }}>
            Selesai Hari Ini
          </div>
          <div style={{ fontSize: 28, fontWeight: 700, marginTop: 4 }}>{data.summary?.selesai_hari_ini ?? 0} Pasien</div>
          <div style={{ fontSize: 13, color: "var(--muted)" }}>Sudah diverifikasi hari ini</div>
        </div>
      </div>

      <form className="card" onSubmit={handleFilterSubmit} style={{ display: "flex", flexWrap: "wrap", gap: 10, alignItems: "end" }}>
        <div style={{ flex: "1 1 200px" }}>
          <label style={{ fontSize: 12, fontWeight: 600 }}>Pencarian Pasien</label>
          <input className="input" placeholder="Cari nama pasien atau No. RM..." value={q} onChange={(e) => setQ(e.target.value)} />
        </div>
        <div style={{ width: 150 }}>
          <label style={{ fontSize: 12, fontWeight: 600 }}>Level Risiko</label>
          <select className="select" value={triase} onChange={(e) => setTriase(e.target.value)}>
            <option value="">Semua risiko</option>
            <option value="darurat">Darurat</option>
            <option value="sedang">Sedang</option>
            <option value="rendah">Rendah</option>
          </select>
        </div>
        <div style={{ width: 170 }}>
          <label style={{ fontSize: 12, fontWeight: 600 }}>Status</label>
          <select className="select" value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)}>
            <option value="">Semua status</option>
            <option value="menunggu_dokter">Menunggu Dokter</option>
            <option value="draft">Draft</option>
            <option value="selesai">Selesai</option>
          </select>
        </div>
        <div style={{ width: 145 }}>
          <label style={{ fontSize: 12, fontWeight: 600 }}>Dari Tanggal</label>
          <input className="input" type="date" value={dateFrom} onChange={(e) => setDateFrom(e.target.value)} />
        </div>
        <div style={{ width: 145 }}>
          <label style={{ fontSize: 12, fontWeight: 600 }}>Sampai Tanggal</label>
          <input className="input" type="date" value={dateTo} onChange={(e) => setDateTo(e.target.value)} />
        </div>
        <button type="submit" className="btn btn-primary">Terapkan</button>
        {user.role === "dokter" && (
          <button type="button" className="btn" onClick={handleExportCsv}>
            <Download size={15} /> Export CSV
          </button>
        )}
      </form>

      {error && <div className="alert alert-danger">{error}</div>}

      <div className="card">
        {loading ? (
          <div style={{ padding: 24, textAlign: "center", color: "var(--muted)" }}>Memuat antrian screening...</div>
        ) : data.items.length === 0 ? (
          <div style={{ padding: 36, textAlign: "center" }}>
            <div style={{ color: "var(--muted)", marginBottom: 12 }}>Belum ada screening</div>
            <Link to="/screenings/new" className="btn btn-primary">
              <PlusCircle size={16} /> + Screening Baru
            </Link>
          </div>
        ) : (
          <>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Waktu</th>
                    <th>Nama Pasien</th>
                    <th>Mata</th>
                    <th>Hasil AI</th>
                    <th>Level Risiko</th>
                    <th>Status</th>
                    <th>Pembuat</th>
                    <th>Aksi</th>
                  </tr>
                </thead>
                <tbody>
                  {data.items.map((row) => (
                    <tr key={row.screening_id} className={row.level_risiko === "darurat" ? "row-darurat" : ""}>
                      <td>{formatDateTime(row.created_at, zona)}</td>
                      <td>
                        <div style={{ fontWeight: 600 }}>{row.nama_pasien}</div>
                        <div style={{ fontSize: 12, color: "var(--muted)" }}>{row.no_rm || "Tanpa No. RM"}</div>
                      </td>
                      <td>{row.eyes.map((e) => e.sisi_mata).join(", ") || "-"}</td>
                      <td>
                        {row.eyes.length === 0
                          ? "Belum dianalisis"
                          : row.eyes.map((e) => (
                              <div key={e.sisi_mata} style={{ fontSize: 12.5 }}>
                                <strong>{e.sisi_mata}:</strong>{" "}
                                {e.kelas_prediksi ? `${e.kelas_prediksi} (${(e.confidence * 100).toFixed(1)}%)` : "Belum dianalisis"}
                              </div>
                            ))}
                      </td>
                      <td>
                        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                          {row.level_risiko === "darurat" && <AlertTriangle size={15} color="#dc2626" />}
                          <RiskBadge level={row.level_risiko} />
                        </div>
                      </td>
                      <td><StatusBadge status={row.status} /></td>
                      <td>{row.pembuat}</td>
                      <td>
                        {row.status === "draft" ? (
                          <Link to={`/screenings/${row.screening_id}/upload`} className="btn">Lanjutkan</Link>
                        ) : (
                          <Link to={`/screenings/${row.screening_id}`} className="btn btn-primary">Buka</Link>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 14, fontSize: 13 }}>
              <div style={{ color: "var(--muted)" }}>
                Total {data.total} screening — Halaman {page} dari {totalPages}
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button type="button" className="btn" disabled={page <= 1} onClick={() => setPage(page - 1)}>Sebelumnya</button>
                <button type="button" className="btn" disabled={page >= totalPages} onClick={() => setPage(page + 1)}>Berikutnya</button>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
