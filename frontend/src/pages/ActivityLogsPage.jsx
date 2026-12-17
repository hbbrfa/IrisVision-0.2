import React, { useEffect, useState } from "react";
import { apiRequest, formatDateTime } from "../api/client";

export default function ActivityLogsPage({ faskes }) {
  const [data, setData] = useState({ items: [], total: 0, page: 1, summary: {} });
  const [kodeAksi, setKodeAksi] = useState("");
  const [hasil, setHasil] = useState("");
  const [dateFrom, setDateFrom] = useState("");
  const [dateTo, setDateTo] = useState("");
  const [page, setPage] = useState(1);
  const [error, setError] = useState("");

  async function loadLogs(targetPage = page) {
    setError("");
    try {
      const params = new URLSearchParams({ page: String(targetPage), page_size: "20" });
      if (kodeAksi) params.set("kode_aksi", kodeAksi);
      if (hasil) params.set("hasil", hasil);
      if (dateFrom) params.set("date_from", dateFrom);
      if (dateTo) params.set("date_to", dateTo);
      const res = await apiRequest(`/admin/logs?${params.toString()}`);
      setData(res);
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => {
    loadLogs(page);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [page]);

  function handleFilter(e) {
    e.preventDefault();
    setPage(1);
    loadLogs(1);
  }

  const totalPages = Math.max(1, Math.ceil((data.total || 0) / 20));
  const zona = faskes?.zona_waktu || "Asia/Jakarta";

  return (
    <div style={{ display: "grid", gap: 16 }}>
      <div className="grid-3">
        <div className="card">
          <div style={{ fontSize: 12, fontWeight: 700, color: "var(--muted)" }}>TOTAL EVENT</div>
          <div style={{ fontSize: 26, fontWeight: 700 }}>{data.summary?.total_events ?? 0}</div>
        </div>
        <div className="card">
          <div style={{ fontSize: 12, fontWeight: 700, color: "var(--primary)" }}>TINGKAT KEBERHASILAN</div>
          <div style={{ fontSize: 26, fontWeight: 700 }}>{data.summary?.success_rate ?? 100}%</div>
        </div>
        <div className="card">
          <div style={{ fontSize: 12, fontWeight: 700, color: "var(--danger)" }}>PERCOBAAN GAGAL</div>
          <div style={{ fontSize: 26, fontWeight: 700, color: "var(--danger)" }}>{data.summary?.failed_count ?? 0}</div>
        </div>
      </div>

      <div className="alert alert-info" style={{ marginBottom: 0 }}>
        <strong>Append-Only:</strong> Log aktivitas tercatat otomatis dan tidak dapat diubah atau dihapus melalui aplikasi. Tidak ada nama pasien, kata sandi, atau token yang disimpan.
      </div>

      <form className="card" onSubmit={handleFilter} style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "end" }}>
        <div>
          <label style={{ fontSize: 12, fontWeight: 600 }}>Kode Aksi</label>
          <select className="select" value={kodeAksi} onChange={(e) => setKodeAksi(e.target.value)}>
            <option value="">Semua Aksi</option>
            <option value="LOGIN_BERHASIL">LOGIN_BERHASIL</option>
            <option value="LOGIN_GAGAL">LOGIN_GAGAL</option>
            <option value="SCREENING_DIBUAT">SCREENING_DIBUAT</option>
            <option value="FOTO_DIUNGGAH">FOTO_DIUNGGAH</option>
            <option value="ANALISIS_SELESAI">ANALISIS_SELESAI</option>
            <option value="VERIFIKASI_DOKTER">VERIFIKASI_DOKTER</option>
            <option value="CETAK_PDF">CETAK_PDF</option>
            <option value="EKSPOR_CSV">EKSPOR_CSV</option>
            <option value="KELOLA_AKUN">KELOLA_AKUN</option>
            <option value="UBAH_PENGATURAN">UBAH_PENGATURAN</option>
          </select>
        </div>
        <div>
          <label style={{ fontSize: 12, fontWeight: 600 }}>Hasil</label>
          <select className="select" value={hasil} onChange={(e) => setHasil(e.target.value)}>
            <option value="">Semua</option>
            <option value="berhasil">Berhasil</option>
            <option value="gagal">Gagal</option>
          </select>
        </div>
        <div>
          <label style={{ fontSize: 12, fontWeight: 600 }}>Dari Tanggal</label>
          <input className="input" type="date" value={dateFrom} onChange={(e) => setDateFrom(e.target.value)} />
        </div>
        <div>
          <label style={{ fontSize: 12, fontWeight: 600 }}>Sampai Tanggal</label>
          <input className="input" type="date" value={dateTo} onChange={(e) => setDateTo(e.target.value)} />
        </div>
        <button type="submit" className="btn btn-primary">Terapkan Filter</button>
      </form>

      {error && <div className="alert alert-danger">{error}</div>}

      <div className="card">
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Waktu</th>
                <th>Pengguna</th>
                <th>Aksi</th>
                <th>Keterangan</th>
                <th>Hasil</th>
                <th>Alamat IP</th>
              </tr>
            </thead>
            <tbody>
              {data.items.map((log) => (
                <tr key={log.log_id}>
                  <td>{formatDateTime(log.created_at, zona)}</td>
                  <td>{log.actor_name || "Tidak diketahui"}</td>
                  <td><code>{log.kode_aksi}</code></td>
                  <td>{log.keterangan || "-"}</td>
                  <td>
                    <span className={`badge ${log.hasil === "berhasil" ? "badge-rendah" : "badge-darurat"}`}>
                      {log.hasil}
                    </span>
                  </td>
                  <td>{log.ip_address || "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 12, fontSize: 13 }}>
          <span style={{ color: "var(--muted)" }}>Halaman {page} dari {totalPages}</span>
          <div style={{ display: "flex", gap: 8 }}>
            <button type="button" className="btn" disabled={page <= 1} onClick={() => setPage(page - 1)}>Sebelumnya</button>
            <button type="button" className="btn" disabled={page >= totalPages} onClick={() => setPage(page + 1)}>Berikutnya</button>
          </div>
        </div>
      </div>
    </div>
  );
}
