import React, { useEffect, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { Download, Printer } from "lucide-react";
import { apiRequest, formatDateTime, RiskBadge } from "../api/client";

const REKOMENDASI_MAP = {
  pantau_rutin: "Pantau Rutin di Faskes",
  rujuk_terjadwal: "Rujuk Terjadwal",
  rujuk_segera: "Rujuk Segera / CITO",
};

export default function ReferralPreviewPage({ faskes }) {
  const { id } = useParams();
  const navigate = useNavigate();
  const [detail, setDetail] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    apiRequest(`/screenings/${id}`)
      .then(setDetail)
      .catch((err) => setError(err.message));
  }, [id]);

  if (error) return <div className="alert alert-danger">{error}</div>;
  if (!detail) return <div className="card">Memuat pratinjau surat rujukan...</div>;

  if (!detail.review || detail.status !== "selesai") {
    return (
      <div className="card">
        <h3>Belum diverifikasi dokter</h3>
        <p style={{ color: "var(--muted)" }}>
          Surat rujukan dan ringkasan PDF hanya tersedia setelah Dokter memverifikasi hasil screening ini.
        </p>
        <button type="button" className="btn btn-primary" onClick={() => navigate(`/screenings/${id}`)}>
          &lt;- Kembali ke Ringkasan
        </button>
      </div>
    );
  }

  const zona = faskes?.zona_waktu || "Asia/Jakarta";

  return (
    <div style={{ display: "grid", gap: 16 }}>
      <div className="card no-print" style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 10, alignItems: "center" }}>
        <button type="button" className="btn" onClick={() => navigate(`/screenings/${id}`)}>
          &lt;- Kembali ke Ringkasan
        </button>
        <div style={{ display: "flex", gap: 10 }}>
          <a href={`/api/screenings/${id}/report.pdf`} target="_blank" rel="noreferrer" className="btn btn-primary">
            <Download size={15} /> Unduh PDF
          </a>
          <button type="button" className="btn" onClick={() => window.print()}>
            <Printer size={15} /> Cetak
          </button>
        </div>
      </div>

      <div
        className="card"
        style={{
          maxWidth: 794,
          margin: "0 auto",
          width: "100%",
          padding: "36px 40px",
          background: "#fff",
        }}
      >
        <div style={{ textAlign: "center", borderBottom: "2px solid #0f172a", paddingBottom: 14, marginBottom: 18 }}>
          <div style={{ fontSize: 12, textTransform: "uppercase", color: "var(--primary)", fontWeight: 700 }}>
            {faskes?.jenis_faskes?.replace("_", " ") || "Faskes"}
          </div>
          <h2 style={{ margin: "4px 0" }}>{faskes?.nama_faskes || "Faskes IrisVision"}</h2>
          <div style={{ fontSize: 13, color: "var(--muted)" }}>
            SURAT RUJUKAN & RINGKASAN SCREENING RETINA • {formatDateTime(detail.created_at, zona)}
          </div>
        </div>

        <h4 style={{ color: "var(--primary)", marginBottom: 6 }}>Identitas Pasien & Anamnesis</h4>
        <table style={{ marginBottom: 16 }}>
          <tbody>
            <tr>
              <th style={{ width: 170 }}>Nama Pasien</th>
              <td>{detail.patient.nama_pasien}</td>
              <th style={{ width: 150 }}>No. Rekam Medis</th>
              <td>{detail.patient.no_rm || "-"}</td>
            </tr>
            <tr>
              <th>Usia / Jenis Kelamin</th>
              <td>{detail.patient.usia} th / {detail.patient.jenis_kelamin === "L" ? "Laki-laki" : "Perempuan"}</td>
              <th>Diabetes Melitus</th>
              <td>{detail.anamnesis.status_dm}</td>
            </tr>
            <tr>
              <th>Keluhan</th>
              <td colSpan={3}>{(detail.anamnesis.keluhan || []).join(", ") || "-"}</td>
            </tr>
          </tbody>
        </table>

        <h4 style={{ color: "var(--primary)", marginBottom: 6 }}>Hasil Analisis Citra Fundus (AI Decision Support)</h4>
        <table style={{ marginBottom: 16 }}>
          <thead>
            <tr>
              <th>Mata</th>
              <th>Prediksi AI</th>
              <th>Confidence</th>
              <th>Model</th>
            </tr>
          </thead>
          <tbody>
            {detail.images.map((img) => (
              <tr key={img.image_id}>
                <td>{img.sisi_mata === "OD" ? "Oculus Dexter (OD)" : "Oculus Sinister (OS)"}</td>
                <td>{img.ai_result?.kelas_prediksi || "-"}</td>
                <td>{img.ai_result ? `${(img.ai_result.confidence * 100).toFixed(1)}%` : "-"}</td>
                <td>{img.ai_result?.model_version || "-"}</td>
              </tr>
            ))}
          </tbody>
        </table>

        <h4 style={{ color: "var(--primary)", marginBottom: 6 }}>Keputusan & Rekomendasi Dokter</h4>
        <table style={{ marginBottom: 24 }}>
          <tbody>
            <tr>
              <th style={{ width: 200 }}>Level Risiko Final</th>
              <td><RiskBadge level={detail.review.triase_final} /></td>
            </tr>
            <tr>
              <th>Rekomendasi Tindak Lanjut</th>
              <td>{REKOMENDASI_MAP[detail.review.rekomendasi] || detail.review.rekomendasi}</td>
            </tr>
            <tr>
              <th>RS Tujuan Rujukan</th>
              <td>{detail.review.rs_tujuan || "-"}</td>
            </tr>
            <tr>
              <th>Catatan Dokter</th>
              <td>{detail.review.catatan_dokter || "-"}</td>
            </tr>
          </tbody>
        </table>

        <div style={{ textAlign: "right", marginBottom: 24 }}>
          <div>Dokter Penanggung Jawab,</div>
          <div style={{ height: 48 }} />
          <strong>{detail.review.reviewer_nama}</strong>
          {detail.review.reviewer_no_str && <div style={{ fontSize: 12.5 }}>No. STR: {detail.review.reviewer_no_str}</div>}
        </div>

        <div className="alert alert-warning" style={{ marginBottom: 0 }}>
          <strong>Disclaimer:</strong> Alat ini memberikan bantuan inferensi ML, bukan diagnosis medis final. Dokumen ini diperlakukan sebagai dokumen rahasia.
        </div>
      </div>
    </div>
  );
}
