import React, { useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { AlertTriangle, Trash2, UploadCloud } from "lucide-react";
import { apiRequest } from "../api/client";

export default function ScreeningStep2Page() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [detail, setDetail] = useState(null);
  const [uploading, setUploading] = useState({ OD: false, OS: false });
  const [analyzing, setAnalyzing] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState("");
  const abortRef = useRef(null);

  async function loadDetail() {
    try {
      const res = await apiRequest(`/screenings/${id}`);
      setDetail(res);
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => {
    loadDetail();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  async function handleUpload(sisiMata, file) {
    if (!file) return;
    setError("");
    setUploading((u) => ({ ...u, [sisiMata]: true }));
    try {
      const fd = new FormData();
      fd.append("sisi_mata", sisiMata);
      fd.append("file", file);
      await apiRequest(`/screenings/${id}/images`, {
        method: "POST",
        body: fd,
      });
      await loadDetail();
    } catch (err) {
      setError(err.message);
    } finally {
      setUploading((u) => ({ ...u, [sisiMata]: false }));
    }
  }

  async function handleDelete(sisiMata) {
    setError("");
    try {
      await apiRequest(`/screenings/${id}/images/${sisiMata}`, { method: "DELETE" });
      await loadDetail();
    } catch (err) {
      setError(err.message);
    }
  }

  async function handleAnalyze() {
    setError("");
    setAnalyzing(true);
    setProgress(20);
    const controller = new AbortController();
    abortRef.current = controller;
    const timer = setInterval(() => {
      setProgress((p) => (p < 90 ? p + 10 : p));
    }, 500);

    try {
      await apiRequest(`/screenings/${id}/analyze`, {
        method: "POST",
        signal: controller.signal,
      });
      setProgress(100);
      navigate(`/screenings/${id}`);
    } catch (err) {
      if (err.name === "AbortError") {
        setError("Proses analisis dibatalkan oleh pengguna. Status screening tetap draft.");
      } else {
        setError(err.message);
      }
    } finally {
      clearInterval(timer);
      setAnalyzing(false);
    }
  }

  function handleAbort() {
    if (abortRef.current) {
      abortRef.current.abort();
    }
  }

  const imagesBySide = {};
  (detail?.images || []).forEach((img) => {
    imagesBySide[img.sisi_mata] = img;
  });
  const hasAnyImage = Object.keys(imagesBySide).length > 0;

  return (
    <div>
      <div className="stepper">
        <div className="step-pill">1. Pasien & Anamnesis</div>
        <div className="step-pill active">2. Foto Fundus & Analisis</div>
        <div className="step-pill">3. Ringkasan & Verifikasi</div>
      </div>

      {detail && (
        <div className="card" style={{ marginBottom: 16, display: "flex", flexWrap: "wrap", gap: 14, alignItems: "center" }}>
          <strong>{detail.patient.nama_pasien}</strong>
          {detail.patient.no_rm && <span className="badge badge-neutral">{detail.patient.no_rm}</span>}
          <span>{detail.patient.usia} th • {detail.patient.jenis_kelamin === "L" ? "Laki-laki" : "Perempuan"}</span>
          <span>DM: {detail.anamnesis.status_dm}</span>
          <span>Keluhan: {(detail.anamnesis.keluhan || []).join(", ") || "tidak ada"}</span>
        </div>
      )}

      {error && <div className="alert alert-danger">{error}</div>}

      <div className="grid-2">
        {["OD", "OS"].map((side) => {
          const img = imagesBySide[side];
          const label = side === "OD" ? "Mata Kanan (OD)" : "Mata Kiri (OS)";
          return (
            <div key={side} className="card">
              <div style={{ fontSize: 12, fontWeight: 700, color: "var(--muted)", textTransform: "uppercase" }}>Foto Fundus</div>
              <h3 style={{ marginTop: 4 }}>{label}</h3>

              {img ? (
                <div>
                  <img
                    src={`/api/images/${img.image_id}/file?t=${encodeURIComponent(img.uploaded_at)}`}
                    alt={label}
                    style={{ width: "100%", height: 260, objectFit: "contain", background: "#0f172a", borderRadius: 8 }}
                  />
                  <div style={{ marginTop: 8, fontSize: 12.5, color: "var(--muted)" }}>
                    {img.format} • {img.lebar_px} x {img.tinggi_px} px
                  </div>
                  {img.low_resolution_warning && (
                    <div className="alert alert-warning" style={{ marginTop: 8, display: "flex", gap: 8, alignItems: "center" }}>
                      <AlertTriangle size={16} />
                      <span>Resolusi sisi terpendek &lt; 512 px; dapat menurunkan kualitas hasil analisis.</span>
                    </div>
                  )}
                  <div style={{ display: "flex", gap: 8, marginTop: 10 }}>
                    <label className="btn" style={{ cursor: "pointer" }}>
                      Ganti
                      <input type="file" accept="image/jpeg,image/png" hidden onChange={(e) => handleUpload(side, e.target.files?.[0])} />
                    </label>
                    <button type="button" className="btn" onClick={() => handleDelete(side)}>
                      <Trash2 size={14} /> Hapus
                    </button>
                  </div>
                </div>
              ) : (
                <label
                  style={{
                    display: "flex",
                    flexDirection: "column",
                    alignItems: "center",
                    justifyContent: "center",
                    height: 260,
                    border: "2px dashed #cbd5e1",
                    borderRadius: 10,
                    cursor: "pointer",
                    color: "var(--muted)",
                    gap: 8,
                  }}
                >
                  <UploadCloud size={32} />
                  <span>{uploading[side] ? "Mengunggah..." : "Klik atau tarik berkas JPEG/PNG ke sini"}</span>
                  <span style={{ fontSize: 12 }}>Maksimal 10 MB per berkas</span>
                  <input type="file" accept="image/jpeg,image/png" hidden onChange={(e) => handleUpload(side, e.target.files?.[0])} />
                </label>
              )}
            </div>
          );
        })}
      </div>

      <div className="alert alert-info" style={{ marginTop: 16 }}>
        Format JPEG/PNG, maksimal <strong>10 MB</strong> per berkas. Minimal 1 foto (OD dan/atau OS). Metadata EXIF dihapus otomatis saat disimpan.
      </div>

      <div style={{ display: "flex", justifyContent: "space-between", marginTop: 16 }}>
        <button type="button" className="btn" onClick={() => navigate("/screenings/new")}>
          &lt;- Kembali
        </button>
        <button type="button" className="btn btn-primary" disabled={!hasAnyImage || analyzing} onClick={handleAnalyze}>
          Analisis Sekarang
        </button>
      </div>

      {analyzing && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(15, 23, 42, 0.55)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 50,
          }}
        >
          <div className="card" style={{ width: "100%", maxWidth: 420, textAlign: "center" }}>
            <h3 style={{ marginTop: 0 }}>Menganalisis foto...</h3>
            <div style={{ fontSize: 13, color: "var(--muted)", marginBottom: 14 }}>
              Model: MobileNetV2 (From-Scratch v1.0.0) + Grad-CAM
            </div>
            <div style={{ width: "100%", height: 10, background: "#e2e8f0", borderRadius: 999, overflow: "hidden", marginBottom: 16 }}>
              <div style={{ width: `${progress}%`, height: "100%", background: "var(--primary)", transition: "width 0.3s" }} />
            </div>
            <button type="button" className="btn btn-danger" onClick={handleAbort}>
              Abort
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
