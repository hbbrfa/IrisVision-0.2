import React, { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { AlertTriangle, CheckCircle2, FileText } from "lucide-react";
import { apiRequest, formatDateTime, RiskBadge, StatusBadge } from "../api/client";

const CLASS_DISPLAY = {
  NORMAL: "Normal",
  KATARAK: "Katarak",
  DR: "Diabetic Retinopathy",
  GLAUKOMA: "Glaukoma",
};

const DEFAULT_REKOMENDASI = {
  darurat: "rujuk_segera",
  sedang: "rujuk_terjadwal",
  rendah: "pantau_rutin",
};

export default function ScreeningSummaryPage({ user, faskes }) {
  const { id } = useParams();
  const navigate = useNavigate();
  const [detail, setDetail] = useState(null);
  const [activeEye, setActiveEye] = useState("OD");
  const [showHeatmap, setShowHeatmap] = useState(false);

  const [keputusan, setKeputusan] = useState("setuju");
  const [triaseFinal, setTriaseFinal] = useState("rendah");
  const [rekomendasi, setRekomendasi] = useState("pantau_rutin");
  const [rsTujuan, setRsTujuan] = useState("");
  const [catatanDokter, setCatatanDokter] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [successMsg, setSuccessMsg] = useState("");

  async function loadDetail() {
    setError("");
    try {
      const res = await apiRequest(`/screenings/${id}`);
      setDetail(res);
      if (res.images?.length > 0) {
        setActiveEye(res.images[0].sisi_mata);
      }
      if (res.review) {
        setKeputusan(res.review.keputusan);
        setTriaseFinal(res.review.triase_final);
        setRekomendasi(res.review.rekomendasi);
        setRsTujuan(res.review.rs_tujuan || "");
        setCatatanDokter(res.review.catatan_dokter || "");
      } else if (res.triase_otomatis) {
        setKeputusan("setuju");
        setTriaseFinal(res.triase_otomatis);
        setRekomendasi(DEFAULT_REKOMENDASI[res.triase_otomatis] || "pantau_rutin");
      }
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => {
    loadDetail();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  function handleTriaseFinalChange(newLevel) {
    setTriaseFinal(newLevel);
    setRekomendasi(DEFAULT_REKOMENDASI[newLevel] || "pantau_rutin");
    if (detail?.triase_otomatis && newLevel !== detail.triase_otomatis) {
      setKeputusan("ubah");
    }
  }

  async function handleSaveReview(e) {
    e.preventDefault();
    setError("");
    setSuccessMsg("");
    setSaving(true);
    try {
      await apiRequest(`/screenings/${id}/review`, {
        method: "PUT",
        body: JSON.stringify({
          keputusan,
          triase_final: triaseFinal,
          rekomendasi,
          rs_tujuan: rsTujuan || null,
          catatan_dokter: catatanDokter || null,
        }),
      });
      setSuccessMsg("Verifikasi dokter berhasil disimpan.");
      await loadDetail();
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  }

  if (!detail) {
    return <div className="card">{error ? <div className="alert alert-danger">{error}</div> : "Memuat ringkasan pasien..."}</div>;
  }

  const zona = faskes?.zona_waktu || "Asia/Jakarta";
  const ambang = faskes?.ambang_confidence ?? 0.5;
  const activeImg = detail.images.find((i) => i.sisi_mata === activeEye) || detail.images[0];
  const isDarurat = (detail.review?.triase_final || detail.triase_otomatis) === "darurat";
  const rsOptions = (faskes?.rs_rujukan || "")
    .split("\n")
    .map((s) => s.trim())
    .filter(Boolean);

  return (
    <div style={{ display: "grid", gap: 16 }}>
      {isDarurat && (
        <div className="alert alert-danger" style={{ display: "flex", alignItems: "center", gap: 10, fontWeight: 700, marginBottom: 0 }}>
          <AlertTriangle size={20} />
          PERINGATAN DARURAT: Segera tangani / rujuk pasien tanpa menunggu antrian biasa!
        </div>
      )}

      <div className="card" style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", gap: 12, alignItems: "center" }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <h2 style={{ margin: 0 }}>{detail.patient.nama_pasien}</h2>
            {detail.patient.no_rm && <span className="badge badge-neutral">{detail.patient.no_rm}</span>}
            <StatusBadge status={detail.status} />
          </div>
          <div style={{ fontSize: 13, color: "var(--muted)", marginTop: 4 }}>
            {detail.patient.usia} tahun ({detail.patient.jenis_kelamin === "L" ? "Laki-laki" : "Perempuan"}) • {formatDateTime(detail.created_at, zona)}
          </div>
        </div>

        <div style={{ display: "flex", gap: 12, alignItems: "center", flexWrap: "wrap" }}>
          <div>
            <div style={{ fontSize: 11, color: "var(--muted)", fontWeight: 700 }}>LEVEL OTOMATIS</div>
            <RiskBadge level={detail.triase_otomatis} />
          </div>
          <div>
            <div style={{ fontSize: 11, color: "var(--muted)", fontWeight: 700 }}>LEVEL FINAL</div>
            {detail.review ? <RiskBadge level={detail.review.triase_final} /> : <span className="badge badge-neutral">Belum Diverifikasi</span>}
          </div>
        </div>
      </div>

      {error && <div className="alert alert-danger">{error}</div>}
      {successMsg && <div className="alert alert-success">{successMsg}</div>}

      <div className="grid-2">
        <div className="card">
          <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
            {detail.images.map((img) => (
              <button
                key={img.sisi_mata}
                type="button"
                className={`btn ${activeImg?.sisi_mata === img.sisi_mata ? "btn-primary" : ""}`}
                onClick={() => setActiveEye(img.sisi_mata)}
              >
                {img.sisi_mata === "OD" ? "Mata Kanan (OD)" : "Mata Kiri (OS)"}
              </button>
            ))}
          </div>

          {activeImg && (
            <div>
              <img
                src={
                  showHeatmap && activeImg.ai_result?.heatmap_path
                    ? `/api/images/${activeImg.image_id}/heatmap`
                    : `/api/images/${activeImg.image_id}/file`
                }
                alt={`Fundus ${activeImg.sisi_mata}`}
                style={{ width: "100%", height: 290, objectFit: "contain", background: "#0f172a", borderRadius: 8 }}
              />

              <label style={{ display: "flex", gap: 8, alignItems: "center", marginTop: 10, fontSize: 13.5, fontWeight: 600, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={showHeatmap}
                  disabled={!activeImg.ai_result?.heatmap_path}
                  onChange={(e) => setShowHeatmap(e.target.checked)}
                />
                Tampilkan area perhatian (heatmap Grad-CAM)
              </label>
              <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 4 }}>
                Keterangan: area perhatian model, bukan lokasi lesi pasti. ({activeImg.format} • {activeImg.lebar_px}x{activeImg.tinggi_px} px)
              </div>
            </div>
          )}
        </div>

        <div style={{ display: "grid", gap: 14 }}>
          {detail.images.map((img) => {
            const ai = img.ai_result;
            const lowConf = ai && ai.confidence < ambang;
            return (
              <div key={img.image_id} className="card">
                <div style={{ fontSize: 12, fontWeight: 700, color: "var(--primary)", textTransform: "uppercase" }}>
                  Hasil Inferensi AI — {img.sisi_mata === "OD" ? "Mata Kanan (OD)" : "Mata Kiri (OS)"}
                </div>
                {ai ? (
                  <>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginTop: 6 }}>
                      <div style={{ fontSize: 22, fontWeight: 700 }}>
                        {CLASS_DISPLAY[ai.kelas_prediksi] || ai.kelas_prediksi}
                      </div>
                      <div style={{ fontSize: 16, fontWeight: 700, color: "var(--primary)" }}>
                        Confidence: {(ai.confidence * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 10 }}>
                      Model: {ai.model_version} • Latensi: {ai.latency_ms ?? "-"} ms
                    </div>

                    {lowConf && (
                      <div className="alert alert-warning">
                        Keyakinan rendah — tinjauan manual sangat disarankan.
                      </div>
                    )}

                    <div style={{ display: "grid", gap: 6 }}>
                      {Object.entries(ai.probabilitas || {})
                        .sort((a, b) => b[1] - a[1])
                        .map(([cls, prob]) => (
                          <div key={cls}>
                            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5 }}>
                              <span>{CLASS_DISPLAY[cls] || cls}</span>
                              <strong>{(prob * 100).toFixed(1)}%</strong>
                            </div>
                            <div style={{ height: 7, background: "#e2e8f0", borderRadius: 999, overflow: "hidden" }}>
                              <div style={{ width: `${Math.min(100, prob * 100)}%`, height: "100%", background: cls === ai.kelas_prediksi ? "var(--primary)" : "#94a3b8" }} />
                            </div>
                          </div>
                        ))}
                    </div>

                    {ai.kelas_prediksi === "NORMAL" && (
                      <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 10 }}>
                        Catatan: Hasil normal tidak menyingkirkan penyakit mata; lakukan pemeriksaan sesuai gejala.
                      </div>
                    )}
                  </>
                ) : (
                  <div style={{ color: "var(--muted)", marginTop: 6 }}>Belum dianalisis.</div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Aturan Triase Otomatis & Anamnesis</h3>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 10 }}>
            <span className="badge badge-neutral">
              DM: {detail.anamnesis.status_dm === "ya" ? `Ya (${detail.anamnesis.lama_dm_tahun ?? "-"} th)` : detail.anamnesis.status_dm}
            </span>
            {detail.anamnesis.gula_darah_mgdl && (
              <span className="badge badge-neutral">
                {detail.anamnesis.jenis_gula_darah || "GD"}: {detail.anamnesis.gula_darah_mgdl} mg/dL
              </span>
            )}
            {(detail.anamnesis.keluhan || []).map((k) => (
              <span key={k} className={`badge ${["turun_mendadak", "kilatan_tirai"].includes(k) ? "badge-darurat" : "badge-neutral"}`}>
                {k}
              </span>
            ))}
          </div>
          {detail.anamnesis.catatan_petugas && (
            <div style={{ fontSize: 13, marginBottom: 10 }}>
              <strong>Catatan Petugas:</strong> {detail.anamnesis.catatan_petugas}
            </div>
          )}
          <div style={{ fontSize: 13, background: "#f8fafc", padding: 10, borderRadius: 8, border: "1px solid var(--border)" }}>
            <div style={{ fontWeight: 700, marginBottom: 4 }}>Alasan Triase Otomatis:</div>
            {(detail.alasan_triase || "-").split("\n").map((line, i) => (
              <div key={i} style={{ marginBottom: 3 }}>• {line}</div>
            ))}
          </div>

          <h4 style={{ marginBottom: 6 }}>Riwayat Singkat (Maks. 3 Screening Sebelumnya)</h4>
          {detail.previous_screenings.length === 0 ? (
            <div style={{ fontSize: 13, color: "var(--muted)" }}>Belum ada riwayat screening sebelumnya.</div>
          ) : (
            <div style={{ display: "grid", gap: 6 }}>
              {detail.previous_screenings.map((ps) => (
                <div key={ps.screening_id} style={{ fontSize: 13, display: "flex", justifyContent: "space-between", padding: "6px 10px", background: "#f8fafc", borderRadius: 6 }}>
                  <span>{formatDateTime(ps.created_at, zona)} — {ps.ringkasan_ai}</span>
                  <RiskBadge level={ps.level} />
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="card">
          <h3 style={{ marginTop: 0 }}>Panel Verifikasi Klinis Dokter</h3>
          {user.role !== "dokter" && (
            <div className="alert alert-info">Mode baca: hanya Dokter yang dapat menyimpan verifikasi klinis.</div>
          )}

          <form onSubmit={handleSaveReview} style={{ display: "grid", gap: 12 }}>
            <div>
              <label style={{ fontSize: 13, fontWeight: 600 }}>Keputusan terhadap Prediksi/Triase AI</label>
              <div style={{ display: "flex", gap: 10, marginTop: 4 }}>
                <button
                  type="button"
                  disabled={user.role !== "dokter"}
                  className={`btn ${keputusan === "setuju" ? "btn-primary" : ""}`}
                  onClick={() => {
                    setKeputusan("setuju");
                    if (detail.triase_otomatis) handleTriaseFinalChange(detail.triase_otomatis);
                  }}
                >
                  Setuju
                </button>
                <button
                  type="button"
                  disabled={user.role !== "dokter"}
                  className={`btn ${keputusan === "ubah" ? "btn-primary" : ""}`}
                  onClick={() => setKeputusan("ubah")}
                >
                  Ubah Level
                </button>
              </div>
            </div>

            <div className="grid-2">
              <div>
                <label style={{ fontSize: 13, fontWeight: 600 }}>Level Risiko Final *</label>
                <select
                  className="select"
                  disabled={user.role !== "dokter"}
                  value={triaseFinal}
                  onChange={(e) => handleTriaseFinalChange(e.target.value)}
                >
                  <option value="rendah">Rendah</option>
                  <option value="sedang">Sedang</option>
                  <option value="darurat">Darurat</option>
                </select>
              </div>

              <div>
                <label style={{ fontSize: 13, fontWeight: 600 }}>Rekomendasi Tindak Lanjut *</label>
                <select
                  className="select"
                  disabled={user.role !== "dokter"}
                  value={rekomendasi}
                  onChange={(e) => setRekomendasi(e.target.value)}
                >
                  <option value="pantau_rutin">Pantau Rutin</option>
                  <option value="rujuk_terjadwal">Rujuk Terjadwal</option>
                  <option value="rujuk_segera">Rujuk Segera</option>
                </select>
              </div>
            </div>

            <div>
              <label style={{ fontSize: 13, fontWeight: 600 }}>RS Tujuan Rujukan</label>
              {rsOptions.length > 0 && (
                <select
                  className="select"
                  disabled={user.role !== "dokter"}
                  value={rsOptions.includes(rsTujuan) ? rsTujuan : ""}
                  onChange={(e) => setRsTujuan(e.target.value)}
                  style={{ marginBottom: 6 }}
                >
                  <option value="">-- Pilih dari daftar Faskes atau ketik di bawah --</option>
                  {rsOptions.map((rs) => (
                    <option key={rs} value={rs}>{rs}</option>
                  ))}
                </select>
              )}
              <input
                className="input"
                disabled={user.role !== "dokter"}
                value={rsTujuan}
                onChange={(e) => setRsTujuan(e.target.value)}
                placeholder="Nama RS tujuan rujukan (opsional)"
              />
            </div>

            <div>
              <label style={{ fontSize: 13, fontWeight: 600 }}>
                Catatan Dokter {triaseFinal !== detail.triase_otomatis ? "* (Wajib karena level diubah)" : "(opsional)"}
              </label>
              <textarea
                className="textarea"
                rows={3}
                maxLength={1000}
                disabled={user.role !== "dokter"}
                value={catatanDokter}
                onChange={(e) => setCatatanDokter(e.target.value)}
                placeholder="Catatan medis & instruksi rujukan dokter..."
              />
            </div>

            <div style={{ display: "flex", gap: 10, justifyContent: "space-between", flexWrap: "wrap" }}>
              <button type="button" className="btn" onClick={() => navigate("/")}>
                &lt;- Kembali ke Antrian
              </button>
              <div style={{ display: "flex", gap: 8 }}>
                {detail.review && (
                  <Link to={`/screenings/${id}/referral`} className="btn">
                    <FileText size={15} /> Cetak Surat Rujukan
                  </Link>
                )}
                {user.role === "dokter" && (
                  <button type="submit" className="btn btn-primary" disabled={saving}>
                    <CheckCircle2 size={15} /> {saving ? "Menyimpan..." : "Simpan Verifikasi"}
                  </button>
                )}
              </div>
            </div>
          </form>
        </div>
      </div>

      <div className="alert alert-warning" style={{ marginBottom: 0 }}>
        <strong>Pemberitahuan Regulasi:</strong> Alat ini memberikan bantuan inferensi ML, bukan diagnosis medis final. Hasil Normal tidak menyingkirkan penyakit mata; lakukan pemeriksaan sesuai gejala.
      </div>
    </div>
  );
}
