import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { AlertTriangle, Search, ShieldAlert } from "lucide-react";
import { apiRequest, formatDateTime, RiskBadge } from "../api/client";

const KELUHAN_OPTIONS = [
  { code: "kabur_bertahap", label: "Pandangan kabur bertahap", desc: "Penurunan visus perlahan dalam hitungan minggu hingga bulan", urgent: false },
  { code: "turun_mendadak", label: "Penurunan penglihatan mendadak", desc: "Gelap total atau hilang visus tiba-tiba dalam kurun 1-24 jam", urgent: true },
  { code: "nyeri_mata", label: "Nyeri pada bola mata", desc: "Rasa berdenyut, tekanan, atau sakit kepala sesisi", urgent: false },
  { code: "mata_merah", label: "Mata merah berulang", desc: "Injeksi konjungtiva/siliar tanpa sekret purulen", urgent: false },
  { code: "kilatan_tirai", label: "Kilatan cahaya atau bayangan seperti tirai", desc: "Fotopsia (kilatan petir) dan skotoma perifer progresif", urgent: true },
  { code: "floaters", label: "Bintik melayang (floaters)", desc: "Bintik abu-abu atau serat laba-laba yang bergerak mengikuti arah lirikan", urgent: false },
  { code: "tidak_ada", label: "Tidak ada keluhan mata", desc: "Skrining preventif rutin (membatalkan keluhan lain di atas)", urgent: false },
];

export default function ScreeningStep1Page({ faskes }) {
  const navigate = useNavigate();
  const [namaPasien, setNamaPasien] = useState("");
  const [noRm, setNoRm] = useState("");
  const [tahunLahir, setTahunLahir] = useState("");
  const [jenisKelamin, setJenisKelamin] = useState("L");
  const [selectedPatient, setSelectedPatient] = useState(null);
  const [candidates, setCandidates] = useState([]);
  const [searched, setSearched] = useState(false);
  const [forceNewPatient, setForceNewPatient] = useState(false);

  const [statusDm, setStatusDm] = useState("tidak");
  const [lamaDmTahun, setLamaDmTahun] = useState("");
  const [gulaDarah, setGulaDarah] = useState("");
  const [jenisGulaDarah, setJenisGulaDarah] = useState("GDS");
  const [keluhan, setKeluhan] = useState([]);
  const [catatanPetugas, setCatatanPetugas] = useState("");

  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  async function handleSearchPatient() {
    setError("");
    try {
      const params = new URLSearchParams();
      if (namaPasien.trim()) params.set("nama", namaPasien.trim());
      if (noRm.trim()) params.set("no_rm", noRm.trim());
      const res = await apiRequest(`/patients?${params.toString()}`);
      setCandidates(res);
      setSearched(true);
      setSelectedPatient(null);
      setForceNewPatient(res.length === 0);
    } catch (err) {
      setError(err.message);
    }
  }

  function handleSelectCandidate(p) {
    setSelectedPatient(p);
    setNamaPasien(p.nama_pasien);
    setNoRm(p.no_rm || "");
    setTahunLahir(String(p.tahun_lahir));
    setJenisKelamin(p.jenis_kelamin);
    setForceNewPatient(false);
  }

  function toggleKeluhan(code) {
    if (code === "tidak_ada") {
      setKeluhan((prev) => (prev.includes("tidak_ada") ? [] : ["tidak_ada"]));
      return;
    }
    setKeluhan((prev) => {
      const withoutNone = prev.filter((c) => c !== "tidak_ada");
      return withoutNone.includes(code)
        ? withoutNone.filter((c) => c !== code)
        : [...withoutNone, code];
    });
  }

  async function submitScreening(goNext) {
    setError("");
    setSaving(true);
    try {
      const payload = {
        patient_id: selectedPatient ? selectedPatient.patient_id : null,
        nama_pasien: selectedPatient ? null : namaPasien,
        no_rm: selectedPatient ? null : (noRm || null),
        tahun_lahir: selectedPatient ? null : Number(tahunLahir),
        jenis_kelamin: selectedPatient ? null : jenisKelamin,
        force_new_patient: forceNewPatient,
        status_dm: statusDm,
        lama_dm_tahun: statusDm === "ya" && lamaDmTahun !== "" ? Number(lamaDmTahun) : null,
        gula_darah_mgdl: gulaDarah !== "" ? Number(gulaDarah) : null,
        jenis_gula_darah: gulaDarah !== "" ? jenisGulaDarah : null,
        keluhan,
        catatan_petugas: catatanPetugas || null,
      };
      const res = await apiRequest("/screenings", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      if (goNext) {
        navigate(`/screenings/${res.screening_id}/upload`);
      } else {
        navigate("/");
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div>
      <div className="stepper">
        <div className="step-pill active">1. Pasien & Anamnesis</div>
        <div className="step-pill">2. Foto Fundus & Analisis</div>
        <div className="step-pill">3. Ringkasan & Verifikasi</div>
      </div>

      <div className="alert alert-warning" style={{ display: "flex", gap: 10, alignItems: "center" }}>
        <ShieldAlert size={18} />
        <div>
          <strong>PERHATIAN PRIVASI DATA PRIBADI KESEHATAN:</strong> Isi nama pasien saja. DILARANG memasukkan NIK, alamat domisili, atau nomor telepon pasien pada kolom mana pun, termasuk catatan.
        </div>
      </div>

      {error && <div className="alert alert-danger">{error}</div>}

      <div style={{ display: "grid", gap: 18 }}>
        <div className="card">
          <h3 style={{ marginTop: 0 }}>Data Demografi Pasien</h3>
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "end" }}>
            <div style={{ flex: "1 1 260px" }}>
              <label style={{ fontSize: 13, fontWeight: 600 }}>Nama Pasien * (2-100 karakter, tanpa angka)</label>
              <input
                className="input"
                value={namaPasien}
                onChange={(e) => {
                  setNamaPasien(e.target.value);
                  setSelectedPatient(null);
                }}
                placeholder="Nama lengkap pasien"
              />
            </div>
            <div style={{ width: 220 }}>
              <label style={{ fontSize: 13, fontWeight: 600 }}>No. Rekam Medis (opsional)</label>
              <input
                className="input"
                value={noRm}
                onChange={(e) => {
                  setNoRm(e.target.value);
                  setSelectedPatient(null);
                }}
                placeholder="mis. RM-000518"
              />
            </div>
            <button type="button" className="btn btn-primary" onClick={handleSearchPatient}>
              <Search size={15} /> Cari Pasien
            </button>
          </div>

          {searched && (
            <div style={{ marginTop: 14 }}>
              {candidates.length > 0 ? (
                <div className="alert alert-info">
                  <strong>Ditemukan {candidates.length} pasien dengan data serupa:</strong>
                  <div className="table-wrap" style={{ marginTop: 8 }}>
                    <table>
                      <thead>
                        <tr>
                          <th>Nama</th>
                          <th>No. RM</th>
                          <th>Lahir / JK</th>
                          <th>Screening Terakhir</th>
                          <th></th>
                        </tr>
                      </thead>
                      <tbody>
                        {candidates.map((p) => (
                          <tr key={p.patient_id}>
                            <td>{p.nama_pasien}</td>
                            <td>{p.no_rm || "-"}</td>
                            <td>{p.tahun_lahir} / {p.jenis_kelamin}</td>
                            <td>
                              {p.last_screening_date ? (
                                <span style={{ display: "inline-flex", gap: 6, alignItems: "center" }}>
                                  {formatDateTime(p.last_screening_date, faskes?.zona_waktu)} <RiskBadge level={p.last_screening_level} />
                                </span>
                              ) : "-"}
                            </td>
                            <td>
                              <button type="button" className="btn btn-primary" onClick={() => handleSelectCandidate(p)}>
                                {selectedPatient?.patient_id === p.patient_id ? "Terpilih" : "Pilih"}
                              </button>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <button
                    type="button"
                    className="btn"
                    style={{ marginTop: 8 }}
                    onClick={() => {
                      setSelectedPatient(null);
                      setForceNewPatient(true);
                    }}
                  >
                    + Daftarkan sebagai pasien baru
                  </button>
                </div>
              ) : (
                <div className="alert alert-info" style={{ marginTop: 10 }}>
                  Pasien belum terdaftar. Lengkapi tahun lahir dan jenis kelamin di bawah untuk mendaftarkan pasien baru.
                </div>
              )}
            </div>
          )}

          <div className="grid-2" style={{ marginTop: 14 }}>
            <div>
              <label style={{ fontSize: 13, fontWeight: 600 }}>Tahun Lahir *</label>
              <input
                className="input"
                type="number"
                min={1900}
                max={new Date().getFullYear()}
                disabled={Boolean(selectedPatient)}
                value={tahunLahir}
                onChange={(e) => setTahunLahir(e.target.value)}
                placeholder="mis. 1962"
              />
            </div>
            <div>
              <label style={{ fontSize: 13, fontWeight: 600 }}>Jenis Kelamin *</label>
              <select
                className="select"
                disabled={Boolean(selectedPatient)}
                value={jenisKelamin}
                onChange={(e) => setJenisKelamin(e.target.value)}
              >
                <option value="L">Laki-laki (L)</option>
                <option value="P">Perempuan (P)</option>
              </select>
            </div>
          </div>
        </div>

        <div className="card">
          <h3 style={{ marginTop: 0 }}>Riwayat Diabetes Melitus (DM)</h3>
          <div style={{ display: "flex", gap: 10, marginBottom: 14 }}>
            {["ya", "tidak", "tidak_tahu"].map((val) => (
              <button
                key={val}
                type="button"
                className={`btn ${statusDm === val ? "btn-primary" : ""}`}
                onClick={() => setStatusDm(val)}
              >
                {val === "ya" ? "Ya" : val === "tidak" ? "Tidak" : "Tidak Tahu"}
              </button>
            ))}
          </div>

          <div className="grid-3">
            <div>
              <label style={{ fontSize: 13, fontWeight: 600 }}>Lama Menderita DM (tahun)</label>
              <input
                className="input"
                type="number"
                min={0}
                max={100}
                disabled={statusDm !== "ya"}
                value={lamaDmTahun}
                onChange={(e) => setLamaDmTahun(e.target.value)}
                placeholder="mis. 12"
              />
            </div>
            <div>
              <label style={{ fontSize: 13, fontWeight: 600 }}>Gula Darah Terakhir (mg/dL)</label>
              <input
                className="input"
                type="number"
                min={20}
                max={1000}
                value={gulaDarah}
                onChange={(e) => setGulaDarah(e.target.value)}
                placeholder="20 - 1000"
              />
            </div>
            <div>
              <label style={{ fontSize: 13, fontWeight: 600 }}>Jenis Pemeriksaan</label>
              <select className="select" value={jenisGulaDarah} onChange={(e) => setJenisGulaDarah(e.target.value)}>
                <option value="GDS">GDS (Sewaktu)</option>
                <option value="GDP">GDP (Puasa)</option>
              </select>
            </div>
          </div>
        </div>

        <div className="card">
          <h3 style={{ marginTop: 0 }}>Keluhan Gejala Penglihatan</h3>
          <div style={{ display: "grid", gap: 10 }}>
            {KELUHAN_OPTIONS.map((opt) => (
              <label
                key={opt.code}
                style={{
                  display: "flex",
                  gap: 12,
                  alignItems: "flex-start",
                  padding: "10px 12px",
                  borderRadius: 8,
                  border: `1px solid ${keluhan.includes(opt.code) ? "var(--primary)" : "var(--border)"}`,
                  background: opt.urgent ? "#fef2f2" : "#fff",
                  cursor: "pointer",
                }}
              >
                <input
                  type="checkbox"
                  checked={keluhan.includes(opt.code)}
                  onChange={() => toggleKeluhan(opt.code)}
                  style={{ marginTop: 4 }}
                />
                <div>
                  <div style={{ fontWeight: 600, display: "flex", alignItems: "center", gap: 6 }}>
                    {opt.label}
                    {opt.urgent && (
                      <span className="badge badge-darurat">
                        <AlertTriangle size={12} /> Risiko Tinggi / Darurat
                      </span>
                    )}
                  </div>
                  <div style={{ fontSize: 12.5, color: "var(--muted)" }}>{opt.desc}</div>
                </div>
              </label>
            ))}
          </div>

          <div style={{ marginTop: 14 }}>
            <label style={{ fontSize: 13, fontWeight: 600 }}>
              Catatan Petugas (opsional, tanpa data pribadi) — {catatanPetugas.length}/500
            </label>
            <textarea
              className="textarea"
              rows={3}
              maxLength={500}
              value={catatanPetugas}
              onChange={(e) => setCatatanPetugas(e.target.value)}
              placeholder="Tuliskan keluhan penyerta lain (tanpa NIK, alamat, atau nomor telepon)..."
            />
          </div>
        </div>

        <div style={{ display: "flex", justifyContent: "flex-end", gap: 10 }}>
          <button type="button" className="btn" onClick={() => navigate("/")}>Batal</button>
          <button type="button" className="btn" disabled={saving} onClick={() => submitScreening(false)}>
            Simpan Draft
          </button>
          <button type="button" className="btn btn-primary" disabled={saving} onClick={() => submitScreening(true)}>
            {saving ? "Menyimpan..." : "Lanjut ke Foto Fundus ->"}
          </button>
        </div>
      </div>
    </div>
  );
}
