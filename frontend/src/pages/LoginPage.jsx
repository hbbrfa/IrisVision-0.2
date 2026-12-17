import React, { useState } from "react";
import { Eye, EyeOff, ShieldAlert } from "lucide-react";
import { apiRequest } from "../api/client";

export default function LoginPage({ faskes, onLoginSuccess, onSetupComplete }) {
  const setupRequired = Boolean(faskes?.setup_required);
  const [showPwd, setShowPwd] = useState(false);
  const [showForgotInfo, setShowForgotInfo] = useState(false);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  // Login form state
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");

  // Setup form state
  const [namaFaskes, setNamaFaskes] = useState("");
  const [jenisFaskes, setJenisFaskes] = useState("puskesmas");
  const [alamat, setAlamat] = useState("");
  const [namaAdmin, setNamaAdmin] = useState("");
  const [setupEmail, setSetupEmail] = useState("");
  const [setupPwd, setSetupPwd] = useState("");
  const [setupConfirm, setSetupConfirm] = useState("");

  async function handleLogin(e) {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const data = await apiRequest("/auth/login", {
        method: "POST",
        body: JSON.stringify({ email, password }),
      });
      onLoginSuccess(data.user);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleSetup(e) {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      await apiRequest("/setup", {
        method: "POST",
        body: JSON.stringify({
          nama_faskes: namaFaskes,
          jenis_faskes: jenisFaskes,
          alamat: alamat || null,
          nama_admin: namaAdmin,
          email: setupEmail,
          password: setupPwd,
          konfirmasi_password: setupConfirm,
        }),
      });
      await onSetupComplete();
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ minHeight: "100vh", display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", background: "var(--bg)" }}>
      <div style={{ background: "linear-gradient(135deg, #0f766e 0%, #115e59 100%)", color: "#fff", padding: "48px 40px", display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
        <div>
          <div style={{ fontSize: 13, fontWeight: 700, letterSpacing: "0.08em", opacity: 0.85, textTransform: "uppercase" }}>
            IrisVision AI — CDSS v2.1
          </div>
          <h1 style={{ fontSize: 34, marginTop: 12, marginBottom: 14 }}>
            {setupRequired ? "Setup Awal Faskes" : "Selamat Datang, Rekan Klinis"}
          </h1>
          <p style={{ fontSize: 15, opacity: 0.9, maxWidth: 460 }}>
            Sistem pendukung keputusan skrining dan triase penyakit mata berbasis citra fundus retina (Normal, Katarak, Diabetic Retinopathy, Glaukoma) dengan explainability Grad-CAM.
          </p>
        </div>

        <div style={{ background: "rgba(255,255,255,0.12)", borderRadius: 10, padding: 14, fontSize: 13, display: "flex", gap: 10, alignItems: "flex-start" }}>
          <ShieldAlert size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Purwarupa Edukatif — Bukan Alat Diagnosis Klinis.</strong> Alat ini memberikan bantuan inferensi machine learning, bukan diagnosis medis final.
          </div>
        </div>
      </div>

      <div style={{ display: "flex", alignItems: "center", justifyContent: "center", padding: 28 }}>
        <div className="card" style={{ width: "100%", maxWidth: 440, padding: 28 }}>
          <div style={{ marginBottom: 18 }}>
            <div style={{ fontSize: 12, fontWeight: 700, color: "var(--primary)", textTransform: "uppercase" }}>
              {faskes?.nama_faskes || "Instalasi Baru"}
            </div>
            <h2 style={{ margin: "4px 0 0", fontSize: 22 }}>
              {setupRequired ? "Konfigurasi Faskes & Admin Pertama" : "Masuk Akun"}
            </h2>
          </div>

          {error && <div className="alert alert-danger">{error}</div>}

          {setupRequired ? (
            <form onSubmit={handleSetup} style={{ display: "grid", gap: 12 }}>
              <div>
                <label style={{ fontSize: 13, fontWeight: 600 }}>Nama Faskes *</label>
                <input className="input" required value={namaFaskes} onChange={(e) => setNamaFaskes(e.target.value)} placeholder="mis. Puskesmas Gondokusuman" />
              </div>
              <div>
                <label style={{ fontSize: 13, fontWeight: 600 }}>Jenis Faskes *</label>
                <select className="select" value={jenisFaskes} onChange={(e) => setJenisFaskes(e.target.value)}>
                  <option value="puskesmas">Puskesmas</option>
                  <option value="klinik">Klinik</option>
                  <option value="rumah_sakit">Rumah Sakit</option>
                </select>
              </div>
              <div>
                <label style={{ fontSize: 13, fontWeight: 600 }}>Alamat Faskes (opsional)</label>
                <input className="input" value={alamat} onChange={(e) => setAlamat(e.target.value)} placeholder="Alamat singkat faskes" />
              </div>
              <hr style={{ border: "none", borderTop: "1px solid var(--border)", margin: "4px 0" }} />
              <div>
                <label style={{ fontSize: 13, fontWeight: 600 }}>Nama Admin Faskes *</label>
                <input className="input" required value={namaAdmin} onChange={(e) => setNamaAdmin(e.target.value)} placeholder="Nama lengkap admin" />
              </div>
              <div>
                <label style={{ fontSize: 13, fontWeight: 600 }}>Email Admin *</label>
                <input className="input" type="email" required value={setupEmail} onChange={(e) => setSetupEmail(e.target.value)} placeholder="admin@faskes.go.id" />
              </div>
              <div>
                <label style={{ fontSize: 13, fontWeight: 600 }}>Kata Sandi * (min. 8 karakter, huruf & angka)</label>
                <input className="input" type="password" required value={setupPwd} onChange={(e) => setSetupPwd(e.target.value)} />
              </div>
              <div>
                <label style={{ fontSize: 13, fontWeight: 600 }}>Konfirmasi Kata Sandi *</label>
                <input className="input" type="password" required value={setupConfirm} onChange={(e) => setSetupConfirm(e.target.value)} />
              </div>
              <button type="submit" className="btn btn-primary" disabled={loading} style={{ marginTop: 6, width: "100%" }}>
                {loading ? "Menyimpan..." : "Simpan dan Mulai"}
              </button>
            </form>
          ) : (
            <form onSubmit={handleLogin} style={{ display: "grid", gap: 14 }}>
              <div>
                <label style={{ fontSize: 13, fontWeight: 600 }}>Email Faskes Terdaftar *</label>
                <input className="input" type="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="nama@faskes.go.id" />
              </div>
              <div>
                <label style={{ fontSize: 13, fontWeight: 600 }}>Kata Sandi *</label>
                <div style={{ position: "relative" }}>
                  <input
                    className="input"
                    type={showPwd ? "text" : "password"}
                    required
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder="Masukkan kata sandi"
                    style={{ paddingRight: 40 }}
                  />
                  <button
                    type="button"
                    onClick={() => setShowPwd(!showPwd)}
                    style={{ position: "absolute", right: 10, top: "50%", transform: "translateY(-50%)", background: "none", border: "none", cursor: "pointer", color: "var(--muted)" }}
                  >
                    {showPwd ? <EyeOff size={17} /> : <Eye size={17} />}
                  </button>
                </div>
              </div>

              <button type="submit" className="btn btn-primary" disabled={loading} style={{ width: "100%" }}>
                {loading ? "Memverifikasi..." : "Masuk"}
              </button>

              <div style={{ textAlign: "center" }}>
                <button
                  type="button"
                  onClick={() => setShowForgotInfo(!showForgotInfo)}
                  style={{ background: "none", border: "none", color: "var(--primary)", fontSize: 13, cursor: "pointer", textDecoration: "underline" }}
                >
                  Lupa kata sandi?
                </button>
                {showForgotInfo && (
                  <div className="alert alert-info" style={{ marginTop: 10, textAlign: "left" }}>
                    Hubungi Admin Faskes Anda untuk melakukan reset kata sandi akun.
                  </div>
                )}
              </div>
            </form>
          )}
        </div>
      </div>
    </div>
  );
}
