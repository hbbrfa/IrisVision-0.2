import React, { useState } from "react";
import { apiRequest } from "../api/client";

export default function ProfilePage({ user, faskes, onUserUpdated }) {
  const [namaLengkap, setNamaLengkap] = useState(user.nama_lengkap);
  const [noStr, setNoStr] = useState(user.no_str || "");
  const [profileMsg, setProfileMsg] = useState("");
  const [profileErr, setProfileErr] = useState("");

  const [pwdOld, setPwdOld] = useState("");
  const [pwdNew, setPwdNew] = useState("");
  const [pwdConfirm, setPwdConfirm] = useState("");
  const [pwdMsg, setPwdMsg] = useState("");
  const [pwdErr, setPwdErr] = useState("");

  const hasMinLen = pwdNew.length >= 8;
  const hasAlphaNum = /[A-Za-z]/.test(pwdNew) && /\d/.test(pwdNew);
  const isDifferent = pwdNew !== "" && pwdNew !== pwdOld;

  async function handleSaveProfile(e) {
    e.preventDefault();
    setProfileMsg("");
    setProfileErr("");
    try {
      const updated = await apiRequest("/me", {
        method: "PATCH",
        body: JSON.stringify({
          nama_lengkap: namaLengkap,
          no_str: user.role === "dokter" ? noStr || null : null,
        }),
      });
      onUserUpdated(updated);
      setProfileMsg("Profil berhasil diperbarui.");
    } catch (err) {
      setProfileErr(err.message);
    }
  }

  async function handleChangePassword(e) {
    e.preventDefault();
    setPwdMsg("");
    setPwdErr("");
    try {
      const res = await apiRequest("/me/password", {
        method: "PATCH",
        body: JSON.stringify({
          password_lama: pwdOld,
          password_baru: pwdNew,
          konfirmasi_password: pwdConfirm,
        }),
      });
      setPwdMsg(res.message);
      setPwdOld("");
      setPwdNew("");
      setPwdConfirm("");
    } catch (err) {
      setPwdErr(err.message);
    }
  }

  return (
    <div className="grid-2">
      <div className="card">
        <h3 style={{ marginTop: 0 }}>Informasi Akun & Faskes</h3>
        {profileMsg && <div className="alert alert-success">{profileMsg}</div>}
        {profileErr && <div className="alert alert-danger">{profileErr}</div>}

        <form onSubmit={handleSaveProfile} style={{ display: "grid", gap: 12 }}>
          <div>
            <label style={{ fontSize: 13, fontWeight: 600 }}>Nama Lengkap *</label>
            <input className="input" required value={namaLengkap} onChange={(e) => setNamaLengkap(e.target.value)} />
          </div>
          <div>
            <label style={{ fontSize: 13, fontWeight: 600 }}>Email Terdaftar (hanya baca)</label>
            <input className="input" disabled value={user.email} />
          </div>
          <div className="grid-2">
            <div>
              <label style={{ fontSize: 13, fontWeight: 600 }}>Peran (Role)</label>
              <input className="input" disabled value={user.role} />
            </div>
            <div>
              <label style={{ fontSize: 13, fontWeight: 600 }}>Faskes</label>
              <input className="input" disabled value={faskes?.nama_faskes || "-"} />
            </div>
          </div>
          {user.role === "dokter" && (
            <div>
              <label style={{ fontSize: 13, fontWeight: 600 }}>Nomor STR (opsional, dicetak pada surat rujukan)</label>
              <input className="input" value={noStr} onChange={(e) => setNoStr(e.target.value)} placeholder="mis. 31.2.1.100.2.19.123456" />
            </div>
          )}
          <button type="submit" className="btn btn-primary">Simpan Perubahan Profil</button>
        </form>
      </div>

      <div className="card">
        <h3 style={{ marginTop: 0 }}>Perbarui Kata Sandi</h3>
        {pwdMsg && <div className="alert alert-success">{pwdMsg}</div>}
        {pwdErr && <div className="alert alert-danger">{pwdErr}</div>}

        <form onSubmit={handleChangePassword} style={{ display: "grid", gap: 12 }}>
          <div>
            <label style={{ fontSize: 13, fontWeight: 600 }}>Kata Sandi Lama *</label>
            <input className="input" type="password" required value={pwdOld} onChange={(e) => setPwdOld(e.target.value)} />
          </div>
          <div>
            <label style={{ fontSize: 13, fontWeight: 600 }}>Kata Sandi Baru *</label>
            <input className="input" type="password" required value={pwdNew} onChange={(e) => setPwdNew(e.target.value)} />
          </div>
          <div>
            <label style={{ fontSize: 13, fontWeight: 600 }}>Konfirmasi Kata Sandi Baru *</label>
            <input className="input" type="password" required value={pwdConfirm} onChange={(e) => setPwdConfirm(e.target.value)} />
          </div>

          <div style={{ fontSize: 12.5, background: "#f8fafc", padding: 10, borderRadius: 8, border: "1px solid var(--border)" }}>
            <div style={{ fontWeight: 700, marginBottom: 4 }}>Kriteria Kata Sandi:</div>
            <div style={{ color: hasMinLen ? "var(--success)" : "var(--muted)" }}>{hasMinLen ? "✓" : "○"} Minimal 8 karakter</div>
            <div style={{ color: hasAlphaNum ? "var(--success)" : "var(--muted)" }}>{hasAlphaNum ? "✓" : "○"} Mengandung kombinasi huruf dan angka</div>
            <div style={{ color: isDifferent ? "var(--success)" : "var(--muted)" }}>{isDifferent ? "✓" : "○"} Berbeda dari kata sandi lama</div>
          </div>

          <button type="submit" className="btn btn-primary">Simpan Kata Sandi</button>
        </form>
      </div>
    </div>
  );
}
