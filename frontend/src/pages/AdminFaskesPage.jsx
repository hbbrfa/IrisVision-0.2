import React, { useEffect, useState } from "react";
import { Plus, ShieldAlert } from "lucide-react";
import { apiRequest } from "../api/client";

export default function AdminFaskesPage({ user, onFaskesUpdated }) {
  const [tab, setTab] = useState("users");
  const [users, setUsers] = useState([]);
  const [search, setSearch] = useState("");
  const [roleFilter, setRoleFilter] = useState("");
  const [showAddModal, setShowAddModal] = useState(false);

  const [newNama, setNewNama] = useState("");
  const [newEmail, setNewEmail] = useState("");
  const [newRole, setNewRole] = useState("petugas");
  const [newPwd, setNewPwd] = useState("");

  const [faskesForm, setFaskesForm] = useState({
    nama_faskes: "",
    jenis_faskes: "puskesmas",
    alamat: "",
    rs_rujukan: "",
    ambang_confidence: 0.5,
    zona_waktu: "Asia/Jakarta",
  });

  const [msg, setMsg] = useState("");
  const [err, setErr] = useState("");

  async function loadUsers() {
    const params = new URLSearchParams();
    if (search.trim()) params.set("q", search.trim());
    if (roleFilter) params.set("role", roleFilter);
    const list = await apiRequest(`/admin/users?${params.toString()}`);
    setUsers(list);
  }

  async function loadFaskes() {
    const f = await apiRequest("/admin/faskes");
    setFaskesForm({
      nama_faskes: f.nama_faskes || "",
      jenis_faskes: f.jenis_faskes || "puskesmas",
      alamat: f.alamat || "",
      rs_rujukan: f.rs_rujukan || "",
      ambang_confidence: f.ambang_confidence ?? 0.5,
      zona_waktu: f.zona_waktu || "Asia/Jakarta",
    });
  }

  useEffect(() => {
    loadUsers().catch((e) => setErr(e.message));
    loadFaskes().catch((e) => setErr(e.message));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleCreateUser(e) {
    e.preventDefault();
    setErr("");
    setMsg("");
    try {
      await apiRequest("/admin/users", {
        method: "POST",
        body: JSON.stringify({
          nama_lengkap: newNama,
          email: newEmail,
          role: newRole,
          password_sementara: newPwd,
        }),
      });
      setShowAddModal(false);
      setNewNama("");
      setNewEmail("");
      setNewPwd("");
      setMsg("Pengguna baru berhasil ditambahkan.");
      await loadUsers();
    } catch (e2) {
      setErr(e2.message);
    }
  }

  async function handleToggleStatus(target) {
    setErr("");
    setMsg("");
    try {
      const nextStatus = target.status === "aktif" ? "nonaktif" : "aktif";
      await apiRequest(`/admin/users/${target.user_id}`, {
        method: "PATCH",
        body: JSON.stringify({ status: nextStatus }),
      });
      setMsg(`Status akun ${target.nama_lengkap} diubah menjadi ${nextStatus}.`);
      await loadUsers();
    } catch (e2) {
      setErr(e2.message);
    }
  }

  async function handleSaveFaskes(e) {
    e.preventDefault();
    setErr("");
    setMsg("");
    try {
      const updated = await apiRequest("/admin/faskes", {
        method: "PUT",
        body: JSON.stringify({
          ...faskesForm,
          ambang_confidence: Number(faskesForm.ambang_confidence),
        }),
      });
      setMsg("Pengaturan Faskes berhasil disimpan.");
      onFaskesUpdated(updated);
    } catch (e2) {
      setErr(e2.message);
    }
  }

  const activeAdminCount = users.filter((u) => u.role === "admin" && u.status === "aktif").length;

  return (
    <div style={{ display: "grid", gap: 16 }}>
      <div className="alert alert-info" style={{ display: "flex", gap: 10, alignItems: "center", marginBottom: 0 }}>
        <ShieldAlert size={18} />
        <div>
          <strong>Pembatasan Hak Akses Privasi:</strong> Admin Faskes hanya mengelola akun dan pengaturan sistem; tidak dapat mengakses nama pasien, rekam klinis, atau citra fundus.
        </div>
      </div>

      <div style={{ display: "flex", gap: 10 }}>
        <button type="button" className={`btn ${tab === "users" ? "btn-primary" : ""}`} onClick={() => setTab("users")}>
          Manajemen Pengguna ({users.length})
        </button>
        <button type="button" className={`btn ${tab === "faskes" ? "btn-primary" : ""}`} onClick={() => setTab("faskes")}>
          Pengaturan Faskes & Rujukan
        </button>
      </div>

      {msg && <div className="alert alert-success">{msg}</div>}
      {err && <div className="alert alert-danger">{err}</div>}

      {tab === "users" ? (
        <div className="card">
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 14 }}>
            <input
              className="input"
              style={{ flex: "1 1 220px" }}
              placeholder="Cari nama atau email..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <select className="select" style={{ width: 160 }} value={roleFilter} onChange={(e) => setRoleFilter(e.target.value)}>
              <option value="">Semua Peran</option>
              <option value="admin">Admin Faskes</option>
              <option value="dokter">Dokter</option>
              <option value="petugas">Petugas</option>
            </select>
            <button type="button" className="btn" onClick={loadUsers}>Cari</button>
            <button type="button" className="btn btn-primary" onClick={() => setShowAddModal(true)}>
              <Plus size={15} /> + Tambah Pengguna
            </button>
          </div>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Nama Pengguna</th>
                  <th>Email</th>
                  <th>Peran</th>
                  <th>Status</th>
                  <th>Aksi</th>
                </tr>
              </thead>
              <tbody>
                {users.map((u) => {
                  const isLastActiveAdmin = u.role === "admin" && u.status === "aktif" && activeAdminCount <= 1;
                  return (
                    <tr key={u.user_id}>
                      <td>
                        <strong>{u.nama_lengkap}</strong>
                        {u.user_id === user.user_id && <span style={{ marginLeft: 6, fontSize: 11, color: "var(--primary)" }}>(Anda)</span>}
                      </td>
                      <td>{u.email}</td>
                      <td style={{ textTransform: "uppercase", fontWeight: 600 }}>{u.role}</td>
                      <td>
                        <span className={`badge ${u.status === "aktif" ? "badge-rendah" : "badge-neutral"}`}>{u.status}</span>
                      </td>
                      <td>
                        <button
                          type="button"
                          className="btn"
                          disabled={isLastActiveAdmin}
                          title={isLastActiveAdmin ? "Admin aktif terakhir tidak dapat dinonaktifkan" : ""}
                          onClick={() => handleToggleStatus(u)}
                        >
                          {u.status === "aktif" ? "Nonaktifkan" : "Aktifkan"}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {showAddModal && (
            <div style={{ position: "fixed", inset: 0, background: "rgba(15,23,42,0.5)", display: "flex", alignItems: "center", justifyContent: "center", zIndex: 50 }}>
              <div className="card" style={{ width: "100%", maxWidth: 420 }}>
                <h3 style={{ marginTop: 0 }}>Tambah Pengguna Baru</h3>
                <form onSubmit={handleCreateUser} style={{ display: "grid", gap: 10 }}>
                  <input className="input" required placeholder="Nama Lengkap" value={newNama} onChange={(e) => setNewNama(e.target.value)} />
                  <input className="input" type="email" required placeholder="Email" value={newEmail} onChange={(e) => setNewEmail(e.target.value)} />
                  <select className="select" value={newRole} onChange={(e) => setNewRole(e.target.value)}>
                    <option value="petugas">Petugas</option>
                    <option value="dokter">Dokter</option>
                    <option value="admin">Admin Faskes</option>
                  </select>
                  <input className="input" type="password" required placeholder="Kata sandi sementara (min 8 kar, huruf+angka)" value={newPwd} onChange={(e) => setNewPwd(e.target.value)} />
                  <div style={{ display: "flex", gap: 8, justifyContent: "flex-end", marginTop: 6 }}>
                    <button type="button" className="btn" onClick={() => setShowAddModal(false)}>Batal</button>
                    <button type="submit" className="btn btn-primary">Simpan</button>
                  </div>
                </form>
              </div>
            </div>
          )}
        </div>
      ) : (
        <form className="card" onSubmit={handleSaveFaskes} style={{ display: "grid", gap: 12, maxWidth: 680 }}>
          <div>
            <label style={{ fontSize: 13, fontWeight: 600 }}>Nama Faskes *</label>
            <input className="input" required value={faskesForm.nama_faskes} onChange={(e) => setFaskesForm({ ...faskesForm, nama_faskes: e.target.value })} />
          </div>
          <div className="grid-2">
            <div>
              <label style={{ fontSize: 13, fontWeight: 600 }}>Jenis Faskes</label>
              <select className="select" value={faskesForm.jenis_faskes} onChange={(e) => setFaskesForm({ ...faskesForm, jenis_faskes: e.target.value })}>
                <option value="puskesmas">Puskesmas</option>
                <option value="klinik">Klinik</option>
                <option value="rumah_sakit">Rumah Sakit</option>
              </select>
            </div>
            <div>
              <label style={{ fontSize: 13, fontWeight: 600 }}>Zona Waktu</label>
              <select className="select" value={faskesForm.zona_waktu} onChange={(e) => setFaskesForm({ ...faskesForm, zona_waktu: e.target.value })}>
                <option value="Asia/Jakarta">Asia/Jakarta (WIB)</option>
                <option value="Asia/Makassar">Asia/Makassar (WITA)</option>
                <option value="Asia/Jayapura">Asia/Jayapura (WIT)</option>
              </select>
            </div>
          </div>
          <div>
            <label style={{ fontSize: 13, fontWeight: 600 }}>Alamat Singkat</label>
            <input className="input" value={faskesForm.alamat} onChange={(e) => setFaskesForm({ ...faskesForm, alamat: e.target.value })} />
          </div>
          <div>
            <label style={{ fontSize: 13, fontWeight: 600 }}>Ambang Confidence Minimum (0.30 - 0.90)</label>
            <input
              className="input"
              type="number"
              step="0.05"
              min="0.30"
              max="0.90"
              value={faskesForm.ambang_confidence}
              onChange={(e) => setFaskesForm({ ...faskesForm, ambang_confidence: e.target.value })}
            />
          </div>
          <div>
            <label style={{ fontSize: 13, fontWeight: 600 }}>Daftar RS Rujukan (satu RS per baris)</label>
            <textarea
              className="textarea"
              rows={4}
              value={faskesForm.rs_rujukan}
              onChange={(e) => setFaskesForm({ ...faskesForm, rs_rujukan: e.target.value })}
              placeholder={"RSUD Kota\nRSUP Dr. Kariadi"}
            />
          </div>
          <div>
            <button type="submit" className="btn btn-primary">Simpan Pengaturan</button>
          </div>
        </form>
      )}
    </div>
  );
}
