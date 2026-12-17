import React from "react";
import { NavLink, useNavigate } from "react-router-dom";
import {
  Activity,
  ClipboardList,
  LogOut,
  PlusCircle,
  Settings,
  User as UserIcon,
} from "lucide-react";
import { apiRequest } from "../api/client";

export default function Layout({ user, faskes, title, onLogout, children }) {
  const navigate = useNavigate();

  async function handleLogout() {
    try {
      await apiRequest("/auth/logout", { method: "POST" });
    } catch {
      // ignore
    }
    onLogout();
    navigate("/login");
  }

  const isClinical = user.role === "petugas" || user.role === "dokter";
  const isAdmin = user.role === "admin";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <div className="brand-icon">IV</div>
          <div>
            <div style={{ fontWeight: 700, fontSize: 15 }}>IrisVision AI</div>
            <div style={{ fontSize: 11, color: "var(--muted)" }}>CDSS v2.1 Ocular</div>
          </div>
        </div>

        {isClinical && (
          <NavLink to="/screenings/new" className="nav-cta">
            <PlusCircle size={17} /> Screening Baru
          </NavLink>
        )}

        <div className="nav-section-label">
          {isAdmin ? "Manajemen & Sistem" : "Klinis & Layanan"}
        </div>

        {isClinical && (
          <NavLink to="/" end className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
            <ClipboardList size={17} /> Antrian & Riwayat
          </NavLink>
        )}

        {isAdmin && (
          <>
            <NavLink to="/admin" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
              <Settings size={17} /> Administrasi Faskes
            </NavLink>
            <NavLink to="/admin/logs" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
              <Activity size={17} /> Log Aktivitas
            </NavLink>
          </>
        )}

        <NavLink to="/profile" className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
          <UserIcon size={17} /> Profil Saya
        </NavLink>

        <div style={{ marginTop: "auto", paddingTop: 14, borderTop: "1px solid var(--border)", fontSize: 12, color: "var(--muted)" }}>
          <div>Model AI: MobileNetV2</div>
          <div style={{ color: "var(--primary)", fontWeight: 600 }}>From-Scratch v1.0.0</div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div>
            <div style={{ fontSize: 12, color: "var(--muted)" }}>
              {faskes?.nama_faskes || "Faskes IrisVision"}
            </div>
            <div style={{ fontWeight: 700, fontSize: 17 }}>{title}</div>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <div style={{ textAlign: "right" }}>
              <div style={{ fontSize: 13.5, fontWeight: 600 }}>{user.nama_lengkap}</div>
              <div style={{ fontSize: 11, color: "var(--primary)", fontWeight: 700, textTransform: "uppercase" }}>
                {user.role === "admin" ? "Admin Faskes" : user.role}
              </div>
            </div>
            <button type="button" className="btn" onClick={handleLogout}>
              <LogOut size={15} /> Keluar
            </button>
          </div>
        </header>

        <main className="content-wrap">{children}</main>
      </div>
    </div>
  );
}
