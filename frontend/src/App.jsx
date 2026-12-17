import React, { useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { apiRequest } from "./api/client";
import Layout from "./components/Layout";
import ActivityLogsPage from "./pages/ActivityLogsPage";
import AdminFaskesPage from "./pages/AdminFaskesPage";
import LoginPage from "./pages/LoginPage";
import ProfilePage from "./pages/ProfilePage";
import QueuePage from "./pages/QueuePage";
import ReferralPreviewPage from "./pages/ReferralPreviewPage";
import ScreeningStep1Page from "./pages/ScreeningStep1Page";
import ScreeningStep2Page from "./pages/ScreeningStep2Page";
import ScreeningSummaryPage from "./pages/ScreeningSummaryPage";

export default function App() {
  const [faskes, setFaskes] = useState(null);
  const [user, setUser] = useState(null);
  const [booting, setBooting] = useState(true);

  async function refreshBootstrap() {
    try {
      const f = await apiRequest("/faskes");
      setFaskes(f);
    } catch {
      setFaskes({ setup_required: false, nama_faskes: "IrisVision AI", zona_waktu: "Asia/Jakarta" });
    }
    try {
      const me = await apiRequest("/me");
      setUser(me);
    } catch {
      setUser(null);
    }
    setBooting(false);
  }

  useEffect(() => {
    refreshBootstrap();
  }, []);

  if (booting) {
    return <div style={{ padding: 40, textAlign: "center" }}>Memuat IrisVision AI...</div>;
  }

  if (!user) {
    return (
      <BrowserRouter>
        <Routes>
          <Route
            path="*"
            element={
              <LoginPage
                faskes={faskes}
                onLoginSuccess={(u) => setUser(u)}
                onSetupComplete={refreshBootstrap}
              />
            }
          />
        </Routes>
      </BrowserRouter>
    );
  }

  const isAdmin = user.role === "admin";
  const isClinical = user.role === "petugas" || user.role === "dokter";

  return (
    <BrowserRouter>
      <Routes>
        {isClinical && (
          <>
            <Route
              path="/"
              element={
                <Layout user={user} faskes={faskes} title="Antrian & Riwayat Screening" onLogout={() => setUser(null)}>
                  <QueuePage user={user} faskes={faskes} />
                </Layout>
              }
            />
            <Route
              path="/screenings/new"
              element={
                <Layout user={user} faskes={faskes} title="Screening Baru — Pasien & Anamnesis" onLogout={() => setUser(null)}>
                  <ScreeningStep1Page faskes={faskes} />
                </Layout>
              }
            />
            <Route
              path="/screenings/:id/upload"
              element={
                <Layout user={user} faskes={faskes} title="Screening Baru — Foto Fundus & Analisis" onLogout={() => setUser(null)}>
                  <ScreeningStep2Page />
                </Layout>
              }
            />
            <Route
              path="/screenings/:id"
              element={
                <Layout user={user} faskes={faskes} title="Ringkasan Pasien & Verifikasi Dokter" onLogout={() => setUser(null)}>
                  <ScreeningSummaryPage user={user} faskes={faskes} />
                </Layout>
              }
            />
            <Route
              path="/screenings/:id/referral"
              element={
                <Layout user={user} faskes={faskes} title="Pratinjau Surat Rujukan & Ringkasan" onLogout={() => setUser(null)}>
                  <ReferralPreviewPage faskes={faskes} />
                </Layout>
              }
            />
          </>
        )}

        {isAdmin && (
          <>
            <Route
              path="/admin"
              element={
                <Layout user={user} faskes={faskes} title="Administrasi Faskes" onLogout={() => setUser(null)}>
                  <AdminFaskesPage user={user} onFaskesUpdated={(f) => setFaskes({ ...faskes, ...f })} />
                </Layout>
              }
            />
            <Route
              path="/admin/logs"
              element={
                <Layout user={user} faskes={faskes} title="Log Aktivitas Sistem" onLogout={() => setUser(null)}>
                  <ActivityLogsPage faskes={faskes} />
                </Layout>
              }
            />
          </>
        )}

        <Route
          path="/profile"
          element={
            <Layout user={user} faskes={faskes} title="Profil Pengguna & Keamanan Akun" onLogout={() => setUser(null)}>
              <ProfilePage user={user} faskes={faskes} onUserUpdated={(u) => setUser(u)} />
            </Layout>
          }
        />

        <Route path="*" element={<Navigate to={isAdmin ? "/admin" : "/"} replace />} />
      </Routes>
    </BrowserRouter>
  );
}
