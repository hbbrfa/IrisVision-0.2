# Traceability Matrix — SRS IrisVision AI v2.1

| ID SRS | Kebutuhan | Implementasi (Backend / Frontend / DB) | Verifikasi / Pengujian |
| :--- | :--- | :--- | :--- |
| `FR-AUTH-01` | Setup awal sekali (Faskes + Admin pertama) | `POST /api/setup` (`routers/auth.py`), `LoginPage.jsx` | `test_api_e2e.py` (201 pertama, 403 kedua) |
| `FR-AUTH-02..05` | Login bcrypt, JWT 8 jam, rate limit 5x/15m | `security.py`, `routers/auth.py` | `test_api_e2e.py` |
| `FR-AUTH-06`, `FR-ADM-09` | RBAC & Admin diblokir dari data klinis | `require_roles(...)` di semua router | `test_api_e2e.py` (Admin -> 403 pada `/api/patients` & `/api/screenings`) |
| `FR-ADM-01..08` | Kelola user, proteksi admin terakhir, log append-only | `routers/admin.py`, `db/init.sql` (`REVOKE UPDATE, DELETE`) | `AdminFaskesPage.jsx`, `ActivityLogsPage.jsx` |
| `FR-PAS-01..09` | Cari pasien, validasi tanpa NIK/HP, log netral | `routers/patients.py`, `schemas.py`, `ScreeningStep1Page.jsx` | `test_api_e2e.py` (cek `activity_logs` tanpa nama pasien) |
| `FR-IMG-01..06` | Upload OD/OS, magic bytes, 10MB, strip EXIF, SHA-256 | `services/image_service.py`, `routers/screenings.py` | `test_api_e2e.py` (415 invalid, EXIF length == 0, low-res warning) |
| `FR-AI-01..08` | MobileNetV2 from scratch + Grad-CAM + timeout 30s | `services/ai_service.py`, `experiments/mobilenetv2_scratch/` | `evaluate_mobilenetv2.py` (85.65% acc, 172ms CPU), `test_api_e2e.py` |
| `FR-TRI-01..06` | Aturan triase T-1 s.d. T-5 terpusat | `services/triage.py` (`TriageEngine`) | `test_triage.py` (6/6 skenario T-1..T-5 lulus) |
| `FR-REV-01..11` | Verifikasi dokter, wajib alasan jika ubah, PDF A4 + disclaimer | `routers/screenings.py`, `services/pdf_service.py`, `UI-05`, `UI-06` | `test_api_e2e.py` (403 Petugas, 422 tanpa alasan, 409 PDF pre-review, `%PDF`) |
| `FR-HIS-01..06` | Antrian prioritas & ekspor CSV khusus Dokter | `GET /api/screenings`, `GET /api/screenings/export.csv`, `QueuePage.jsx` | `test_api_e2e.py` (403 Petugas, 200 Dokter) |
