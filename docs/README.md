# IrisVision AI v2.1 — Dokumentasi Proyek

Kumpulan dokumentasi teknis dan panduan operasional **IrisVision AI v2.1** yang disatukan ke dalam satu file dengan pembagian per bab.

## Daftar Isi

1. [Instalasi & Konfigurasi](#1-panduan-instalasi--konfigurasi-irisvision-ai-v21)
2. [Panduan Pengguna (Per Role)](#2-panduan-pengguna-irisvision-ai-v21-per-role)
3. [Dokumentasi Skema Database](#3-dokumentasi-skema-database-postgresql-14-srs-v21)
4. [Backup & Restore](#4-panduan-backup--restore-database-dan-berkas-citra)
5. [Traceability Matrix (SRS v2.1)](#5-traceability-matrix--srs-irisvision-ai-v21)

---

## 1. Panduan Instalasi & Konfigurasi IrisVision AI v2.1

### 1.1 Prasyarat Sistem
- **Server Faskes:** PC/Server (Linux Ubuntu LTS disarankan, atau Windows) dengan minimal 4 vCPU, 8 GB RAM (GPU tidak wajib untuk inferensi).
- **Perangkat Lunak (Mode Docker Compose — Direkomendasikan):**
  - Docker Engine 24+ & Docker Compose v2+.
- **Perangkat Lunak (Mode Lokal Tanpa Docker):**
  - Python 3.12 / 3.13
  - Node.js 20+ / 24+
  - PostgreSQL 14+

### 1.2 Konfigurasi Lingkungan (`.env`)
Salin berkas `.env.example` menjadi `.env` di root proyek:
```bash
cp .env.example .env
```
Ubah nilai sensitif pada `.env` (jangan pernah meng-commit `.env` ke Git):
- `POSTGRES_PASSWORD`: kata sandi superuser PostgreSQL.
- `APP_DB_PASSWORD`: kata sandi role `irisvision_app`.
- `JWT_SECRET_KEY`: kunci acak minimal 64 karakter.
- `COOKIE_SECURE`: set `true` jika diakses melalui HTTPS (disarankan di produksi/LAN Faskes).
- `WEB_PORT`: port web UI (default `8080`).

### 1.3 Menjalankan dengan Docker Compose (3 Container: `db`, `api`, `web`)
1. Pastikan checkpoint model AI berada di `experiments/mobilenetv2_scratch/outputs/best_mobilenetv2.pt`.
2. Jalankan seluruh layanan:
   ```bash
   docker compose up -d --build
   ```
3. Periksa status kesehatan sistem (`OR-03`):
   ```bash
   curl http://localhost:8080/health
   ```
   Output sehat: `{"status":"ok","api":"ok","database":"ok","ai_model":"ok"}`.
4. Buka browser ke `http://localhost:8080`. Pada akses pertama kali, halaman **Setup Awal Faskes** akan muncul untuk membuat profil Faskes dan akun Admin pertama.

### 1.4 Menjalankan secara Lokal (Development)
1. **Database PostgreSQL:** Buat database `irisvision` dan jalankan `db/init.sql`.
2. **Backend FastAPI:**
   ```bash
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000
   ```
3. **Frontend React + Vite:**
   ```bash
   cd frontend && npm install && npm run dev
   ```
   Akses UI di `http://localhost:5173` (proxy `/api` dan `/health` otomatis diteruskan ke port `8000`).

---

## 2. Panduan Pengguna IrisVision AI v2.1 (Per Role)

> **Disclaimer Regulasi:** IrisVision AI adalah purwarupa edukatif dan alat bantu keputusan klinis (CDSS), **bukan** alat diagnosis medis final.

### 2.1 Setup Awal & Login (Semua Role)
1. Saat sistem baru diinstal dan belum ada akun, buka aplikasi untuk mengisi **Setup Awal Faskes** (nama Faskes, jenis Faskes, alamat opsional, dan akun Admin Faskes pertama). Setelah selesai, halaman setup otomatis ditutup.
2. Masuk menggunakan **Email** dan **Kata Sandi** yang terdaftar (sesi berlaku 8 jam).
3. Menu **Profil Saya** tersedia untuk mengubah nama lengkap, No. STR (khusus Dokter), dan memperbarui kata sandi.

### 2.2 Role: Petugas (Perawat / Staf Poli)
- **Antrian & Riwayat:** Melihat daftar screening dengan prioritas kasus **Darurat** di bagian paling atas.
- **Screening Baru (Langkah 1 — Pasien & Anamnesis):**
  1. Masukkan nama pasien (dan No. RM bila ada), lalu klik **Cari Pasien** untuk mencegah duplikasi atau penggabungan pasien bernama sama.
  2. **Privasi:** Dilarang memasukkan NIK, alamat, atau nomor telepon pada kolom mana pun.
  3. Isi riwayat Diabetes Melitus, gula darah terakhir (opsional), dan keluhan mata.
- **Screening Baru (Langkah 2 — Foto Fundus & Analisis):**
  1. Unggah foto fundus mata kanan (`OD`) dan/atau mata kiri (`OS`) berformat JPEG/PNG (maks. 10 MB).
  2. Klik **Analisis Sekarang** untuk menjalankan inferensi MobileNetV2, peta perhatian Grad-CAM, dan aturan triase otomatis (`T-1` s.d. `T-5`).
- **Ringkasan & Cetak Surat Rujukan:** Petugas dapat melihat ringkasan dalam mode baca dan mengunduh/mencetak **Surat Rujukan PDF** setelah hasil diverifikasi oleh Dokter.

### 2.3 Role: Dokter
- Memiliki seluruh hak akses Petugas, ditambah:
  1. **Verifikasi Klinis:** Pada halaman Ringkasan Pasien, Dokter meninjau foto fundus, toggle heatmap Grad-CAM, probabilitas 4 kelas AI, anamnesis, dan alasan triase otomatis.
  2. Pilih **Setuju** atau **Ubah Level** (wajib mengisi catatan alasan jika level final berbeda dari triase otomatis), pilih rekomendasi tindak lanjut & RS tujuan, lalu klik **Simpan Verifikasi**.
  3. **Ekspor CSV:** Pada halaman Antrian & Riwayat, Dokter dapat menekan **Export CSV** untuk mengunduh riwayat screening sesuai filter aktif (maks. 5.000 baris).

### 2.4 Role: Admin Faskes
- **Pembatasan Privasi:** Admin Faskes **tidak dapat** mengakses nama pasien, anamnesis, foto fundus, maupun hasil AI.
- **Administrasi Faskes:**
  - Tab **Manajemen Pengguna:** Menambah akun (`admin`, `petugas`, `dokter`), mengubah role/status aktif-nonaktif, dan reset kata sandi. Admin aktif terakhir tidak dapat dinonaktifkan.
  - Tab **Pengaturan Faskes & Rujukan:** Mengubah nama/jenis/alamat Faskes, daftar RS rujukan, ambang confidence (`0.30–0.90`), dan zona waktu (`WIB/WITA/WIT`).
- **Log Aktivitas:** Memantau rekaman audit *append-only* dengan filter tanggal, aksi, dan hasil (tanpa fitur ubah/hapus).

---

## 3. Dokumentasi Skema Database PostgreSQL 14+ (SRS v2.1)

Skema lengkap didefinisikan pada `db/init.sql` dengan **8 tabel utama** dan seluruh primary key bertipe `UUID`.

| No | Tabel | Deskripsi & Aturan Kunci |
| :--- | :--- | :--- |
| 1 | `users` | Akun pengguna (`admin`, `petugas`, `dokter`), `email` unik, `password_hash` bcrypt, `status` (`aktif`/`nonaktif`), `no_str` opsional. |
| 2 | `faskes_profile` | Satu baris konfigurasi Faskes (`nama_faskes`, `jenis_faskes`, `rs_rujukan`, `ambang_confidence` 0.30–0.90, `zona_waktu`). |
| 3 | `patients` | Data minimal pasien: `nama_pasien` (2–100 karakter), `no_rm` (partial unique index `WHERE no_rm IS NOT NULL`), `tahun_lahir`, `jenis_kelamin`. Tanpa NIK/alamat/telepon. |
| 4 | `screenings` | Transaksi screening: relasi ke `patients` dan `users`, `status` (`draft`/`menunggu_dokter`/`selesai`), data anamnesis DM & `keluhan` (`TEXT[]`), `triase_otomatis`, `alasan_triase`. |
| 5 | `fundus_images` | Metadata foto fundus (`OD`/`OS` unik per `screening_id`), `file_path` lokal non-publik, `sha256`, `format` (`JPEG`/`PNG`), `lebar_px`, `tinggi_px`. |
| 6 | `ai_results` | Hasil inferensi AI per foto (`1:0..1` dengan `fundus_images`), `model_version`, `kelas_prediksi` (`NORMAL`/`KATARAK`/`DR`/`GLAUKOMA`), `confidence`, `probabilitas` (`JSONB`), `heatmap_path`, `latency_ms`. |
| 7 | `doctor_reviews` | Verifikasi dokter (`1:0..1` dengan `screenings`), `keputusan` (`setuju`/`ubah`), `triase_final`, `rekomendasi`, `rs_tujuan`, `catatan_dokter`. |
| 8 | `activity_logs` | Log audit *append-only* (`user_id` nullable, `kode_aksi`, `jenis_target`, `target_id`, `hasil`, `keterangan`, `ip_address`). Role `irisvision_app` hanya memiliki hak `SELECT, INSERT` (hak `UPDATE, DELETE, TRUNCATE` dicabut). |

---

## 4. Panduan Backup & Restore Database dan Berkas Citra

### 4.1 Backup Harian (PostgreSQL + Folder Storage)
Disarankan menjalankan backup otomatis setiap hari di luar jam operasional.

#### Backup Database (Docker Compose)
```bash
docker compose exec -T db pg_dump -U postgres -d irisvision -F c -f /tmp/irisvision_backup.dump
docker compose cp db:/tmp/irisvision_backup.dump ./backups/irisvision_$(date +%F).dump
```

#### Backup Berkas Foto Fundus & Heatmap
```bash
docker run --rm -v irisvision_ai_iris_storage:/data -v $(pwd)/backups:/backup alpine \
  tar czf /backup/storage_$(date +%F).tar.gz -C /data .
```

### 4.2 Prosedur Restore (Pemulihan)
1. Hentikan container `api` agar tidak ada transaksi aktif:
   ```bash
   docker compose stop api
   ```
2. Restore database PostgreSQL:
   ```bash
   docker compose cp ./backups/irisvision_YYYY-MM-DD.dump db:/tmp/restore.dump
   docker compose exec -T db pg_restore -U postgres -d irisvision --clean --if-exists /tmp/restore.dump
   ```
3. Restore berkas foto fundus & heatmap:
   ```bash
   docker run --rm -v irisvision_ai_iris_storage:/data -v $(pwd)/backups:/backup alpine \
     tar xzf /backup/storage_YYYY-MM-DD.tar.gz -C /data
   ```
4. Jalankan kembali container `api` dan verifikasi `/health`:
   ```bash
   docker compose start api
   curl http://localhost:8080/health
   ```

---

## 5. Traceability Matrix — SRS IrisVision AI v2.1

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
