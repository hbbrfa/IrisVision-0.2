# Panduan Instalasi & Konfigurasi IrisVision AI v2.1

## 1. Prasyarat Sistem
- **Server Faskes:** PC/Server (Linux Ubuntu LTS disarankan, atau Windows) dengan minimal 4 vCPU, 8 GB RAM (GPU tidak wajib untuk inferensi).
- **Perangkat Lunak (Mode Docker Compose — Direkomendasikan):**
  - Docker Engine 24+ & Docker Compose v2+.
- **Perangkat Lunak (Mode Lokal Tanpa Docker):**
  - Python 3.12 / 3.13
  - Node.js 20+ / 24+
  - PostgreSQL 14+

## 2. Konfigurasi Lingkungan (`.env`)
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

## 3. Menjalankan dengan Docker Compose (3 Container: `db`, `api`, `web`)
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

## 4. Menjalankan secara Lokal (Development)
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
