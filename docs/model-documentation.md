# Audit Teknis Repositori & Kesiapan Pengembangan Model CNN (MobileNetV2 vs ResNet-50)

**Proyek:** IrisVision AI v2.1 — Sistem Deteksi & Triase Penyakit Mata Berbasis Citra Fundus (CDSS)  
**Branch Aktif:** `image-clasification`  
**Tanggal Audit & Pembaruan:** 20 Desember 2026 (Diperbarui setelah reorganisasi folder `datasets/` & penambahan dataset `Retinal Fundus Images`)  
**Peran Auditor:** Senior AI & Software Engineer

---

## 1. Status Git & Progres Tim

### 1.1 Branch Aktif & Daftar Seluruh Branch (`git branch -a -vv`)
Workspace berada pada branch **`image-clasification`** yang menunjuk pada commit `ed074b0`.

| Branch | Commit Hash | Status / Tracking | Pesan Commit Terakhir |
| :--- | :--- | :--- | :--- |
| `* image-clasification` *(aktif)* | `ed074b0` | `origin/image-clasification` | `upload pertama` |
| `main` | `ed074b0` | `origin/main` | `upload pertama` |
| `remotes/origin/HEAD` | `ed074b0` | `-> origin/main` | `upload pertama` |
| `remotes/origin/main` | `ed074b0` | Remote utama | `upload pertama` |
| `remotes/origin/image-clasification` | `ed074b0` | Remote branch AI | `upload pertama` |
| `remotes/origin/frontend` | `5989acd` | Remote branch UI (+2 commit di depan `main`) | `Aku Push Frontend tampilan baru soalnya laptopku mau di servis` |

### 1.2 Riwayat Commit (`git log --oneline -n 20`)
- **Pada branch `image-clasification` dan `main`:** Baru terdapat **1 commit awal** (`ed074b0 upload pertama`) yang mengunggah kerangka aplikasi *full-stack* IrisVision AI v2.1 beserta dataset `dataset2_balanced` dan baseline awal MobileNetV2 *from scratch*.
- **Pada seluruh repositori (`git log --all --oneline`):** Terdapat total **3 commit**:
  1. `ed074b0` — `upload pertama` (`HEAD -> image-clasification`, `main`, `origin/main`, `origin/image-clasification`)
  2. `2a3b014` — `Push Asset gambar dulu ya` (oleh `itsalodia`, 18 Des 2026, di jalur `origin/frontend`)
  3. `5989acd` — `Aku Push Frontend tampilan baru soalnya laptopku mau di servis` (oleh `itsalodia`, 19 Des 2026, `origin/frontend`)

### 1.3 Posisi Branch terhadap `main`, Perubahan Lokal, & Progres Tim
- **Perbandingan terhadap `main`:** Branch `image-clasification` berstatus **100% *up-to-date*** (`0 ahead, 0 behind`) terhadap `main` dan `origin/main` (sama-sama menunjuk ke `ed074b0`). Tidak ada branch `develop`.
- **Status Perubahan Lokal (Uncommitted) Saat Ini:**
  - Folder baru `datasets/` telah dibuat untuk menampung `datasets/dataset2_balanced/` dan `datasets/Retinal Fundus Images/`, serta sudah dimasukkan ke `.gitignore` (baris 10: `datasets/`).
  - **Catatan Penting Git Tracking:** Karena `dataset2_balanced/` (6.086 file) sebelumnya ter-commit di `ed074b0`, pemindahannya ke `datasets/dataset2_balanced/` kini tercatat di `git status` sebagai **6.086 file terhapus (`D dataset2_balanced/...`)**, sementara seluruh isi `datasets/` diabaikan oleh `.gitignore`. Jika perubahan ini di-commit, repositori Git akan menjadi jauh lebih ringan (praktik terbaik ML), namun **perlu dikoordinasikan dengan tim** agar rekan yang menarik branch ini menyiapkan folder `datasets/` secara lokal.
- **Ringkasan fitur/perubahan terakhir tim:**
  1. **Baseline Sistem (`ed074b0`):** Mengimplementasikan skema PostgreSQL 8 tabel, REST API FastAPI (autentikasi JWT, RBAC 3 role, upload citra fundus dengan validasi *magic bytes* & penghapusan EXIF, inferensi `MobileNetV2` *from scratch* + `Grad-CAM`, `TriageEngine` aturan `T-1` s.d. `T-5`, verifikasi dokter, cetak PDF rujukan, ekspor CSV), pengujian E2E `pytest`, dataset `dataset2_balanced` (6.086 citra), dan dokumentasi SRS di `docs/`.
  2. **Progres Anggota Tim Frontend (`origin/frontend` — `2a3b014` & `5989acd`):** Menambahkan aset gambar profil tim/logo di `frontend/public/assets/*.webp` (8 file) dan melakukan perombakan besar antarmuka React di folder `frontend/` (38 file berubah: `+2.128 / -3.167` baris), termasuk halaman `NewScreening.jsx`, `UploadFundus.jsx`, `ScreeningDetail.jsx`, dan `constants.js`. **Perubahan di `origin/frontend` sama sekali tidak menyentuh `backend/`, `experiments/`, `db/`, maupun `datasets/`.**

---

## 2. Peta Struktur Folder & Tech Stack

### 2.1 Peta Struktur Direktori Utama
```text
d:\IrisVision-0.2\
├── .gitignore                          # Eksklusi Git (.venv/, .env, storage/, node_modules/, *.db, datasets/)
├── docker-compose.yml                  # Orkestrasi 3 container produksi: db (Postgres 16), api (FastAPI), web (Nginx+React)
├── backend/                            # Layanan REST API & Integrasi Inferensi AI
│   ├── Dockerfile                      # Container API berbasis python:3.12-slim + PyTorch CPU wheel
│   ├── requirements.txt                # Dependensi Python backend (FastAPI, SQLAlchemy, Pillow, OpenCV, ReportLab, Pytest)
│   ├── app/
│   │   ├── config.py                   # Konfigurasi environment (Pydantic Settings, MODEL_PATH, STORAGE_DIR, batas upload)
│   │   ├── database.py                 # Koneksi SQLAlchemy & healthcheck database
│   │   ├── main.py                     # Entrypoint FastAPI, middleware CORS/Request-ID, endpoint /health
│   │   ├── models.py                   # ORM SQLAlchemy untuk 8 tabel utama (termasuk FundusImage & AIResult)
│   │   ├── schemas.py                  # Validasi request/response Pydantic v2 sesuai SRS v2.1
│   │   ├── security.py                 # Autentikasi JWT cookie/bearer, hashing bcrypt, RBAC, audit logger
│   │   ├── routers/
│   │   │   ├── auth.py                 # Setup awal faskes, login/logout, manajemen profil
│   │   │   ├── admin.py                # Manajemen user & konfigurasi ambang confidence faskes (0.30 - 0.90)
│   │   │   ├── patients.py             # Pencarian & registrasi pasien tanpa NIK/alamat/telepon
│   │   │   └── screenings.py           # Alur screening, upload OD/OS, trigger inferensi AI, review dokter, PDF & CSV
│   │   └── services/
│   │       ├── ai_service.py           # Loader singleton MobileNetV2 (.pt) + perhitungan overlay Grad-CAM
│   │       ├── image_service.py        # Cek magic bytes JPEG/PNG, batas 10MB, strip EXIF, SHA-256, simpan lokal
│   │       ├── triage.py               # Mesin aturan klinis TriageEngine (T-1 s.d. T-5)
│   │       └── pdf_service.py          # Generator surat rujukan PDF A4 dengan ReportLab
│   └── tests/
│       ├── test_api_e2e.py             # Uji integrasi end-to-end seluruh workflow klinis & inferensi AI
│       └── test_triage.py              # Unit test aturan triase T-1 s.d. T-5
├── datasets/                           # [Diabaikan di .gitignore:10] Repositori lokal dataset citra fundus
│   ├── dataset2_balanced/              # Dataset baseline (6.086 citra RGB 224x224, 4 kelas SRS)
│   │   ├── train/                      # 5.200 citra (1.300/kelas: cataract, diabetic_retinopathy, glaucoma, normal)
│   │   ├── val/                        # 440 citra (54 cataract, 150 DR, 134 glaucoma, 102 normal)
│   │   └── test/                       # 446 citra (55 cataract, 152 DR, 136 glaucoma, 103 normal)
│   └── Retinal Fundus Images/          # Dataset baru berskala besar (57.115 citra JPEG RGB 512-1024px)
│       ├── train/                      # 55.446 total (36.352 pada 4 kelas SRS + 19.094 di other/*)
│       ├── val/                        # 433 total (333 pada 4 kelas SRS + 100 di other/*)
│       └── test/                       # 1.236 total (963 pada 4 kelas SRS + 273 di other/*)
│           ├── Cataract/               # Kelas SRS: KATARAK
│           ├── Diabetic_Retinopathy/   # Kelas SRS: DR
│           ├── Glaucoma/               # Kelas SRS: GLAUKOMA
│           ├── Normal_Fundus/          # Kelas SRS: NORMAL
│           └── other/                  # Di luar kontrak 4 kelas SRS (AMD, Hypertensive_Retinopathy, Pathological_Myopia)
├── db/
│   └── init.sql                        # DDL PostgreSQL 14+ (8 tabel UUID, constraint CHECK kelas AI, role irisvision_app)
├── docs/                               # Dokumentasi teknis sistem & laporan model
│   ├── AI_MODEL_REPORT.md              # Ringkasan hasil baseline MobileNetV2 from scratch
│   ├── BACKUP_RESTORE.md               # SOP backup/restore PostgreSQL & volume storage
│   ├── DATABASE.md                     # Penjelasan 8 tabel skema database
│   ├── INSTALLATION.md                 # Panduan instalasi Docker & development lokal
│   ├── model-documentation.md          # Dokumen audit teknis & peta pengembangan model CNN ini
│   ├── openapi.json                    # Spesifikasi kontrak REST API OpenAPI
│   ├── TRACEABILITY_MATRIX.md          # Pemetaan kebutuhan SRS (FR/NFR) ke kode & pengujian
│   └── USER_GUIDE.md                   # Panduan penggunaan per role (Admin, Petugas, Dokter)
├── experiments/                        # Ruang kerja riset, pelatihan, dan evaluasi model Deep Learning
│   └── mobilenetv2_scratch/            # Eksperimen baseline MobileNetV2 (weights=None)
│       ├── train_mobilenetv2.py        # Script training PyTorch (CATATAN: baris 18 masih menunjuk ke /dataset2_balanced)
│       ├── evaluate_mobilenetv2.py     # Script evaluasi (CATATAN: baris 22 masih menunjuk ke /dataset2_balanced)
│       ├── gradcam.py                  # Modul perhitungan Grad-CAM & blending heatmap OpenCV
│       └── outputs/                    # Artefak hasil training & evaluasi
│           ├── best_mobilenetv2.pt     # Checkpoint terbaik (Epoch 26) yang saat ini dipakai produksi oleh backend
│           ├── config.json             # Hyperparameter & statistik normalisasi eksperimen
│           ├── confusion_matrix.png    # Visualisasi confusion matrix data test
│           ├── metrics.json            # Akurasi, precision/recall/F1 per kelas, latensi CPU, metadata Grad-CAM
│           └── gradcam_samples/        # 20 sampel PNG overlay Grad-CAM (5 per kelas)
└── frontend/                           # Antarmuka pengguna SPA berbasis React 19 + Vite 6
    ├── Dockerfile & nginx.conf         # Build multi-stage produksi & reverse proxy ke backend:8000
    ├── package.json & vite.config.js   # Konfigurasi dependensi & bundler frontend
    └── src/                            # Komponen UI, API client, dan halaman alur screening
```

### 2.2 Identifikasi Tech Stack & Lingkungan Eksekusi
- **Framework Deep Learning:** **PyTorch (`torch` & `torchvision`)** — **bukan** TensorFlow/Keras. Terverifikasi pada `experiments/mobilenetv2_scratch/train_mobilenetv2.py` (baris 11–15), `backend/app/services/ai_service.py` (baris 17–20), dan `backend/Dockerfile` (baris 10).
- **Versi Python & Kondisi Environment Lokal:**
  - **Target Proyek:** **Python 3.12** (`backend/Dockerfile` baris 1 menggunakan `python:3.12-slim`; `docs/INSTALLATION.md` baris 9 menyebut `Python 3.12 / 3.13`).
  - **Kondisi Mesin Lokal Saat Ini:** Folder `.venv/` **belum dibuat**. Perintah `python` global mengarah ke **Python 3.14.7** tanpa instalasi `torch`, namun di mesin ini sudah tersedia **`uv 0.11.8`** beserta **CPython 3.12.13** (`C:\Users\LENOVO\AppData\Roaming\uv\python\cpython-3.12.13-windows-x86_64-none\python.exe`) yang siap dipakai membuat `.venv` Python 3.12.
  - **Hardware GPU Lokal:** Terdeteksi **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (VRAM `6144 MiB`, Driver `591.86`) — sangat memadai untuk melatih MobileNetV2 maupun ResNet-50 dengan PyTorch CUDA + AMP FP16.
- **Library Utama Backend & Visi Komputer (`backend/requirements.txt` baris 1–16):**
  - Web & ORM: `fastapi==0.115.8`, `uvicorn[standard]==0.34.0`, `sqlalchemy==2.0.38`, `psycopg[binary]==3.2.4`, `pydantic==2.10.6`, `pydantic-settings==2.7.1`, `python-multipart==0.0.20`
  - Keamanan & Dokumen: `PyJWT==2.10.1`, `bcrypt==4.2.1`, `reportlab==4.3.1`
  - Pemrosesan Citra: `pillow>=11.0.0`, `numpy>=2.0.0`, `opencv-python-headless>=4.10.0`
  - Testing: `pytest==8.3.4`, `httpx==0.28.1`
  - *Catatan Gap Dependensi:* `torch`, `torchvision`, `scikit-learn`, dan `matplotlib` digunakan oleh script di `experiments/` tetapi **belum didefinisikan** di `backend/requirements.txt` maupun file `requirements` khusus eksperimen (di Docker, `torch` & `torchvision` versi CPU diinstal langsung via `RUN pip install` pada `backend/Dockerfile` baris 10).
- **Frontend & Infrastruktur (`frontend/package.json`, `docker-compose.yml`):** React `^19.0.0`, React Router DOM `^7.1.5`, Lucide React `^0.475.0`, Vite `^6.1.0`, PostgreSQL `16-alpine`, Nginx.

---

## 3. Status Progres Proyek (Sudah Sampai Mana)

| Komponen | Status | Bukti File & Referensi Baris | Catatan Evaluasi Teknis |
| :--- | :---: | :--- | :--- |
| **Dataset & Manajemen Data** | **Parsial / WIP** | `datasets/dataset2_balanced/` (6.086 citra); `datasets/Retinal Fundus Images/` (57.115 citra); `.gitignore:10` | Dua dataset sudah tersusun rapi di bawah `datasets/` dan diabaikan oleh `.gitignore:10`. **Namun:** belum ada script loader/filter/sanitasi untuk mengecualikan folder `other/` dan menangani 49 duplikat `train`↔`val` pada `Retinal Fundus Images` (serta 125 konflik label pada `dataset2_balanced`); selain itu, path di `train_mobilenetv2.py:18` & `evaluate_mobilenetv2.py:22` belum diperbarui ke `datasets/dataset2_balanced`. |
| **Preprocessing & Augmentasi Citra** | **Parsial / WIP** | `experiments/mobilenetv2_scratch/train_mobilenetv2.py:20-22, 50-62`; `backend/app/services/image_service.py:34-94`; `backend/app/services/ai_service.py:130-134` | Validasi *magic bytes*, strip EXIF, resize `224x224`, augmentasi *on-the-fly* (`HorizontalFlip`, `Rotation(15)`, `ColorJitter`), dan normalisasi statistik train fundus sudah berjalan untuk baseline. **Namun:** belum ada konfigurasi normalisasi ImageNet untuk *transfer learning* maupun statistik `train_mean`/`train_std` untuk `Retinal Fundus Images`, serta terdapat risiko *double augmentation* pada split `train` yang sudah diaugmentasi offline. |
| **Arsitektur & Training Model** | **Parsial / WIP** | `experiments/mobilenetv2_scratch/train_mobilenetv2.py:120-237`; `experiments/mobilenetv2_scratch/outputs/best_mobilenetv2.pt` | Baseline **MobileNetV2 *from scratch* (`weights=None`)** di `dataset2_balanced` **Selesai** dilatih hingga Epoch 26 (`val_macro_f1=0.8966`). **Namun:** kode & eksperimen **ResNet-50** **Belum Ada**, eksperimen pada dataset baru `Retinal Fundus Images` **Belum Ada**, dan pipeline komparasi MobileNetV2 vs ResNet-50 **Belum Ada**. |
| **Evaluasi & Metrik** | **Parsial / WIP** | `experiments/mobilenetv2_scratch/evaluate_mobilenetv2.py:92-183`; `outputs/metrics.json:1-282`; `outputs/confusion_matrix.png`; `outputs/gradcam_samples/` | Akurasi, precision, recall, F1-score per kelas, *confusion matrix* PNG, benchmark latensi CPU, dan 20 sampel Grad-CAM untuk baseline MobileNetV2 sudah tersedia. **Namun:** file `outputs/history.json` (ditulis di `train_mobilenetv2.py:235`) tidak ada di repo, **plot kurva training/validation loss & accuracy Belum Ada**, dan laporan komparasi MobileNetV2 vs ResNet-50 **Belum Ada**. |
| **Integrasi Sistem / Deployment** | **Selesai** *(baseline)* / **Parsial** *(multi-model)* | `backend/app/services/ai_service.py:86-192`; `backend/app/routers/screenings.py:625-734`; `backend/app/services/triage.py:42-133`; `docker-compose.yml:1-57`; `frontend/src/` | Endpoint inferensi `/api/screenings/{id}/analyze`, Grad-CAM, `TriageEngine`, cetak PDF, E2E test (`backend/tests/test_api_e2e.py`), UI React, dan Docker Compose sudah terintegrasi penuh. **Catatan:** `ai_service.py:124` & `153` masih mengunci (*hardcode*) instansiasi `models.mobilenet_v2` dan target layer `self._model.features[-1]` (belum dinamis untuk ResNet-50). |
| **Dokumentasi & Konfigurasi** | **Parsial / WIP** | `docs/model-documentation.md`, `docs/AI_MODEL_REPORT.md`, `docs/INSTALLATION.md`, `docs/DATABASE.md`, `docs/TRACEABILITY_MATRIX.md`, `docs/openapi.json`, `.gitignore:1-10` | Dokumentasi SRS, audit model, dan `.gitignore` (`datasets/`) sudah diperbarui. **Namun:** file **`README.md` di root Belum Ada**, file **`.env.example` Belum Ada** (padahal diinstruksikan `cp .env.example .env` pada `docs/INSTALLATION.md:15`), dan file `requirements` khusus eksperimen ML **Belum Ada**. |

---

## 4. Kontrak Integrasi untuk Model CNN Saya

Agar model hasil eksperimen MobileNetV2 maupun ResNet-50 (baik dilatih di `dataset2_balanced` maupun `Retinal Fundus Images`) dapat langsung dipasang ke backend tanpa merusak database, mesin triase, PDF rujukan, maupun tampilan frontend, model wajib mematuhi kontrak berikut:

### 4.1 Kontrak Input & Format Bobot Model (`.pt`)
1. **Lokasi & Format File Bobot:**
   - Backend memuat file PyTorch `.pt` dari `settings.MODEL_PATH`, yang secara default menunjuk ke `experiments/mobilenetv2_scratch/outputs/best_mobilenetv2.pt` (`backend/app/config.py:28`, `docker-compose.yml:34`, `backend/Dockerfile:13`).
   - File `.pt` **bukan** sekadar `state_dict` mentah, melainkan **dictionary checkpoint** yang dibaca dengan `torch.load(..., map_location="cpu", weights_only=False)` pada `backend/app/services/ai_service.py:114-126` dengan struktur key berikut:
     ```python
     {
         "model_version": "ResNet50-ft-v1.0.0",          # WAJIB <= 30 karakter!
         "architecture": "resnet50",                     # "mobilenet_v2" | "resnet50"
         "pretrained": True,                             # Metadata eksperimen
         "model_state_dict": model.state_dict(),         # Bobot PyTorch (WAJIB)
         "class_to_idx": {                               # Standarisasi indeks 4 kelas (WAJIB)
             "cataract": 0,
             "diabetic_retinopathy": 1,
             "glaucoma": 2,
             "normal": 3,
         },
         "srs_label_map": {                              # Pemetaan nama kelas -> kode SRS (WAJIB)
             "cataract": "KATARAK",
             "diabetic_retinopathy": "DR",
             "glaucoma": "GLAUKOMA",
             "normal": "NORMAL",
         },
         "input_size": 224,                              # Resolusi sisi persegi (int)
         "train_mean": [0.485, 0.456, 0.406],            # Mean RGB sesuai rezim training
         "train_std": [0.229, 0.224, 0.225],             # Std RGB sesuai rezim training
         "best_epoch": best_epoch,
         "best_val_macro_f1": best_val_f1,
         "best_val_acc": val_acc,
     }
     ```
   - **Mapping Wajib untuk `Retinal Fundus Images`:** Karena nama folder pada `Retinal Fundus Images` berbeda format dan memiliki folder `other/`, wajib diterapkan pemetaan eksplisit berikut sebelum training agar kompatibel dengan kontrak `ai_service.py:24-35`:
     | Folder di `datasets/Retinal Fundus Images` | Nama Kelas Kanonik (`class_to_idx`) | Indeks | Label SRS (`srs_label_map`) | Tindakan |
     | :--- | :--- | :---: | :--- | :--- |
     | `Cataract` | `cataract` | `0` | `KATARAK` | **Sertakan** |
     | `Diabetic_Retinopathy` | `diabetic_retinopathy` | `1` | `DR` | **Sertakan** |
     | `Glaucoma` | `glaucoma` | `2` | `GLAUKOMA` | **Sertakan** |
     | `Normal_Fundus` | `normal` | `3` | `NORMAL` | **Sertakan** |
     | `other/` (`AMD`, `Hypertensive_Retinopathy`, `Pathological_Myopia`) | — | — | — | **Kecualikan** *(di luar kontrak 4 kelas SRS)* |
2. **Praproses Input Citra saat Inferensi (`ai_service.py:130-146`):**
   - Citra yang disimpan `image_service.py` berformat `JPEG` atau `PNG` (RGB bersih tanpa EXIF, maks. 10 MB).
   - Pipeline transformasi inferensi: `Image.open(path).convert("RGB")` -> `transforms.Resize((input_size, input_size))` (`224x224`, tanpa *center crop*) -> `transforms.ToTensor()` (rentang piksel `[0.0, 1.0]`, dimensi `(1, 3, 224, 224)`) -> `transforms.Normalize(mean=ckpt["train_mean"], std=ckpt["train_std"])`.

### 4.2 Kontrak Output Inferensi, Database, Triase, & Frontend
1. **Kode Label Kelas SRS (Harga Mati / *Strict Enum*):**
   - Output `kelas_prediksi` dan keempat key dalam `probabilitas` **WAJIB** menggunakan string huruf kapital **`"NORMAL"`**, **`"KATARAK"`**, **`"DR"`**, dan **`"GLAUKOMA"`**.
   - Kontrak ini dikunci di 5 lapisan sekaligus:
     - Database PostgreSQL `CHECK (kelas_prediksi IN ('NORMAL', 'KATARAK', 'DR', 'GLAUKOMA'))` (`db/init.sql:84`)
     - Mesin triase `PATHOLOGICAL_CLASSES` & `CLASS_DISPLAY_NAMES` (`backend/app/services/triage.py:9-16`)
     - Generator surat rujukan PDF (`backend/app/services/pdf_service.py:19-24`)
     - Frontend aktif (`frontend/src/pages/ScreeningSummaryPage.jsx:6-11`) dan frontend baru di `origin/frontend` (`frontend/src/constants.js:4-5`).
2. **Batas Panjang `model_version` di Database:**
   - Kolom `ai_results.model_version` dibatasi **`VARCHAR(30) NOT NULL`** (`db/init.sql:83` dan `backend/app/models.py:124`). Jangan membuat string `model_version` lebih dari 30 karakter (misalnya `"MobileNetV2-rfi-ft-v1.0.0"` = 25 karakter aman; string > 30 karakter akan menyebabkan *database exception* di PostgreSQL).
3. **Presisi Skor & Aturan Triase:**
   - `confidence`: `float` dalam `[0.0, 1.0]` dibulatkan 3 desimal (`Numeric(4, 3)` pada `backend/app/models.py:126`). Nilai ini dievaluasi terhadap `ambang_confidence` Faskes (default `0.50`) oleh aturan triase `T-4` (`triage.py:86`).
   - `probabilitas`: `dict[str, float]` berisi distribusi `softmax` 4 kelas (dibulatkan 4 desimal, total ~1,0).
   - `heatmap_path`: Citra PNG RGB `224x224` hasil *alpha-blending* Grad-CAM (`0.55` citra asli + `0.45` `cv2.COLORMAP_JET`, `ai_service.py:164-174`) yang disimpan ke `storage/heatmaps/{screening_id}/{sisi_mata}_gradcam_{uuid}.png`.
   - `latency_ms`: Batas target SRS `NFR-PER-01` adalah **`<= 5.000 ms`** pada CPU (`docs/AI_MODEL_REPORT.md:26`), dengan *hard timeout* API **30 detik** (`backend/app/config.py:29`, `backend/app/routers/screenings.py:661`).

### 4.3 Analisis Risiko *Merge Conflict* & Konvensi Direktori Eksperimen
- **File yang DILARANG / Dihindari untuk Diedit Selama Fase Eksperimen:**
  1. **Seluruh isi folder `frontend/`:** Anggota tim lain baru saja memodifikasi 38 file di `origin/frontend` (`5989acd`). Menyentuh file apa pun di `frontend/` pada branch `image-clasification` hampir pasti memicu *merge conflict* besar.
  2. **`experiments/mobilenetv2_scratch/outputs/best_mobilenetv2.pt`:** File ini menjadi acuan default `backend/app/config.py:28` dan diuji langsung oleh `backend/tests/test_api_e2e.py:170`. Biarkan seluruh artefak baseline di `experiments/mobilenetv2_scratch/outputs/` tetap utuh.
  3. **`backend/app/config.py`, `backend/Dockerfile`, `docker-compose.yml`, dan `backend/app/services/ai_service.py`:** Tunda pengeditan file integrasi backend sampai model pemenang hasil komparasi MobileNetV2 vs ResNet-50 sudah ditetapkan.
- **Konvensi Direktori Eksperimen yang Sesuai Pola Tim:**
  Mengikuti pola penamaan `<arsitektur>_<rezim>` pada `experiments/mobilenetv2_scratch/`, tempatkan kode baru Anda secara terisolasi di dalam `experiments/`:
  ```text
  experiments/
  ├── mobilenetv2_scratch/        # (Eksisting - pertahankan outputs/ sebagai acuan baseline)
  ├── mobilenetv2_pretrained/     # Eksperimen MobileNetV2 Transfer Learning (ImageNet)
  ├── resnet50_scratch/           # Eksperimen ResNet-50 From Scratch (opsional, jika apple-to-apple scratch)
  ├── resnet50_pretrained/        # Eksperimen ResNet-50 Transfer Learning (ImageNet)
  └── comparison/                 # Utilitas loader multi-dataset, plot kurva loss/acc, & tabel perbandingan
  ```

---

## 5. Audit Kesiapan Khusus MobileNetV2 & ResNet-50

### 5.1 Perbandingan Mendalam Dua Dataset di `datasets/`

| Aspek Audit | `datasets/dataset2_balanced/` (Baseline Lama) | `datasets/Retinal Fundus Images/` (Dataset Baru) |
| :--- | :--- | :--- |
| **Total File** | **6.086** (`.jpg`: 6.077, `.png`: 8, `.jpeg`: 1) | **57.115** (100% `.jpeg`) — **37.648** pada 4 kelas SRS + **19.467** di `other/` |
| **Resolusi & Mode** | Seragam `224 × 224` px (`RGB`) | Resolusi tinggi **`512 × 512` hingga `1024 × 1024` px** (`RGB`, median `512×512`, 0 corrupt pada sampel) |
| **Distribusi `train` (4 Kelas SRS)** | **5.200** (`cataract`: 1.300, `DR`: 1.300, `glaucoma`: 1.300, `normal`: 1.300) | **36.352** (`Cataract`: 6.845, `DR`: 7.912, `Glaucoma`: 8.390, `Normal_Fundus`: 13.205) |
| **Distribusi `val` (4 Kelas SRS)** | **440** (`cataract`: 54, `DR`: 150, `glaucoma`: 134, `normal`: 102) | **333** (`Cataract`: **24**, `DR`: **211**, `Glaucoma`: **44**, `Normal_Fundus`: **54**) |
| **Distribusi `test` (4 Kelas SRS)** | **446** (`cataract`: 55, `DR`: 152, `glaucoma`: 136, `normal`: 103) | **963** (`Cataract`: 112, `DR`: **516**, `Glaucoma`: 156, `Normal_Fundus`: 179) |
| **Subkelas Tambahan (`other/`)** | Tidak ada | **19.467 citra** (`AMD`: 7.410, `Hypertensive_Retinopathy`: 6.224, `Pathological_Myopia`: 5.833) |
| **Konflik Label Antar-Kelas (SHA-256)** | **125 pasang (KRITIS!)** — 120 `glaucoma`↔`normal` + 5 `DR`↔`glaucoma` | **0 (BERSIH!)** — tidak ditemukan satupun konflik label antar-kelas |
| **Kebocoran Lintas Split (SHA-256)** | **3 pasang `val` ↔ `test`** (semuanya juga berlabel beda) | **49 pasang `train` ↔ `val`** (semuanya pada kelas `Diabetic_Retinopathy`, **0 bocor ke `test`**) |
| **Irisan SHA-256 Antar Kedua Dataset** | `0` file identik *byte-for-byte* *(perhatikan beda resolusi 224px vs 512–1024px; potensi irisan visual tetap perlu dicek dengan pHash jika ingin cross-testing)* | *(sama)* |

### 5.2 Kode Template & Script Acuan yang Sudah Ada
Anda **tidak perlu menulis dari nol**. Tiga file di `experiments/mobilenetv2_scratch/` sudah berkualitas baik dan dapat dijadikan template:
1. `train_mobilenetv2.py` (baris 1–241): Sudah mengimplementasikan `set_seed(42)` deterministik, `AdamW`, `CrossEntropyLoss(label_smoothing=0.05)`, `CosineAnnealingLR`, mixed-precision `torch.amp.autocast` + `GradScaler`, *early stopping* berbasis `val_macro_f1`, serta format checkpoint `.pt` yang kompatibel dengan backend. *(Catatan: baris 18 masih memuat `DATASET_DIR = PROJECT_ROOT / "dataset2_balanced"`, sehingga script baru wajib menggunakan path `PROJECT_ROOT / "datasets" / ...` yang bisa dikonfigurasi via argumen CLI).*
2. `evaluate_mobilenetv2.py` (baris 1–194): Sudah menghitung laporan klasifikasi lengkap (`scikit-learn`), *confusion matrix* PNG, benchmark latensi CPU + Grad-CAM 20 sampel, dan hash SHA-256 checkpoint ke `metrics.json`. *(Catatan: baris 22 juga masih menunjuk ke `PROJECT_ROOT / "dataset2_balanced"`).*
3. `gradcam.py` (baris 1–87): Kelas `GradCAM` dan fungsi `overlay_heatmap` bersifat *model-agnostic* (dapat langsung dipakai untuk ResNet-50 selama parameter `target_layer` disesuaikan).

### 5.3 Temuan Potensi Masalah Teknis Sejak Dini (*Early Risk Identification*)

#### A. Jebakan Teknis pada Dataset Baru `datasets/Retinal Fundus Images/` (PENTING)
1. **Folder `other/` Memecah Kontrak 4 Kelas jika Memakai `ImageFolder` Polos:**
   - Memanggil `datasets.ImageFolder("datasets/Retinal Fundus Images/train")` secara langsung akan membaca `other/` sebagai **kelas ke-5** (`num_classes=5`), yang tidak kompatibel dengan `db/init.sql:84`, `triage.py`, dan `ai_service.py`. Gunakan *custom `Dataset`* yang hanya membaca 4 folder target (`Cataract`, `Diabetic_Retinopathy`, `Glaucoma`, `Normal_Fundus`) dan memetakannya ke indeks `0..3` sesuai `DEFAULT_CLASS_TO_IDX`.
2. **Kebocoran 49 Citra `train` ↔ `val` & Split `val` yang Sangat Kecil dan Timpang:**
   - Sebanyak **49 file identik** (contoh: `Severe DR4366_left_0_7757.jpeg`, `Severe DR4374_right_0_3206.jpeg`) ada sekaligus di `train/Diabetic_Retinopathy` dan `val/Diabetic_Retinopathy` (~23% dari 211 citra `val/Diabetic_Retinopathy`).
   - Selain itu, split `val` 4-kelas hanya berukuran **333 citra** (dengan `val/Cataract` hanya **24 citra** dan `val/Glaucoma` hanya **44 citra** — rasio timpang `8,8:1` terhadap `DR`). Melakukan *early stopping* pada `val` sekecil ini (dan bocor) berisiko menghasilkan *validation macro-F1* yang fluktuatif/bias.
   - **Solusi yang direkomendasikan:** Hapus/eksklusikan 49 duplikat tersebut dari `train` (atau dedup berdasarkan SHA-256 + group pasien dari prefix nama file seperti `DR4366` agar tidak ada *patient-level leakage* antara `train` dan `val`!), dan pertimbangkan membangun split `val` terstratifikasi yang lebih representatif (mis. 10–15% per kelas dari citra unik non-augmentasi) sambil menjaga `test` (963 citra, **0 duplikat**) tetap murni *untouched* sebagai *final benchmark*.
3. **Ketidakseimbangan Kelas & Indikasi Augmentasi Offline di `train`:**
   - Pada `train` 4-kelas (`36.352` citra), `Normal_Fundus` (`13.205`) hampir **2× lipat** `Cataract` (`6.845`), dan pola nama file seperti `Severe DR4366_left_0_7757.jpeg` menunjukkan sebagian besar `train` sudah melalui augmentasi offline. Gunakan augmentasi *on-the-fly* yang moderat (hindari distorsi warna/rotasi ekstrem berlebih) dan gunakan `class_weight` pada `CrossEntropyLoss` (atau `WeightedRandomSampler`) agar recall kelas minoritas (`KATARAK` & `GLAUKOMA`) optimal.
4. **Throughput I/O & Waktu Training pada 36.352 Citra Resolusi Tinggi (`512–1024px`):**
   - Ukuran `train` 4-kelas pada `Retinal Fundus Images` **~7× lebih besar** dan resolusi file mentah **4×–20× lebih besar** pikselnya daripada `dataset2_balanced`. Pada RTX 3050 6GB di Windows, aktifkan `num_workers=4`, `persistent_workers=True`, `pin_memory=True`, dan `torch.amp.autocast("cuda")` agar GPU tidak *starved* menunggu decode JPEG di CPU.

#### B. Masalah Integritas Data pada Dataset Lama `datasets/dataset2_balanced/` (KRITIS)
Hasil audit hash SHA-256 terhadap seluruh **6.086 file** di `datasets/dataset2_balanced/` menemukan **128 duplikat identik *byte-for-byte***:
- **125 Konflik Label Antar-Kelas:** **120 pasang gambar identik** berlabel ganda `glaucoma` dan `normal` di `train` (penyebab utama recall `GLAUKOMA` baseline hanya **66,18%** di `metrics.json:23-28`), serta **5 pasang** `diabetic_retinopathy` ↔ `glaucoma`.
- **3 Kebocoran Berkas Identik `val` ↔ `test` dengan Label Berbeda:** `test/DR/DR807.jpg == val/glaucoma/Glaucoma810.jpg`, `test/glaucoma/Glaucoma1058.jpg == val/normal/Healthy10.jpg`, dan `test/normal/Healthy523.jpg == val/glaucoma/Glaucoma371.jpg`.
- **Bias Augmentasi Offline:** `train/cataract` terdiri dari **78,5% citra `aug_*`** (1.020/1.300), serta `val/cataract` dan `test/cataract` masing-masing memuat 16 file `aug_*.jpg`.
- **Kesimpulan Strategis:** Penambahan `datasets/Retinal Fundus Images/` merupakan langkah yang **sangat tepat**, karena dataset baru ini memiliki **0 konflik label antar-kelas**, resolusi jauh lebih tinggi (`512–1024px`, sesuai standar `MIN_RECOMMENDED_PX = 512` di `backend/app/config.py:31`!), dan jumlah sampel `Glaucoma` yang jauh lebih kaya (`8.390` train, `156` test) untuk mengatasi bottleneck recall `GLAUKOMA` (`66,18%` -> target `>= 80%`).

#### C. Perbedaan Praproses Normalisasi: *From Scratch* vs *Pretrained ImageNet*
- Di ekosistem **PyTorch `torchvision`** (berbeda dari TensorFlow/Keras), praproses bawaan `MobileNet_V2_Weights.IMAGENET1K_V1/V2` dan `ResNet50_Weights.IMAGENET1K_V1/V2` **seragam**: menerima tensor RGB `[0.0, 1.0]` dengan normalisasi ImageNet:
  - `IMAGENET_MEAN = [0.485, 0.456, 0.406]`
  - `IMAGENET_STD  = [0.229, 0.224, 0.225]`
- Baseline `train_mobilenetv2.py:20-21` menggunakan statistik empiris `dataset2_balanced` (`TRAIN_MEAN = [0.5773, 0.3808, 0.2381]`, `TRAIN_STD = [0.3007, 0.2228, 0.2011]`) karena dilatih murni dari nol (`weights=None`).
- **Aturan kritis:**
  - Untuk **Transfer Learning (Pretrained ImageNet)** pada MobileNetV2 & ResNet-50, gunakan `IMAGENET_MEAN` & `IMAGENET_STD`, lalu simpan nilai tersebut ke `ckpt["train_mean"]` dan `ckpt["train_std"]` (karena `ai_service.py:121-133` otomatis membaca statistik dari checkpoint `.pt`).
  - Untuk **From Scratch (`weights=None`)** di `Retinal Fundus Images`, hitung terlebih dahulu `mean` & `std` kanal RGB khusus split `train` 4-kelas dari `Retinal Fundus Images` (jangan meminjam statistik `dataset2_balanced` secara mentah).

#### D. Perbedaan Struktur Classifier, Target Layer Grad-CAM, & Ukuran Checkpoint (MobileNetV2 vs ResNet-50)
| Aspek Teknis (`torchvision.models`) | MobileNetV2 (`mobilenet_v2`) | ResNet-50 (`resnet50`) | Risiko jika Tidak Disesuaikan |
| :--- | :--- | :--- | :--- |
| **Jumlah Parameter (4 kelas)** | ~2,23 Juta | ~23,52 Juta (~10,5× lebih besar) | ResNet-50 butuh regularisasi & LR tepat (`1e-4` saat fine-tuning) |
| **Layer Classifier Terakhir** | `model.classifier[1]` (`Linear(1280, 4)`) | `model.fc` (`Linear(2048, 4)`) | `AttributeError` saat mengganti head transfer learning |
| **Target Layer Grad-CAM** | `model.features[-1]` (output `7x7`, `1280` ch) | **`model.layer4[-1]`** (output `7x7`, `2048` ch) | **`AttributeError: 'ResNet' object has no attribute 'features'`** di `evaluate` & `ai_service.py:153` |
| **Ukuran Checkpoint (`state_dict`)** | ~8,8 MB | **~94 – 98 MB** | Mendekati **hard limit GitHub 100 MB/file**! Jika menyimpan optimizer state (~280 MB), `git push` akan ditolak GitHub |
| **Estimasi Latensi CPU + Grad-CAM** | ~172 ms (terukur di `metrics.json:118`) | ~500 – 900 ms | Masih aman di bawah batas `NFR-PER-01` (`<= 5.000 ms`) |

---

## 6. Rekomendasi Langkah Kerja Prioritas

Berikut adalah **5 langkah konkret pertama** yang paling aman dan logis untuk dikerjakan di branch `image-clasification`:

1. **Siapkan Virtual Environment Python 3.12 + PyTorch CUDA & Konfirmasi Status Git `dataset2_balanced/`**
   - Buat `.venv` lokal berbasis CPython 3.12 (`uv venv .venv --python 3.12`), instal PyTorch CUDA untuk **RTX 3050 6GB** beserta `torchvision`, `scikit-learn`, `matplotlib`, `pillow`, dan `opencv-python-headless`, lalu simpan daftar dependensi ke `experiments/requirements-ml.txt`.
   - `.gitignore` kini sudah memuat `datasets/`. Komunikasikan dengan tim sebelum meng-commit penghapusan tracking lama `dataset2_balanced/` agar tidak ada anggota tim yang kaget saat `git pull`.

2. **Bangun Data Loader 4-Kelas & Pipeline Sanitasi untuk `datasets/Retinal Fundus Images/`**
   - Buat modul loader bersama (mis. `experiments/common/dataset.py`) yang mendukung pemilihan dataset (`--dataset rfi` atau `--dataset dataset2`) tanpa mengubah struktur file mentah di `datasets/`.
   - Untuk `Retinal Fundus Images`: (a) **eksklusikan folder `other/`**, (b) petakan nama folder `Cataract`, `Diabetic_Retinopathy`, `Glaucoma`, `Normal_Fundus` ke indeks kanonik `0..3` & label SRS (`KATARAK`, `DR`, `GLAUKOMA`, `NORMAL`), (c) **buang 49 duplikat `train`↔`val` pada `Diabetic_Retinopathy`** dari `train` (dan cek pengelompokan ID pasien agar tidak bocor antara `train` dan `val`), serta (d) gunakan `CrossEntropyLoss` berbobot (*class weights*) untuk mengatasi ketimpangan `Normal_Fundus` (13.205) vs `Cataract` (6.845).

3. **Bangun Script Training & Evaluasi Modular (MobileNetV2 vs ResNet-50) + Kurva Loss/Accuracy**
   - Buat folder terisolasi di bawah `experiments/` (mis. `experiments/mobilenetv2_rfi/` dan `experiments/resnet50_rfi/` atau skema `pretrained` vs `scratch`), sambil membiarkan `experiments/mobilenetv2_scratch/outputs/best_mobilenetv2.pt` utuh sebagai baseline sistem.
   - Simpan `history.json` dan hasilkan grafik `training_curves.png` (Loss, Accuracy, Macro-F1 per epoch) secara otomatis.
   - Pastikan target layer Grad-CAM dinamis (`model.features[-1]` untuk MobileNetV2, `model.layer4[-1]` untuk ResNet-50), panjang `model_version` `<= 30` karakter, hanya menyimpan `model_state_dict` (tanpa state optimizer), dan atur `.gitignore` untuk file bobot eksperimen berukuran besar (`>50 MB`) agar tidak memblokir `git push`.

4. **Jalankan Komparasi *Head-to-Head* pada `test` Split `Retinal Fundus Images` (963 Citra) & Cross-Evaluation**
   - Latih MobileNetV2 dan ResNet-50 dengan `SEED = 42` pada split `train`/`val` yang sama, lalu evaluasi keduanya pada split `test` (`963` citra 4-kelas, 0 duplikat) menggunakan metrik: **Test Accuracy** (target SRS `>= 85%`), **Macro Precision / Recall / F1-Score**, **Per-Class Recall** (khususnya `GLAUKOMA` target `>= 80%` & `DR`), **Latensi CPU + Grad-CAM** (`<= 5.000 ms`), **Ukuran Model (MB)**, serta evaluasi visual 20 sampel **Grad-CAM**.
   - *(Nilai tambah riset)* Uji pula generalisasi lintas dataset (*cross-dataset evaluation*) pada subset bersih `datasets/dataset2_balanced/test` untuk membuktikan ketahanan model terhadap variasi kamera fundus.

5. **Adaptasi `ai_service.py` (Tahap Akhir Integrasi Model Terbaik) & Verifikasi `pytest`**
   - Setelah model pemenang terpilih, perbarui `backend/app/services/ai_service.py` (baris 124 & 153) agar mendukung pembacaan key `ckpt.get("architecture", "mobilenet_v2")` secara dinamis (termasuk target layer Grad-CAM `layer4[-1]` bila ResNet-50 terpilih) tanpa mengubah skema `InferenceOutput`.
   - Jalankan `pytest backend/tests/` untuk memverifikasi seluruh alur API, `TriageEngine`, dan generator PDF lulus 100% sebelum *merge* ke `main`.
