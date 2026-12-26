# Dokumentasi Pengembangan Model CNN (MobileNetV2 vs ResNet-50)

**Proyek:** IrisVision AI v2.1 — Sistem Deteksi & Triase Penyakit Mata Berbasis Citra Fundus (CDSS)  
**Branch Pengembangan:** `image-clasification`  
**Tanggal Pembaruan:** 22 Desember 2026 (Diperbarui sesuai 3 dataset baru: `OIA-ODIR`, `FD3611`, dan `gunavenkatdoddi-kaggle` beserta hasil audit aktual pada [dataset-audit-report.md](file:///d:/IrisVision-0.2/docs/dataset-audit-report.md))  
**Fokus Ruang Lingkup:** Manajemen dataset, praproses citra fundus, pelatihan & evaluasi komparatif **MobileNetV2 vs ResNet-50**, serta kontrak integrasi model pada branch `image-clasification`.

---

## 1. Peta Struktur Folder & Tech Stack

### 1.1 Peta Struktur Direktori Utama (Fokus Model, Dataset, & Integrasi)
```text
d:\IrisVision-0.2\
├── .gitignore                          # Eksklusi Git (.venv/, .env, storage/, node_modules/, *.db, datasets/)
├── docker-compose.yml                  # Orkestrasi container (db, api, web) — menunjuk MODEL_PATH
├── backend/                            # Layanan REST API & Integrasi Inferensi AI (jangan diubah sebelum tahap integrasi)
│   ├── Dockerfile                      # Container API berbasis python:3.12-slim + PyTorch CPU wheel
│   ├── requirements.txt                # Dependensi backend (FastAPI, SQLAlchemy, Pillow, OpenCV, ReportLab, Pytest)
│   └── app/
│       ├── config.py                   # Konfigurasi MODEL_PATH, AI_TIMEOUT_SECONDS=30, MIN_RECOMMENDED_PX=512
│       ├── models.py                   # ORM SQLAlchemy (AIResult: model_version VARCHAR(30), confidence Numeric(4,3))
│       ├── routers/screenings.py       # Endpoint POST /api/screenings/{id}/analyze & GET /api/images/{id}/heatmap
│       └── services/
│           ├── ai_service.py           # Loader singleton MobileNetV2 (.pt) + Grad-CAM overlay
│           ├── image_service.py        # Validasi magic bytes JPEG/PNG, maks 10MB, strip EXIF, SHA-256
│           ├── triage.py               # Mesin aturan klinis TriageEngine (T-1 s.d. T-5)
│           └── pdf_service.py          # Generator surat rujukan PDF A4
├── datasets/                           # [Diabaikan di .gitignore:10] 3 Dataset Lokal (total 17.828 citra, 0 korup)
│   ├── OIA-ODIR/                       # Standar emas klinis: 10.000 citra (5.000 pasien x OD/OS), 3 split resmi + .xlsx
│   │   ├── Training Set/               # 7.000 citra (3.500 pasien) + training annotation (English).xlsx
│   │   ├── On-site Test Set/           # 2.000 citra (1.000 pasien) + on-site test annotation (English).xlsx
│   │   └── Off-site Test Set/          # 1.000 citra (500 pasien) + off-site test annotation (English).xlsx
│   ├── FD3611/                         # Fundus klinis NIOH Bangladesh: 3.611 PNG RGBA + fd3611_master_metadata.csv
│   │   ├── FD3611/                     # 5 folder: Diabetic_Retinopathy, Normal, Media_Hazy, Optic_Disc_Disorder, Myopic_Retinopathy
│   │   └── Supporting_Documents/       # Sertifikat validasi dokter mata & IRB
│   └── gunavenkatdoddi-kaggle/         # Dataset kompilasi Kaggle: 4.217 citra (4 kelas SRS tanpa split bawaan)
│       └── dataset/                    # cataract (1.038), diabetic_retinopathy (1.098), glaucoma (1.007), normal (1.074)
├── db/
│   └── init.sql                        # DDL PostgreSQL 14+ (constraint CHECK kelas AI & VARCHAR(30) model_version)
├── docs/                               # Dokumentasi SRS, laporan model, dan hasil audit dataset
│   ├── SRS_IrisVision_AI_v2.1.docx     # Dokumen spesifikasi kebutuhan sistem (SRS v2.1)
│   ├── AI_MODEL_REPORT.md              # Laporan baseline awal MobileNetV2 from scratch
│   ├── dataset-audit-report.md         # Laporan audit lengkap 6 aspek untuk 3 dataset baru (17.828 citra)
│   ├── assets/datasets_audit_samples.png # Contact sheet 24 sampel verifikasi visual lintas 3 dataset & anomali
│   ├── model-documentation.md          # Dokumen panduan & peta pengembangan model CNN ini
│   ├── DATABASE.md, INSTALLATION.md, TRACEABILITY_MATRIX.md, USER_GUIDE.md, BACKUP_RESTORE.md, openapi.json
├── experiments/                        # Ruang kerja utama riset, audit, pelatihan, & evaluasi di branch image-clasification
│   ├── common/
│   │   └── audit_dataset.py            # Script CLI auditor multi-dataset reusable (read-only, stdlib + Pillow + NumPy)
│   └── mobilenetv2_scratch/            # Baseline eksisting MobileNetV2 (weights=None) — pertahankan outputs/ tetap utuh
│       ├── train_mobilenetv2.py        # Template script training PyTorch + AMP + CosineAnnealingLR + Early Stopping
│       ├── evaluate_mobilenetv2.py     # Template evaluasi test set, confusion matrix, benchmark CPU, 20 sampel Grad-CAM
│       ├── gradcam.py                  # Modul reusable GradCAM + overlay_heatmap
│       └── outputs/                    # best_mobilenetv2.pt (Epoch 26), config.json, metrics.json, confusion_matrix.png
└── frontend/                           # SPA React 19 + Vite 6 (di luar cakupan branch image-clasification)
```

### 1.2 Tech Stack & Lingkungan Eksekusi ML
- **Framework Deep Learning:** **PyTorch (`torch` & `torchvision`)** — bukan TensorFlow/Keras (terverifikasi pada `experiments/mobilenetv2_scratch/train_mobilenetv2.py:11-15`, `backend/app/services/ai_service.py:17-20`, dan `backend/Dockerfile:10`).
- **Versi Python & Environment Lokal:**
  - **Target Proyek:** **Python 3.12** (`backend/Dockerfile:1` menggunakan `python:3.12-slim`).
  - **Kondisi Lokal:** Folder `.venv/` belum dibuat; `uv 0.11.8` dan **CPython 3.12.13** sudah tersedia di mesin lokal sehingga script ringan dapat langsung dijalankan lewat `uv run --python 3.12 ...` dan environment training PyTorch CUDA dapat dibuat dengan `uv venv .venv --python 3.12`.
  - **Hardware GPU Lokal:** **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (VRAM `6144 MiB`, Driver `591.86`) — sangat memadai untuk melatih MobileNetV2 dan ResNet-50 dengan PyTorch CUDA + AMP FP16.
- **Dependensi Inti & Gap ML:**
  - `backend/requirements.txt` (baris 1–16) berisi dependensi API & citra (`fastapi==0.115.8`, `pillow>=11.0.0`, `numpy>=2.0.0`, `opencv-python-headless>=4.10.0`, `pytest==8.3.4`), sedangkan `torch`, `torchvision`, `scikit-learn`, dan `matplotlib` belum dicatat di file `requirements` khusus eksperimen (di Docker, `torch`/`torchvision` CPU diinstal terpisah pada `backend/Dockerfile:10`).

---

## 2. Status Progres Pengembangan Model & Dataset

| Komponen | Status | Bukti File & Referensi | Catatan Evaluasi Teknis |
| :--- | :---: | :--- | :--- |
| **Dataset & Audit Kualitas Data** | **Selesai (Audit) / WIP (Manifest Split)** | `datasets/{OIA-ODIR,FD3611,gunavenkatdoddi-kaggle}/`; `experiments/common/audit_dataset.py`; `docs/dataset-audit-report.md`; `docs/assets/datasets_audit_samples.png` | Audit 6 aspek pada **17.828 citra** selesai (0 korup, 0 *false positive* pada deteksi *near-duplicate* 2-tahap). **Tahap berikutnya:** membangun *manifest* dataset bersih (*patient-grouped split*, bebas duplikat lintas dataset, bebas komorbiditas & non-fundus). |
| **Preprocessing & Augmentasi Citra** | **Parsial / WIP** | `experiments/mobilenetv2_scratch/train_mobilenetv2.py:20-62`; `backend/app/services/image_service.py:34-94`; `backend/app/services/ai_service.py:130-134` | Pipeline baseline *from scratch* sudah ada. **Belum ada:** loader multi-sumber dengan komposit aman `RGBA -> RGB` latar hitam (untuk `FD3611`), normalisasi ImageNet untuk *transfer learning*, serta keselarasan `FOV-crop` antara training dan inferensi. |
| **Arsitektur & Training Model** | **Parsial / WIP** | `experiments/mobilenetv2_scratch/train_mobilenetv2.py:120-237`; `outputs/best_mobilenetv2.pt` | Baseline **MobileNetV2 *from scratch*** lama sudah ada (akurasi test `85,65%`, recall `GLAUKOMA` `66,18%` pada dataset lama). **Belum ada:** training ulang **MobileNetV2** dan **ResNet-50** pada komposisi dataset baru yang bersih (*head-to-head*). |
| **Evaluasi & Metrik** | **Parsial / WIP** | `experiments/mobilenetv2_scratch/evaluate_mobilenetv2.py:92-183`; `outputs/metrics.json`; `outputs/confusion_matrix.png` | Template evaluasi klasifikasi, confusion matrix, latensi CPU, dan 20 sampel Grad-CAM sudah tersedia. **Belum ada:** grafik kurva *training/validation loss & accuracy* (`training_curves.png`), evaluasi pada *hold-out test set* `OIA-ODIR`, dan tabel perbandingan MobileNetV2 vs ResNet-50. |
| **Integrasi Inferensi (`ai_service.py`)** | **Selesai (MobileNetV2) / Parsial (ResNet-50)** | `backend/app/services/ai_service.py:86-192`; `backend/app/services/triage.py:42-133`; `backend/tests/test_api_e2e.py` | Inferensi MobileNetV2 + Grad-CAM + `TriageEngine` berjalan end-to-end. **Catatan:** `ai_service.py:124` & `153` masih mengunci `models.mobilenet_v2` dan `self._model.features[-1]`; baru akan diadaptasi di tahap akhir jika ResNet-50 terpilih sebagai model pemenang. |
| **Dokumentasi Model & Konfigurasi** | **Selesai (Audit) / Parsial (Env ML)** | `docs/model-documentation.md`, `docs/dataset-audit-report.md`, `docs/AI_MODEL_REPORT.md`, `docs/SRS_IrisVision_AI_v2.1.docx`, `.gitignore:10` | Dokumentasi audit & peta model lengkap; `datasets/` sudah diabaikan di `.gitignore:10`. **Belum ada:** `experiments/requirements-ml.txt` untuk reproduktifitas environment training. |

---

## 3. Kontrak Integrasi untuk Model CNN

Agar model pemenang (baik MobileNetV2 maupun ResNet-50) dapat langsung diintegrasikan ke backend tanpa merusak database, `TriageEngine`, PDF rujukan, maupun UI, model **wajib** mematuhi kontrak berikut:

### 3.1 Kontrak Input & Format Checkpoint Model (`.pt`)
1. **Lokasi & Struktur Dictionary `.pt` (`backend/app/config.py:28`, `backend/app/services/ai_service.py:114-126`):**
   Backend memuat dictionary PyTorch melalui `torch.load(settings.MODEL_PATH, map_location="cpu", weights_only=False)` dengan key wajib:
   ```python
   {
       "model_version": "ResNet50-odir-ft-v1.0.0",     # WAJIB <= 30 karakter! (db/init.sql:83)
       "architecture": "resnet50",                     # "mobilenet_v2" | "resnet50"
       "pretrained": True,                             # Metadata rezim pelatihan
       "model_state_dict": model.state_dict(),         # Hanya bobot model (JANGAN simpan optimizer state!)
       "class_to_idx": {                               # Urutan indeks kanonik 4 kelas (WAJIB)
           "cataract": 0,
           "diabetic_retinopathy": 1,
           "glaucoma": 2,
           "normal": 3,
       },
       "srs_label_map": {                              # Pemetaan kelas kanonik -> kode SRS (WAJIB)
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
2. **Praproses Input saat Inferensi (`ai_service.py:130-146`):**
   - Citra masuk berupa `JPEG` atau `PNG` (`RGB` bersih tanpa EXIF, maks. 10 MB, rekomendasi `>= 512px` di `config.py:31`).
   - Transformasi inferensi: `Image.open(path).convert("RGB")` → `transforms.Resize((input_size, input_size))` (`224×224`) → `transforms.ToTensor()` (`[0.0, 1.0]`, shape `(1, 3, 224, 224)`) → `transforms.Normalize(mean=ckpt["train_mean"], std=ckpt["train_std"])`.

### 3.2 Kontrak Output Inferensi, Database, & Triase
- **Kode Label Kelas SRS (*Strict Enum*):** `kelas_prediksi` dan keempat key pada `probabilitas` **WAJIB** bernilai tepat **`"NORMAL"`**, **`"KATARAK"`**, **`"DR"`**, dan **`"GLAUKOMA"`** (dikunci oleh `CHECK` di `db/init.sql:84`, `triage.py:9-16`, dan `pdf_service.py:19-24`).
- **Panjang `model_version`:** Maksimal **30 karakter** (`VARCHAR(30) NOT NULL` pada `db/init.sql:83` dan `backend/app/models.py:124`).
- **Skor & Triase:** `confidence` (`Numeric(4, 3)`, `[0.000, 1.000]`) dievaluasi terhadap `ambang_confidence` Faskes (default `0.50`) pada aturan `T-4` (`triage.py:86`); `probabilitas` berupa JSONB 4 kelas (4 desimal, jumlah ~1,0).
- **Grad-CAM & Batas Latensi:** Overlay PNG RGB `224×224` (`0.55` citra asli + `0.45` `COLORMAP_JET`, `ai_service.py:164-174`). Target latensi CPU + Grad-CAM sesuai SRS `NFR-PER-01` adalah **`<= 5.000 ms`** dengan *hard timeout* API `30 detik` (`config.py:29`).

### 3.3 Isolasi Area Kerja & Konvensi Direktori pada Branch `image-clasification`
- **Area yang Dijaga Utuh Selama Fase Eksperimen:**
  - Jangan menyentuh `frontend/`, `db/`, maupun `experiments/mobilenetv2_scratch/outputs/best_mobilenetv2.pt` (masih dipakai `backend/tests/test_api_e2e.py:170`).
  - Tunda modifikasi `backend/app/services/ai_service.py` dan `backend/app/config.py` sampai model pemenang terpilih.
- **Konvensi Penempatan Kode Eksperimen:**
  ```text
  experiments/
  ├── common/                     # Utilitas bersama (audit_dataset.py, dataset builder/manifest, shared evaluator)
  ├── mobilenetv2_scratch/        # Baseline lama (pertahankan utuh sebagai pembanding awal)
  ├── mobilenetv2_v2/             # Eksperimen MobileNetV2 pada dataset bersih baru (scratch / pretrained)
  ├── resnet50_v2/                # Eksperimen ResNet-50 pada dataset bersih baru (scratch / pretrained)
  └── comparison/                 # Grafik kurva loss/acc & laporan perbandingan MobileNetV2 vs ResNet-50
  ```

---

## 4. Audit Kesiapan Khusus MobileNetV2 & ResNet-50

### 4.1 Ringkasan Komparatif 3 Dataset Baru (Berdasarkan Hasil Audit Aktual)
Detail lengkap, tabel silang *Folder × CSV*, verifikasi Excel, dan contoh pasangan *near-duplicate* terdokumentasi di [docs/dataset-audit-report.md](file:///d:/IrisVision-0.2/docs/dataset-audit-report.md) serta bukti visual pada [docs/assets/datasets_audit_samples.png](file:///d:/IrisVision-0.2/docs/assets/datasets_audit_samples.png).

| Aspek Audit Aktual | `datasets/OIA-ODIR/` | `datasets/FD3611/` | `datasets/gunavenkatdoddi-kaggle/` |
| :--- | :--- | :--- | :--- |
| **Total Citra & Korup** | **10.000** (`0` korup, 5.000 pasien × OD/OS) | **3.611** (`0` korup, 1 file `desktop.ini`) | **4.217** (`0` korup, tanpa split bawaan) |
| **Format, Mode, & Resolusi** | `.jpg` `RGB`, med `2592×1728` (`25` < 512px) | `.png` **`RGBA`**, med `1362×1403` (`0` < 512px) | Campuran `.jpg`/`.jpeg`/`.png`, **`1.240` (29,4%) `256×256` (< 512px)** |
| **4 Kelas SRS Bersih** | **7.077** mata (*eye-level*): `KATARAK` 413, `DR` 1.996, `GLAUKOMA` 324, `NORMAL` 4.344 | **2.569** folder (`DR` 349 / **329** valid CSV; `NORMAL` 2.220 / **2.218** valid CSV); **`KATARAK` & `GLAUKOMA` = 0** | **4.217** (`cataract` 1.038, `DR` 1.098, `glaucoma` 1.007, `normal` 1.074) — **tetapi campuran sub-sumber** |
| **Imbalance Ratio (4 SRS)** | `12,60:1` s.d. `13,63:1` (per split) | `6,36:1` (`NORMAL` vs `DR`) | `1,09:1` (seimbang semu karena augmentasi offline) |
| **Anomali Label / Metadata** | **1.689** pasien mata asimetris; **654** komorbiditas; **5** non-fundus resmi (`4` *anterior segment*, `1` *no fundus*); **16** praproses khusus | `Cataract` tidak ada di CSV; `146` mata `Glaucoma` di CSV tidak ada foldernya; **171** mismatch folder vs CSV; `4` grup SHA-256 duplikat | `100% DR` = EyePACS `.jpeg`; `100% normal` = OIA-ODIR `.jpg`; `1.240` file `_<id>_<rand>.jpg` aug offline `256px`; `2` grup konflik SHA-256 (`cataract`↔`glaucoma`) |
| **Kebocoran Lintas Dataset (Verifikasi 2-Tahap)** | **`1.827`** pasangan terverifikasi ke `gunavenkatdoddi-kaggle` (**0** ke `FD3611`) | **`0`** pasangan ke `OIA-ODIR` maupun `gunavenkatdoddi-kaggle` | **`1.678`** nama file identik dari `OIA-ODIR Training Set` (`1.009` pasien) + `15` pasangan *near-duplicate* ke `OIA-ODIR On-site/Off-site Test` |
| **Status Kelayakan** | **Tulang Punggung & Benchmark Uji Emas** | **Suplemen Selektif (`DR` & `NORMAL` Valid CSV saja)** | **Hanya Suplemen Non-Duplikat (Utamakan HD PNG `cataract`/`glaucoma`)** |

### 4.2 Kode Template Acuan yang Tersedia
- `experiments/common/audit_dataset.py`: Sudah menyediakan parser `.xlsx` `OIA-ODIR` berbasis atribut referensi sel (`r="E2"`), pembacaan `fd3611_master_metadata.csv`, `crop_fundus_fov()`, komposit aman `RGBA -> RGB`, serta deteksi *near-duplicate* 2-tahap yang dapat diimpor ulang oleh builder dataset training.
- `experiments/mobilenetv2_scratch/train_mobilenetv2.py` (241 baris), `evaluate_mobilenetv2.py` (194 baris), dan `gradcam.py` (87 baris): Sudah memuat template *deterministic seed*, AMP FP16, `AdamW`, `CosineAnnealingLR`, *early stopping* berbasis `val_macro_f1`, benchmark latensi CPU, dan `GradCAM` yang *model-agnostic*. *(Catatan: `train_mobilenetv2.py:18` dan `evaluate_mobilenetv2.py:22` masih merujuk ke path lama `/dataset2_balanced`, sehingga script baru wajib membaca dari manifest dataset bersih).*

### 4.3 Potensi Masalah Teknis Kritis untuk MobileNetV2 & ResNet-50
1. **Bahaya *Shortcut Learning* dari Sub-Sumber Campuran (`gunavenkatdoddi-kaggle`):**
   ResNet-50 (~23,5 juta parameter) akan sangat mudah mempelajari korelasi palsu dari asal sub-sumber (`DR` = EyePACS `.jpeg` dengan `Mean R/B = 2.02` & sudut terang pada 104 citra; `normal` = OIA-ODIR `.jpg`; `cataract`/`glaucoma` = 1.240 file augmentasi `256×256` + 29 citra tepi putih `cMean=255.0`). Jangan melatih model secara mentah pada `gunavenkatdoddi-kaggle`.
2. **Kebocoran Lintas Dataset & Pasien (`OIA-ODIR` ↔ `gunavenkatdoddi-kaggle`):**
   Menggabungkan `gunavenkatdoddi-kaggle` ke `train` tanpa menghapus seluruh 1.678+ berkas duplikat OIA-ODIR (serta pasangan *verified near-duplicate* ke `On-site`/`Off-site Test Set`) akan merusak validitas evaluasi. Selain itu, di internal `OIA-ODIR` ditemukan pula pasangan *near-duplicate* lintas split (`480` pasangan) yang wajib dibersihkan sebelum finalisasi split.
3. **Penanganan Aman Mode `RGBA` pada `FD3611`:**
   Seluruh 3.611 citra `FD3611` bertipe `RGBA` transparan. Wajib gunakan `Image.alpha_composite(black_bg, rgba).convert("RGB")` pada DataLoader agar sudut gambar selalu konsisten hitam `(0, 0, 0)` sama seperti `OIA-ODIR` dan foto kamera klinis Faskes.
4. **Perbedaan Praproses Normalisasi (*From Scratch* vs *Pretrained ImageNet*):**
   Di PyTorch `torchvision`, baik `MobileNet_V2_Weights.IMAGENET1K_V2` maupun `ResNet50_Weights.IMAGENET1K_V2` sama-sama memakai input RGB `[0.0, 1.0]` dengan normalisasi ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). Jika melatih *from scratch* (`weights=None`), hitung `train_mean`/`train_std` eksak khusus dari manifest `train` bersih, lalu simpan ke dalam checkpoint `.pt` agar `ai_service.py:121-133` otomatis sinkron.
5. **Perbedaan Arsitektur, Classifier, Target Layer Grad-CAM, & Ukuran File `.pt`:**

| Aspek Teknis (`torchvision.models`) | MobileNetV2 (`mobilenet_v2`) | ResNet-50 (`resnet50`) | Risiko jika Tidak Disesuaikan |
| :--- | :--- | :--- | :--- |
| **Jumlah Parameter (4 kelas)** | ~2,23 Juta | ~23,52 Juta (~10,5× lebih besar) | ResNet-50 mudah *overfit* & butuh LR lebih kecil (`1e-4` saat fine-tuning) |
| **Layer Classifier Terakhir** | `model.classifier[1]` (`Linear(1280, 4)`) | `model.fc` (`Linear(2048, 4)`) | `AttributeError` saat mengganti head klasifikasi |
| **Target Layer Grad-CAM** | `model.features[-1]` (`7×7`, `1280` ch) | **`model.layer4[-1]`** (`7×7`, `2048` ch) | **`AttributeError: 'ResNet' object has no attribute 'features'`** di evaluasi & `ai_service.py:153` |
| **Ukuran Checkpoint (`state_dict`)** | ~8,8 MB | **~94 – 98 MB** | Mendekati batas **100 MB/file GitHub**! Jangan simpan `optimizer.state_dict()` (~280 MB) dan masukkan `*.pt` eksperimen besar ke `.gitignore` |
| **Estimasi Latensi CPU + Grad-CAM** | ~172 ms (terukur di baseline) | ~500 – 900 ms | Tetap aman di bawah batas `NFR-PER-01` (`<= 5.000 ms`) |

---

## 5. Rekomendasi Langkah Kerja Prioritas

1. **Setup Virtual Environment Python 3.12 + PyTorch CUDA (`RTX 3050 6GB`):**
   - Buat `.venv` lokal memakai `uv venv .venv --python 3.12`, instal PyTorch CUDA, `torchvision`, `scikit-learn`, `matplotlib`, `pillow`, dan `opencv-python-headless`, lalu dokumentasikan di `experiments/requirements-ml.txt`.
2. **Bangun Script Pembuat Manifest Dataset Bersih (`experiments/common/build_manifest.py`):**
   - Pertahankan **folder `datasets/` tetap *read-only***; simpan hasil kurasi sebagai file manifest (`train`/`val`/`test`) yang memuat:
     - **Hold-out `test` emas:** `OIA-ODIR On-site Test Set` + `Off-site Test Set` (hanya 4 kelas SRS bersih *eye-level*, buang 5 non-fundus, 16 praproses khusus, dan komorbiditas).
     - **`train` & `val` (patient-grouped stratified 85/15):** `OIA-ODIR Training Set` (4 kelas SRS bersih *eye-level*) + suplemen **hanya ke `train`** berupa `FD3611` valid CSV (`DR` 329 + subset `Normal` valid CSV) dan suplemen HD PNG non-duplikat dari `gunavenkatdoddi-kaggle` (`cataract_*.png` & `Glaucoma_*.png`) setelah membuang seluruh duplikat SHA-256 & *verified near-duplicate* terhadap `val`/`test`.
3. **Bangun Pipeline Training & Evaluasi Terpadu untuk MobileNetV2 vs ResNet-50:**
   - Gunakan *class-weighted* `CrossEntropyLoss` (atau `WeightedRandomSampler`) untuk menangani ketimpangan kelas (`GLAUKOMA` & `KATARAK`), `SEED = 42`, komposit `RGBA -> RGB` latar hitam, serta *early stopping* berbasis **`val_macro_f1`**.
   - Simpan otomatis `history.json`, grafik `training_curves.png` (Loss, Accuracy, Macro-F1), `confusion_matrix.png`, `metrics.json`, dan 20 sampel visual `gradcam_samples/` dengan target layer dinamis (`features[-1]` vs `layer4[-1]`) serta `model_version <= 30` karakter.
4. **Jalankan Eksperimen *Head-to-Head* & Bandingkan Metrik Klinis SRS:**
   - Evaluasi MobileNetV2 vs ResNet-50 pada *hold-out test set* identik berdasarkan: **Test Accuracy** (`>= 85%`), **Macro F1-Score**, **Per-Class Recall** (prioritas utama mengangkat `GLAUKOMA` dari `66,18%` → `>= 80%`), **Latensi CPU + Grad-CAM** (`<= 5.000 ms`), ukuran file `.pt`, dan kualitas klinis peta perhatian Grad-CAM.
5. **Integrasi Model Pemenang ke `ai_service.py` (Tahap Akhir) & Uji E2E:**
   - Setelah model pemenang ditetapkan, adaptasi `backend/app/services/ai_service.py` (baris 124 & 153) agar membaca key `"architecture"` secara dinamis (`mobilenet_v2` maupun `resnet50`) tanpa mengubah kontrak `InferenceOutput`, lalu jalankan `pytest backend/tests/` untuk memastikan seluruh alur screening, triase `T-1..T-5`, dan PDF tetap lulus 100%.
