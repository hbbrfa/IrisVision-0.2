# Laporan Audit Komprehensif Dataset Citra Fundus Retina

- **Target Direktori Audit:** `datasets`
- **Dataset Terdeteksi (3):** `FD3611`, `OIA-ODIR`, `gunavenkatdoddi-kaggle`
- **Total Citra Dipindai:** **17,828** berkas gambar (0 korup)
- **Waktu Pemindaian:** `198.89` detik (mode *read-only*, 0 file diubah)
- **Tanggal Audit:** 2026-12-21 21:47:22
- **Script Auditor:** `experiments/common/audit_dataset.py`

---

## 1. Ringkasan Eksekutif & Status Kelayakan Dataset

Audit *read-only* telah dijalankan pada seluruh citra aktual di disk untuk menilai kesiapan ketiga dataset terhadap kontrak sistem **IrisVision AI v2.1** (4 kelas tunggal: `KATARAK`, `DR`, `GLAUKOMA`, `NORMAL`; citra fundus retina; target SRS `Accuracy >= 85%` dan `Recall GLAUKOMA >= 80%`).

| Dataset | Total Citra | 4 Kelas SRS Bersih | Status Kelayakan | Ringkasan Alasan Teknis |
| :--- | ---: | ---: | :---: | :--- |
| `FD3611` | 3,611 | 2,569 | **Parsial (Hanya `DR` & `NORMAL` Layak; `KATARAK`/`GLAUKOMA` Tidak Layak)** | Fundus klinis asli PNG `RGBA` beresolusi tinggi, namun `Cataract` **tidak ada** (`Media_Hazy` hanya proksi kekeruhan media) dan `Optic_Disc_Disorder` memuat **0** baris `Glaucoma` pada CSV, serta terdapat mismatch folder vs CSV. |
| `OIA-ODIR` | 10,000 | 7,077 | **Siap Latih (Setelah Filter Eye-Level)** | Standar emas klinis (5.000 pasien, 3 split resmi). Wajib gunakan label *eye-level* (bukan kolom pasien), buang komorbiditas/penyakit lain, 5 citra non-fundus resmi, dan 16 citra praproses khusus. |
| `gunavenkatdoddi-kaggle` | 4,217 | 4,217 | **Perlu Revisi / Deduplikasi Ketat** | Memiliki 4 kelas tepat kontrak SRS, **tetapi** merupakan kompilasi campuran sub-sumber (OIA-ODIR + EyePACS + offline aug `256x256` + HD PNG) dengan kebocoran besar ke `OIA-ODIR` dan risiko tinggi *shortcut learning*. |

### Matriks Kelayakan Per Kelas SRS (Kesimpulan Cepat)

| Kelas SRS | `OIA-ODIR` (Eye-Level Bersih) | `gunavenkatdoddi-kaggle` | `FD3611` (Folder × CSV) | Keputusan Awal |
| :--- | :--- | :--- | :--- | :--- |
| **`KATARAK`** | 413 mata (bersih) | 1,038 (campuran ODIR + aug 256px + PNG) | **Tidak Tersedia** (`Media_Hazy` bukan katarak murni) | Gunakan `OIA-ODIR` + suplemen non-duplikat HD PNG Kaggle (buang duplikat ODIR & evaluasi hati-hati aug `256px`). |
| **`DR`** | 1,996 mata (bersih) | 1,098 (100% EyePACS `.jpeg`) | 349 folder (`329` valid CSV) | Sumber sangat kaya: `OIA-ODIR` + `FD3611` (hanya baris cocok CSV) + EyePACS (wajib hati-hati *domain shortcut* `.jpeg`). |
| **`GLAUKOMA`** | 324 mata (bersih) | 1,007 (campuran ODIR + aug 256px + PNG) | **Tidak Tersedia** (0 `Glaucoma` di folder `Optic_Disc_Disorder`) | Gunakan `OIA-ODIR` + suplemen non-duplikat HD PNG Kaggle; jangan campurkan `Optic_Disc_Disorder` FD3611. |
| **`NORMAL`** | 4,344 mata (bersih) | 1,074 (mayoritas duplikat ODIR `.jpg`) | 2,220 folder (`2.218` valid CSV) | Gunakan `OIA-ODIR` + `FD3611` (valid CSV); keluarkan duplikat ODIR dari Kaggle. |

## 2. Mengapa Audit Dataset Wajib Dilakukan Sebelum Training CNN

Dalam *Deep Learning* medis (terutama perbandingan arsitektur **MobileNetV2** vs **ResNet-50**), kualitas data menentukan batas atas (*ceiling*) performa model jauh lebih kuat dibandingkan sekadar menambah kedalaman layer atau tuning *hyperparameter*. Tiga risiko klasik yang dicegah oleh audit ini:

1. ***Shortcut Learning* (Jalan Pintas Artefak Kamera/Format):** Jaringan konvolusi seperti ResNet-50 (23,5 juta parameter) sangat lihai mengeksploitasi korelasi palsu. Jika kelas `DR` didominasi foto `.jpeg` kamera EyePACS, kelas `NORMAL` didominasi PNG `RGBA` FD3611 (latar transparan), dan kelas `KATARAK` didominasi foto `256x256` hasil augmentasi offline, CNN dapat mencapai akurasi 98% di laboratorium dengan hanya menebak **jenis kamera, resolusi, atau warna bingkai sudut**—bukan mikroaneurisma, *optic cup-to-disc ratio*, atau kekeruhan lensa. Akibatnya model gagal total di Puskesmas/RS.
2. ***Data Leakage* (Kebocoran Gambar, Lintas Resolusi, & Level Pasien):** Jika foto pasien yang sama (atau versi *crop/resize* dari `OIA-ODIR` yang terselip di `gunavenkatdoddi-kaggle`) hadir di `train` sekaligus `test`, ResNet-50 yang berkapasitas besar akan tampak jauh lebih unggul daripada MobileNetV2 hanya karena lebih cepat **menghafal anatomi pembuluh darah pasien**, bukan karena kemampuan generalisasi lebih baik.
3. ***Label Noise* & Ketimpangan Kelas (*Class Imbalance*):** Menggabungkan label pasien OIA-ODIR langsung ke kedua mata atau memasukkan `Media_Hazy` / `Optic_Disc_Disorder` FD3611 tanpa verifikasi CSV menyuntikkan label bertentangan yang menurunkan kalibrasi *confidence* dan merusak aturan triase `T-4` (`ambang_confidence = 0.50`).

## 3. Metodologi & Cara Kerja Setiap Tahap Audit

Seluruh pemeriksaan diotomatisasi secara *read-only* dalam satu script modular [audit_dataset.py](file:///d:/IrisVision-0.2/experiments/common/audit_dataset.py) yang memanfaatkan `concurrent.futures.ProcessPoolExecutor` dengan library super ringan (Python stdlib + `Pillow` + `NumPy`):

| Tahap | Metode Teknis di `audit_dataset.py` | Alasan Memilih Metode Ini |
| :---: | :--- | :--- |
| **1** | **Auto-Discovery & Parser Metadata Eksak:** Parser `.xlsx` berbasis `zipfile` + `xml.etree.ElementTree` yang memetakan kolom dari atribut referensi sel (`r="E2"`), bukan indeks urutan tag `<c>`; plus cross-tab `fd3611_master_metadata.csv`. | Mencegah pergeseran kolom XML bila ada sel kosong di Excel OIA-ODIR tanpa menambah dependensi eksternal, serta memverifikasi kecocokan folder vs CSV pada FD3611 secara 100% eksak. |
| **2** | **Uji Integritas & Audit Alpha (`RGBA`):** `Image.open()` diikuti `img.load()` penuh pada tiap berkas, deteksi ekstensi, dimensi `< 512 px`, serta pengecekan warna RGB tersembunyi di balik piksel transparan (`alpha < 128`). | Menangkap berkas korup/terpotong sebelum training dan mendeteksi risiko perubahan warna sudut latar saat PNG `RGBA` (FD3611) dikonversi ke `RGB`. |
| **3** | **Heuristik Modalitas Piksel + Contact Sheet:** Mengukur kecerahan rata-rata 4 patch sudut `10%x10%` (`corner_mean > 45.0`) dan rasio dominasi Merah/Biru area tengah `50%x50%` (`R/B < 1.15` saat `B > 45`), plus rendering 24 sampel via `Pillow`. | Foto fundus standar memiliki bingkai sudut gelap dan pantulan retina dominan merah-oranye. Heuristik ini menangkap foto segmen anterior/eksternal maupun citra praproses khusus, lalu diverifikasi langsung lewat contact sheet visual. |
| **4** | **SHA-256 + Verifikasi Near-Duplicate 2-Tahap (`Inscribed-FOV H+V dHash <= 4` + Korelasi Gradien Kanal Hijau `24x24`):** Tahap 1 menyaring kandidat `O(N)` memakai *5-chunk pigeonhole bucketing* pada dHash 64-bit H+V di persegi dalam lingkaran FOV (`16%..84%`); Tahap 2 memverifikasi struktur pembuluh darah lewat korelasi gradien kanal Hijau (`grad_r >= 0.90` & `rgb_r >= 0.97`, atau `mae <= 0.035` & `rgb_r >= 0.88`). | SHA-256 gagal menangkap duplikat beda resolusi/crop (`2304x1728` OIA-ODIR vs `512x512` Kaggle), sedangkan dHash tunggal pada foto fundus memicu *false positive* akibat kemiripan gradasi cahaya makula -> diskus optikus. Verifikasi 2-tahap mengeliminasi *false positive* dan hanya meloloskan duplikat sungguhan. |
| **5** | **Regex Patient-ID OD/OS & Offline Augmentation:** Mengekstrak pola `_left`/`_right`, prefix `aug_`, suffix `_0_<digits>`, dan pola `_<idx>_<7digit>.jpg`, lalu menyilangkan ID pasien antar split dan antar dataset. | Mengukur risiko *patient-level leakage* dan *double augmentation* (augmentasi on-the-fly di atas citra yang sudah diaugmentasi offline). |
| **6** | **Statistik Warna RGB Paralel Eksak:** Mengakumulasi `sum(X)` dan `sum(X^2)` kanal R, G, B pada skala `[0, 1]` (`224x224`) di tiap worker, lalu menghitung `std = sqrt(E[X^2] - E[X]^2)`. | Menghasilkan `mean` dan `std` populasi yang persis secara matematis untuk mendeteksi *color domain shift* antar kamera/dataset. |

## 4. Hasil Audit Lengkap (6 Aspek Pemeriksaan)

### 4.1 Struktur Folder, Verifikasi Metadata, & Distribusi Kelas

#### A. Ringkasan Distribusi 4 Kelas Kontrak SRS vs Luar Kontrak per Dataset & Split

| Dataset | Split | `KATARAK` (Clean) | `DR` (Clean) | `GLAUKOMA` (Clean) | `NORMAL` (Clean) | Proksi / Ambigu | Komorbiditas | Penyakit Lain | Non-Fundus (Meta) | Total | Imbalance Ratio (4 SRS) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FD3611` | `all` | 0 | 349 | 0 | 2,220 | 751 | 0 | 291 | 0 | **3,611** | **6.36:1** |
| `OIA-ODIR` | `Off-site Test Set` | 45 | 204 | 32 | 430 | 0 | 64 | 223 | 2 | **1,000** | **13.44:1** |
| `OIA-ODIR` | `On-site Test Set` | 81 | 391 | 65 | 819 | 0 | 117 | 527 | 0 | **2,000** | **12.60:1** |
| `OIA-ODIR` | `Training Set` | 287 | 1,401 | 227 | 3,095 | 0 | 473 | 1,514 | 3 | **7,000** | **13.63:1** |
| `gunavenkatdoddi-kaggle` | `all` | 1,038 | 1,098 | 1,007 | 1,074 | 0 | 0 | 0 | 0 | **4,217** | **1.09:1** |

#### B. Audit Mendalam Metadata `FD3611` (`fd3611_master_metadata.csv`)

- **Berkas Metadata:** `datasets/FD3611/FD3611/metadata/fd3611_master_metadata.csv` — Total **2,270** baris, **2,267** `PatientID` unik (terdapat **3** `PatientID` muncul 2× di CSV: `499211` (2x), `24993` (2x), `70283` (2x)).
- **Daftar Seluruh Kolom CSV (6 kolom):** `SerialNo`, `PatientID`, `Age`, `Gender`, `Left`, `Right`.
- **File Non-Gambar Terdeteksi di Folder Citra:** `datasets/FD3611/FD3611/Optic_Disc_Disorder/desktop.ini`.

**Seluruh Nilai Unik Label/Diagnosis pada Kolom `Left` dan `Right` di `fd3611_master_metadata.csv`:**

| Nilai Label di CSV (Persis Sesuai File) | Jumlah di Kolom `Left` | Jumlah di Kolom `Right` | Total Mata di CSV | Catatan Klinis / Kesesuaian SRS |
| :--- | ---: | ---: | ---: | :--- |
| `Chorioretinal Scar` | 5 | 4 | **9** | Di luar kontrak 4 kelas SRS |
| `Coats disease` | 0 | 1 | **1** | Di luar kontrak 4 kelas SRS |
| `Diabetic Retinopathy` | 163 | 167 | **330** | Cocok langsung -> `DR` |
| `Glaucoma` | 72 | 74 | **146** | **Ada di CSV (146 mata), TETAPI tidak ada foldernya di `FD3611/FD3611/`** |
| `Maculopathy` | 26 | 38 | **64** | Di luar kontrak 4 kelas SRS |
| `Media  Hazzy` | 0 | 1 | **1** | Proksi kekeruhan media (bukan diagnosis spesifik `KATARAK`; ada typo spasi/ejaan) |
| `Media Hazy` | 310 | 299 | **609** | Proksi kekeruhan media (bukan diagnosis spesifik `KATARAK`; ada typo spasi/ejaan) |
| `Myopic Retinopathy` | 96 | 101 | **197** | Di luar kontrak 4 kelas SRS |
| `Neuroretinitis` | 1 | 1 | **2** | Di luar kontrak 4 kelas SRS |
| `Normal` | 1,368 | 1,364 | **2,732** | Cocok langsung -> `NORMAL` |
| `Opic Atrophy` | 1 | 0 | **1** | Di luar kontrak 4 kelas SRS |
| `Opitc Atrophy` | 0 | 1 | **1** | Di luar kontrak 4 kelas SRS |
| `Optic Disc Disorder` | 132 | 123 | **255** | Kelainan diskus optikus umum (bukan spesifik `GLAUKOMA`) |
| `RD` | 10 | 10 | **20** | Di luar kontrak 4 kelas SRS |
| `Retinal Degeneration` | 27 | 27 | **54** | Di luar kontrak 4 kelas SRS |
| `Retinal Detachment` | 8 | 7 | **15** | Di luar kontrak 4 kelas SRS |
| `Retinal Hemorrhage` | 27 | 30 | **57** | Di luar kontrak 4 kelas SRS |
| `Retinal Vascular Occlusion` | 22 | 18 | **40** | Di luar kontrak 4 kelas SRS |
| `Retinal degeneration` | 1 | 2 | **3** | Di luar kontrak 4 kelas SRS |
| `Retinal ischemia` | 1 | 0 | **1** | Di luar kontrak 4 kelas SRS |
| `Retinocytoma` | 0 | 1 | **1** | Di luar kontrak 4 kelas SRS |
| `Vascular Alteration` | 0 | 1 | **1** | Di luar kontrak 4 kelas SRS |

- **Kolom Demografi Lainnya:** `Gender` = {'Female': 1097, 'Male': 1173}; `Age` (min=3, maks=86 tahun); `SerialNo` = nomor urut `1..2270`. **Kesimpulan Pasti:** Label `Cataract` **TIDAK ADA** di kolom mana pun pada `fd3611_master_metadata.csv`, sedangkan label `Glaucoma` ada pada **146 mata di CSV** namun **tidak ikut dipublikasikan** pada 5 folder gambar FD3611.

**Tabel Silang (*Cross-Tab*) `Nama Folder FD3611 × Label Mata di CSV`:**

| Nama Folder | `Normal` | `Media Hazy` | `Diabetic Retinopathy` | `Optic Disc Disorder` | `Myopic Retinopathy` | `Retinal Hemorrhage` | `Maculopathy` | `Retinal Degeneration` | `Retinal Vascular Occlusion` | `NOT_IN_CSV` | `Chorioretinal Scar` | `Retinal Detachment` | `Retinal degeneration` | `RD` | `Opic Atrophy` | `Optic Disc Disorder | Retinal Detachment` | `Opitc Atrophy` | Total Gambar | Mismatch vs CSV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Diabetic_Retinopathy` | 9 | 2 | 329 | 0 | 0 | 1 | 4 | 3 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **349** | **20** |
| `Media_Hazy` | 18 | 442 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **464** | **22** |
| `Myopic_Retinopathy` | 64 | 2 | 0 | 0 | 197 | 11 | 4 | 4 | 6 | 0 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | **291** | **94** |
| `Normal` | 2,218 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **2,220** | **2** |
| `Optic_Disc_Disorder` | 22 | 0 | 0 | 254 | 0 | 0 | 2 | 1 | 1 | 0 | 1 | 2 | 0 | 1 | 1 | 1 | 1 | **287** | **33** |

- **Contoh Mismatch Folder vs CSV FD3611:** `datasets/FD3611/FD3611/Diabetic_Retinopathy/128753_left.png` (folder `Diabetic_Retinopathy` vs CSV `Media Hazy`); `datasets/FD3611/FD3611/Diabetic_Retinopathy/129166_left.png` (folder `Diabetic_Retinopathy` vs CSV `Normal`); `datasets/FD3611/FD3611/Diabetic_Retinopathy/129405_left.png` (folder `Diabetic_Retinopathy` vs CSV `Normal`); `datasets/FD3611/FD3611/Diabetic_Retinopathy/130905_left.png` (folder `Diabetic_Retinopathy` vs CSV `Normal`); `datasets/FD3611/FD3611/Diabetic_Retinopathy/138727_right.png` (folder `Diabetic_Retinopathy` vs CSV `Normal`); `datasets/FD3611/FD3611/Diabetic_Retinopathy/138875_left.png` (folder `Diabetic_Retinopathy` vs CSV `Media Hazy`).

#### C. Verifikasi Parser Excel `.xlsx` & Pemetaan Eye-Level `OIA-ODIR`

Parser XML berbasis atribut referensi sel (`r="E2"`) memverifikasi bahwa jumlah pasien dan berkas gambar pada ketiga file anotasi Bahasa Inggris **100% cocok** dengan spesifikasi resmi:

| Split OIA-ODIR | Berkas Excel | Kolom | Pasien Resmi | Pasien Terbaca | Status | Citra di Disk | Hilang / Yatim | Pasien Mata Asimetris |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| `Training Set` | `datasets/OIA-ODIR/Training Set/Annotation/training annotation (English).xlsx` | 15 | 3,500 | 3,500 | **COCOK** | 7,000 | 0 / 0 | 1,202 |
| `On-site Test Set` | `datasets/OIA-ODIR/On-site Test Set/Annotation/on-site test annotation (English).xlsx` | 15 | 1,000 | 1,000 | **COCOK** | 2,000 | 0 / 0 | 312 |
| `Off-site Test Set` | `datasets/OIA-ODIR/Off-site Test Set/Annotation/off-site test annotation (English).xlsx` | 15 | 500 | 500 | **COCOK** | 1,000 | 0 / 0 | 175 |

- **Temuan Kritis Eye-Level:** Ditemukan total **1,689 pasien (dari 5.000)** dengan kondisi mata kiri dan kanan **berbeda kelas** (membuktikan label *patient-level* tidak boleh langsung disalin ke kedua mata), serta **5 citra non-fundus resmi** berdasarkan keyword Excel: `datasets/OIA-ODIR/Training Set/Images/1706_left.jpg` (`anterior segment image`), `datasets/OIA-ODIR/Training Set/Images/1710_right.jpg` (`anterior segment image`), `datasets/OIA-ODIR/Training Set/Images/4580_left.jpg` (`no fundus image`), `datasets/OIA-ODIR/Off-site Test Set/Images/1257_left.jpg` (`anterior segment image`), `datasets/OIA-ODIR/Off-site Test Set/Images/1322_right.jpg` (`anterior segment image`).
- **Contoh Mata Komorbiditas (Multi-Label):** `datasets/OIA-ODIR/Training Set/Images/2_left.jpg` (`laser spot，moderate non proliferative retinopathy`); `datasets/OIA-ODIR/Training Set/Images/6_right.jpg` (`moderate non proliferative retinopathy，epiretinal membrane`); `datasets/OIA-ODIR/Training Set/Images/11_left.jpg` (`moderate non proliferative retinopathy，hypertensive retinopathy`); `datasets/OIA-ODIR/Training Set/Images/11_right.jpg` (`moderate non proliferative retinopathy，hypertensive retinopathy`).

#### D. Komposisi Sub-Sumber Campuran pada `gunavenkatdoddi-kaggle`

| Kelas Folder | `odir_style_jpg` (`*_left/right.jpg`) | `eyepacs_dr_jpeg` (`*.jpeg`) | `kaggle_offline_aug_jpg` (`_<id>_<rand>.jpg`) | `hd_png_source` (`*.png`) | Total |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cataract` | 298 | 0 | 640 | 100 | **1,038** |
| `diabetic_retinopathy` | 0 | 1,098 | 0 | 0 | **1,098** |
| `glaucoma` | 306 | 0 | 600 | 101 | **1,007** |
| `normal` | 1,074 | 0 | 0 | 0 | **1,074** |

### 4.2 Integritas File, Format, Mode Warna, & Resolusi

| Dataset | Korup | Ekstensi File | Mode Warna | Lebar (min / med / maks) | Tinggi (min / med / maks) | Resolusi `< 512px` | `RGBA` Transparan (Hidden White BG) |
| :--- | ---: | :--- | :--- | :--- | :--- | ---: | ---: |
| `FD3611` | 0 | `.png`: 3,611 | `RGBA`: 3,611 | 674 / 1362 / 1676 | 698 / 1403 / 1657 | 0 (0.0%) | 3,611 (0 putih) |
| `OIA-ODIR` | 0 | `.jpg`: 10,000 | `RGB`: 10,000 | 160 / 2592 / 5184 | 120 / 1728 / 3456 | 25 (0.2%) | 0 (0 putih) |
| `gunavenkatdoddi-kaggle` | 0 | `.jpeg`: 1,098, `.jpg`: 2,918, `.png`: 201 | `RGB`: 4,217 | 256 / 512 / 2592 | 256 / 512 / 1728 | 1,240 (29.4%) | 0 (0 putih) |

- **Sorotan Resolusi `< 512px` pada `gunavenkatdoddi-kaggle`:** `cataract`: **640** citra, `glaucoma`: **600** citra (mayoritas merupakan citra augmentasi offline `256x256` yang berada di bawah batas rekomendasi `MIN_RECOMMENDED_PX = 512` pada `backend/app/config.py:31`).

### 4.3 Audit Modalitas Citra (Fundus Retina vs Curiga Non-Fundus/Anomali)

Heuristik objektif berbasis piksel (`corner_mean > 45` atau `center R/B < 1.15` saat `B > 45`) dijalankan pada seluruh citra valid setelah komposit aman `RGBA -> RGB` di atas latar hitam:

| Dataset | Split | Kategori / Kelas | Total | Curiga Non-Fundus/Anomali | % Curiga | Sudut Terang (`>45`) | Dominasi Merah Rendah (`R/B<1.15`) | Rata-rata `corner_mean` | Rata-rata `R/B` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FD3611` | `all` | `Diabetic_Retinopathy` | 349 | 0 | 0.00% | 0 | 0 | 0.0 | 38.20 |
| `FD3611` | `all` | `Media_Hazy` | 464 | 8 | 1.72% | 0 | 8 | 0.0 | 25.24 |
| `FD3611` | `all` | `Myopic_Retinopathy` | 291 | 0 | 0.00% | 0 | 0 | 0.0 | 27.72 |
| `FD3611` | `all` | `Normal` | 2,220 | 5 | 0.23% | 0 | 5 | 0.0 | 10.62 |
| `FD3611` | `all` | `Optic_Disc_Disorder` | 287 | 0 | 0.00% | 0 | 0 | 0.0 | 11.90 |
| `OIA-ODIR` | `Off-site Test Set` | `comorbidity:comorbidity` | 64 | 0 | 0.00% | 0 | 0 | 0.0 | 9.88 |
| `OIA-ODIR` | `Off-site Test Set` | `non_fundus_meta:non_fundus_meta` | 2 | 0 | 0.00% | 0 | 0 | 0.0 | 1.79 |
| `OIA-ODIR` | `Off-site Test Set` | `other_disease:other` | 223 | 0 | 0.00% | 0 | 0 | 0.0 | 6.56 |
| `OIA-ODIR` | `Off-site Test Set` | `srs_clean:cataract` | 45 | 0 | 0.00% | 0 | 0 | 0.0 | 6.76 |
| `OIA-ODIR` | `Off-site Test Set` | `srs_clean:diabetic_retinopathy` | 204 | 0 | 0.00% | 0 | 0 | 0.0 | 6.09 |
| `OIA-ODIR` | `Off-site Test Set` | `srs_clean:glaucoma` | 32 | 0 | 0.00% | 0 | 0 | 0.0 | 7.93 |
| `OIA-ODIR` | `Off-site Test Set` | `srs_clean:normal` | 430 | 2 | 0.47% | 0 | 2 | 0.0 | 8.08 |
| `OIA-ODIR` | `On-site Test Set` | `comorbidity:comorbidity` | 117 | 0 | 0.00% | 0 | 0 | 0.0 | 6.22 |
| `OIA-ODIR` | `On-site Test Set` | `other_disease:other` | 527 | 1 | 0.19% | 0 | 1 | 0.0 | 7.12 |
| `OIA-ODIR` | `On-site Test Set` | `srs_clean:cataract` | 81 | 1 | 1.23% | 0 | 1 | 0.0 | 12.33 |
| `OIA-ODIR` | `On-site Test Set` | `srs_clean:diabetic_retinopathy` | 391 | 0 | 0.00% | 0 | 0 | 0.0 | 6.92 |
| `OIA-ODIR` | `On-site Test Set` | `srs_clean:glaucoma` | 65 | 0 | 0.00% | 0 | 0 | 0.0 | 8.42 |
| `OIA-ODIR` | `On-site Test Set` | `srs_clean:normal` | 819 | 0 | 0.00% | 0 | 0 | 0.0 | 8.58 |
| `OIA-ODIR` | `Training Set` | `comorbidity:comorbidity` | 473 | 1 | 0.21% | 0 | 1 | 0.0 | 5.48 |
| `OIA-ODIR` | `Training Set` | `non_fundus_meta:non_fundus_meta` | 3 | 0 | 0.00% | 0 | 0 | 0.0 | 3.84 |
| `OIA-ODIR` | `Training Set` | `other_disease:other` | 1,514 | 1 | 0.07% | 0 | 1 | 0.0 | 5.98 |
| `OIA-ODIR` | `Training Set` | `srs_clean:cataract` | 287 | 2 | 0.70% | 0 | 2 | 0.0 | 6.97 |
| `OIA-ODIR` | `Training Set` | `srs_clean:diabetic_retinopathy` | 1,401 | 0 | 0.00% | 0 | 0 | 0.0 | 6.98 |
| `OIA-ODIR` | `Training Set` | `srs_clean:glaucoma` | 227 | 1 | 0.44% | 0 | 1 | 0.0 | 6.96 |
| `OIA-ODIR` | `Training Set` | `srs_clean:normal` | 3,095 | 2 | 0.06% | 0 | 2 | 0.0 | 7.06 |
| `gunavenkatdoddi-kaggle` | `all` | `cataract` | 1,038 | 32 | 3.08% | 29 | 3 | 7.1 | 6.15 |
| `gunavenkatdoddi-kaggle` | `all` | `diabetic_retinopathy` | 1,098 | 105 | 9.56% | 104 | 4 | 15.4 | 3.38 |
| `gunavenkatdoddi-kaggle` | `all` | `glaucoma` | 1,007 | 6 | 0.60% | 0 | 6 | 0.0 | 6.22 |
| `gunavenkatdoddi-kaggle` | `all` | `normal` | 1,074 | 2 | 0.19% | 2 | 0 | 0.5 | 7.56 |

#### Bukti Visual Verifikasi Manusia (`docs/assets/datasets_audit_samples.png`)

![Contact Sheet Audit 3 Dataset Fundus](assets/datasets_audit_samples.png)

**Ringkasan Hasil Verifikasi Visual Contact Sheet:**
- **Modalitas Utama 3 Dataset:** Seluruh sampel normal dan penyakit pada `FD3611` (Baris 1), `gunavenkatdoddi-kaggle` termasuk `cataract_*.png` & `Glaucoma_*.png` (Baris 2), serta `OIA-ODIR` (Baris 3) **terkonfirmasi merupakan foto fundus retina asli** (membantah kekhawatiran bahwa folder `cataract` berisi foto mata eksternal).
- **Bukti Anomali Nyata (Baris 4):** (1) Citra `1706_left.jpg` & `1710_right.jpg` di `OIA-ODIR` benar-benar merupakan **foto mata eksternal/segmen anterior** (tampak kelopak & bulu mata) yang dibungkus *mask* lingkaran hitam (`cMean=0.0`), sehingga hanya tertangkap secara pasti oleh filter keyword Excel (`anterior segment image`); (2) Citra `2174_right.jpg` di `gunavenkatdoddi-kaggle` menampilkan **sudut putih solid (`cMean=255.0`)** akibat pemotongan ulang dari 16 citra praproses khusus `OIA-ODIR`; (3) Sampel `R/B < 1.15` (`138584_left.png` FD3611 & `4935_left.jpg` OIA-ODIR) merupakan fundus berkabut tebal / *underexposed* dengan rona abu-kebiruan.

**Contoh Citra Terdeteksi Curiga Non-Fundus / Anomali oleh Heuristik Piksel:**

- **`FD3611`:** `datasets/FD3611/FD3611/Media_Hazy/138186_left.png` (`cMean=0.0`, `R/B=1.02`, `low_red_dominance`); `datasets/FD3611/FD3611/Media_Hazy/138584_left.png` (`cMean=0.0`, `R/B=0.86`, `low_red_dominance`); `datasets/FD3611/FD3611/Media_Hazy/140468_left.png` (`cMean=0.0`, `R/B=0.9`, `low_red_dominance`)
- **`OIA-ODIR`:** `datasets/OIA-ODIR/On-site Test Set/Images/4935_left.jpg` (`cMean=0.1`, `R/B=0.91`, `low_red_dominance`); `datasets/OIA-ODIR/Training Set/Images/1268_left.jpg` (`cMean=0.0`, `R/B=1.01`, `low_red_dominance`); `datasets/OIA-ODIR/Training Set/Images/1281_left.jpg` (`cMean=0.0`, `R/B=1.01`, `low_red_dominance`)
- **`gunavenkatdoddi-kaggle`:** `datasets/gunavenkatdoddi-kaggle/dataset/cataract/2174_right.jpg` (`cMean=255.0`, `R/B=4.72`, `bright_corners`); `datasets/gunavenkatdoddi-kaggle/dataset/cataract/2175_left.jpg` (`cMean=255.0`, `R/B=4.82`, `bright_corners`); `datasets/gunavenkatdoddi-kaggle/dataset/cataract/2180_left.jpg` (`cMean=255.0`, `R/B=2.82`, `bright_corners`)

### 4.4 Deteksi Duplikat & Kebocoran Data (*Intra-Dataset* & *Cross-Dataset Leakage*)

#### A. Exact Duplicate (SHA-256)

- **Total Citra Valid:** 17,828 | **Hash SHA-256 Unik:** 17,821 | **Grup Exact Duplicate:** **7** (Intra-dataset: **7**, Lintas-dataset: **0**).
- **Konflik Kelas Intra-Dataset (SHA-256):** **6** grup | **Kebocoran Lintas Split Intra-Dataset (SHA-256):** **0** grup.
- **Rincian Intra-Dataset SHA-256:** `FD3611`: 4 grup, `OIA-ODIR`: 1 grup, `gunavenkatdoddi-kaggle`: 2 grup
- **Contoh Exact Duplicate SHA-256:**
  - `c022f33dd7cd...` (2 file): `datasets/FD3611/FD3611/Myopic_Retinopathy/128956_right.png` (FD3611/all/other) == `datasets/FD3611/FD3611/Optic_Disc_Disorder/128956_right.png` (FD3611/all/glaucoma)
  - `b341e5d3b2d5...` (2 file): `datasets/FD3611/FD3611/Myopic_Retinopathy/26066_left.png` (FD3611/all/other) == `datasets/FD3611/FD3611/Optic_Disc_Disorder/26066_left.png` (FD3611/all/glaucoma)
  - `1ad3beae430d...` (2 file): `datasets/FD3611/FD3611/Myopic_Retinopathy/26066_right.png` (FD3611/all/other) == `datasets/FD3611/FD3611/Optic_Disc_Disorder/26066_right.png` (FD3611/all/glaucoma)
  - `2da798c43514...` (2 file): `datasets/FD3611/FD3611/Normal/196920_left.png` (FD3611/all/normal) == `datasets/FD3611/FD3611/Optic_Disc_Disorder/196920_left.png` (FD3611/all/glaucoma)
  - `a4747f8ee41e...` (2 file): `datasets/gunavenkatdoddi-kaggle/dataset/cataract/1415_right.jpg` (gunavenkatdoddi-kaggle/all/cataract) == `datasets/gunavenkatdoddi-kaggle/dataset/glaucoma/1415_right.jpg` (gunavenkatdoddi-kaggle/all/glaucoma)
  - `b7496c3fd447...` (2 file): `datasets/gunavenkatdoddi-kaggle/dataset/cataract/625_left.jpg` (gunavenkatdoddi-kaggle/all/cataract) == `datasets/gunavenkatdoddi-kaggle/dataset/glaucoma/625_left.jpg` (gunavenkatdoddi-kaggle/all/glaucoma)

#### B. Near-Duplicate Lintas Resolusi/Crop (FOV-Cropped 64-bit dHash, `Hamming <= 4`)

- **Hasil Penyaringan 2-Tahap:** Tahap 1 (`Inscribed-FOV H+V dHash <= 4`) menghasilkan **98,615** pasangan kandidat -> Tahap 2 (korelasi gradien kanal Hijau `24x24`) menolak **94,880** *false positive* iluminasi fundus, menyisakan **3,735** pasangan *verified near-duplicate*.
- **Distribusi Jarak Hamming (Verified Non-SHA256):** {0: 961, 1: 897, 2: 686, 3: 606, 4: 585} (khusus lintas dataset: {0: 740, 1: 539, 2: 284, 3: 158, 4: 106}).
- **Guard Tambahan:** 139 citra ber-hash degeneratif (bit aktif `<5` atau `>59`) disaring; 32 bucket terlampau besar dilewati.

| Lingkup Kebocoran / Duplikasi (`FOV-dHash <= 4`) | Pasangan Terdeteksi | Detail Tambahan |
| :--- | ---: | :--- |
| **Lintas Dataset:** `OIA-ODIR <-> gunavenkatdoddi-kaggle` | **1,827** | Citra unik terlibat: `1,621` (kiri) ↔ `1,765` (kanan) |
| **Rincian Split Lintas Dataset:** `OIA-ODIR[Training Set] <-> gunavenkatdoddi-kaggle[all]` | **1,812** | `1,606` citra unik dari sisi kiri |
| **Rincian Split Lintas Dataset:** `OIA-ODIR[Off-site Test Set] <-> gunavenkatdoddi-kaggle[all]` | **9** | `9` citra unik dari sisi kiri |
| **Rincian Split Lintas Dataset:** `OIA-ODIR[On-site Test Set] <-> gunavenkatdoddi-kaggle[all]` | **6** | `6` citra unik dari sisi kiri |
| **Intra-Dataset:** `OIA-ODIR` | **1,370** | Lintas kelas: 868 pasangan; Lintas split: 480 pasangan |
| **Intra-Dataset:** `gunavenkatdoddi-kaggle` | **519** | Lintas kelas: 22 pasangan; Lintas split: 0 pasangan |
| **Intra-Dataset:** `FD3611` | **19** | Lintas kelas: 5 pasangan; Lintas split: 0 pasangan |

**Contoh Pasangan Terdeteksi `Inscribed-FOV dHash + Verifikasi Gradien Hijau` Beserta Skor Hamming (Bebas *False Positive*):**

| Tipe | Hamming (`d`) | Skor Tahap-2 (`grad_r` / `rgb_r` / `mae`) | Berkas A (Resolusi & Label) | Berkas B (Resolusi & Label) |
| :--- | :---: | :---: | :--- | :--- |
| Lintas Dataset | **`d=0`** | `0.987` / `1.000` / `0.002` | `datasets/OIA-ODIR/Training Set/Images/1297_left.jpg` (`2736x1824`, `comorbidity:comorbidity (comorbidity)`) | `datasets/gunavenkatdoddi-kaggle/dataset/glaucoma/1297_left.jpg` (`512x512`, `glaucoma (glaucoma)`) |
| Lintas Dataset | **`d=0`** | `0.990` / `1.000` / `0.002` | `datasets/OIA-ODIR/Training Set/Images/2676_right.jpg` (`2592x1728`, `srs_clean:normal (normal)`) | `datasets/gunavenkatdoddi-kaggle/dataset/normal/2676_right.jpg` (`512x512`, `normal (normal)`) |
| Lintas Dataset | **`d=1`** | `0.998` / `1.000` / `0.002` | `datasets/OIA-ODIR/Training Set/Images/3315_right.jpg` (`2048x1536`, `srs_clean:normal (normal)`) | `datasets/gunavenkatdoddi-kaggle/dataset/normal/3315_right.jpg` (`512x512`, `normal (normal)`) |
| Lintas Dataset | **`d=1`** | `0.985` / `0.999` / `0.002` | `datasets/OIA-ODIR/Training Set/Images/2919_left.jpg` (`2592x1728`, `srs_clean:normal (normal)`) | `datasets/gunavenkatdoddi-kaggle/dataset/normal/2919_left.jpg` (`512x512`, `normal (normal)`) |
| Lintas Dataset | **`d=2`** | `0.988` / `1.000` / `0.001` | `datasets/OIA-ODIR/Training Set/Images/3084_right.jpg` (`2592x1728`, `srs_clean:normal (normal)`) | `datasets/gunavenkatdoddi-kaggle/dataset/normal/3084_right.jpg` (`512x512`, `normal (normal)`) |
| Lintas Dataset | **`d=2`** | `0.998` / `1.000` / `0.001` | `datasets/OIA-ODIR/Training Set/Images/2952_left.jpg` (`1956x1934`, `srs_clean:normal (normal)`) | `datasets/gunavenkatdoddi-kaggle/dataset/normal/2952_left.jpg` (`512x512`, `normal (normal)`) |
| Lintas Dataset | **`d=3`** | `0.996` / `1.000` / `0.001` | `datasets/OIA-ODIR/Training Set/Images/3062_right.jpg` (`2090x2080`, `srs_clean:normal (normal)`) | `datasets/gunavenkatdoddi-kaggle/dataset/normal/3062_right.jpg` (`512x512`, `normal (normal)`) |
| Lintas Dataset | **`d=3`** | `0.994` / `1.000` / `0.002` | `datasets/OIA-ODIR/Training Set/Images/1447_left.jpg` (`2048x1536`, `srs_clean:glaucoma (glaucoma)`) | `datasets/gunavenkatdoddi-kaggle/dataset/glaucoma/1447_left.jpg` (`512x512`, `glaucoma (glaucoma)`) |
| Lintas Dataset | **`d=4`** | `0.622` / `0.899` / `0.030` | `datasets/OIA-ODIR/Training Set/Images/2178_right.jpg` (`2464x1632`, `srs_clean:cataract (cataract)`) | `datasets/gunavenkatdoddi-kaggle/dataset/cataract/2178_right.jpg` (`512x512`, `cataract (cataract)`) |
| Lintas Dataset | **`d=4`** | `0.738` / `0.991` / `0.029` | `datasets/OIA-ODIR/Training Set/Images/438_right.jpg` (`1936x1296`, `srs_clean:normal (normal)`) | `datasets/gunavenkatdoddi-kaggle/dataset/normal/3000_right.jpg` (`512x512`, `normal (normal)`) |
| Intra-Dataset | **`d=0`** | `0.995` / `1.000` / `0.001` | `datasets/OIA-ODIR/Training Set/Images/438_right.jpg` (`1936x1296`, `Training Set/srs_clean:normal`) | `datasets/OIA-ODIR/Training Set/Images/3000_right.jpg` (`1956x1934`, `Training Set/srs_clean:normal`) |
| Intra-Dataset | **`d=0`** | `0.954` / `0.998` / `0.005` | `datasets/gunavenkatdoddi-kaggle/dataset/glaucoma/_399_7128170.jpg` (`256x256`, `all/glaucoma`) | `datasets/gunavenkatdoddi-kaggle/dataset/glaucoma/Glaucoma_094.png` (`2592x1728`, `all/glaucoma`) |
| Intra-Dataset | **`d=1`** | `0.991` / `1.000` / `0.003` | `datasets/gunavenkatdoddi-kaggle/dataset/cataract/_90_3742626.jpg` (`256x256`, `all/cataract`) | `datasets/gunavenkatdoddi-kaggle/dataset/cataract/_90_4763455.jpg` (`256x256`, `all/cataract`) |
| Intra-Dataset | **`d=1`** | `0.994` / `1.000` / `0.004` | `datasets/gunavenkatdoddi-kaggle/dataset/glaucoma/1294_left.jpg` (`512x512`, `all/glaucoma`) | `datasets/gunavenkatdoddi-kaggle/dataset/glaucoma/_113_3440509.jpg` (`256x256`, `all/glaucoma`) |
| Intra-Dataset | **`d=2`** | `0.564` / `0.975` / `0.034` | `datasets/OIA-ODIR/Training Set/Images/166_left.jpg` (`1956x1934`, `Training Set/srs_clean:normal`) | `datasets/OIA-ODIR/Off-site Test Set/Images/3459_left.jpg` (`1956x1934`, `Off-site Test Set/srs_clean:normal`) |
| Intra-Dataset | **`d=2`** | `0.673` / `0.992` / `0.023` | `datasets/OIA-ODIR/Training Set/Images/438_right.jpg` (`1936x1296`, `Training Set/srs_clean:normal`) | `datasets/OIA-ODIR/Training Set/Images/2539_right.jpg` (`1936x1296`, `Training Set/srs_clean:normal`) |

**Contoh Pasangan Lintas Dataset dengan Perbedaan Label (`Verified Near-Duplicate`):**

- `d=0` (`grad_r=0.987`, `rgb_r=1.000`): `datasets/OIA-ODIR/Training Set/Images/1297_left.jpg` (`comorbidity:comorbidity (comorbidity)`) ↔ `datasets/gunavenkatdoddi-kaggle/dataset/glaucoma/1297_left.jpg` (`glaucoma (glaucoma)`)
- `d=1` (`grad_r=0.992`, `rgb_r=1.000`): `datasets/OIA-ODIR/Training Set/Images/2052_right.jpg` (`comorbidity:comorbidity (comorbidity)`) ↔ `datasets/gunavenkatdoddi-kaggle/dataset/cataract/2052_right.jpg` (`cataract (cataract)`)
- `d=0` (`grad_r=0.997`, `rgb_r=1.000`): `datasets/OIA-ODIR/Training Set/Images/2032_right.jpg` (`comorbidity:comorbidity (comorbidity)`) ↔ `datasets/gunavenkatdoddi-kaggle/dataset/glaucoma/2032_right.jpg` (`glaucoma (glaucoma)`)
- `d=0` (`grad_r=0.996`, `rgb_r=1.000`): `datasets/OIA-ODIR/Training Set/Images/2234_right.jpg` (`comorbidity:comorbidity (comorbidity)`) ↔ `datasets/gunavenkatdoddi-kaggle/dataset/cataract/2234_right.jpg` (`cataract (cataract)`)
- `d=1` (`grad_r=0.993`, `rgb_r=1.000`): `datasets/OIA-ODIR/Training Set/Images/2020_left.jpg` (`comorbidity:comorbidity (comorbidity)`) ↔ `datasets/gunavenkatdoddi-kaggle/dataset/glaucoma/2020_left.jpg` (`glaucoma (glaucoma)`)

### 4.5 Analisis Pola Penamaan File (Patient-Level OD/OS & Augmentasi Offline)

| Dataset | Total File | Pasien Unik (Nama File) | Pasien Punya OD & OS | Pola `_left` / `_right` / Tanpa Sisi | File Augmentasi Offline | Kebocoran Pasien Intra-Split |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| `FD3611` | 3,611 | 1,987 | 1,619 | 1,793 / 1,817 / 1 | 0 (0.0%) | **0** |
| `OIA-ODIR` | 10,000 | 5,000 | 5,000 | 5,000 / 5,000 / 0 | 0 (0.0%) | **0** |
| `gunavenkatdoddi-kaggle` | 4,217 | 1,539 | 1,203 | 1,400 / 1,376 / 1,441 | 1,240 (29.4%) | **0** |

#### Irisan Nama File & ID Pasien `gunavenkatdoddi-kaggle` ↔ `OIA-ODIR`

- **Irisan Nama File Eksak (`*_left/right.jpg`) per Split OIA-ODIR:** `Training Set`: **1,678** berkas
- **Irisan ID Pasien Unik per Split OIA-ODIR:** `Training Set`: **1,009** pasien
- **Rincian Kelas Kaggle → Split OIA-ODIR:** `kaggle/cataract -> OIA-ODIR/Training Set`: 298; `kaggle/glaucoma -> OIA-ODIR/Training Set`: 306; `kaggle/normal -> OIA-ODIR/Training Set`: 1,074
- **Contoh Berkas Nama Identik Lintas Dataset:**
  - `datasets/gunavenkatdoddi-kaggle/dataset/cataract/0_left.jpg` (label `cataract`) ↔ `datasets/OIA-ODIR/Training Set/Images/0_left.jpg` (`kw=cataract`)
  - `datasets/gunavenkatdoddi-kaggle/dataset/cataract/103_left.jpg` (label `cataract`) ↔ `datasets/OIA-ODIR/Training Set/Images/103_left.jpg` (`kw=cataract`)
  - `datasets/gunavenkatdoddi-kaggle/dataset/cataract/1062_right.jpg` (label `cataract`) ↔ `datasets/OIA-ODIR/Training Set/Images/1062_right.jpg` (`kw=cataract`)
  - `datasets/gunavenkatdoddi-kaggle/dataset/cataract/1083_left.jpg` (label `cataract`) ↔ `datasets/OIA-ODIR/Training Set/Images/1083_left.jpg` (`kw=cataract，moderate non proliferative retinopathy`)
  - `datasets/gunavenkatdoddi-kaggle/dataset/cataract/1084_right.jpg` (label `cataract`) ↔ `datasets/OIA-ODIR/Training Set/Images/1084_right.jpg` (`kw=cataract，mild nonproliferative retinopathy`)

### 4.6 Statistik Distribusi Warna RGB per Dataset & per Kelas (Skala `[0.0, 1.0]`, Input `224×224`)

*(Untuk `OIA-ODIR`, statistik dihitung khusus pada `Training Set` agar bebas dari distribusi data uji; untuk `FD3611` dan `gunavenkatdoddi-kaggle` dihitung pada seluruh sampel karena belum memiliki split bawaan.)*

| Dataset | Kelas / Kategori | Jumlah Citra | Mean `[R, G, B]` | Std `[R, G, B]` | Rasio `Mean R / Mean B` |
| :--- | :--- | ---: | :--- | :--- | ---: |
| `FD3611` | `Media_Hazy (proxy->KATARAK)` | 464 | `[0.3989, 0.2807, 0.1092]` | `[0.2670, 0.2018, 0.1369]` | 3.65 |
| `FD3611` | `Optic_Disc_Disorder (proxy->GLAUKOMA)` | 287 | `[0.3635, 0.2474, 0.1290]` | `[0.2549, 0.1802, 0.1314]` | 2.82 |
| `FD3611` | `diabetic_retinopathy` | 349 | `[0.3943, 0.2389, 0.0567]` | `[0.2618, 0.1718, 0.0893]` | 6.95 |
| `FD3611` | `normal` | 2,220 | `[0.3862, 0.2636, 0.1322]` | `[0.2617, 0.1845, 0.1344]` | 2.92 |
| `OIA-ODIR` | `cataract` | 287 | `[0.3103, 0.2248, 0.1322]` | `[0.3148, 0.2503, 0.1775]` | 2.35 |
| `OIA-ODIR` | `diabetic_retinopathy` | 1,401 | `[0.2971, 0.1895, 0.0999]` | `[0.3159, 0.2133, 0.1321]` | 2.97 |
| `OIA-ODIR` | `glaucoma` | 227 | `[0.2629, 0.1629, 0.0904]` | `[0.2666, 0.1783, 0.1214]` | 2.91 |
| `OIA-ODIR` | `normal` | 3,095 | `[0.3003, 0.1870, 0.1007]` | `[0.3029, 0.2030, 0.1323]` | 2.98 |
| `gunavenkatdoddi-kaggle` | `cataract` | 1,038 | `[0.4429, 0.3160, 0.1873]` | `[0.3287, 0.2612, 0.1907]` | 2.36 |
| `gunavenkatdoddi-kaggle` | `diabetic_retinopathy` | 1,098 | `[0.4517, 0.3133, 0.2240]` | `[0.2717, 0.1998, 0.1672]` | 2.02 |
| `gunavenkatdoddi-kaggle` | `glaucoma` | 1,007 | `[0.3625, 0.2261, 0.1293]` | `[0.2855, 0.1934, 0.1359]` | 2.80 |
| `gunavenkatdoddi-kaggle` | `normal` | 1,074 | `[0.4209, 0.2623, 0.1424]` | `[0.2796, 0.1949, 0.1373]` | 2.96 |
| **GABUNGAN 4 SRS CLEAN** | *(Semua Dataset, ODIR Train)* | **11,796** | `[0.3613, 0.2370, 0.1311]` | `[0.2977, 0.2106, 0.1486]` | 2.76 |

## 5. Analisis Dampak terhadap Model MobileNetV2 & ResNet-50

1. **Bahaya *Shortcut Learning* pada `gunavenkatdoddi-kaggle` (Khususnya ResNet-50):** Pada `gunavenkatdoddi-kaggle`, 100% kelas `diabetic_retinopathy` berasal dari EyePACS (`.jpeg`), 100% kelas `normal` dari OIA-ODIR (`.jpg`), sedangkan `cataract` dan `glaucoma` masing-masing memuat ratusan citra `256x256` hasil augmentasi offline (`_<idx>_<rand>.jpg`) dan ~100 PNG resolusi tinggi. ResNet-50 (23,5 juta parameter) akan sangat mudah memanfaatkan perbedaan ketajaman/kompresi dan distribusi warna antar sub-sumber tersebut sebagai jalan pintas, sehingga akurasi validasi internal tampak tinggi tetapi jeblok pada data uji klinis murni (`OIA-ODIR On-site/Off-site Test Set`).
2. **Kebocoran Uji Lintas Dataset (`gunavenkatdoddi-kaggle` ↔ `OIA-ODIR`):** Audit `FOV-dHash` dan pencocokan nama file membuktikan ribuan gambar di `gunavenkatdoddi-kaggle` merupakan salinan *crop/resize* dari `OIA-ODIR` (termasuk pasien dari `On-site Test Set` dan `Off-site Test Set` bila ada). Jika `gunavenkatdoddi-kaggle` langsung digabung ke `train` tanpa menghapus seluruh pasien yang beririsan dengan split `val`/`test` `OIA-ODIR`, seluruh perbandingan **MobileNetV2 vs ResNet-50** menjadi tidak sah secara ilmiah.
3. **Jebakan `RGBA` & Ketidakcocokan Kelas pada `FD3611`:** Seluruh citra `FD3611` berformat PNG `RGBA` dengan sudut transparan. Saat loader PyTorch/Pillow memuatnya, wajib dilakukan *alpha compositing* ke kanvas hitam `(0, 0, 0)` sebelum `convert('RGB')`—serta hanya mengambil kelas `Diabetic_Retinopathy` dan `Normal` yang **cocok dengan `fd3611_master_metadata.csv`** (mengeluarkan baris mismatch dan `desktop.ini`). Memaksa memasukkan `Media_Hazy` sebagai `KATARAK` atau `Optic_Disc_Disorder` sebagai `GLAUKOMA` akan mengaburkan batas fitur klinis dan menurunkan *Recall* `GLAUKOMA`.
4. **Dampak Keterbatasan Sampel `KATARAK` & `GLAUKOMA` pada `OIA-ODIR`:** Setelah disaring ke level mata bersih (*pure single-label* tanpa komorbiditas), jumlah sampel `KATARAK` dan `GLAUKOMA` di `OIA-ODIR` jauh lebih kecil daripada `NORMAL` dan `DR` (imbalance tinggi). Oleh karena itu, training MobileNetV2 & ResNet-50 **wajib** memakai *class-weighted* `CrossEntropyLoss` (atau `WeightedRandomSampler`), *early stopping* berbasis **`val_macro_f1`** (bukan accuracy), dan sebaiknya menguji **Transfer Learning ImageNet** (`IMAGENET1K_V2`) di samping *from scratch* agar fitur *optic disc* glaukoma terpelajari kuat.

## 6. Rekomendasi Tindak Lanjut Konkret Sebelum Tahap Training

1. **Jadikan `OIA-ODIR` (Eye-Level Clean) sebagai Tulang Punggung & Benchmark Uji Resmi:**
   - Gunakan **hanya label eye-level** (`Left/Right-Diagnostic Keywords`) untuk mengambil 4 kelas SRS tunggal bersih (`KATARAK`, `DR`, `GLAUKOMA`, `NORMAL`), dan **kecualikan** mata komorbiditas multi-label, penyakit lain (`A/H/M/O`), 5 berkas non-fundus resmi (`anterior segment image` / `no fundus image`), serta 16 berkas praproses khusus rumah sakit.
   - Pertahankan **`OIA-ODIR On-site Test Set` + `Off-site Test Set`** (bersih, *eye-level*) sebagai **hold-out `test` set emas** untuk evaluasi akhir perbandingan MobileNetV2 vs ResNet-50, lalu bagi `OIA-ODIR Training Set` secara *patient-grouped stratified* (85% `train` / 15% `val`) agar tidak ada satu pun pasien yang terbelah antara `train` dan `val`.
2. **Strategi Pengayaan Data Training yang Bebas Bocor & Bebas Shortcut:**
   - **Tambahkan `FD3611` secara selektif (HANYA ke `train`/`val`, dengan `alpha_composite` hitam):** Ambil hanya `Diabetic_Retinopathy` (329 mata cocok CSV) dan subset `Normal` (valid CSV) untuk memperkaya variasi kamera fundus klinis. **Jangan masukkan** `Media_Hazy`, `Optic_Disc_Disorder`, `Myopic_Retinopathy`, maupun baris mismatch CSV.
   - **Saring ketat `gunavenkatdoddi-kaggle` (HANYA suplemen non-duplikat ke `train`):** Keluarkan **seluruh** file yang terdeteksi duplikat/irisan dengan `OIA-ODIR` (baik kecocokan nama file/ID pasien maupun `FOV-dHash <= 4`), **utamakan suplemen HD PNG** (`cataract_*.png` & `Glaucoma_*.png`) untuk memperkuat kelas minoritas `KATARAK` dan `GLAUKOMA`, serta hindari memasukkan file augmentasi offline `256x256` (`_<idx>_<rand>.jpg`) ke `val`/`test` (dan batasi/hindari di `train` untuk mencegah *double augmentation*).
3. **Standarisasi Pipeline Praproses Training ↔ Produksi (`backend/app/services/ai_service.py`):**
   - Terapkan `FOV-crop` konsisten atau *resize* bersih ke `224x224` (komposit `RGBA -> RGB` di atas hitam bila ada PNG transparan), gunakan normalisasi ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) untuk skenario *Transfer Learning* atau statistik `train_mean`/`train_std` aktual dari manifest training bersih untuk skenario *from scratch*.
   - Simpan pembagian data bersih sebagai **manifest JSON/CSV terpisah di `experiments/`** (jangan mengubah isi folder `datasets/`) sehingga kedua model **MobileNetV2** dan **ResNet-50** dilatih dan diuji pada data yang 100% identik (*apple-to-apple*).
