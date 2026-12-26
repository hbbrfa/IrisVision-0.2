# Laporan Audit Suplemen Dataset Baru (`CSDI-main` & `EyePACS-AIROGS-light-V2`)

- **Target Pemindaian Lintas Dataset:** `datasets` (5 dataset, total **27,555** citra)
- **Dataset Suplemen Fokus (2):** `CSDI-main`, `EyePACS-AIROGS-light-V2_Riley Kiefer`
- **Total Citra Dataset Baru:** **9,727** berkas (0 korup)
- **Waktu Pemindaian:** `192.17` detik (mode *read-only*, 0 file di `datasets/` diubah)
- **Tanggal Audit:** 2026-12-22 15:33:32
- **Script Auditor:** [experiments/common/audit_dataset.py](file:///d:/IrisVision-0.2/experiments/common/audit_dataset.py) (histori batch lama tetap utuh di [docs/dataset-audit-report.md](file:///d:/IrisVision-0.2/docs/dataset-audit-report.md))

---

## 1. Ringkasan Eksekutif & Status Kelayakan Dataset Baru

| Dataset Baru | Total Citra | Kandidat Bersih SRS | Status Kelayakan | Ringkasan Alasan & Aturan Pakai |
| :--- | ---: | ---: | :---: | :--- |
| `CSDI-main` | 187 | **148** `KATARAK` bersih (`score >= 3.0`, bebas ODIR) + `9` `NORMAL` | **Layak sebagai Suplemen `KATARAK` (Wajib Crop `fundus_region` & Dedup)** | Seluruh `91/91` berkas `cataract_*.png` **100% identik SHA-256** dengan `gunavenkatdoddi-kaggle/cataract/*.png`; hanya **81** citra klinis `.jpg` RS Peking & `15` `NL_*.png` yang baru. Citra klinis `.jpg` memiliki kotak putih anonimisasi di pojok kiri-atas (wajib dipotong dengan `fundus_region_x1..y2`). |
| `EyePACS-AIROGS-light-V2_Riley Kiefer` | 9,540 | **4,741** `RG` (`GLAUKOMA` bersih, bebas bocor) | **Layak sebagai Suplemen `GLAUKOMA` (*Capped Sampling* `RG`; `NRG` Dikeluarkan)** | Seluruh citra *full-field fundus* `512×512`. `RG` sangat bernilai untuk memperkuat kelas minoritas `GLAUKOMA`, **tetapi wajib di-*cap*** di `train` agar tidak memicu *camera/domain shortcut*. `NRG` **dikeluarkan** dari `NORMAL` murni karena masih berisiko mengandung `DR` dari skrining EyePACS. |

## 2. Struktur Folder, Filter File Non-Target, & Audit Metadata/Label

### 2.1 `CSDI-main` (Katarak Berbasis Skor Keparahan 0–10)

- **Isolasi File Non-Target:** Hanya folder `original_images/` (**187** berkas gambar) yang dipindai. Sebanyak **186 file kode VLM** di dalam `csdi/` (framework *LLaMA-Factory*) dan **8 file di root `CSDI-main/`** (`augment_fundus_images.py, create_dataset_json.py, crop_fundus_images.py, CSDI_annotations.csv, dataset_split.py, LICENSE.md, prompt.py, README.md`) dipisahkan secara tegas dari pipeline klasifikasi.
- **Audit `CSDI_annotations.csv`:** `datasets/CSDI-main/CSDI-main/CSDI_annotations.csv` — **187** baris, **15 kolom** (`id, score, English_diagnosis, Chinese_diagnosis, original_image_width, original_image_height, fundus_region_x1, fundus_region_y1, fundus_region_x2, fundus_region_y2, optic_disc_clear, optic_disc_x1, optic_disc_y1, optic_disc_x2, optic_disc_y2`), **0** gambar tanpa anotasi CSV. Visibilitas diskus optikus (`optic_disc_clear`): `{'visible': 178, 'not_visible': 9}`.

**Distribusi 5 Tingkat Keparahan `CSDI` × Sub-Sumber Citra:**

| Tingkat Keparahan (Skor Pakar) | Pemetaan SRS | `csdi_public_cataract_png` | `csdi_public_nl_png` | `csdi_pku_clinical_jpg` | Total |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Normal [0,1)` | `NORMAL` (`srs_clean`) | 0 | 7 | 2 | **9** |
| `Acceptable [1,3)` | Borderline (`srs_proxy` — **kecualikan dari `KATARAK` bersih**) | 11 | 4 | 15 | **30** |
| `Mild [3,5)` | `KATARAK` (`srs_clean`) | 18 | 4 | 17 | **39** |
| `Moderate [5,7)` | `KATARAK` (`srs_clean`) | 34 | 0 | 14 | **48** |
| `Severe [7,10]` | `KATARAK` (`srs_clean`) | 28 | 0 | 33 | **61** |

- **Audit Pasien Klinis & Split Bawaan (`dataset_split.py`, `37` file `val`):** Terdeteksi **33 grup inisial pasien Pinyin** dengan `>=2` foto (contoh pasangan OD/OS: `CSDI_CGR, CSDI_HAY, CSDI_HFM, CSDI_HJX, CSDI_HZH, CSDI_JFZ`). Sebanyak **8 pasien terbelah** antara `train` dan `val` bawaan `dataset_split.py`: `CSDI_HFM` → `HFM1.jpg (train), HFM4.jpg (val)`; `CSDI_HZH` → `HZH1.jpg (val), HZH2.jpg (train)`; `CSDI_LL` → `LL1.jpg (train), LL2.jpg (val)`; `CSDI_LXW` → `LXW1.jpg (train), LXW2.jpg (val)`; `CSDI_MYZ` → `MYZ1.jpg (train), MYZ2.jpg (val)`; `CSDI_SYY` → `SYY1.jpg (val), SYY2.jpg (train)`; `CSDI_WC` → `WC1.jpg (train), WC2.jpg (val)`; `CSDI_ZJC` → `ZJC1.jpg (train), ZJC2.jpg (val)` → **Jangan pakai split bawaan `dataset_split.py`;** bila dimasukkan ke `train`, pastikan seluruh foto satu pasien tetap di `train`.

### 2.2 `EyePACS-AIROGS-light-V2_Riley Kiefer` (`RG` vs `NRG`)

- **Audit `metadata.csv`:** `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/metadata.csv` — **9,540** baris, **8 kolom** (`id, file_name, label, label_binary, folder, source_dataset, relative_file_type, file_path`). Verifikasi disk vs CSV: `missing=0`, `label_mismatch=0`, `folder_mismatch=0` (**100% cocok**).
- **Peringatan Kolom `id` (Bukan `PatientID` Unik):** Terdapat hanya **3,270** nilai `id` unik dari `9.540` baris (**3,270** ID berulang, maks **4×** lintas `source_dataset` dan `label`). Tidak ada kolom sisi mata (`OD`/`OS`) maupun ID pasien unik.

| Split Bawaan | `RG` (*Referable Glaucoma* → `GLAUKOMA` Clean) | `NRG` (*Non-Referable* → `srs_proxy` **Dikecualikan**) | `EyePACS-DEV` | `EyePACS-TRAIN` | Total |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train` | **4,000** | 4,000 | 3,000 | 5,000 | **8,000** |
| `validation` | **385** | 385 | 0 | 770 | **770** |
| `test` | **385** | 385 | 0 | 770 | **770** |

## 3. Integritas File, Modalitas Full-Field, & Verifikasi Crop `fundus_region` CSDI

| Dataset | Korup | Ekstensi | Mode Warna | Lebar (min/med/maks) | Tinggi (min/med/maks) | `< 512px` | `optic_disc_cropped` | `single_corner_artifact` | `bright_corners` | `low_red_dominance` |
| :--- | ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `CSDI-main` | 0 | `.jpg`: 81, `.png`: 106 | `RGB`: 179, `RGBA`: 8 | 1526/2592/2736 | 1224/1728/1824 | 0 (0.0%) | **0** | **81** | 0 | 0 |
| `EyePACS-AIROGS-light-V2_Riley Kiefer` | 0 | `.jpg`: 9,540 | `RGB`: 9,540 | 512/512/512 | 512/512/512 | 0 (0.0%) | **0** | **0** | 0 | 88 |

### 3.1 Verifikasi Pemotongan `fundus_region_x1..y2` terhadap Artefak Kotak Putih `CSDI-main`

- **Jumlah Citra CSDI Terdeteksi `single_corner_artifact` (Kotak Putih Anonimisasi):** **81** citra.
- **Hasil Verifikasi Crop Menggunakan `fundus_region_x1..y2` dari `CSDI_annotations.csv`:** **75/81 (92.6%)** citra **100% BERSIH** dari kotak putih (tidak lagi memicu `single_corner_artifact`, fraksi piksel putih sudut `< 0.5%`, dan `max_single_corner_mean < 25.0`).
- **Contoh Citra Terverifikasi:** `CGR1.jpg` (`bbox=(540, 83, 2197, 1740)`), `CGR2.jpg` (`bbox=(539, 84, 2197, 1740)`), `DJD1.jpg` (`bbox=(0, 11, 1650, 1668)`), `DLY-OD.jpg` (`bbox=(539, 82, 2197, 1741)`), `FDL1.jpg` (`bbox=(538, 82, 2197, 1741)`), `HAY1.jpg` (`bbox=(538, 82, 2197, 1741)`).
- **Citra yang Masih Menyisakan Piksel Terang Pasca-Crop (6):** `DJD1.jpg`, `HJX1.jpg`, `HJX2.jpg`, `LSH1.jpg`, `LSH2.jpg`, `NSY1.jpg`. **Hasil verifikasi visual (`new_datasets_audit_samples.png`, Baris 2):** Pada `CGR1.jpg` (`2734×1822`), kotak putih berada di luar lingkaran fundus sehingga terbuang 100% (`cleared=True`). Sebaliknya, pada citra yang sudah terpotong rapat seperti `LSH1.jpg` (`1711×1645`) dan `LSH2.jpg` (`1526×1610`), kotak putih berada tepat di dalam sudut kotak `fundus_region` sehingga `cleared=False`. **Mitigasi:** Terapkan *circular FOV mask* (hitamkan area di luar lingkaran retina) atau keluarkan keenam berkas tersebut dari `train`.

### 3.2 Bukti Visual Verifikasi Manusia (`docs/assets/new_datasets_audit_samples.png`)

![Contact Sheet Audit Dataset Suplemen Baru](assets/new_datasets_audit_samples.png)

- **Baris 1 (`CSDI-main`):** Memperlihatkan gradasi kekeruhan lensa dari `Normal [0,1)` hingga `Severe [7,10]` — seluruhnya citra fundus retina *full-field*.
- **Baris 2 (*Before vs After* Crop `fundus_region`):** Menampilkan 3 pasangan citra klinis `.jpg` RS Peking berdampingan (kiri = mentah dengan kotak putih pojok kiri-atas; kanan = setelah dipotong koordinat CSV). Pada `CGR1.jpg` (`2734×1822`) kotak putih hilang bersih (`cleared=True`), sedangkan pada `LSH1.jpg` & `LSH2.jpg` (yang sudah di-crop rapat) kotak putih masih tampak di pojok kiri-atas (`cleared=False`).
- **Baris 3–4 (`EyePACS-AIROGS`):** Seluruh sampel `RG` (*kandidat `GLAUKOMA`*) dan `NRG` terkonfirmasi merupakan **citra *full-field fundus* `512×512`** (`0` *optic-disc cropped*). Tiga sampel merah `low_red_dominance` di kanan Baris 4 (`1326.jpg`, `2251.jpg`, `1471.jpg`) merupakan fundus berkabut/pantulan kebiruan, bukan foto mata eksternal.

## 4. Deteksi Duplikat Intra-Dataset & *Cross-Dataset Leakage* Lintas 5 Dataset

### 4.1 Exact Duplicate (`SHA-256`)

- **Intra-dataset `CSDI-main`:** **0** grup exact duplicate SHA-256.
- **Intra-dataset `EyePACS-AIROGS-light-V2_Riley Kiefer`:** **0** grup exact duplicate SHA-256.

| Pasangan Lintas Dataset (`SHA-256`) | Jumlah Pasangan | Rincian Kelas / Sub-Sumber |
| :--- | ---: | :--- |
| `CSDI-main <-> gunavenkatdoddi-kaggle` | **91** | `Acceptable [1,3) (train) <-> cataract/hd_png_source (all)`: 8; `Acceptable [1,3) (val) <-> cataract/hd_png_source (all)`: 3; `Mild [3,5) (train) <-> cataract/hd_png_source (all)`: 13; `Mild [3,5) (val) <-> cataract/hd_png_source (all)`: 5; `Moderate [5,7) (train) <-> cataract/hd_png_source (all)`: 27; `Moderate [5,7) (val) <-> cataract/hd_png_source (all)`: 7; `Severe [7,10] (train) <-> cataract/hd_png_source (all)`: 21; `Severe [7,10] (val) <-> cataract/hd_png_source (all)`: 7 |

- **Temuan Penting `CSDI cataract_*.png` ↔ `Kaggle cataract/*.png`:** **91 dari 100** berkas HD PNG `cataract` di Kaggle 100% identik SHA-256 dengan `CSDI-main` (`{'Mild [3,5)': 18, 'Moderate [5,7)': 34, 'Acceptable [1,3)': 11, 'Severe [7,10]': 28}`).
- **Bonus Temuan Kualitas Label Kaggle:** **11** berkas `cataract_*.png` di `gunavenkatdoddi-kaggle` ternyata di `CSDI_annotations.csv` memiliki **skor keparahan pakar `< 3.0`** (*Acceptable/Normal*, bukan katarak klinis jelas): `cataract_008.png` (Acceptable [1,3) (score=2.5; od_clear=visible; src=csdi_public_cataract_png)); `cataract_009.png` (Acceptable [1,3) (score=2.0; od_clear=visible; src=csdi_public_cataract_png)); `cataract_011.png` (Acceptable [1,3) (score=2.0; od_clear=visible; src=csdi_public_cataract_png)); `cataract_031.png` (Acceptable [1,3) (score=2.5; od_clear=visible; src=csdi_public_cataract_png)); `cataract_041.png` (Acceptable [1,3) (score=2.0; od_clear=visible; src=csdi_public_cataract_png)); `cataract_044.png` (Acceptable [1,3) (score=2.0; od_clear=visible; src=csdi_public_cataract_png)); `cataract_055.png` (Acceptable [1,3) (score=2.0; od_clear=visible; src=csdi_public_cataract_png)); `cataract_056.png` (Acceptable [1,3) (score=2.0; od_clear=visible; src=csdi_public_cataract_png)).

### 4.2 Verified Near-Duplicate 2-Tahap (`Inscribed-FOV H+V dHash <= 4` + Korelasi Gradien Hijau `24×24`)

- **Penyaringan 2-Tahap:** Tahap 1 menghasilkan **49,569** kandidat → Tahap 2 menolak **47,383** *false positive* iluminasi fundus (bucket terlampau besar dilewati: `53`). Distribusi jarak Hamming terverifikasi lintas dataset: `{0: 9, 1: 28, 2: 21, 3: 47, 4: 53}`.

| Lingkup / Pasangan Lintas Dataset & Split | Pasangan Terverifikasi | Status Kebocoran |
| :--- | ---: | :--- |
| **Intra-dataset:** `CSDI-main` | **29** | Lintas split: `8`, Lintas label: `11` |
| **Intra-dataset:** `EyePACS-AIROGS-light-V2_Riley Kiefer` | **1,999** | Lintas split: `482`, Lintas label: `148` |
| **Cross-dataset:** `EyePACS-AIROGS-light-V2_Riley Kiefer[train] <-> gunavenkatdoddi-kaggle[all]` | **43** | Hapus dari `train` |
| **Cross-dataset:** `EyePACS-AIROGS-light-V2_Riley Kiefer[train] <-> OIA-ODIR[Training Set]` | **42** | Hapus dari `train` |
| **Cross-dataset:** `CSDI-main[train] <-> gunavenkatdoddi-kaggle[all]` | **31** | Hapus dari `train` |
| **Cross-dataset:** `EyePACS-AIROGS-light-V2_Riley Kiefer[train] <-> OIA-ODIR[Off-site Test Set]` | **8** | **WAJIB HAPUS (Bocor ke Test!)** |
| **Cross-dataset:** `CSDI-main[val] <-> gunavenkatdoddi-kaggle[all]` | **8** | Hapus dari `train` |
| **Cross-dataset:** `EyePACS-AIROGS-light-V2_Riley Kiefer[test] <-> gunavenkatdoddi-kaggle[all]` | **8** | Hapus dari `train` |
| **Cross-dataset:** `EyePACS-AIROGS-light-V2_Riley Kiefer[train] <-> OIA-ODIR[On-site Test Set]` | **6** | **WAJIB HAPUS (Bocor ke Test!)** |
| **Cross-dataset:** `EyePACS-AIROGS-light-V2_Riley Kiefer[validation] <-> gunavenkatdoddi-kaggle[all]` | **5** | Hapus dari `train` |
| **Cross-dataset:** `EyePACS-AIROGS-light-V2_Riley Kiefer[test] <-> OIA-ODIR[Training Set]` | **3** | Hapus dari `train` |
| **Cross-dataset:** `EyePACS-AIROGS-light-V2_Riley Kiefer[validation] <-> OIA-ODIR[Training Set]` | **2** | Hapus dari `train` |
| **Cross-dataset:** `CSDI-main[train] <-> EyePACS-AIROGS-light-V2_Riley Kiefer[train]` | **1** | Hapus dari `train` |
| **Cross-dataset:** `EyePACS-AIROGS-light-V2_Riley Kiefer[validation] <-> OIA-ODIR[On-site Test Set]` | **1** | **WAJIB HAPUS (Bocor ke Test!)** |

**Rincian Cross-Dataset Berdasarkan Sub-Sumber (termasuk `Kaggle cataract/*.png`, `glaucoma/*.png`, `DR *.jpeg`):**

- `EyePACS-AIROGS-light-V2_Riley Kiefer/NRG <-> gunavenkatdoddi-kaggle/diabetic_retinopathy (eyepacs_dr_jpeg)`: **31** pasangan
- `EyePACS-AIROGS-light-V2_Riley Kiefer/NRG <-> OIA-ODIR/srs_clean:normal (oia_odir_official)`: **21** pasangan
- `EyePACS-AIROGS-light-V2_Riley Kiefer/RG <-> OIA-ODIR/srs_clean:normal (oia_odir_official)`: **13** pasangan
- `CSDI-main/Severe [7,10] <-> gunavenkatdoddi-kaggle/cataract (kaggle_offline_aug_jpg)`: **11** pasangan
- `EyePACS-AIROGS-light-V2_Riley Kiefer/NRG <-> OIA-ODIR/srs_clean:diabetic_retinopathy (oia_odir_official)`: **9** pasangan
- `CSDI-main/Moderate [5,7) <-> gunavenkatdoddi-kaggle/cataract (kaggle_offline_aug_jpg)`: **9** pasangan
- `EyePACS-AIROGS-light-V2_Riley Kiefer/RG <-> OIA-ODIR/srs_clean:diabetic_retinopathy (oia_odir_official)`: **9** pasangan
- `EyePACS-AIROGS-light-V2_Riley Kiefer/RG <-> gunavenkatdoddi-kaggle/diabetic_retinopathy (eyepacs_dr_jpeg)`: **9** pasangan
- `CSDI-main/Mild [3,5) <-> gunavenkatdoddi-kaggle/cataract (kaggle_offline_aug_jpg)`: **8** pasangan
- `EyePACS-AIROGS-light-V2_Riley Kiefer/NRG <-> OIA-ODIR/other_disease:other (oia_odir_official)`: **6** pasangan
- `EyePACS-AIROGS-light-V2_Riley Kiefer/NRG <-> gunavenkatdoddi-kaggle/normal (odir_style_jpg)`: **6** pasangan
- `CSDI-main/Acceptable [1,3) <-> gunavenkatdoddi-kaggle/cataract (kaggle_offline_aug_jpg)`: **3** pasangan
- `EyePACS-AIROGS-light-V2_Riley Kiefer/RG <-> gunavenkatdoddi-kaggle/normal (odir_style_jpg)`: **3** pasangan
- `EyePACS-AIROGS-light-V2_Riley Kiefer/NRG <-> gunavenkatdoddi-kaggle/glaucoma (kaggle_offline_aug_jpg)`: **2** pasangan
- `EyePACS-AIROGS-light-V2_Riley Kiefer/NRG <-> gunavenkatdoddi-kaggle/glaucoma (hd_png_source)`: **2** pasangan
- `CSDI-main/Severe [7,10] <-> gunavenkatdoddi-kaggle/cataract (hd_png_source)`: **2** pasangan
- `EyePACS-AIROGS-light-V2_Riley Kiefer/RG <-> OIA-ODIR/comorbidity:comorbidity (oia_odir_official)`: **2** pasangan
- `EyePACS-AIROGS-light-V2_Riley Kiefer/NRG <-> gunavenkatdoddi-kaggle/glaucoma (odir_style_jpg)`: **1** pasangan
- `EyePACS-AIROGS-light-V2_Riley Kiefer/NRG <-> OIA-ODIR/srs_clean:glaucoma (oia_odir_official)`: **1** pasangan
- `CSDI-main/Normal [0,1) <-> EyePACS-AIROGS-light-V2_Riley Kiefer/NRG (EyePACS-TRAIN)`: **1** pasangan

**Contoh Pasangan Verified Near-Duplicate & Skor Hamming (`grad_r` / `rgb_r` / `mae`):**

| Tipe | Hamming (`d`) | Skor (`grad_r` / `rgb_r` / `mae`) | Berkas A | Berkas B |
| :--- | :---: | :---: | :--- | :--- |
| Cross | **`d=4`** | `0.653` / `0.986` / `0.032` | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/NRG/EyePACS-TRAIN-NRG-1191.jpg` (`train/NRG`) | `datasets/OIA-ODIR/On-site Test Set/Images/1953_right.jpg` (`On-site Test Set/other_disease:other (oia_odir_official)`) |
| Cross | **`d=3`** | `0.697` / `0.986` / `0.034` | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/NRG/EyePACS-TRAIN-NRG-1191.jpg` (`train/NRG`) | `datasets/OIA-ODIR/Off-site Test Set/Images/4761_right.jpg` (`Off-site Test Set/srs_clean:diabetic_retinopathy (oia_odir_official)`) |
| Cross | **`d=4`** | `0.624` / `0.979` / `0.035` | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/NRG/EyePACS-TRAIN-NRG-168.jpg` (`train/NRG`) | `datasets/OIA-ODIR/Off-site Test Set/Images/4761_right.jpg` (`Off-site Test Set/srs_clean:diabetic_retinopathy (oia_odir_official)`) |
| Cross | **`d=4`** | `0.584` / `0.986` / `0.030` | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/NRG/EyePACS-TRAIN-NRG-903.jpg` (`train/NRG`) | `datasets/OIA-ODIR/Off-site Test Set/Images/4761_right.jpg` (`Off-site Test Set/srs_clean:diabetic_retinopathy (oia_odir_official)`) |
| Cross | **`d=0`** | `0.968` / `0.998` / `0.005` | `datasets/CSDI-main/CSDI-main/original_images/cataract_063.png` (`val/Severe [7,10]`) | `datasets/gunavenkatdoddi-kaggle/dataset/cataract/_391_2115124.jpg` (`all/cataract (kaggle_offline_aug_jpg)`) |
| Cross | **`d=1`** | `0.952` / `0.999` / `0.005` | `datasets/CSDI-main/CSDI-main/original_images/cataract_007.png` (`train/Moderate [5,7)`) | `datasets/gunavenkatdoddi-kaggle/dataset/cataract/_267_7559168.jpg` (`all/cataract (kaggle_offline_aug_jpg)`) |
| Cross | **`d=2`** | `0.613` / `0.978` / `0.020` | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/RG/EyePACS-DEV-RG-697.jpg` (`train/RG`) | `datasets/OIA-ODIR/Training Set/Images/4035_right.jpg` (`Training Set/srs_clean:diabetic_retinopathy (oia_odir_official)`) |
| Cross | **`d=3`** | `0.612` / `0.978` / `0.020` | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/RG/EyePACS-TRAIN-RG-799.jpg` (`train/RG`) | `datasets/OIA-ODIR/Training Set/Images/4035_right.jpg` (`Training Set/srs_clean:diabetic_retinopathy (oia_odir_official)`) |
| Cross | **`d=4`** | `0.743` / `0.984` / `0.031` | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/RG/EyePACS-TRAIN-RG-940.jpg` (`train/RG`) | `datasets/OIA-ODIR/Training Set/Images/4154_right.jpg` (`Training Set/srs_clean:diabetic_retinopathy (oia_odir_official)`) |
| Cross | **`d=1`** | `0.950` / `0.998` / `0.014` | `datasets/CSDI-main/CSDI-main/original_images/cataract_013.png` (`train/Moderate [5,7)`) | `datasets/gunavenkatdoddi-kaggle/dataset/cataract/_273_7267841.jpg` (`all/cataract (kaggle_offline_aug_jpg)`) |
| Intra | **`d=0`** | `0.999` / `1.000` / `0.000` | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/RG/EyePACS-DEV-RG-1154.jpg` (`train/RG`) | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/validation/RG/EyePACS-TRAIN-RG-2515.jpg` (`validation/RG`) |
| Intra | **`d=0`** | `0.998` / `1.000` / `0.001` | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/RG/EyePACS-DEV-RG-207.jpg` (`train/RG`) | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/RG/EyePACS-TRAIN-RG-265.jpg` (`train/RG`) |
| Intra | **`d=3`** | `0.800` / `0.957` / `0.031` | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/RG/EyePACS-DEV-RG-207.jpg` (`train/RG`) | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/test/RG/EyePACS-TRAIN-RG-2887.jpg` (`test/RG`) |
| Intra | **`d=0`** | `0.998` / `1.000` / `0.000` | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/RG/EyePACS-DEV-RG-762.jpg` (`train/RG`) | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/RG/EyePACS-TRAIN-RG-2025.jpg` (`train/RG`) |
| Intra | **`d=3`** | `0.787` / `0.955` / `0.031` | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/RG/EyePACS-TRAIN-RG-265.jpg` (`train/RG`) | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/test/RG/EyePACS-TRAIN-RG-2887.jpg` (`test/RG`) |
| Intra | **`d=0`** | `0.999` / `1.000` / `0.000` | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/RG/EyePACS-DEV-RG-1331.jpg` (`train/RG`) | `datasets/EyePACS-AIROGS-light-V2_Riley Kiefer/eyepac-light-v2-512-jpg/train/RG/EyePACS-TRAIN-RG-1995.jpg` (`train/RG`) |

**Ringkasan Angka Keamanan terhadap `OIA-ODIR` Hold-Out Test Set (`On-site + Off-site`):** `CSDI -> ODIR Test` = **0** berkas; `AIROGS -> ODIR Test` = **14** berkas *(catatan penting: contoh pasangan `AIROGS -> ODIR Test` di atas lolos lewat cabang toleran `mae <= 0.035 & rgb_r >= 0.88` dengan **`grad_r = 0.584–0.697`**, bukan kriteria ketat `grad_r >= 0.90 & rgb_r >= 0.97` — sangat kemungkinan merupakan kemiripan iluminasi fundus gelap; namun tetap aman untuk dikecualikan secara konservatif saat membangun manifest)*; `AIROGS RG <-> Kaggle DR` (`SHA-256` / `Near`) = **0** / **8** berkas; `AIROGS RG <-> Kaggle glaucoma/*.png` = **0** berkas. Sementara itu, duplikat internal **`EyePACS-AIROGS`** (`1.999` pasangan, `482` lintas split) **benar-benar duplikat sejati** (contoh `EyePACS-DEV-RG-1154.jpg` vs `EyePACS-TRAIN-RG-2515.jpg` dengan **`d=0, grad_r=0.999, rgb_r=1.000, mae=0.000`**), serta **`CSDI cataract_063/007/013.png` ↔ `Kaggle _*.jpg`** (`d=0..1, grad_r=0.950–0.968, rgb_r=0.998–0.999`) terbukti merupakan versi augmentasi `256×256` dari citra `cataract_*.png` yang sama.

## 5. Analisis *Domain Shift* Warna RGB (`224×224`, Skala `[0, 1]`) vs `OIA-ODIR Training Set`

| Dataset | Kelas / Kategori | Jumlah | Mean `[R, G, B]` | Std `[R, G, B]` | Rasio `R/B` | `Δ Mean` vs `OIA-ODIR` (Kelas Padanan) |
| :--- | :--- | ---: | :--- | :--- | ---: | :--- |
| `OIA-ODIR` *(Acuan Train)* | `cataract` | 287 | `[0.3103, 0.2248, 0.1322]` | `[0.3148, 0.2503, 0.1775]` | 2.35 | *(baseline 0)* |
| `OIA-ODIR` *(Acuan Train)* | `diabetic_retinopathy` | 1,401 | `[0.2971, 0.1895, 0.0999]` | `[0.3159, 0.2133, 0.1321]` | 2.97 | *(baseline 0)* |
| `OIA-ODIR` *(Acuan Train)* | `glaucoma` | 227 | `[0.2629, 0.1629, 0.0904]` | `[0.2666, 0.1783, 0.1214]` | 2.91 | *(baseline 0)* |
| `OIA-ODIR` *(Acuan Train)* | `normal` | 3,095 | `[0.3003, 0.1870, 0.1007]` | `[0.3029, 0.2030, 0.1323]` | 2.98 | *(baseline 0)* |
| `CSDI-main` | `Acceptable [1,3) (proxy->KATARAK)` | 30 | `[0.2732, 0.1672, 0.0792]` | `[0.3080, 0.1907, 0.1064]` | 3.45 | - |
| `CSDI-main` | `cataract` | 148 | `[0.2750, 0.2009, 0.1038]` | `[0.3132, 0.2345, 0.1325]` | 2.65 | `[-0.0353, -0.0239, -0.0284]` |
| `CSDI-main` | `normal` | 9 | `[0.2705, 0.1516, 0.0809]` | `[0.3006, 0.1741, 0.1064]` | 3.34 | `[-0.0298, -0.0354, -0.0198]` |
| `EyePACS-AIROGS-light-V2_Riley Kiefer` | `NRG (proxy->NORMAL)` | 4,770 | `[0.3666, 0.2263, 0.1397]` | `[0.2750, 0.1853, 0.1495]` | 2.62 | `[+0.0663, +0.0393, +0.0390]` |
| `EyePACS-AIROGS-light-V2_Riley Kiefer` | `glaucoma` | 4,770 | `[0.3455, 0.2278, 0.1539]` | `[0.2706, 0.1927, 0.1563]` | 2.24 | `[+0.0826, +0.0649, +0.0635]` |

- **Implikasi ke MobileNetV2 & ResNet-50:** Perbedaan kecerahan & keseimbangan warna (`Δ Mean`) antara kamera `EyePACS-AIROGS` vs `OIA-ODIR` serta `CSDI` vs `OIA-ODIR` menegaskan pentingnya: (1) **augmentasi warna moderat** (`ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10)`) saat training, (2) **normalisasi ImageNet** untuk *transfer learning* (atau `train_mean/std` eksak dari manifest final untuk *from scratch*), dan (3) **membatasi porsi suplemen domain eksternal (`capped sampling`)** agar model tidak menghafal gaya warna kamera.

## 6. Rekomendasi Final Komposisi Manifest (`train` / `val` / `test`)

Prinsip utama rancangan manifest final (disimpan nanti sebagai file CSV/JSON terpisah di `experiments/` tanpa mengubah isi `datasets/`):
1. **Hold-out `test` emas 100% klinis murni (`OIA-ODIR On-site + Off-site Test Set`):** Tidak dicampur dataset lain agar evaluasi perbandingan MobileNetV2 vs ResNet-50 adil, bebas bocor, dan mencerminkan distribusi klinis nyata.
2. **`val` 100% dari `OIA-ODIR Training Set` (*patient-grouped stratified* ~15% pasien):** Mencegah *patient-level leakage* dan menjaga metrik `val_macro_f1` tetap jujur terhadap domain target.
3. ***Capped Sampling* `AIROGS RG` (`+600` citra acak terstratifikasi `EyePACS-DEV`/`TRAIN` ke `train`):** Meskipun tersedia **4.770** `RG` bersih (bebas bocor), menuangkan seluruh 4.770 akan membuat **>95%** kelas `GLAUKOMA` di `train` berasal dari satu domain `EyePACS 512×512` (memicu *camera/domain shortcut*). Membatasi `AIROGS RG` pada **`+600` citra** menjaga rasio sehat terhadap `OIA-ODIR` (`193`) + `Kaggle PNG` (`~101`) sehingga total `GLAUKOMA` di `train` seimbang dengan `KATARAK` dan `DR`.
4. **Deduplikasi `CSDI cataract_*.png` ↔ `Kaggle cataract/*.png` & Eksklusi `score < 3.0`:** Seluruh `91` berkas `cataract_*.png` yang identik hanya dihitung **satu kali** (dan berkas yang di `CSDI` ber-skor `< 3.0` **dikeluarkan**); hanya citra klinis `.jpg` `CSDI` yang **sudah dipotong dengan `fundus_region_x1..y2`** dan `score >= 3.0` yang masuk `train`.
5. **Eksklusi Total `AIROGS NRG` dari `NORMAL` murni** & *capped sampling* `FD3611 Normal` (`+400` valid CSV) agar kelas `NORMAL` tidak mendominasi ekstrem.

### Tabel Rancangan Komposisi Manifest Final 4 Kelas SRS (`train` / `val` / `test`)

| Kelas SRS | `OIA-ODIR` Train (85%) | Suplemen `train` (Terkurasi & Bebas Bocor) | Total **`train`** | **`val`** (`OIA-ODIR` 15%) | **`test`** (`On-site + Off-site` Emas) | Total Akhir |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **`KATARAK`** | 233 | `+148` `CSDI` (`score>=3.0`, klinis wajib crop BBox) `+9` `Kaggle PNG` unik di luar CSDI | **390** | 41 | 126 | **557** |
| **`DR`** | 1,191 | `+329` `FD3611` (`Diabetic_Retinopathy` valid CSV, *alpha composite* hitam) | **1,520** | 210 | 595 | **2,325** |
| **`GLAUKOMA`** | 193 | `+101` `Kaggle glaucoma/*.png` unik `+600` `AIROGS RG` *(capped dari `4,741` bersih)* | **894** | 34 | 97 | **1,025** |
| **`NORMAL`** | 2,628 | `+400` `FD3611 Normal` *(capped dari `2,217` valid CSV)* `+9` `CSDI score<1` | **3,037** | 464 | 1,249 | **4,750** |
| **TOTAL / IMBALANCE** | **4,245** | *(0 `AIROGS NRG`, 0 `Media_Hazy`, 0 `Optic_Disc_Disorder`, 0 `aug256`)* | **5,841** (**IR 7.79:1**) | **749** (IR 13.65:1) | **2,067** (IR 12.88:1) | **8,657** |

- **Perbandingan Imbalance Ratio `train`:** Turun drastis dari **`13,63:1`** (`OIA-ODIR Training Set` murni) menjadi **`7.79:1`** dengan tetap mempertahankan **`class_weight`** pada `CrossEntropyLoss` dan *early stopping* berbasis **`val_macro_f1`**.
- **Catatan Eksklusi Kebersihan `OIA-ODIR`:** `0` berkas dari daftar 16 citra praproses khusus rumah sakit telah dikecualikan dari `test` emas; seluruh `480` pasangan *near-duplicate* internal lintas split (`OIA-ODIR`) juga perlu ditinjau saat `build_manifest.py` dibangun agar `test` benar-benar steril.
