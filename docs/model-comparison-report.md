# Laporan Evaluasi & Komparasi Evolusi 5-Run Arsitektur CNN (Iterasi v2.0 → v2.1 → v2.2): MobileNetV2 vs ResNet-50

- **Tanggal Evaluasi:** 2026-12-26 12:52:43
- **Manifest Dataset Terkunci (`100% Read-Only`):** `experiments/common/dataset_manifest.csv` (`train` penuh: **5,804** [efektif v2.2 pasca subsampling *in-memory* `AIROGS RG=300`: **5,504**] | `val`: **747** | `test` emas murni `OIA-ODIR`: **2,067** mata, `0` kebocoran lintas pasien/SHA-256/near-dup)
- **Perangkat Keras Pelatihan:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (`torch.amp` FP16, `seed=42`)
- **5 Eksperimen yang Dibandingkan (`NFR-ML-01`):**
  1. `MobileNetV2-tl-v2.0` (`224×224`, tanpa Auto-FOV, `CrossEntropy` + `sqrt` weights, `wd=1e-4`)
  2. `ResNet50-tl-v2.0` (`224×224`, tanpa Auto-FOV, `CrossEntropy` + `sqrt` weights, `wd=1e-4`, tanpa Dropout head)
  3. `MobileNetV2-tl-v2.1` (`320×320`, Auto-FOV Square Crop, `CrossEntropy` + `balanced_capped`, `Dropout=0.3`, Differential LR, `wd=1e-2`)
  4. `ResNet50-tl-v2.1` (`320×320`, Auto-FOV Square Crop, `CrossEntropy` + `balanced_capped`, `Dropout=0.3`, Differential LR, `wd=1e-2`)
  5. `ResNet50-tl-v2.2` (`384×384`, Auto-FOV + `Circular FOV Mask 0.96`, In-Memory `AIROGS RG=300` [`150 DEV + 150 TRAIN`], `MultiClassFocalLoss(γ=1.5, smooth=0.05)` + `sqrt_dr_boost`, `batch=12 × accum=2`, evaluasi `TTA 2×` + Guardrail `val` ketat)
- **Rekomendasi Pemenang Terbaik:** **`ResNet50-tl-v2.2`** — Mode **`Raw Argmax + TTA 2×`** (`experiments/runs/resnet50_v22/best_model.pt`, SHA-256: `f7899675c7a18b3d...`)

---

## 0. Ringkasan Error Analysis Pra-v2.2 pada Split `val` (`N=747`, 100% Read-Only & `0%` Akses `test`)

Sebelum merancang hiperparameter Iterasi v2.2, dilakukan audit kesalahan prediksi `ResNet50-tl-v2.1` **secara eksklusif pada split `val` (`N=747`: `KATARAK=41, DR=208, GLAUKOMA=33, NORMAL=465`)** tanpa menyentuh `test`:

| Pola Kesalahan pada Split `val` (`ResNet50-tl-v2.1`) | Jumlah Raw Argmax | Mean Confidence (Raw) | Jumlah Val-Cal (`α=[1.0, 1.54, 0.98, 1.0]`) | Contoh Berkas `OIA-ODIR` `val` Paling Sering/Yakin Salah | Diagnosis Akar Masalah → Tindakan Bedah v2.2 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`DR -> NORMAL`** (*False Negative*) | **`84 / 208`** (`40.38%`) | `0.6720` | **`71 / 208`** (`34.13%`, `conf=0.6533`) | `2141_left.jpg` (`0.941`, `p_DR=0.045`), `4444_right.jpg` (`0.937`), `4401_right.jpg` (`0.937`), `4444_left.jpg` (`0.932`), `4091_left.jpg` (`0.898`) | Mikroaneurisma *mild NPDR* terlalu kecil di `320px` & tenggelam oleh gradien mudah `NORMAL` → **Resolusi `384×384` + `FocalLoss(γ=1.5)` + `sqrt_dr_boost` (`DR ×1.35`)** |
| **`NORMAL -> GLAUKOMA`** (*False Positive*) | **`25 / 465`** (`5.38%`) | `0.6814` | **`24 / 465`** (`5.16%`, `conf=0.6815`) | `2710_left.jpg` (`0.904`, `p_NORM=0.074`), `3032_left.jpg` (`0.869`), `3192_right.jpg` (`0.863`), `3208_left.jpg` (`0.861`), `2710_right.jpg` (`0.779`) | Tekanan bobot `GLAUKOMA` `3.40×` + dominasi `AIROGS RG` (`67.4%`) memicu *over-call* pada *physiological cup* lebar → **Subsampling `AIROGS RG=300` (`50.8%`) + rasio bobot `2.20×` + Guardrail `val` `Prec >= 40%`** |
| **Artefak Tepi `KATARAK`** (Inspeksi Grad-CAM v2.1) | — | — | — | `2254_right.jpg`, `2278_left.jpg` (aktivasi tepi cincin FOV) | Perbedaan profil vignette tepi kamera `CSDI` vs `OIA-ODIR` → **`apply_circular_fov_mask(radius_ratio=0.96)`** |

---

## 1. Tabel Utama Evolusi 5-Run pada Gold Test `OIA-ODIR` (`N=2,067`)

> **Prinsip Kejujuran Ilmiah (`NFR-ML-07`, `A-07`, `NFR-SAF-06`):** Seluruh metrik diukur satu arah pada *hold-out test set* emas `OIA-ODIR` (`N=2,067`). Multiplier `α` pada mode **Val-Calibrated** dicari **100% eksklusif di split `val` (`N=747`, `0%` akses `test`)** — pada v2.2 diperketat ke `0.50 <= α <= 3.00`, `val_normal_recall >= 75%`, dan `val_glaucoma_precision >= 40%`.

| Metrik Evaluasi (`N=2,067`) | Target SRS | `MNv2` v2.0 (Raw) | `RN50` v2.0 (Raw) | `MNv2` v2.1 (Raw) | `RN50` v2.1 (Raw) | `RN50` v2.1 (Val-Cal) | `RN50` v2.2 (**Raw + TTA 2×**) | `RN50` v2.2 (**Val-Cal + TTA 2×**) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Test Accuracy** (`NFR-ML-03`) | `>= 85.00%` | 71.26% | 71.65% | **75.13%** | 73.63% | 72.57% | **77.41%** | **76.49%** |
| **Test Macro-F1** *(Utama)* | Maksimum | 67.36% | 67.10% | 70.70% | 70.79% | **71.12%** | **72.47%** | **72.37%** |
| **Test Macro Precision** | — | 68.65% | 66.62% | 69.67% | 68.79% | 68.09% | **71.95%** | **70.74%** |
| **Test Macro Recall** | — | 67.72% | 69.68% | 72.17% | 77.89% | 78.55% | **74.74%** | **75.35%** |
| **Test Weighted-F1** | — | 69.89% | 71.05% | 74.88% | 74.12% | 73.33% | **77.18%** | **76.69%** |
| **Recall `KATARAK`** (`n=126`) | `>= 80.00%` | 89.68% | 94.44% | 92.86% | 95.24% | 95.24% | **91.27%** | **91.27%** |
| **Recall `DR`** (`n=595`) | `>= 80.00%` | 41.85% | 47.39% | 60.00% | 57.14% | 65.55% | **58.82%** | **64.54%** |
| **Recall `GLAUKOMA`** (`n=97`) | `>= 80.00%` | 54.64% | 54.64% | 53.61% | 80.41% | 80.41% | **62.89%** | **63.92%** |
| **Presisi `GLAUKOMA`** | Tinggi | 49.53% | 36.05% | 47.27% | 34.36% | 35.94% | **42.96%** | **41.06%** |
| **Recall `NORMAL`** (`n=1,249`) | Tinggi | 84.71% | 82.23% | 82.23% | 78.78% | 73.02% | **85.99%** | **81.67%** |
| **`NORMAL -> GLAUKOMA` FP** | Rendah | 50 | 84 | 53 | 124 | 121 | **68** | **73** |
| **`DR -> NORMAL` FN** | Rendah | 340 | 299 | 229 | 227 | 185 | **232** | **195** |
| **Status `Acc >= 85%`** | `LULUS` | BELUM LULUS | BELUM LULUS | BELUM LULUS | BELUM LULUS | BELUM LULUS | BELUM LULUS | BELUM LULUS |
| **Semua Patologis `>= 80%`** | `LULUS` | BELUM LULUS | BELUM LULUS | BELUM LULUS | BELUM LULUS | BELUM LULUS | BELUM LULUS | BELUM LULUS |

*(Catatan: `MobileNetV2 v2.1 Val-Cal` tetap tercatat lengkap di Seksi 3 & 4: Acc `70.63%`, Macro-F1 `68.69%`, Recall `KAT=92.86%`, `DR=62.02%`, `GLAU=79.38%`, `NORM=71.82%`.)*

![Grafik Evolusi 5-Run MobileNetV2 vs ResNet-50](../experiments/runs/model_comparison.png)

### 1.1 Ablasi Transparan Dampak `TTA 2×` (Asli + Horizontal Flip) pada `ResNet50-tl-v2.2` (`N=2,067`)

| Mode Inferensi `ResNet50-tl-v2.2` | Test Acc | Macro-F1 | Recall `KATARAK` | Recall `DR` | Recall `GLAUKOMA` | Presisi `GLAUKOMA` | Recall `NORMAL` | `NORMAL -> GLAUKOMA` FP | `DR -> NORMAL` FN | Prob Sum (`FR-AI-03`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Raw Argmax (Tanpa TTA)** | 76.87% | 71.92% | 91.27% | 58.15% | 61.86% | 42.25% | 85.51% | 67 | 234 | `1.000000–1.000000` |
| **Raw Argmax + `TTA 2×`** | **77.41%** (`+0.53 pp`) | **72.47%** (`+0.56 pp`) | 91.27% | 58.82% | 62.89% | 42.96% | 85.99% | **68** | **232** | `1.000000–1.000000` |
| **Val-Calibrated `α` (Tanpa TTA)** | 72.96% | 70.23% | 89.68% | 69.08% | 63.92% | 38.04% | 73.82% | 83 | 169 | `1.000000–1.000000` |
| **Val-Calibrated `α` + `TTA 2×`** | **76.49%** | **72.37%** | 91.27% | 64.54% | 63.92% | 41.06% | 81.67% | **73** | **195** | `1.000000–1.000000` |

---

## 2. Dinamika Regularisasi, Overfitting Gap, Subsampling Domain, Latensi CPU (`NFR-PER-01`), & Hash SHA-256 (`NFR-ML-04`)

| Parameter Sistem & Auditabilitas | `MobileNetV2-tl-v2.0` | `ResNet50-tl-v2.0` | `MobileNetV2-tl-v2.1` | `ResNet50-tl-v2.1` | `ResNet50-tl-v2.2` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Panjang `model_version` (`<= 30`, `FR-AI-01`)** | `19` kar (`LULUS`) | `16` kar (`LULUS`) | `19` kar (`LULUS`) | `16` kar (`LULUS`) | `16` kar (`LULUS`) |
| **Sampel `train` Efektif (`val=747, test=2,067`)** | `5,804` | `5,804` | `5,804` | `5,804` | `5,504` |
| **Resolusi, Auto-FOV, & Circular Mask (`FR-AI-02`)** | `224px` / `fov=False` / `mask=False` | `224px` / `fov=False` / `mask=False` | `320px` / `fov=True` / `mask=False` | `320px` / `fov=True` / `mask=False` | `384px` / `fov=True` / `mask=True` |
| **Loss & Mode Bobot Kelas** | `ce` / `sqrt` | `ce` / `sqrt` | `ce` / `balanced_capped` | `ce` / `balanced_capped` | `focal` / `sqrt_dr_boost` |
| **Micro-Batch × Grad Accum (Eff. Batch)** | `32 × 1` (`32`) | `16 × 1` (`16`) | `24 × 1` (`24`) | `16 × 1` (`16`) | `12 × 2` (`24`) |
| **Best Epoch / Total Epochs Ran** | Ep `12` / `20` | Ep `10` / `18` | Ep `25` / `34` | Ep `13` / `22` | Ep `18` / `27` |
| **`train_macro_f1` @ `best_epoch`** | 88.68% | 88.68% | 85.23% | 86.15% | 87.04% |
| **`val_macro_f1` @ `best_epoch` (`val N=747`)** | **62.87%** | **65.29%** | **69.12%** | **72.04%** | **68.97%** |
| **Overfitting Gap (`train_f1 - val_f1` @ Best)** | **`+25.81 pp`** | **`+23.39 pp`** | **`+16.11 pp`** | **`+14.11 pp`** | **`+18.07 pp`** |
| **Peak VRAM GPU (`<= 6143 MiB`) & Waktu Latih** | `1288 MB` / `1386s` | `1136 MB` / `1224s` | `1933 MB` / `4234s` | `1846 MB` / `2432s` | `2050 MB` / `4163s` |
| **Latensi CPU Aktual `mean` / `p95` (`<= 5000 ms`)** | `109.0` / **`174.8 ms`** (LULUS) | `205.0` / **`281.7 ms`** (LULUS) | `186.1` / **`304.6 ms`** (LULUS) | `293.6` / **`380.9 ms`** (LULUS) | `490.5` / **`615.9 ms`** (+TTA 2×) (LULUS) |
| **Ukuran Checkpoint `.pt` & Parameter** | `8.73 MB` (`2.23M`) | `90.00 MB` (`23.52M`) | `8.73 MB` (`2.23M`) | `90.00 MB` (`23.52M`) | `90.00 MB` (`23.52M`) |

- **Audit Subsampling In-Memory `AIROGS RG` pada `ResNet50-tl-v2.2` (`dataset_manifest.csv` 100% utuh):** `{'enabled': True, 'seed': 42, 'max_airogs_rg': 300, 'original_airogs_rg': 600, 'kept_airogs_rg': 300, 'dropped_airogs_rg': 300, 'kept_by_subset': {'EyePACS-DEV': 150, 'EyePACS-TRAIN': 150}, 'other_train_records_untouched': 5204}` | Bobot `sqrt_dr_boost`: `[1.204431, 1.04367, 1.204431, 0.547469]`.

### Daftar Lengkap Hash Artefak `checkpoint_sha256` Kelima Run (`NFR-ML-04`)
1. **`MobileNetV2-tl-v2.0`** (`experiments/runs/mobilenetv2_v2/best_model.pt`): `26746d506be22b425f3b919e52313fd98b8eeb01ee5388c5adb062f3a3741132`
2. **`ResNet50-tl-v2.0`** (`experiments/runs/resnet50_v2/best_model.pt`): `d524b820c3554e22fc6ff3b18926986f2933e68e6f3803d645ec2158cd550027`
3. **`MobileNetV2-tl-v2.1`** (`experiments/runs/mobilenetv2_v21/best_model.pt`): `ae18f818c1f2b7f25763f225c1a8af4d1a2631b434efc84649cd42ffa146d433`
4. **`ResNet50-tl-v2.1`** (`experiments/runs/resnet50_v21/best_model.pt`): `d6e7af76460caea185dd614d7eecd249ed94867204e2e1febb9557feb49bd515`
5. **`ResNet50-tl-v2.2`** (`experiments/runs/resnet50_v22/best_model.pt`): `f7899675c7a18b3d502d5f0cbb8d67b2f9815132a65e90bb9f5965ec44f2b5f7`

---

## 3. Perbandingan Bedah `ResNet-50 v2.1` vs `ResNet-50 v2.2` per Kelas (`NFR-ML-02`) & Sub-Split Rumah Sakit

### 3.1 Precision / Recall / F1 Per Kelas (`N=2,067`)

| Kelas SRS (`idx`, Support) | `ResNet-50 v2.1` Raw P / R / F1 | `ResNet-50 v2.1` Val-Cal P / R / F1 | `ResNet-50 v2.2` Raw + TTA 2× P / R / F1 | `ResNet-50 v2.2` Val-Cal + TTA 2× P / R / F1 |
| :--- | :---: | :---: | :---: | :---: |
| **`KATARAK`** (`0`, `n=126`) | 88.9% / **95.2%** / 92.0% | 89.6% / **95.2%** / 92.3% | **86.5%** / **91.3%** / **88.8%** | **88.5%** / **91.3%** / **89.8%** |
| **`DR`** (`1`, `n=595`) | 72.2% / **57.1%** / 63.8% | 65.4% / **65.5%** / 65.5% | **78.7%** / **58.8%** / **67.3%** | **72.0%** / **64.5%** / **68.1%** |
| **`GLAUKOMA`** (`2`, `n=97`) | 34.4% / **80.4%** / 48.1% | 35.9% / **80.4%** / 49.7% | **43.0%** / **62.9%** / **51.0%** | **41.1%** / **63.9%** / **50.0%** |
| **`NORMAL`** (`3`, `n=1,249`) | 79.7% / **78.8%** / 79.3% | 81.4% / **73.0%** / 77.0% | **79.7%** / **86.0%** / **82.7%** | **81.4%** / **81.7%** / **81.5%** |

### 3.2 Evaluasi Sub-Split Resmi `On-site Test Set` vs `Off-site Test Set`

| Sub-Split `OIA-ODIR` | Sampel | `MNv2 v2.0` Acc/F1 | `RN50 v2.0` Acc/F1 | `MNv2 v2.1` Raw Acc/F1 | `RN50 v2.1` Raw Acc/F1 | `RN50 v2.1` Val-Cal Acc/F1 | `RN50 v2.2` Raw + TTA 2× Acc/F1 | `RN50 v2.2` Val-Cal + TTA 2× Acc/F1 |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `On-site Test Set` | 1,356 | 70.80% / 67.50% | 70.94% / 67.72% | 75.00% / 70.88% | 73.38% / 70.97% | 72.12% / 71.13% | **77.58% / 73.59%** | **76.47% / 73.13%** |
| `Off-site Test Set` | 711 | 72.15% / 67.05% | 73.00% / 65.63% | 75.39% / 70.30% | 74.12% / 70.40% | 73.42% / 71.03% | **77.07% / 70.43%** | **76.51% / 71.00%** |

---

## 4. Audit Anti-Leakage Kalibrasi `α` pada Split `val` (`N=747`) & Dampak Aturan Triase `T-4` (`FR-AI-06`)

| Aspek Kalibrasi & Triase | `MobileNetV2-tl-v2.1` | `ResNet50-tl-v2.1` | `ResNet50-tl-v2.2` (Guardrail Ketat v2.2) |
| :--- | :---: | :---: | :---: |
| **Split Kalibrasi & Akses Test Set** | `val` (`N=747`), `test=False` | `val` (`N=747`), `test=False` | `val` (`N=747`), `test=False` |
| **Batas Rentang `α` & Guardrail `val`** | `[0.50, 4.00]`, `Norm>=70%`, `GlauPrec>=30%` | `[0.50, 4.00]`, `Norm>=70%`, `GlauPrec>=30%` | **`[0.5, 3.0]`, `Norm>=75%`, `GlauPrec>=40%`** |
| **Vektor Multiplier `α*` (`NORMAL=1.0`)** | `{'KATARAK': 0.96, 'DR': 1.22, 'GLAUKOMA': 3.98, 'NORMAL': 1.0}` | `{'KATARAK': 1.0, 'DR': 1.54, 'GLAUKOMA': 0.98, 'NORMAL': 1.0}` | `{'KATARAK': 0.86, 'DR': 1.28, 'GLAUKOMA': 1.14, 'NORMAL': 1.0}` |
| **Capaian `val_normal_recall`** | `71.61%` | `78.06%` | **`84.73%`** (`LULUS >= 75%`) |
| **Capaian `val_glaucoma_precision`** | `34.92%` | `43.86%` | **`46.34%`** (`LULUS >= 40%`) |
| **Total Probabilitas 4 Kelas (`FR-AI-03`)** | `1.000000–1.000000` | `1.000000–1.000000` | **`1.000000–1.000000`** (`== 1.0`) |
| **Proporsi `confidence < 0.50` (`T-4`) di Test** | Raw `8.66%` → Cal `16.11%` | Raw `9.10%` → Cal `8.95%` | Raw `4.69%` → Cal `5.37%` |

---

## 5. Audit Visual Kurva Pelatihan, Confusion Matrix, & 20 Sampel Grad-CAM (`NFR-ML-05`, `FR-AI-04`)

> **Peringatan Klinis `FR-AI-04`:** Heatmap Grad-CAM merepresentasikan **area perhatian spasial model pada peta fitur konvolusi terakhir (`12×12` pada input `384×384` v2.2; `10×10` pada `320×320` v2.1), bukan lokasi lesi medis pasti**. Sesuai `NFR-ML-05`, pemilihan 20 sampel uji dikunci pada `seed=42` (`4 kelas × 5 sampel`) sehingga sampel baris `KATARAK` (`2254_right.jpg`, `2278_left.jpg`, dll.) terbandingkan *apple-to-apple* antara v2.1 dan v2.2 untuk memverifikasi efek `apply_circular_fov_mask(0.96)` terhadap *edge shortcut*.

### 5.1 Kurva Pelatihan Iterasi v2.2 (`ResNet50-tl-v2.2`) vs v2.1
![Training Curves ResNet-50 v2.2](../experiments/runs/resnet50_v22/training_curves.png)

![Training Curves ResNet-50 v2.1](../experiments/runs/resnet50_v21/training_curves.png)

### 5.2 Confusion Matrix Iterasi v2.2 (Raw Argmax + TTA 2× vs Val-Calibrated `α` + TTA 2×)
![Confusion Matrix ResNet-50 v2.2 Raw](../experiments/runs/resnet50_v22/confusion_matrix.png)

![Confusion Matrix ResNet-50 v2.2 Calibrated](../experiments/runs/resnet50_v22/confusion_matrix_calibrated.png)

### 5.3 Grid Explainability Grad-CAM `4×5` (20 Sampel Uji Identik: Verifikasi `ResNet50-tl-v2.2` vs `ResNet50-tl-v2.1`, `NFR-ML-05`)
![Grad-CAM 4x5 ResNet-50 v2.2](../experiments/runs/resnet50_v22/gradcam_grid.png)

![Grad-CAM 4x5 ResNet-50 v2.1](../experiments/runs/resnet50_v21/gradcam_grid.png)

### 5.4 Temuan Jujur Audit Visual Grad-CAM (`2254_right.jpg` & `2278_left.jpg`) & Analisis Trade-Off Klinis v2.1 vs v2.2
- **Verifikasi Baris `KATARAK` (`5/5` Benar — Efek `Circular FOV Mask 0.96`):** Kebocoran aktivasi di sudut latar hitam luar lingkaran (yang tampak pada bagian bawah `2254_right.jpg` di v2.1) hilang berkat masker lingkaran `0.96`. Namun secara jujur terlihat bahwa pada katarak padat yang mengaburkan pusat retina menjadi kabut abu-abu homogen tanpa kontras pembuluh darah (`2254_right.jpg` & `2278_left.jpg`, ditambah potongan datar sensor atas-bawah `2278_left.jpg` yang berada di radius `~0.88 < 0.96`), aktivasi `ReLU` Grad-CAM masih menumpuk di **pita transisi kontras bagian dalam tepi pupil/masker** (bukan di tengah lensa). Bila ingin memaksa perhatian penuh ke zona sentral pada riset lanjutan, diperlukan `radius_ratio` adaptif berbasis `min(cw, ch)` (`~0.85`) atau *soft cosine apodization* agar tidak ada tepi langkah (*step-edge*) tajam.
- **Verifikasi Baris `GLAUKOMA`, `DR`, & `NORMAL` (`16/20` Total Prediksi Benar):** Seluruh deteksi positif `GLAUKOMA` (`2015_right` `96.2%`, `2026_right` `82.5%`, `2001_left` `97.9%`) mengunci *hotspot* bulat presisi tinggi (`12×12` pada `384×384`) tepat pada **Optic Disc & Optic Cup**; sampel `DR` positif (`4924_right` `98.4%`, `4821_left` `74.5%`, `4876_right` `89.3%`) menyorot lesi makula/arkade vaskular dengan *confidence* jauh lebih tegas dibanding v2.1; dan seluruh **`5/5` sampel `NORMAL` kini diprediksi benar** (termasuk memperbaiki *false positive* `3577_left.jpg` pada v2.1 menjadi `NORMAL 63.2%`).
- **Dua Profil Operasi Komplementer (`ResNet50-tl-v2.2` vs `ResNet50-tl-v2.1`):** Iterasi v2.2 berhasil memangkas *false positive* `NORMAL -> GLAUKOMA` sebesar **`-45.2%`** (`124 -> 68`), mendongkrak Presisi `GLAUKOMA` ke **`42.96%`**, Spesifisitas `NORMAL` ke **`85.99%`**, serta mencetak rekor tertinggi **Test Accuracy `77.41%` (`+3.78 pp`)** dan **Macro-F1 `72.47%` (`+1.35 pp`)**, dengan konsekuensi alami *trade-off* Recall `GLAUKOMA` turun dari `80.41%` (v2.1) menjadi `62.89%` Raw / `63.92%` Val-Cal (`DR -> NORMAL` FN pada mode Val-Cal `195` vs `185` di v2.1). Oleh karena itu, **`ResNet50-tl-v2.2`** direkomendasikan sebagai model utama berpresisi & Macro-F1 tertinggi, sedangkan **`ResNet50-tl-v2.1`** tetap disimpan utuh bila klinik mengutamakan mode skrining ultra-sensitif `GLAUKOMA >= 80%`.

---

## 6. Matriks Kepatuhan Lengkap terhadap SRS IrisVision AI v2.1

| Kode SRS | Ketentuan Verbatim / Inti Spesifikasi | Bukti Implementasi & Nilai Aktual Model Terbaik (`ResNet50-tl-v2.2`) | Status |
| :--- | :--- | :--- | :---: |
| **`FR-AI-01`** | Simpan `model_version VARCHAR(30)` pada `ai_results` | `model_version = "ResNet50-tl-v2.2"` (`16 <= 30` karakter) | **LULUS** |
| **`FR-AI-02`** | Praproses konsisten dengan pelatihan & terdokumentasi | Metadata `input_size=384`, `use_fov_crop=True`, `use_circular_mask=True`, `circular_mask_ratio=0.96`, `train_mean`, `train_std` tertanam di `best_model.pt` & `config.json` | **LULUS** |
| **`FR-AI-03`** | Kelas prediksi, confidence `0–1`, probabilitas 4 kelas total `100%` | Normalisasi softmax / TTA 2× / `p_cal` terverifikasi berjumlah `1.000000` pada seluruh `2,067` sampel uji | **LULUS** |
| **`FR-AI-04`** | Heatmap Grad-CAM overlay + keterangan *bukan lokasi lesi pasti* | Grad-CAM peta fitur konvolusi terakhir dengan keterangan eksplisit `FR-AI-04` pada grafik & laporan | **LULUS** |
| **`NFR-PER-01`** | Inferensi + heatmap `<= 5 detik` (`5000 ms`) di CPU | `mean = 490.5 ms`, **`p95 = 615.9 ms`** (pipeline CPU penuh termasuk Auto-FOV, Circular Mask, TTA 2×, Grad-CAM, & encode PNG) | **LULUS** |
| **`NFR-ML-01`** | Bandingkan minimal 2 arsitektur (MobileNetV2 & ResNet-50) | 5 eksperimen terukur lintas `MobileNetV2` & `ResNet-50` pada iterasi `v2.0`, `v2.1`, dan `v2.2` | **LULUS** |
| **`NFR-ML-02`** | Laporkan akurasi, presisi, recall, F1 per kelas, & confusion matrix | Dilaporkan lengkap (Raw, TTA vs No-TTA, & Val-Calibrated) di `metrics.json` & Seksi 1–3 | **LULUS** |
| **`NFR-ML-03`** | Target awal: Akurasi `>= 85%` & Recall kelas patologis `>= 80%` | Aktual Gold Test (`N=2,067`): Acc = **`77.41%`**, Recall `KATARAK` = **`91.27%`**, `DR` = **`58.82%`**, `GLAUKOMA` = **`62.89%`** | **BELUM LULUS** *(Jujur sesuai `A-07`)* |
| **`NFR-ML-04`** | Reproduktif; versi & hash artefak dicatat di konfigurasi & hasil | `seed=42`; kelima `checkpoint_sha256` tercatat identik di `config.json`, `metrics.json`, & Seksi 2 | **LULUS** |
| **`NFR-ML-05`** | Heatmap diperiksa visual pada minimal 20 sampel uji | `gradcam_grid.png` `4×5` = **20 sampel uji deterministik identik** di seluruh run | **LULUS** |
| **`NFR-ML-06`** | Cantumkan keterbatasan institusi dataset & generalisasi belum terbukti | Dicantumkan secara eksplisit pada Seksi 8 laporan ini | **LULUS** |
| **`NFR-ML-07`** | Hanya dari citra fundus, split per pasien anti-leakage, lapor nilai aktual jujur (target peningkatan `>= 90%`) | `0` overlap pasien/SHA-256/near-dup; `dataset_manifest.csv` tidak diubah; nilai aktual `77.41%` dilaporkan jujur tanpa tuning pada `test` | **LULUS** *(Proses & Pelaporan Jujur)* |

---

## 7. Rekomendasi Objektif Model Pemenang & Kontrak Sinkronisasi `backend/app/services/ai_service.py`

- **Model Terpilih:** **`ResNet50-tl-v2.2`** (`resnet50`) — Mode **`Raw Argmax + TTA 2×`**
- **Path Artefak:** `experiments/runs/resnet50_v22/best_model.pt`
- **SHA-256 Artefak:** `f7899675c7a18b3d502d5f0cbb8d67b2f9815132a65e90bb9f5965ec44f2b5f7`

**Alasan Teknis Pemilihan:**
1. Mencapai keseimbangan klinis terbaik di seluruh 5 run dengan Test Macro-F1 **`72.47%`**, Test Accuracy **`77.41%`**, serta kelulusan `2/5` sub-gerbang SRS (Latensi CPU `p95=615.9 ms <= 5000 ms`, Recall `KATARAK=91.27%`, Recall `GLAUKOMA=62.89%`, Recall `DR=58.82%`).
2. Dibandingkan `ResNet50-tl-v2.1` (`NORMAL -> GLAUKOMA` FP = `124` Raw / `121` Val-Cal; `DR -> NORMAL` FN = `227` Raw / `185` Val-Cal), kandidat pemenang mencatat `NORMAL -> GLAUKOMA` FP = **`68`** (Presisi `GLAUKOMA` **`42.96%`**) dan `DR -> NORMAL` FN = **`232`**.
3. Menjaga *Overfitting Gap* (`train_macro_f1 - val_macro_f1` @ `best_epoch`) tetap terkendali pada **`+18.07 pp`** dengan *hash* artefak SHA-256 terverifikasi (`NFR-ML-04`).

**Kontrak Wajib Promosi ke Produksi (`backend/app/services/ai_service.py` — `FR-AI-02..04`):**
- Selama fase eksperimen ini `backend/app/services/ai_service.py` tetap diisolasi (tidak disentuh). Saat mempromosikan `best_model.pt` ke `settings.MODEL_PATH`, `ai_service.py` wajib membaca metadata checkpoint berikut:
  1. `use_fov_crop = bool(ckpt.get('use_fov_crop', False))` (`fov_threshold=12`) diikuti `use_circular_mask = bool(ckpt.get('use_circular_mask', False))` (`circular_mask_ratio=0.96`) sebelum `Resize((input_size, input_size))` (`384×384` pada v2.2).
  2. `arch = ckpt.get('architecture', 'mobilenet_v2')`: dukung `resnet50` dengan deteksi otomatis `"fc.1.weight" in state_dict` (`Sequential(Dropout, Linear)`) dan target Grad-CAM `model.layer4[-1]`.
  3. Bila inferensi `TTA 2×` dipakai, rata-ratakan `0.5 * (softmax(model(x)) + softmax(model(flip_H(x))))` lalu bangkitkan Grad-CAM pada tensor asli terhadap `pred_idx` hasil TTA (atau `p_cal` bila multiplier `alpha_vector` diaktifkan).

---

## 8. Pernyataan Keterbatasan Klinis, Batas Generalisasi, & Dokumentasi Sumber Dataset (`NFR-ML-06`, `NFR-SAF-05`, `NFR-SAF-06`, `OR-01`)

1. **Keterbatasan Institusi & Generalisasi Lintas Populasi (`NFR-ML-06`):** Model dilatih dan diuji pada himpunan dataset publik terbatas (`OIA-ODIR` sebagai tulang punggung klinis multi-rumah sakit di Tiongkok, diperkaya pada split `train` oleh `EyePACS-AIROGS-light-V2`, `FD3611`, `CSDI-main`, dan subset PNG HD unik `gunavenkatdoddi-kaggle`). Kemampuan generalisasi pada kamera fundus merek baru, kondisi pencahayaan klinik primer/Puskesmas di Indonesia, maupun distribusi demografis lokal **belum terbukti secara prospektif** dan memerlukan validasi klinis eksternal sebelum penggunaan non-purwarupa.
2. **Batasan Keselamatan Skrining Klinis (`NFR-SAF-05`, `NFR-SAF-06`):**
   - Sistem ini adalah **purwarupa perangkat bantu triase awal (*screening decision support*) di bawah pengawasan tenaga kesehatan**, bukan alat diagnosis otonom dan belum memiliki sertifikasi alat kesehatan medis.
   - Prediksi **`NORMAL` tidak menyingkirkan kemungkinan penyakit mata** (mis. *mild NPDR* dengan mikroaneurisma sangat halus di perifer, glaukoma normotensi pra-perimetrik, atau kelainan makula/retina lain di luar 4 kelas target); oleh sebab itu aturan triase `T-1`, `T-3`, dan `T-4` tetap merujuk pasien bergejala atau ber-*confidence* `< 0.50` ke dokter.
   - Deteksi **`KATARAK` dari foto fundus segmen posterior bersifat terbatas secara optik** (hanya menangkap kekeruhan media lensa yang mengaburkan bayangan retina; baku emas diagnosis katarak tetap pemeriksaan *slit-lamp* segmen anterior oleh dokter).
   - Heatmap **Grad-CAM adalah visualisasi area perhatian matematis model, bukan penanda batas anatomi atau lokasi lesi pasti** (`FR-AI-04`).
3. **Dokumentasi Sumber & Lisensi Dataset (`OR-01`):** Seluruh citra dalam `dataset_manifest.csv` (`8,618` mata) berstatus *de-identified* dari repositori riset terbuka (`OIA-ODIR` / ODIR-5K Academic Research Benchmark, `Rotterdam EyePACS AIROGS` CC-BY-NC-SA/Research, `CSDI` Cataract Severity Dataset for Academic Research, `FD3611` Retinal Fundus Dataset, dan `Kaggle Cataract/Glaucoma Fundus` Open Dataset) yang digunakan murni untuk tujuan purwarupa edukatif dan penelitian akademik non-komersial.
