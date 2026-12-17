# Laporan Model AI — MobileNetV2 (From Scratch) + Grad-CAM

## 1. Arsitektur & Konfigurasi Pelatihan
- **Arsitektur:** `torchvision.models.mobilenet_v2(weights=None, num_classes=4)` — **dilatih murni dari nol** (*random initialization*, tanpa ImageNet/transfer learning).
- **Dataset:** `dataset2_balanced/` (6.086 citra RGB `224x224`):
  - `train`: 5.200 citra (1.300 per kelas)
  - `val`: 440 citra (`cataract`: 54, `diabetic_retinopathy`: 150, `glaucoma`: 134, `normal`: 102)
  - `test`: 446 citra (`cataract`: 55, `diabetic_retinopathy`: 152, `glaucoma`: 136, `normal`: 103)
- **Praproses (`FR-AI-02`):** Resize `224x224`, normalisasi statistik `train` (`mean=[0.5773, 0.3808, 0.2381]`, `std=[0.3007, 0.2228, 0.2011]`).
- **Hyperparameter:** `AdamW(lr=1e-3, weight_decay=1e-4)`, `CrossEntropyLoss(label_smoothing=0.05)`, `CosineAnnealingLR`, `batch_size=32`, `seed=42`, AMP FP16 pada NVIDIA GeForce MX330.
- **Checkpoint Terbaik:** `experiments/mobilenetv2_scratch/outputs/best_mobilenetv2.pt` (Epoch 26, `val_macro_f1 = 0.8966`, `val_acc = 0.8841`).

## 2. Hasil Evaluasi pada Split `test`
Detail lengkap tersimpan di `experiments/mobilenetv2_scratch/outputs/metrics.json` dan `confusion_matrix.png`.

- **Akurasi Test (seluruh 446 sampel):** **85.65%** (memenuhi target awal NFR-ML-03 `>= 85%`).
- **Akurasi Test (430 sampel non-`aug_`):** **85.12%**.
- **Metrik Per Kelas (seluruh 446 sampel):**

| Kelas (SRS) | Recall | Precision | F1-Score |
| :--- | ---: | ---: | ---: |
| `KATARAK` | 100.00% | 100.00% | 100.00% |
| `DR` | 95.39% | 97.97% | 96.67% |
| `GLAUKOMA` | 66.18% | 85.71% | 74.69% |
| `NORMAL` | 89.32% | 66.67% | 76.35% |

- **Latensi Inferensi CPU + Grad-CAM (20 sampel):** Rata-rata **172,11 ms**, maksimal **270,91 ms** (jauh di bawah batas `<= 5.000 ms` pada `NFR-PER-01`).
- **Sampel Visual Grad-CAM (`NFR-ML-05`):** 20 gambar overlay tersimpan di `experiments/mobilenetv2_scratch/outputs/gradcam_samples/`.

## 3. Keterbatasan yang Dilaporkan (`NFR-ML-06/07`)
1. Recall kelas `GLAUKOMA` pada split `test` (`66,18%`) masih di bawah target `80%` karena fitur optik disk glaukoma lebih sulit dipelajari dari nol tanpa bobot pretrained, serta adanya overlap 3 berkas identik antara `val` dan `test` dan 16 berkas `aug_` pada `test/cataract`.
2. Anamnesis pasien **tidak** dijadikan masukan CNN; anamnesis diproses terpisah oleh `TriageEngine` (`T-1` s.d. `T-5`).
