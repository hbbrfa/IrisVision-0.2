"""Script Pelatihan Modular Two-Stage Fine-Tuning (MobileNetV2 vs ResNet-50).

Script ini melatih model klasifikasi fundus retina 4 kelas SRS (``KATARAK``,
``DR``, ``GLAUKOMA``, ``NORMAL``) berbasis *transfer learning* ImageNet-1K V2
dengan strategi dua tahap yang 100% *backward-compatible* untuk Iterasi
``v2.0``, ``v2.1``, dan ``v2.2``:
1. **Stage 1 — Head Warmup (Backbone Dibekukan):** Hanya melatih layer klasifikasi
   linier baru menggunakan ``AdamW(lr=1e-3)`` sambil menjaga statistik
   ``BatchNorm2d`` backbone tetap stabil (``.eval()``).
2. **Stage 2 — Full Fine-Tuning (Seluruh Layer Dibuka):** Melatih seluruh bobot
   jaringan dengan *Differential Learning Rate* (``backbone`` vs ``head``),
   ``CosineAnnealingLR``, pilihan loss modular (``CrossEntropyLoss`` atau
   ``MultiClassFocalLoss`` dengan ``label_smoothing=0.05``), mode bobot kelas
   termasuk ``sqrt_dr_boost``, *Gradient Accumulation* (``--grad-accum-steps``),
   serta *Automatic Mixed Precision* (``torch.amp``).

Checkpoint terbaik dipilih berdasarkan ``val_macro_f1`` dan disimpan sesuai
kontrak ketat ``backend/app/services/ai_service.py`` (tanpa state optimizer)
beserta metadata praproses ``FR-AI-02`` lengkap.

Contoh eksekusi Iterasi v2.2:
    .\\.venv\\Scripts\\python.exe experiments/common/train.py \\
        --arch resnet50 --model-version ResNet50-tl-v2.2 \\
        --input-size 384 --use-fov-crop --use-circular-mask \\
        --circular-mask-ratio 0.96 --max-airogs-rg 300 \\
        --loss-type focal --focal-gamma 1.5 \\
        --weight-mode sqrt_dr_boost --dr-weight-mult 1.35 --weight-cap 2.2 \\
        --dropout 0.3 --weight-decay 1e-2 \\
        --batch-size 12 --grad-accum-steps 2 \\
        --out-dir experiments/runs/resnet50_v22
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, recall_score
from torchvision import models

THIS_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from dataset import (  # noqa: E402
    CANONICAL_CLASS_TO_IDX,
    CANONICAL_SRS_LABEL_MAP,
    DEFAULT_CIRCULAR_MASK_RATIO,
    DEFAULT_FOV_THRESHOLD,
    DEFAULT_INPUT_SIZE,
    IDX_TO_CLASS_NAME,
    IDX_TO_SRS_LABEL,
    IMAGENET_MEAN,
    IMAGENET_STD,
    V21_INPUT_SIZE,
    V22_INPUT_SIZE,
    FundusManifestDataset,
    build_fundus_transforms,
    create_manifest_dataloader,
)

SUPPORTED_ARCHS: tuple[str, ...] = ("mobilenet_v2", "resnet50")
MAX_MODEL_VERSION_LEN: int = 30  # Mengacu pada db/init.sql: model_version VARCHAR(30)
BALANCED_CAPPED_MAX_RATIO: float = 3.5


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Menghitung hash kriptografis SHA-256 berkas artefak model secara streaming.

    Tujuan:
        Memenuhi ketentuan auditabilitas ``NFR-ML-04`` SRS IrisVision AI v2.1
        (*"versi dan hash artefak model dicatat pada konfigurasi dan tiap hasil"*).
    Parameter:
        file_path (Path): Path menuju berkas ``best_model.pt``.
        chunk_size (int): Ukuran blok bacaan memori (default ``1 MiB``).
    Return:
        str: String heksadesimal SHA-256 sepanjang 64 karakter huruf kecil.
    """
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


# =============================================================================
# REPRODUKSIBILITAS, LOSS MODULAR (FOCAL LOSS), ARSITEKTUR, & PEMBOBOTAN KELAS
# =============================================================================
def set_global_seed(seed: int) -> None:
    """Mengunci seluruh generator bilangan acak (Python, NumPy, CPU & CUDA PyTorch).

    Tujuan:
        Menjamin eksperimen perbandingan antara MobileNetV2 dan ResNet-50 bersifat
        deterministik, adil, dan dapat direproduksi oleh anggota tim lain.
    Parameter:
        seed (int): Nilai bilangan bulat seed (default ``42``).
    Return:
        None.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MultiClassFocalLoss(nn.Module):
    """Fungsi *Multi-Class Focal Loss* dengan *Label Smoothing* dan bobot kelas per-sampel.

    Tujuan:
        Mengalihkan fokus gradien pembaruan bobot CNN dari sampel mayoritas yang
        sudah mudah dikenali (seperti ``NORMAL`` jelas atau ``KATARAK`` matang
        ber-confidence ``> 0.90``) menuju kasus batas klinis yang sulit
        (*mild NPDR* dengan mikroaneurisma halus yang sering bocor ke ``NORMAL``,
        serta *borderline physiological cup* ``NORMAL`` vs ``GLAUKOMA``).
    Cara Kerja:
        1. Mengonversi ``logits`` ke presisi ``float32`` secara internal agar
           perhitungan ``log_softmax`` dan perpangkatan ``(1 - p_t)^gamma`` bebas
           *underflow/NaN* saat dijalankan di dalam ``torch.amp.autocast("cuda")``.
        2. Menghitung ``log_probs = log_softmax(logits, dim=1)``, mengambil
           log-probabilitas kelas ground-truth ``log_pt``, serta menghitung
           ``p_t = exp(log_pt)``.
        3. Menghitung *Cross-Entropy* terhaluskan (*label smoothing* ``eps=0.05``):
           ``CE_smooth = (1 - eps) * (-log_pt) + eps * (-mean(log_probs))``.
        4. Mengalikan faktor modulasi Focal ``(1 - p_t)^gamma`` dan bobot kelas
           spesifik target ``weight[y]``:
           ``FL = weight[y] * (1 - p_t)^gamma * CE_smooth``.
    Alasan Pentingnya di Deep Learning:
        Pada Error Analysis split ``val`` v2.1, ``84 / 208`` mata ``DR`` ringan
        meleset menjadi ``NORMAL`` karena model terlalu didominasi ribuan gradien
        kecil dari sampel ``NORMAL`` yang mudah. Dengan ``gamma = 1.5``, sampel
        mudah (``p_t = 0.90``) mengalami peredaman gradien hingga ``(0.10)^1.5 = 0.031x``
        (turun ``96.8%``), sedangkan sampel sulit ``DR`` ringan (``p_t = 0.15``)
        tetap mempertahankan ``(0.85)^1.5 = 0.784x`` kekuatan gradiennya.
    Parameter:
        weight (torch.Tensor | None): Tensor 1D bobot kelas ``(C,)`` atau ``None``.
        gamma (float): Eksponen pemfokusan kasus sulit (default ``1.5``).
        label_smoothing (float): Koefisien penghalusan target one-hot (default ``0.05``).
    """

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 1.5,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"focal gamma tidak boleh negatif: {gamma}")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing harus di [0, 1): {label_smoothing}")
        if weight is not None:
            self.register_buffer("weight", weight.detach().clone().float())
        else:
            self.weight: torch.Tensor | None = None
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Menghitung rata-rata *Focal Loss* skalar pada satu mini-batch."""
        # Cast eksplisit ke FP32 agar stabil di bawah AMP FP16 autocast
        logits_fp32 = logits.float()
        log_probs = torch.log_softmax(logits_fp32, dim=1)
        log_pt = log_probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp().clamp(min=1e-7, max=1.0)

        # Komponen Cross-Entropy dengan Label Smoothing (mencegah over-confidence)
        eps = self.label_smoothing
        smooth_nll = -log_probs.mean(dim=1)
        ce_smooth = (1.0 - eps) * (-log_pt) + eps * smooth_nll

        # Faktor modulasi Focal: meredam sampel mudah (pt -> 1), menonjolkan sampel sulit
        focal_term = (1.0 - pt).pow(self.gamma)
        per_sample_loss = focal_term * ce_smooth

        if self.weight is not None:
            sample_weights = self.weight[targets]
            per_sample_loss = sample_weights * per_sample_loss

        return per_sample_loss.mean()


def build_loss_criterion(
    loss_type: str,
    weight_tensor: torch.Tensor | None,
    focal_gamma: float = 1.5,
    label_smoothing: float = 0.05,
) -> nn.Module:
    """Membangun objek fungsi loss sesuai pilihan ``--loss-type`` (``ce`` atau ``focal``)."""
    if loss_type == "ce":
        return nn.CrossEntropyLoss(
            weight=weight_tensor,
            label_smoothing=float(label_smoothing),
        )
    if loss_type == "focal":
        return MultiClassFocalLoss(
            weight=weight_tensor,
            gamma=float(focal_gamma),
            label_smoothing=float(label_smoothing),
        )
    raise ValueError(f"loss_type tidak didukung: {loss_type!r} (gunakan 'ce' atau 'focal').")


def build_classifier_model(
    arch: str,
    num_classes: int = 4,
    dropout: float = 0.3,
    pretrained: bool = True,
    use_sequential_head: bool | None = None,
) -> nn.Module:
    """Membangun arsitektur CNN ``MobileNetV2`` atau ``ResNet-50`` untuk 4 kelas SRS.

    Tujuan:
        Menyediakan pabrik (*factory function*) tunggal pembuatan model baik
        saat pelatihan *transfer learning* Iterasi v2.1/v2.2 (``dropout=0.3``)
        maupun saat memuat ulang checkpoint lama ``v2.0`` dan ``v2.1`` secara
        100% *backward-compatible*.
    Parameter:
        arch (str): Pilihan arsitektur (``"mobilenet_v2"`` atau ``"resnet50"``).
        num_classes (int): Jumlah kelas output (default ``4``).
        dropout (float): Probabilitas dropout pada *classifier head* (default ``0.3``).
        pretrained (bool): ``True`` untuk memuat bobot ImageNet1K-V2.
        use_sequential_head (bool | None): Override eksplisit struktur Sequential
            head saat rekonstruksi dari ``state_dict`` checkpoint.
    Return:
        nn.Module: Model PyTorch siap dipindahkan ke perangkat komputasi.
    """
    if arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        seq_head = True if use_sequential_head is None else bool(use_sequential_head)
        if seq_head:
            model.classifier = nn.Sequential(
                nn.Dropout(p=max(0.0, float(dropout))),
                nn.Linear(in_features, num_classes),
            )
        else:
            model.classifier = nn.Linear(in_features, num_classes)  # type: ignore[assignment]
        return model

    if arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        seq_head = (
            (float(dropout) > 0.0)
            if use_sequential_head is None
            else bool(use_sequential_head)
        )
        if seq_head:
            model.fc = nn.Sequential(  # type: ignore[assignment]
                nn.Dropout(p=max(0.0, float(dropout))),
                nn.Linear(in_features, num_classes),
            )
        else:
            model.fc = nn.Linear(in_features, num_classes)
        return model

    raise ValueError(f"Arsitektur tidak didukung: {arch!r}. Gunakan {SUPPORTED_ARCHS}.")


build_model = build_classifier_model


def build_finetune_param_groups(
    model: nn.Module,
    arch: str,
    lr_backbone: float,
    lr_head: float,
) -> list[dict[str, Any]]:
    """Membagi parameter Stage-2 menjadi kelompok ``backbone`` dan ``head`` (*Differential LR*)."""
    head_module = model.classifier if arch == "mobilenet_v2" else model.fc
    head_param_ids = {id(p) for p in head_module.parameters()}
    backbone_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in head_param_ids
    ]
    head_params = [p for p in head_module.parameters() if p.requires_grad]
    return [
        {"params": backbone_params, "lr": float(lr_backbone), "name": "backbone"},
        {"params": head_params, "lr": float(lr_head), "name": "head"},
    ]


def configure_finetune_stage(model: nn.Module, arch: str, stage: str) -> list[nn.Parameter]:
    """Mengatur pembekuan/pembukaan layer (*freeze/unfreeze*) sesuai tahap pelatihan."""
    if stage == "warmup":
        for param in model.parameters():
            param.requires_grad = False
        head_module = model.classifier if arch == "mobilenet_v2" else model.fc
        for param in head_module.parameters():
            param.requires_grad = True
    elif stage == "finetune":
        for param in model.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Stage tidak dikenal: {stage!r}")

    return [p for p in model.parameters() if p.requires_grad]


def set_stage_train_mode(model: nn.Module, arch: str, stage: str) -> None:
    """Mengatur mode ``.train()`` / ``.eval()`` yang tepat untuk ``BatchNorm2d`` per tahap."""
    if stage == "warmup":
        model.eval()
        head_module = model.classifier if arch == "mobilenet_v2" else model.fc
        head_module.train()
    else:
        model.train()


def resolve_class_weights(
    weight_mode: str,
    train_dataset: FundusManifestDataset,
    manifest_path: Path,
    cap_ratio: float = BALANCED_CAPPED_MAX_RATIO,
    dr_weight_mult: float = 1.35,
    weight_cap: float = 2.2,
) -> list[float] | None:
    """Menentukan vektor bobot kelas loss sesuai ``--weight-mode``.

    Tujuan:
        Menyeimbangkan sensitivitas dan presisi lintas 4 kelas fundus dengan
        memperhitungkan jumlah sampel efektif pada ``train_dataset`` (termasuk
        setelah subsampling *in-memory* ``--max-airogs-rg``).
    Cara Kerja:
        - ``"none"``: seluruh kelas berbobot sama.
        - ``"sqrt_dr_boost"`` (Iterasi v2.2):
          1) Menghitung ``w_c = min(weight_cap, sqrt(N_max / n_c))`` dari distribusi
             aktual ``train_dataset.class_counts()``.
          2) Mengalikan bobot kelas ``DR`` (``idx=1``) dengan ``dr_weight_mult``
             (default ``1.35``) dan membatasinya kembali pada ``weight_cap`` (``2.2``).
          3) Menormalisasi vektor bobot sehingga ``mean(w) == 1.0``.
          Pada ``train`` pasca-subsampling ``AIROGS=300`` (``N=5,504``:
          ``KAT=369, DR=1,518, GLAU=590, NORM=3,027``), rumus ini menghasilkan
          ``[1.204431, 1.043670, 1.204431, 0.547469]`` — menurunkan tekanan
          ``GLAUKOMA:NORMAL`` dari ``3.40x`` (v2.1) ke ``2.20x`` guna meredam
          *false alarm* ``NORMAL -> GLAUKOMA``, sekaligus menaikkan bobot ``DR``
          dari ``0.806`` ke ``1.044`` untuk menekan *false negative* ``DR -> NORMAL``.
        - ``"balanced_capped"`` (Iterasi v2.1): ``min(3.5, N_max / n_c)`` ternormalisasi.
        - ``"sqrt"`` / ``"balanced"`` (Iterasi v2.0): akar/invers frekuensi kelas.
    """
    if weight_mode == "none":
        return None

    counts_map = train_dataset.class_counts()
    n_cls = len(CANONICAL_CLASS_TO_IDX)

    if weight_mode == "sqrt_dr_boost":
        n_max = float(max(counts_map.values()))
        raw_w = [
            min(float(weight_cap), math.sqrt(n_max / float(counts_map[IDX_TO_CLASS_NAME[i]])))
            for i in range(n_cls)
        ]
        dr_idx = CANONICAL_CLASS_TO_IDX["diabetic_retinopathy"]
        raw_w[dr_idx] = min(float(weight_cap), raw_w[dr_idx] * float(dr_weight_mult))
        mean_raw = sum(raw_w) / float(n_cls)
        return [round(w / mean_raw, 6) for w in raw_w]

    if weight_mode == "balanced_capped":
        n_max = float(max(counts_map.values()))
        raw_capped = [
            min(float(cap_ratio), n_max / float(counts_map[IDX_TO_CLASS_NAME[i]]))
            for i in range(n_cls)
        ]
        mean_raw = sum(raw_capped) / float(n_cls)
        return [round(w / mean_raw, 6) for w in raw_capped]

    # Hanya baca rekomendasi statis manifest_summary.json bila train_dataset tidak disubsampling
    sub_enabled = bool(getattr(train_dataset, "subsample_summary", {}).get("enabled", False))
    summary_candidate = manifest_path.parent / "manifest_summary.json"
    if (not sub_enabled) and summary_candidate.is_file():
        try:
            payload = json.loads(summary_candidate.read_text(encoding="utf-8"))
            rec = payload.get("training_recommendations", {})
            if weight_mode == "sqrt" and "cross_entropy_sqrt_smoothed_weights" in rec:
                return [float(x) for x in rec["cross_entropy_sqrt_smoothed_weights"]]
            if weight_mode == "balanced" and "cross_entropy_balanced_weights" in rec:
                return [float(x) for x in rec["cross_entropy_balanced_weights"]]
        except Exception:
            pass

    n_total = sum(counts_map.values())
    balanced = [
        n_total / float(n_cls * counts_map[IDX_TO_CLASS_NAME[i]])
        for i in range(n_cls)
    ]
    if weight_mode == "balanced":
        return [round(w, 6) for w in balanced]

    sqrt_raw = [math.sqrt(w) for w in balanced]
    mean_sqrt = sum(sqrt_raw) / float(n_cls)
    return [round(w / mean_sqrt, 6) for w in sqrt_raw]


# =============================================================================
# LOOP PELATIHAN & VALIDASI 1 EPOCH (AMP FP16 + GRADIENT ACCUMULATION)
# =============================================================================
def run_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    arch: str,
    stage: str,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    grad_accum_steps: int = 1,
) -> dict[str, Any]:
    """Menjalankan satu lintasan penuh (*1 epoch*) pelatihan atau validasi.

    Catatan Edukatif ``--grad-accum-steps`` (Gradient Accumulation pada VRAM 6 GB):
        Saat resolusi input dinaikkan ke ``384x384`` pada ``ResNet-50``, ukuran
        peta aktivasi konvolusi membesar ``(384/320)^2 = 1.44x`` dibandingkan v2.1.
        Dengan ``batch_size=12`` dan ``grad_accum_steps=2``:
        - Setiap forward/backward hanya memakai memori GPU untuk ``12`` gambar
          sehingga *Peak VRAM* aman jauh di bawah batas ``6 GB`` RTX 3050.
        - Gradien dari ``2`` mini-batch berturut-turut dibagi ``actual_window``
          dan dijumlahkan sebelum ``optimizer.step()``, sehingga varians pembaruan
          bobot setara dengan *effective batch size* ``12 x 2 = 24``.
    """
    is_train = optimizer is not None
    use_amp = device.type == "cuda"
    accum_steps = max(1, int(grad_accum_steps)) if is_train else 1
    num_batches = len(loader)

    if is_train:
        set_stage_train_mode(model, arch=arch, stage=stage)
        assert optimizer is not None
        optimizer.zero_grad(set_to_none=True)
    else:
        model.eval()

    running_loss = 0.0
    total_samples = 0
    all_targets: list[int] = []
    all_preds: list[int] = []

    grad_ctx = torch.enable_grad() if is_train else torch.no_grad()
    with grad_ctx:
        for step_idx, (images, targets) in enumerate(loader):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            batch_n = int(targets.size(0))

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                raw_loss = criterion(logits, targets)

            if is_train and optimizer is not None:
                # Hitung ukuran jendela akumulasi aktual (menangani sisa batch terakhir secara presisi)
                group_start = (step_idx // accum_steps) * accum_steps
                actual_window = min(accum_steps, num_batches - group_start)
                scaled_loss = raw_loss / float(max(1, actual_window))

                if scaler is not None and use_amp:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                should_step = (
                    ((step_idx + 1) % accum_steps == 0)
                    or ((step_idx + 1) == num_batches)
                )
                if should_step:
                    if scaler is not None and use_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            preds = logits.argmax(dim=1)
            running_loss += float(raw_loss.item()) * batch_n
            total_samples += batch_n
            all_targets.extend(targets.detach().cpu().tolist())
            all_preds.extend(preds.detach().cpu().tolist())

    y_true = np.asarray(all_targets, dtype=np.int64)
    y_pred = np.asarray(all_preds, dtype=np.int64)
    avg_loss = running_loss / float(max(1, total_samples))
    acc = float((y_true == y_pred).mean()) if total_samples > 0 else 0.0
    macro_f1 = float(
        f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)
    )
    recalls = recall_score(
        y_true, y_pred, labels=[0, 1, 2, 3], average=None, zero_division=0
    )
    per_class_recall = {
        IDX_TO_SRS_LABEL[i]: round(float(recalls[i]), 4) for i in range(4)
    }

    return {
        "loss": round(avg_loss, 6),
        "acc": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "per_class_recall": per_class_recall,
    }


# =============================================================================
# PENYIMPANAN CHECKPOINT KONTRAK BACKEND & PLOTTING KURVA TRAINING
# =============================================================================
def save_contract_checkpoint(
    out_path: Path,
    model: nn.Module,
    model_version: str,
    arch: str,
    best_epoch: int,
    best_val_macro_f1: float,
    best_val_acc: float,
    input_size: int = DEFAULT_INPUT_SIZE,
    use_fov_crop: bool = False,
    fov_threshold: int = DEFAULT_FOV_THRESHOLD,
    use_circular_mask: bool = False,
    circular_mask_ratio: float = DEFAULT_CIRCULAR_MASK_RATIO,
    dropout: float = 0.3,
) -> None:
    """Menyimpan bobot model terbaik sesuai kontrak ketat ``ai_service.py`` (tanpa optimizer).

    Tujuan:
        Menghasilkan berkas ``best_model.pt`` yang ringkas, memuat metadata
        praproses ``FR-AI-02`` lengkap (``input_size``, ``use_fov_crop``,
        ``fov_threshold``, ``use_circular_mask``, ``circular_mask_ratio``,
        ``dropout``), dan 100% siap dimuat oleh ``evaluate.py`` maupun
        ``backend/app/services/ai_service.py``.
    """
    assert 1 <= len(model_version) <= MAX_MODEL_VERSION_LEN, (
        f"model_version {model_version!r} melebihi batas VARCHAR(30) db/init.sql!"
    )
    cpu_state_dict = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }
    payload: dict[str, Any] = {
        "model_version": model_version,
        "architecture": arch,
        "pretrained": True,
        "model_state_dict": cpu_state_dict,
        "class_to_idx": dict(CANONICAL_CLASS_TO_IDX),
        "srs_label_map": dict(CANONICAL_SRS_LABEL_MAP),
        "input_size": int(input_size),
        "use_fov_crop": bool(use_fov_crop),
        "fov_threshold": int(fov_threshold),
        "use_circular_mask": bool(use_circular_mask),
        "circular_mask_ratio": round(float(circular_mask_ratio), 4),
        "dropout": round(float(dropout), 4),
        "train_mean": list(IMAGENET_MEAN),
        "train_std": list(IMAGENET_STD),
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": round(float(best_val_macro_f1), 6),
        "best_val_acc": round(float(best_val_acc), 6),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)


def plot_training_curves(
    history: list[dict[str, Any]],
    out_png: Path,
    model_version: str,
    epochs_warmup: int,
    best_epoch: int,
    loss_title: str = "Cross-Entropy Loss",
) -> None:
    """Merender grafik 3-panel (Loss, Accuracy, Macro-F1) untuk audit dinamika belajar."""
    epochs = [row["epoch"] for row in history]
    tr_loss = [row["train_loss"] for row in history]
    va_loss = [row["val_loss"] for row in history]
    tr_acc = [row["train_acc"] * 100.0 for row in history]
    va_acc = [row["val_acc"] * 100.0 for row in history]
    tr_f1 = [row["train_macro_f1"] * 100.0 for row in history]
    va_f1 = [row["val_macro_f1"] * 100.0 for row in history]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
    fig.suptitle(
        f"Training Dynamics — {model_version} (Best Val Macro-F1 @ Epoch {best_epoch})",
        fontsize=13,
        fontweight="bold",
    )

    panels = [
        (axes[0], tr_loss, va_loss, loss_title, "Loss"),
        (axes[1], tr_acc, va_acc, "Accuracy (%)", "Accuracy (%)"),
        (axes[2], tr_f1, va_f1, "Macro-F1 (%)", "Macro-F1 (%)"),
    ]

    for ax, y_tr, y_va, title, ylabel in panels:
        ax.plot(epochs, y_tr, label="Train", color="#1f77b4", linewidth=2.0, marker="o", markersize=3.5)
        ax.plot(epochs, y_va, label="Val (OIA-ODIR)", color="#d62728", linewidth=2.0, marker="s", markersize=3.5)
        if 0 < epochs_warmup < max(epochs):
            ax.axvline(
                epochs_warmup + 0.5,
                color="#555555",
                linestyle="--",
                linewidth=1.2,
                label="Unfreeze Backbone",
            )
        if best_epoch in epochs:
            b_idx = epochs.index(best_epoch)
            ax.scatter(
                [best_epoch],
                [y_va[b_idx]],
                color="#2ca02c",
                s=95,
                zorder=5,
                label=f"Best (Ep {best_epoch})",
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8.5)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# CLI & ORKESTRASI TWO-STAGE TRAINING
# =============================================================================
def parse_args() -> argparse.Namespace:
    """Mem-parsing argumen baris perintah (CLI) secara 100% backward-compatible."""
    parser = argparse.ArgumentParser(
        description="Pelatihan modular Two-Stage Fine-Tuning MobileNetV2 & ResNet-50 (v2.0/v2.1/v2.2)."
    )
    parser.add_argument(
        "--arch",
        type=str,
        required=True,
        choices=SUPPORTED_ARCHS,
        help="Pilihan arsitektur CNN: mobilenet_v2 atau resnet50.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("experiments/common/dataset_manifest.csv"),
        help="Path menuju dataset_manifest.csv (read-only).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Direktori penyimpanan best_model.pt, history.json, config.json, dan grafik.",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        required=True,
        help="Identitas versi model (wajib <= 30 karakter sesuai db/init.sql VARCHAR(30)).",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=V21_INPUT_SIZE,
        help=f"Resolusi sisi persegi input CNN (v2.2: {V22_INPUT_SIZE}; default v2.1: {V21_INPUT_SIZE}; v2.0: 224).",
    )
    parser.add_argument(
        "--use-fov-crop",
        dest="use_fov_crop",
        action="store_true",
        default=False,
        help="Aktifkan Auto-FOV tight crop + center square-padding hitam (0,0,0).",
    )
    parser.add_argument(
        "--no-fov-crop",
        dest="use_fov_crop",
        action="store_false",
        help="Nonaktifkan Auto-FOV crop (mode kompatibilitas v2.0).",
    )
    parser.add_argument(
        "--fov-threshold",
        type=int,
        default=DEFAULT_FOV_THRESHOLD,
        help="Ambang grayscale deteksi FOV retina (default: 12).",
    )
    parser.add_argument(
        "--use-circular-mask",
        dest="use_circular_mask",
        action="store_true",
        default=False,
        help="Aktifkan masker lingkaran FOV (Iterasi v2.2) untuk memutus edge shortcut.",
    )
    parser.add_argument(
        "--no-circular-mask",
        dest="use_circular_mask",
        action="store_false",
        help="Nonaktifkan masker lingkaran FOV (default backward-compat v2.0/v2.1).",
    )
    parser.add_argument(
        "--circular-mask-ratio",
        type=float,
        default=DEFAULT_CIRCULAR_MASK_RATIO,
        help="Rasio jari-jari masker lingkaran FOV terhadap setengah sisi persegi (default: 0.96).",
    )
    parser.add_argument(
        "--max-airogs-rg",
        type=int,
        default=None,
        help="Batas subsampling in-memory AIROGS RG di split train tanpa ubah CSV (v2.2: 300; default: None).",
    )
    parser.add_argument(
        "--loss-type",
        type=str,
        default="ce",
        choices=("ce", "focal"),
        help="Pilihan fungsi loss: 'ce' (CrossEntropy) atau 'focal' (MultiClassFocalLoss, v2.2).",
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=1.5,
        help="Eksponen gamma pada MultiClassFocalLoss (default v2.2: 1.5).",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="Probabilitas Dropout pada classifier head (default: 0.3).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-2,
        help="Weight decay regularisasi AdamW (default: 1e-2).",
    )
    parser.add_argument(
        "--epochs-warmup",
        type=int,
        default=4,
        help="Jumlah epoch Stage-1 head warmup dengan backbone dibekukan (default: 4).",
    )
    parser.add_argument(
        "--epochs-finetune",
        type=int,
        default=30,
        help="Jumlah maksimum epoch Stage-2 full fine-tuning (default: 30).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Ukuran micro-batch GPU (v2.2 @384 resnet50: 12; default otomatis berdasarkan arch/resolusi).",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=1,
        help="Jumlah langkah akumulasi gradien sebelum optimizer.step() (v2.2: 2; default: 1).",
    )
    parser.add_argument(
        "--lr-warmup",
        type=float,
        default=1e-3,
        help="Learning rate Stage-1 head warmup (default: 1e-3).",
    )
    parser.add_argument(
        "--lr-finetune",
        type=float,
        default=None,
        help="Override LR seragam Stage-2 (opsional legacy; bila kosong memakai Differential LR).",
    )
    parser.add_argument(
        "--lr-backbone",
        type=float,
        default=None,
        help="Learning rate backbone Stage-2 (default: 5e-5 mobilenet_v2, 3e-5 resnet50).",
    )
    parser.add_argument(
        "--lr-head",
        type=float,
        default=None,
        help="Learning rate classifier head Stage-2 (default: 3e-4 mobilenet_v2, 2e-4 resnet50).",
    )
    parser.add_argument(
        "--weight-mode",
        type=str,
        default="balanced_capped",
        choices=("balanced_capped", "sqrt_dr_boost", "sqrt", "balanced", "none"),
        help="Mode pembobotan kelas (v2.2: sqrt_dr_boost; default v2.1: balanced_capped).",
    )
    parser.add_argument(
        "--dr-weight-mult",
        type=float,
        default=1.35,
        help="Pengali khusus bobot kelas DR pada mode sqrt_dr_boost (default: 1.35).",
    )
    parser.add_argument(
        "--weight-cap",
        type=float,
        default=2.2,
        help="Batas atas rasio bobot sebelum normalisasi pada mode sqrt_dr_boost (default: 2.2).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=9,
        help="Batas kesabaran early stopping berbasis val_macro_f1 di Stage-2 (default: 9).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Jumlah proses worker DataLoader (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed deterministik global (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    """Menjalankan pipeline pelatihan penuh Stage-1 -> Stage-2 beserta penyimpanan artefak."""
    t0_total = time.perf_counter()
    args = parse_args()

    model_version = args.model_version.strip()
    assert 1 <= len(model_version) <= MAX_MODEL_VERSION_LEN, (
        f"ASSERT GAGAL: Panjang --model-version ({len(model_version)}) melebihi "
        f"batas maksimum {MAX_MODEL_VERSION_LEN} karakter pada db/init.sql!"
    )

    input_size = int(args.input_size)
    grad_accum_steps = max(1, int(args.grad_accum_steps))
    if args.batch_size is not None:
        batch_size = int(args.batch_size)
    elif args.arch == "mobilenet_v2":
        batch_size = 16 if input_size >= 384 else (24 if input_size >= 320 else 32)
    else:
        batch_size = 12 if input_size >= 384 else 16
    effective_batch_size = batch_size * grad_accum_steps

    if args.lr_finetune is not None:
        lr_backbone = float(args.lr_finetune)
        lr_head = float(args.lr_finetune)
    else:
        lr_backbone = (
            float(args.lr_backbone)
            if args.lr_backbone is not None
            else (5e-5 if args.arch == "mobilenet_v2" else 3e-5)
        )
        lr_head = (
            float(args.lr_head)
            if args.lr_head is not None
            else (3e-4 if args.arch == "mobilenet_v2" else 2e-4)
        )

    manifest_path = (
        args.manifest.resolve()
        if args.manifest.is_absolute()
        else (WORKSPACE_ROOT / args.manifest).resolve()
    )
    out_dir = (
        args.out_dir.resolve()
        if args.out_dir.is_absolute()
        else (WORKSPACE_ROOT / args.out_dir).resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"

    print("=" * 88)
    print(f"PELATIHAN MODEL CNN IRISVISION AI | {model_version} ({args.arch})")
    print(f"Perangkat     : {device} ({gpu_name})")
    print(
        f"Input / Mask  : {input_size}x{input_size} | fov_crop={args.use_fov_crop} "
        f"(thr={args.fov_threshold}) | circ_mask={args.use_circular_mask} "
        f"(ratio={args.circular_mask_ratio}) | dropout={args.dropout}"
    )
    print(
        f"Batch / Accum : micro_bs={batch_size} x accum={grad_accum_steps} "
        f"(eff_bs={effective_batch_size}) | lr_warm={args.lr_warmup:.1e} | "
        f"lr_bb={lr_backbone:.1e} | lr_head={lr_head:.1e} | wd={args.weight_decay:.1e}"
    )
    print(
        f"Loss / Weight : loss={args.loss_type} (gamma={args.focal_gamma}) | "
        f"weight_mode={args.weight_mode} (dr_mult={args.dr_weight_mult}, cap={args.weight_cap})"
    )
    print(
        f"Epochs        : warmup={args.epochs_warmup} + finetune={args.epochs_finetune} "
        f"(patience={args.patience}) | max_airogs_rg={args.max_airogs_rg}"
    )
    print("=" * 88)

    train_tf = build_fundus_transforms(split="train", input_size=input_size, aug_version="v2.1")
    val_tf = build_fundus_transforms(split="val", input_size=input_size, aug_version="v2.1")

    train_ds = FundusManifestDataset(
        manifest_path,
        split="train",
        workspace_root=WORKSPACE_ROOT,
        transform=train_tf,
        input_size=input_size,
        use_fov_crop=args.use_fov_crop,
        fov_threshold=args.fov_threshold,
        use_circular_mask=args.use_circular_mask,
        circular_mask_ratio=args.circular_mask_ratio,
        max_airogs_rg=args.max_airogs_rg,
        subsample_seed=args.seed,
    )
    val_ds = FundusManifestDataset(
        manifest_path,
        split="val",
        workspace_root=WORKSPACE_ROOT,
        transform=val_tf,
        input_size=input_size,
        use_fov_crop=args.use_fov_crop,
        fov_threshold=args.fov_threshold,
        use_circular_mask=args.use_circular_mask,
        circular_mask_ratio=args.circular_mask_ratio,
    )

    train_loader = create_manifest_dataloader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        seed=args.seed,
    )
    val_loader = create_manifest_dataloader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        seed=args.seed,
    )

    class_weights_list = resolve_class_weights(
        weight_mode=args.weight_mode,
        train_dataset=train_ds,
        manifest_path=manifest_path,
        dr_weight_mult=args.dr_weight_mult,
        weight_cap=args.weight_cap,
    )
    weight_tensor = (
        torch.tensor(class_weights_list, dtype=torch.float32, device=device)
        if class_weights_list is not None
        else None
    )
    criterion = build_loss_criterion(
        loss_type=args.loss_type,
        weight_tensor=weight_tensor,
        focal_gamma=args.focal_gamma,
        label_smoothing=0.05,
    )

    print(
        f"Data Loaded   : train={len(train_ds):,d} (counts={train_ds.class_counts()}) | "
        f"val={len(val_ds):,d}"
    )
    if train_ds.subsample_summary.get("enabled"):
        print(f"Subsampling   : {train_ds.subsample_summary}")
    print(f"Class Weights : mode={args.weight_mode} -> {class_weights_list}")

    model = build_classifier_model(
        args.arch,
        num_classes=4,
        dropout=args.dropout,
        pretrained=True,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_ckpt_path = out_dir / "best_model.pt"
    best_val_macro_f1 = -1.0
    best_val_acc = 0.0
    best_train_macro_f1 = 0.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    global_epoch = 0
    stopped_early = False

    # -------------------------------------------------------------------------
    # STAGE 1: HEAD WARMUP (BACKBONE FROZEN)
    # -------------------------------------------------------------------------
    if args.epochs_warmup > 0:
        warmup_params = configure_finetune_stage(model, arch=args.arch, stage="warmup")
        optimizer_s1 = torch.optim.AdamW(
            warmup_params, lr=args.lr_warmup, weight_decay=args.weight_decay
        )
        print(
            f"\n--- [STAGE 1: HEAD WARMUP] {args.epochs_warmup} Epochs "
            f"(Trainable params: {sum(p.numel() for p in warmup_params):,d} / {total_params:,d}) ---"
        )
        for _ in range(args.epochs_warmup):
            global_epoch += 1
            ep_t0 = time.perf_counter()
            cur_lr = float(optimizer_s1.param_groups[0]["lr"])

            tr_metrics = run_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                device=device,
                arch=args.arch,
                stage="warmup",
                optimizer=optimizer_s1,
                scaler=scaler,
                grad_accum_steps=grad_accum_steps,
            )
            va_metrics = run_one_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                arch=args.arch,
                stage="warmup",
            )
            ep_sec = time.perf_counter() - ep_t0

            is_best = va_metrics["macro_f1"] > (best_val_macro_f1 + 1e-6)
            if is_best:
                best_val_macro_f1 = va_metrics["macro_f1"]
                best_val_acc = va_metrics["acc"]
                best_train_macro_f1 = tr_metrics["macro_f1"]
                best_epoch = global_epoch
                save_contract_checkpoint(
                    out_path=best_ckpt_path,
                    model=model,
                    model_version=model_version,
                    arch=args.arch,
                    best_epoch=best_epoch,
                    best_val_macro_f1=best_val_macro_f1,
                    best_val_acc=best_val_acc,
                    input_size=input_size,
                    use_fov_crop=args.use_fov_crop,
                    fov_threshold=args.fov_threshold,
                    use_circular_mask=args.use_circular_mask,
                    circular_mask_ratio=args.circular_mask_ratio,
                    dropout=args.dropout,
                )

            mark = " *BEST*" if is_best else ""
            print(
                f"Ep {global_epoch:02d} [Warmup] | lr={cur_lr:.2e} | "
                f"tr_loss={tr_metrics['loss']:.4f} tr_f1={tr_metrics['macro_f1']*100:.2f}% | "
                f"va_loss={va_metrics['loss']:.4f} va_acc={va_metrics['acc']*100:.2f}% "
                f"va_f1={va_metrics['macro_f1']*100:.2f}% "
                f"(GLAU={va_metrics['per_class_recall']['GLAUKOMA']*100:.1f}%, "
                f"DR={va_metrics['per_class_recall']['DR']*100:.1f}%, "
                f"KAT={va_metrics['per_class_recall']['KATARAK']*100:.1f}%) | "
                f"{ep_sec:.1f}s{mark}"
            )
            history.append(
                {
                    "epoch": global_epoch,
                    "stage": "warmup",
                    "lr": cur_lr,
                    "lr_backbone": 0.0,
                    "lr_head": cur_lr,
                    "train_loss": tr_metrics["loss"],
                    "train_acc": tr_metrics["acc"],
                    "train_macro_f1": tr_metrics["macro_f1"],
                    "val_loss": va_metrics["loss"],
                    "val_acc": va_metrics["acc"],
                    "val_macro_f1": va_metrics["macro_f1"],
                    "val_per_class_recall": va_metrics["per_class_recall"],
                    "epoch_seconds": round(ep_sec, 2),
                    "is_best": is_best,
                }
            )

    if best_ckpt_path.is_file():
        s1_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(s1_ckpt["model_state_dict"])

    # -------------------------------------------------------------------------
    # STAGE 2: FULL FINE-TUNING (DIFFERENTIAL LR + COSINE ANNEALING)
    # -------------------------------------------------------------------------
    if args.epochs_finetune > 0:
        ft_params = configure_finetune_stage(model, arch=args.arch, stage="finetune")
        param_groups_s2 = build_finetune_param_groups(
            model=model,
            arch=args.arch,
            lr_backbone=lr_backbone,
            lr_head=lr_head,
        )
        optimizer_s2 = torch.optim.AdamW(
            param_groups_s2, weight_decay=args.weight_decay
        )
        scheduler_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_s2, T_max=max(1, args.epochs_finetune), eta_min=1e-6
        )
        no_improve_count = 0
        print(
            f"\n--- [STAGE 2: FULL FINE-TUNING] Maks {args.epochs_finetune} Epochs "
            f"(Trainable params: {sum(p.numel() for p in ft_params):,d} / {total_params:,d} | "
            f"lr_bb={lr_backbone:.1e}, lr_head={lr_head:.1e}) ---"
        )
        for _ in range(args.epochs_finetune):
            global_epoch += 1
            ep_t0 = time.perf_counter()
            cur_lr_bb = float(optimizer_s2.param_groups[0]["lr"])
            cur_lr_hd = float(optimizer_s2.param_groups[1]["lr"])

            tr_metrics = run_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                device=device,
                arch=args.arch,
                stage="finetune",
                optimizer=optimizer_s2,
                scaler=scaler,
                grad_accum_steps=grad_accum_steps,
            )
            va_metrics = run_one_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                arch=args.arch,
                stage="finetune",
            )
            scheduler_s2.step()
            ep_sec = time.perf_counter() - ep_t0

            is_best = va_metrics["macro_f1"] > (best_val_macro_f1 + 1e-6)
            if is_best:
                best_val_macro_f1 = va_metrics["macro_f1"]
                best_val_acc = va_metrics["acc"]
                best_train_macro_f1 = tr_metrics["macro_f1"]
                best_epoch = global_epoch
                no_improve_count = 0
                save_contract_checkpoint(
                    out_path=best_ckpt_path,
                    model=model,
                    model_version=model_version,
                    arch=args.arch,
                    best_epoch=best_epoch,
                    best_val_macro_f1=best_val_macro_f1,
                    best_val_acc=best_val_acc,
                    input_size=input_size,
                    use_fov_crop=args.use_fov_crop,
                    fov_threshold=args.fov_threshold,
                    use_circular_mask=args.use_circular_mask,
                    circular_mask_ratio=args.circular_mask_ratio,
                    dropout=args.dropout,
                )
            else:
                no_improve_count += 1

            mark = " *BEST*" if is_best else f" (patience {no_improve_count}/{args.patience})"
            print(
                f"Ep {global_epoch:02d} [FineTune] | lr={cur_lr_bb:.2e}/{cur_lr_hd:.2e} | "
                f"tr_loss={tr_metrics['loss']:.4f} tr_f1={tr_metrics['macro_f1']*100:.2f}% | "
                f"va_loss={va_metrics['loss']:.4f} va_acc={va_metrics['acc']*100:.2f}% "
                f"va_f1={va_metrics['macro_f1']*100:.2f}% "
                f"(GLAU={va_metrics['per_class_recall']['GLAUKOMA']*100:.1f}%, "
                f"DR={va_metrics['per_class_recall']['DR']*100:.1f}%, "
                f"KAT={va_metrics['per_class_recall']['KATARAK']*100:.1f}%) | "
                f"{ep_sec:.1f}s{mark}"
            )
            history.append(
                {
                    "epoch": global_epoch,
                    "stage": "finetune",
                    "lr": cur_lr_bb,
                    "lr_backbone": cur_lr_bb,
                    "lr_head": cur_lr_hd,
                    "train_loss": tr_metrics["loss"],
                    "train_acc": tr_metrics["acc"],
                    "train_macro_f1": tr_metrics["macro_f1"],
                    "val_loss": va_metrics["loss"],
                    "val_acc": va_metrics["acc"],
                    "val_macro_f1": va_metrics["macro_f1"],
                    "val_per_class_recall": va_metrics["per_class_recall"],
                    "epoch_seconds": round(ep_sec, 2),
                    "is_best": is_best,
                }
            )

            if no_improve_count >= args.patience:
                stopped_early = True
                print(
                    f"\nEarly stopping aktif pada Epoch {global_epoch} "
                    f"(tidak ada kenaikan val_macro_f1 selama {args.patience} epoch)."
                )
                break

    total_sec = time.perf_counter() - t0_total
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else 0.0
    )
    ckpt_size_mb = round(best_ckpt_path.stat().st_size / (1024.0 * 1024.0), 2)
    ckpt_sha256 = compute_file_sha256(best_ckpt_path)
    overfitting_gap = round(float(best_train_macro_f1 - best_val_macro_f1), 6)
    loss_plot_title = (
        f"Focal Loss (γ={args.focal_gamma})"
        if args.loss_type == "focal"
        else "Cross-Entropy Loss"
    )

    config_payload: dict[str, Any] = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "model_version": model_version,
        "architecture": args.arch,
        "checkpoint_sha256": ckpt_sha256,
        "pretrained_weights": (
            "MobileNet_V2_Weights.IMAGENET1K_V2"
            if args.arch == "mobilenet_v2"
            else "ResNet50_Weights.IMAGENET1K_V2"
        ),
        "manifest_path": args.manifest.as_posix(),
        "train_samples": len(train_ds),
        "train_class_counts": train_ds.class_counts(),
        "airogs_subsampling": train_ds.subsample_summary,
        "val_samples": len(val_ds),
        "total_parameters": total_params,
        "hyperparameters": {
            "epochs_warmup": args.epochs_warmup,
            "epochs_finetune": args.epochs_finetune,
            "epochs_ran": global_epoch,
            "stopped_early": stopped_early,
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "effective_batch_size": effective_batch_size,
            "lr_warmup": args.lr_warmup,
            "lr_backbone": lr_backbone,
            "lr_head": lr_head,
            "lr_finetune": lr_backbone,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "optimizer": f"AdamW(weight_decay={args.weight_decay:.0e})",
            "scheduler": "CosineAnnealingLR(eta_min=1e-6)",
            "loss_type": args.loss_type,
            "focal_gamma": float(args.focal_gamma) if args.loss_type == "focal" else None,
            "weight_mode": args.weight_mode,
            "dr_weight_mult": float(args.dr_weight_mult) if args.weight_mode == "sqrt_dr_boost" else None,
            "weight_cap": float(args.weight_cap) if args.weight_mode == "sqrt_dr_boost" else None,
            "class_weights": class_weights_list,
            "label_smoothing": 0.05,
            "patience": args.patience,
            "seed": args.seed,
            "input_size": input_size,
            "use_fov_crop": bool(args.use_fov_crop),
            "fov_threshold": int(args.fov_threshold),
            "use_circular_mask": bool(args.use_circular_mask),
            "circular_mask_ratio": round(float(args.circular_mask_ratio), 4),
            "max_airogs_rg": args.max_airogs_rg,
            "augmentation": (
                "RandomHorizontalFlip(0.5) + RandomAffine(deg=20, trans=0.05, "
                "scale=0.90..1.08, fill=0) + ColorJitter(0.15,0.15,0.10,0.02) [NO GaussianBlur]"
            ),
            "normalize_mean": list(IMAGENET_MEAN),
            "normalize_std": list(IMAGENET_STD),
        },
        "hardware_and_runtime": {
            "device": str(device),
            "gpu_name": gpu_name,
            "amp_mixed_precision": device.type == "cuda",
            "peak_vram_mb": peak_vram_mb,
            "total_training_seconds": round(total_sec, 2),
        },
        "best_validation": {
            "best_epoch": best_epoch,
            "best_train_macro_f1": round(best_train_macro_f1, 6),
            "best_val_macro_f1": round(best_val_macro_f1, 6),
            "overfitting_gap_at_best_epoch": overfitting_gap,
            "best_val_acc": round(best_val_acc, 6),
            "checkpoint_path": best_ckpt_path.relative_to(WORKSPACE_ROOT).as_posix(),
            "checkpoint_size_mb": ckpt_size_mb,
            "checkpoint_sha256": ckpt_sha256,
        },
    }

    history_path = out_dir / "history.json"
    config_path = out_dir / "config.json"
    curves_path = out_dir / "training_curves.png"

    history_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    config_path.write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")
    plot_training_curves(
        history=history,
        out_png=curves_path,
        model_version=model_version,
        epochs_warmup=args.epochs_warmup,
        best_epoch=best_epoch,
        loss_title=loss_plot_title,
    )

    print("\n" + "=" * 88)
    print(
        f"SELESAI: {model_version} | Best Epoch={best_epoch} | "
        f"Best Val Macro-F1={best_val_macro_f1*100:.2f}% | "
        f"Overfit Gap={overfitting_gap*100:+.2f} pp | "
        f"Val Acc={best_val_acc*100:.2f}%"
    )
    print(
        f"Waktu={total_sec:.1f}s | Peak VRAM={peak_vram_mb:.1f} MB | "
        f"Ukuran Checkpoint={ckpt_size_mb:.2f} MB | SHA256={ckpt_sha256[:16]}..."
    )
    print(f"Artefak disimpan di: {out_dir}")
    print("=" * 88)


if __name__ == "__main__":
    main()
