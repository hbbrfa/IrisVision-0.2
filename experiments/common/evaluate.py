"""Script Evaluasi Hold-Out Test Emas, TTA 2x, Grad-CAM Dinamis, & Benchmark CPU.

Script ini mengevaluasi checkpoint ``best_model.pt`` pada split ``test`` emas
(``2.067`` mata klinis murni ``OIA-ODIR On-site + Off-site Test Set``) secara
100% *backward-compatible* untuk model ``v2.0``, ``v2.1``, maupun ``v2.2``:
1. Membaca otomatis kontrak praproses dari metadata checkpoint (``input_size``,
   ``use_fov_crop``, ``fov_threshold``, ``use_circular_mask``,
   ``circular_mask_ratio``) sesuai ``FR-AI-02``.
2. Mendukung **Test-Time Augmentation 2x (``--use-tta``)** berupa rata-rata
   probabilitas softmax citra asli dan cermin horizontal (``OD <-> OS``) sambil
   menyimpan metrik **dengan TTA** sekaligus **tanpa TTA** di ``metrics.json``
   agar efek TTA terlihat transparan dan jumlah probabilitas tetap ``1.000000``
   (``FR-AI-03``).
3. Menjalankan kalibrasi multiplier skrining ``alpha`` **100% eksklusif di split
   ``val`` (``N=747``, ``0%`` akses ``test``)** dengan guardrail ketat Iterasi
   v2.2 (``0.50 <= alpha <= 3.00``, ``val_normal_recall >= 75%``,
   ``val_glaucoma_precision >= 40%``).
4. Merender ``confusion_matrix.png``, ``confusion_matrix_calibrated.png``, dan
   ``gradcam_grid.png`` **20 sampel ``4x5`` deterministik** (``seed=42``,
   ``NFR-ML-05``), serta mengukur latensi CPU aktual end-to-end (Auto-FOV +
   Circular Mask + Resize + TTA 2x + Grad-CAM + encode PNG, ``NFR-PER-01 <= 5000 ms``).

Contoh eksekusi Iterasi v2.2:
    .\\.venv\\Scripts\\python.exe experiments/common/evaluate.py \\
        --checkpoint experiments/runs/resnet50_v22/best_model.pt --use-tta
"""

from __future__ import annotations

import argparse
import io
import json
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
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

THIS_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = THIS_DIR.parent.parent
SCRATCH_DIR = WORKSPACE_ROOT / "experiments" / "mobilenetv2_scratch"

for p_dir in (THIS_DIR, SCRATCH_DIR):
    if str(p_dir) not in sys.path:
        sys.path.insert(0, str(p_dir))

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
    FundusManifestDataset,
    ManifestRecord,
    build_fundus_transforms,
    create_manifest_dataloader,
    load_clean_fundus_rgb,
)
from gradcam import GradCAM, overlay_heatmap  # noqa: E402
from train import (  # noqa: E402
    MAX_MODEL_VERSION_LEN,
    build_classifier_model,
    compute_file_sha256,
)

REQUIRED_CHECKPOINT_KEYS: frozenset[str] = frozenset(
    {
        "model_version",
        "architecture",
        "pretrained",
        "model_state_dict",
        "class_to_idx",
        "srs_label_map",
        "input_size",
        "train_mean",
        "train_std",
        "best_epoch",
        "best_val_macro_f1",
        "best_val_acc",
    }
)


# =============================================================================
# PEMUATAN CHECKPOINT KONTRAK & PEMILIHAN TARGET LAYER GRAD-CAM DINAMIS
# =============================================================================
def load_and_verify_checkpoint(
    checkpoint_path: Path,
) -> tuple[nn.Module, dict[str, Any]]:
    """Memuat ``best_model.pt`` sekaligus memverifikasi kepatuhan kontrak backend.

    Tujuan:
        Memastikan file bobot memiliki seluruh key metadata wajib untuk
        ``backend/app/services/ai_service.py``, panjang ``model_version <= 30``,
        bebas dari ``optimizer_state_dict``, serta 100% *backward-compatible*
        terhadap seluruh checkpoint ``v2.0``, ``v2.1``, dan ``v2.2`` (``strict=True``).
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    missing_keys = sorted(REQUIRED_CHECKPOINT_KEYS - set(ckpt.keys()))
    if missing_keys:
        raise ValueError(f"Checkpoint kehilangan key kontrak wajib: {missing_keys}")
    if "optimizer_state_dict" in ckpt or "optimizer" in ckpt:
        raise ValueError("Checkpoint tidak boleh menyimpan state optimizer!")

    model_version = str(ckpt["model_version"])
    if not (1 <= len(model_version) <= MAX_MODEL_VERSION_LEN):
        raise ValueError(
            f"model_version {model_version!r} melanggar batas VARCHAR(30)!"
        )

    arch = str(ckpt["architecture"])
    num_classes = len(ckpt["class_to_idx"])
    state_dict = ckpt["model_state_dict"]

    if arch == "resnet50":
        use_seq_head = "fc.1.weight" in state_dict
        dropout_val = float(ckpt.get("dropout", 0.3 if use_seq_head else 0.0))
    elif arch == "mobilenet_v2":
        use_seq_head = "classifier.1.weight" in state_dict
        dropout_val = float(ckpt.get("dropout", 0.2))
    else:
        use_seq_head = None
        dropout_val = float(ckpt.get("dropout", 0.3))

    model = build_classifier_model(
        arch=arch,
        num_classes=num_classes,
        dropout=dropout_val,
        pretrained=False,
        use_sequential_head=use_seq_head,
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, ckpt


def get_gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Mengembalikan blok konvolusional spasial terakhir sesuai arsitektur CNN.

    Catatan Spasial Peta Fitur:
        - Input ``224x224`` -> peta fitur ``7x7``
        - Input ``320x320`` -> peta fitur ``10x10``
        - Input ``384x384`` (v2.2) -> peta fitur ``12x12`` (lokalisasi Grad-CAM
          lebih tajam pada *Optic Disc* & arkade vaskular makula).
    """
    if arch == "mobilenet_v2":
        return model.features[-1]  # type: ignore[index]
    if arch == "resnet50":
        return model.layer4[-1]  # type: ignore[index]
    raise ValueError(f"Target layer Grad-CAM belum didefinisikan untuk arch={arch!r}")


# =============================================================================
# INFERENSI PROBABILITAS (DENGAN DUKUNGAN TTA 2x HORIZONTAL FLIP),
# KALIBRASI MULTIPLIER SPLIT VAL (0% TEST LEAKAGE), & METRIK SRS v2.1
# =============================================================================
def collect_split_probabilities_with_tta(
    model: nn.Module,
    dataset: FundusManifestDataset,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 4,
    compute_tta: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Mengekstrak ``(y_true, probs_no_tta, probs_tta_2x)`` secara deterministik dalam satu lintasan.

    Catatan Edukatif ``TTA 2x`` (*Test-Time Augmentation* Cermin Horizontal):
        Anatomi foto fundus mata kanan (*Oculus Dexter* / OD, cakram optik di sisi
        nasal-kanan) dan mata kiri (*Oculus Sinister* / OS, cakram optik di sisi
        nasal-kiri) bersifat **simetris cermin horizontal 100% valid secara klinis**.
        Merata-ratakan distribusi probabilitas softmax citra asli ``p_orig`` dan
        cermin horizontal ``p_flip = softmax(f(flip_H(x)))``:
        ``p_tta = 0.5 * (p_orig + p_flip)``
        menekan varians prediksi pada mikroaneurisma ``DR`` perifer dan *borderline
        cup-to-disc* ``GLAUKOMA``, sekaligus menjaga jumlah probabilitas keempat
        kelas tetap eksak ``sum(p_tta) == 1.000000`` sesuai mandat ``FR-AI-03``.
    Parameter:
        model (nn.Module): Model CNN dalam mode evaluasi.
        dataset (FundusManifestDataset): Dataset ``val`` atau ``test``.
        device (torch.device): Perangkat evaluasi (``cuda`` atau ``cpu``).
        batch_size (int): Ukuran batch inferensi.
        num_workers (int): Jumlah proses pembaca gambar DataLoader.
        compute_tta (bool): Bila ``True``, turut menghitung ``probs_tta_2x``.
    Return:
        tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        ``(y_true, probs_no_tta, probs_tta_2x_atau_None)``.
    """
    loader = create_manifest_dataloader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    model_dev = model.to(device)
    model_dev.eval()

    all_targets: list[int] = []
    all_probs_orig: list[list[float]] = []
    all_probs_tta: list[list[float]] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            logits_orig = model_dev(images)
            probs_orig = torch.softmax(logits_orig, dim=1)
            all_targets.extend(targets.tolist())
            all_probs_orig.extend(probs_orig.cpu().tolist())

            if compute_tta:
                # Dimensi tensor batch adalah (B, C, H, W) -> dims=[3] membalik sumbu horizontal W
                images_flipped = torch.flip(images, dims=[3])
                logits_flip = model_dev(images_flipped)
                probs_flip = torch.softmax(logits_flip, dim=1)
                probs_avg = 0.5 * (probs_orig + probs_flip)
                all_probs_tta.extend(probs_avg.cpu().tolist())

    y_true_arr = np.asarray(all_targets, dtype=np.int64)
    probs_orig_arr = np.asarray(all_probs_orig, dtype=np.float64)
    probs_tta_arr = (
        np.asarray(all_probs_tta, dtype=np.float64) if compute_tta else None
    )
    return y_true_arr, probs_orig_arr, probs_tta_arr


def collect_split_probabilities(
    model: nn.Module,
    dataset: FundusManifestDataset,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 4,
    use_tta: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Wrapper kompatibilitas untuk mengekstrak ``(y_true, y_probs)`` dengan/tanpa TTA."""
    y_true, probs_orig, probs_tta = collect_split_probabilities_with_tta(
        model=model,
        dataset=dataset,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        compute_tta=use_tta,
    )
    return y_true, (probs_tta if (use_tta and probs_tta is not None) else probs_orig)


def apply_screening_multipliers(
    probs: np.ndarray,
    alpha: np.ndarray | list[float],
) -> np.ndarray:
    """Mengalikan probabilitas kelas dengan multiplier ``alpha`` dan menormalisasi ulang ke ``1.0``."""
    alpha_arr = np.asarray(alpha, dtype=np.float64).reshape(1, -1)
    scaled = np.asarray(probs, dtype=np.float64) * alpha_arr
    denom = np.maximum(1e-12, scaled.sum(axis=1, keepdims=True))
    return scaled / denom


def compute_classification_report_from_probs(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    subsets: list[str] | None = None,
    triage_conf_threshold: float = 0.50,
) -> tuple[dict[str, Any], np.ndarray]:
    """Menghitung metrik klasifikasi lengkap, kepatuhan ``NFR-ML-03/07``, & audit triase ``T-4``."""
    labels_idx = [0, 1, 2, 3]
    y_pred = y_probs.argmax(axis=1).astype(np.int64)

    test_acc = float(accuracy_score(y_true, y_pred))
    m_prec, m_rec, m_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="macro", zero_division=0
    )
    w_prec, w_rec, w_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="weighted", zero_division=0
    )
    p_cls, r_cls, f_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    cm_norm = cm.astype(np.float64) / np.maximum(1, cm.sum(axis=1, keepdims=True))

    per_class_report: dict[str, dict[str, Any]] = {}
    for idx in labels_idx:
        cls_name = IDX_TO_CLASS_NAME[idx]
        srs_lbl = IDX_TO_SRS_LABEL[idx]
        per_class_report[srs_lbl] = {
            "class_idx": idx,
            "class_name": cls_name,
            "precision": round(float(p_cls[idx]), 6),
            "recall": round(float(r_cls[idx]), 6),
            "f1": round(float(f_cls[idx]), 6),
            "support": int(sup_cls[idx]),
        }

    subsplit_metrics: dict[str, dict[str, Any]] = {}
    if subsets is not None:
        for sub_name in sorted(set(subsets)):
            mask = np.asarray([s == sub_name for s in subsets], dtype=bool)
            if not mask.any():
                continue
            sub_acc = float(accuracy_score(y_true[mask], y_pred[mask]))
            sub_f1 = float(
                f1_score(
                    y_true[mask],
                    y_pred[mask],
                    labels=labels_idx,
                    average="macro",
                    zero_division=0,
                )
            )
            subsplit_metrics[sub_name] = {
                "samples": int(mask.sum()),
                "accuracy": round(sub_acc, 6),
                "macro_f1": round(sub_f1, 6),
            }

    cataract_recall = float(r_cls[CANONICAL_CLASS_TO_IDX["cataract"]])
    dr_recall = float(r_cls[CANONICAL_CLASS_TO_IDX["diabetic_retinopathy"]])
    glaucoma_recall = float(r_cls[CANONICAL_CLASS_TO_IDX["glaucoma"]])
    normal_recall = float(r_cls[CANONICAL_CLASS_TO_IDX["normal"]])

    max_conf = y_probs.max(axis=1)
    row_sums = y_probs.sum(axis=1)
    low_conf_count = int((max_conf < triage_conf_threshold).sum())
    low_conf_rate = float(low_conf_count / max(1, len(y_true)))

    metrics_dict: dict[str, Any] = {
        "test_samples": int(len(y_true)),
        "test_accuracy": round(test_acc, 6),
        "macro_precision": round(float(m_prec), 6),
        "macro_recall": round(float(m_rec), 6),
        "macro_f1": round(float(m_f1), 6),
        "weighted_precision": round(float(w_prec), 6),
        "weighted_recall": round(float(w_rec), 6),
        "weighted_f1": round(float(w_f1), 6),
        "cataract_recall": round(cataract_recall, 6),
        "dr_recall": round(dr_recall, 6),
        "glaucoma_recall": round(glaucoma_recall, 6),
        "normal_recall": round(normal_recall, 6),
        "key_clinical_confusions": {
            "normal_to_glaucoma_fp": int(cm[3, 2]),
            "normal_to_dr_fp": int(cm[3, 1]),
            "dr_to_normal_fn": int(cm[1, 3]),
            "glaucoma_to_normal_fn": int(cm[2, 3]),
            "cataract_to_normal_fn": int(cm[0, 3]),
        },
        "srs_compliance": {
            "target_accuracy_min": 0.85,
            "meets_accuracy_85": test_acc >= 0.85,
            "target_stretch_accuracy_min": 0.90,
            "meets_stretch_accuracy_90": test_acc >= 0.90,
            "target_pathological_recall_min": 0.80,
            "target_glaucoma_recall_min": 0.80,
            "meets_cataract_recall_80": cataract_recall >= 0.80,
            "meets_dr_recall_80": dr_recall >= 0.80,
            "meets_glaucoma_recall_80": glaucoma_recall >= 0.80,
            "meets_all_pathological_recall_80": (
                cataract_recall >= 0.80
                and dr_recall >= 0.80
                and glaucoma_recall >= 0.80
            ),
        },
        "triage_confidence_audit": {
            "default_ambang_confidence": triage_conf_threshold,
            "mean_confidence": round(float(max_conf.mean()), 6),
            "median_confidence": round(float(np.median(max_conf)), 6),
            "t4_low_confidence_count": low_conf_count,
            "t4_low_confidence_rate": round(low_conf_rate, 6),
            "prob_sum_min": round(float(row_sums.min()), 6),
            "prob_sum_max": round(float(row_sums.max()), 6),
        },
        "per_class": per_class_report,
        "subsplit_breakdown": subsplit_metrics,
        "confusion_matrix": {
            "labels_srs": [IDX_TO_SRS_LABEL[i] for i in labels_idx],
            "counts": cm.tolist(),
            "row_normalized": [[round(float(v), 6) for v in row] for row in cm_norm],
        },
    }
    return metrics_dict, y_pred


def _evaluate_alpha_grid_vectorized(
    val_probs: np.ndarray,
    val_true: np.ndarray,
    alphas: np.ndarray,
) -> dict[str, np.ndarray]:
    """Mengevaluasi ribuan kandidat vektor ``alpha`` ``(M, 4)`` secara vektorisasi di NumPy."""
    m_grid = alphas.shape[0]
    acc_arr = np.empty(m_grid, dtype=np.float64)
    f1_arr = np.empty(m_grid, dtype=np.float64)
    rec_mat = np.empty((m_grid, 4), dtype=np.float64)
    prec_mat = np.empty((m_grid, 4), dtype=np.float64)

    class_totals = np.bincount(val_true, minlength=4).astype(np.float64)
    class_totals_safe = np.maximum(1.0, class_totals)

    chunk = 512
    for start in range(0, m_grid, chunk):
        end = min(m_grid, start + chunk)
        a_chunk = alphas[start:end]
        preds = (val_probs[None, :, :] * a_chunk[:, None, :]).argmax(axis=2)
        acc_arr[start:end] = (preds == val_true[None, :]).mean(axis=1)

        tp = np.zeros((end - start, 4), dtype=np.float64)
        pred_cnt = np.zeros((end - start, 4), dtype=np.float64)
        for c_idx in range(4):
            true_c = val_true == c_idx
            pred_c = preds == c_idx
            tp[:, c_idx] = (pred_c & true_c[None, :]).sum(axis=1)
            pred_cnt[:, c_idx] = pred_c.sum(axis=1)

        rec_c = tp / class_totals_safe[None, :]
        prec_c = np.where(pred_cnt > 0, tp / np.maximum(1.0, pred_cnt), 0.0)
        denom_f1 = prec_c + rec_c
        f1_c = np.where(denom_f1 > 0, 2.0 * prec_c * rec_c / np.maximum(1e-12, denom_f1), 0.0)

        rec_mat[start:end] = rec_c
        prec_mat[start:end] = prec_c
        f1_arr[start:end] = f1_c.mean(axis=1)

    return {
        "acc": acc_arr,
        "macro_f1": f1_arr,
        "recalls": rec_mat,
        "precisions": prec_mat,
    }


def fit_val_screening_multipliers(
    val_probs: np.ndarray,
    val_true: np.ndarray,
    alpha_min: float = 0.50,
    alpha_max: float = 3.00,
    min_val_normal_recall: float = 0.75,
    min_val_glaucoma_precision: float = 0.40,
) -> dict[str, Any]:
    """Mencari multiplier kalibrasi skrining ``alpha`` **100% eksklusif di split ``val``**.

    Tujuan (Iterasi v2.2 — Guardrail Spesifisitas & Presisi Lebih Ketat):
        Mengangkat sensitivitas penyakit patologis (``GLAUKOMA`` & ``DR``)
        tanpa mengorbankan spesifisitas mata sehat maupun presisi ``GLAUKOMA``:
        - ``0.50 <= alpha_c <= 3.00`` (diperketat dari ``4.00`` pada v2.1)
        - ``val_normal_recall >= 0.75`` (naik dari ``0.70`` pada v2.1)
        - ``val_glaucoma_precision >= 0.40`` (naik dari ``0.30`` pada v2.1)
        - ``val_cataract_recall >= 0.80``
    """
    neutral = np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float64)

    g_kat = np.linspace(max(alpha_min, 0.70), min(alpha_max, 1.80), 12)
    g_dr = np.linspace(max(alpha_min, 0.70), min(alpha_max, 2.80), 22)
    g_glau = np.linspace(max(alpha_min, 0.60), min(alpha_max, 3.00), 25)
    m0, m1, m2 = np.meshgrid(g_kat, g_dr, g_glau, indexing="ij")
    coarse_grid = np.column_stack(
        [
            m0.ravel(),
            m1.ravel(),
            m2.ravel(),
            np.ones(m0.size, dtype=np.float64),
        ]
    )
    coarse_grid = np.vstack([neutral, np.clip(coarse_grid, alpha_min, alpha_max)])
    coarse_grid[:, 3] = 1.0

    def _score_candidates(grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        stats = _evaluate_alpha_grid_vectorized(val_probs, val_true, grid)
        rec = stats["recalls"]
        prec = stats["precisions"]
        acc = stats["acc"]
        f1 = stats["macro_f1"]

        feasible = (
            (rec[:, 3] >= min_val_normal_recall)
            & (prec[:, 2] >= min_val_glaucoma_precision)
            & (rec[:, 0] >= 0.80)
        )
        reg_l2 = 0.003 * np.sum(np.log(np.maximum(1e-6, grid[:, :3])) ** 2, axis=1)
        utility = (
            0.34 * f1
            + 0.18 * acc
            + 0.24 * np.minimum(0.82, rec[:, 2])
            + 0.24 * np.minimum(0.82, rec[:, 1])
            - reg_l2
        )
        return utility, feasible, stats

    c_util, c_feas, _ = _score_candidates(coarse_grid)
    valid_indices = np.flatnonzero(c_feas)
    fallback_used = False
    if valid_indices.size == 0:
        best_alpha = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        fallback_used = True
    else:
        ranked = valid_indices[np.argsort(c_util[valid_indices])[::-1]]
        top_seeds = coarse_grid[ranked[:6]]

        fine_blocks = [neutral, top_seeds]
        offsets = np.arange(-0.12, 0.121, 0.02)
        d0, d1, d2 = np.meshgrid(offsets, offsets, offsets, indexing="ij")
        delta_3d = np.column_stack([d0.ravel(), d1.ravel(), d2.ravel()])

        for seed_a in top_seeds:
            local_abc = np.clip(seed_a[:3][None, :] + delta_3d, alpha_min, alpha_max)
            local_full = np.column_stack(
                [local_abc, np.ones(local_abc.shape[0], dtype=np.float64)]
            )
            fine_blocks.append(local_full)

        fine_grid = np.unique(np.round(np.vstack(fine_blocks), 4), axis=0)
        fine_grid[:, 3] = 1.0
        f_util, f_feas, _ = _score_candidates(fine_grid)
        f_valid = np.flatnonzero(f_feas)
        if f_valid.size > 0:
            best_alpha = fine_grid[f_valid[int(np.argmax(f_util[f_valid]))]]
        else:
            best_alpha = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
            fallback_used = True

    best_alpha = np.round(best_alpha, 4)
    best_alpha[3] = 1.0

    val_raw_report, _ = compute_classification_report_from_probs(val_true, val_probs)
    val_cal_probs = apply_screening_multipliers(val_probs, best_alpha)
    val_cal_report, _ = compute_classification_report_from_probs(val_true, val_cal_probs)

    return {
        "calibrated_exclusively_on_split": "val",
        "val_samples": int(len(val_true)),
        "test_split_accessed_during_calibration": False,
        "alpha_bounds": [alpha_min, alpha_max],
        "neutral_fallback_used": fallback_used,
        "guardrails": {
            "min_val_normal_recall": min_val_normal_recall,
            "min_val_glaucoma_precision": min_val_glaucoma_precision,
            "achieved_val_normal_recall": val_cal_report["normal_recall"],
            "achieved_val_glaucoma_precision": val_cal_report["per_class"]["GLAUKOMA"]["precision"],
        },
        "alpha_vector": [float(x) for x in best_alpha],
        "alpha_by_srs_label": {
            IDX_TO_SRS_LABEL[i]: float(best_alpha[i]) for i in range(4)
        },
        "val_raw_summary": {
            "val_accuracy": val_raw_report["test_accuracy"],
            "val_macro_f1": val_raw_report["macro_f1"],
            "cataract_recall": val_raw_report["cataract_recall"],
            "dr_recall": val_raw_report["dr_recall"],
            "glaucoma_recall": val_raw_report["glaucoma_recall"],
            "normal_recall": val_raw_report["normal_recall"],
            "glaucoma_precision": val_raw_report["per_class"]["GLAUKOMA"]["precision"],
            "t4_low_confidence_rate": val_raw_report["triage_confidence_audit"]["t4_low_confidence_rate"],
        },
        "val_calibrated_summary": {
            "val_accuracy": val_cal_report["test_accuracy"],
            "val_macro_f1": val_cal_report["macro_f1"],
            "cataract_recall": val_cal_report["cataract_recall"],
            "dr_recall": val_cal_report["dr_recall"],
            "glaucoma_recall": val_cal_report["glaucoma_recall"],
            "normal_recall": val_cal_report["normal_recall"],
            "glaucoma_precision": val_cal_report["per_class"]["GLAUKOMA"]["precision"],
            "t4_low_confidence_rate": val_cal_report["triage_confidence_audit"]["t4_low_confidence_rate"],
        },
    }


def evaluate_on_gold_test(
    model: nn.Module,
    test_ds: FundusManifestDataset,
    device: torch.device,
    batch_size: int = 32,
    num_workers: int = 4,
    use_tta: bool = False,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Mengevaluasi performa klasifikasi Raw Argmax pada 2.067 citra ``test`` emas OIA-ODIR."""
    y_true, y_probs = collect_split_probabilities(
        model=model,
        dataset=test_ds,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        use_tta=use_tta,
    )
    subsets = [rec.source_subset for rec in test_ds.records]
    metrics_dict, y_pred = compute_classification_report_from_probs(
        y_true=y_true,
        y_probs=y_probs,
        subsets=subsets,
    )
    return metrics_dict, y_true, y_pred, y_probs.astype(np.float32)


def select_stratified_records(
    records: list[ManifestRecord],
    per_class: int,
    seed: int = 42,
) -> list[tuple[int, ManifestRecord]]:
    """Memilih ``per_class`` sampel secara deterministik dari tiap kelas SRS (0..3).

    Penting (``NFR-ML-05``):
        Dengan ``seed=42`` dan ``per_class=5`` pada ``dataset_manifest.csv`` yang
        terkunci, fungsi ini memilih **20 sampel uji yang 100% identik** di semua
        run (termasuk ``2254_right.jpg`` dan ``2278_left.jpg`` pada baris ``KATARAK``)
        untuk verifikasi langsung mitigasi *edge shortcut*.
    """
    by_idx: dict[int, list[tuple[int, ManifestRecord]]] = {0: [], 1: [], 2: [], 3: []}
    for pos, rec in enumerate(records):
        by_idx[rec.class_idx].append((pos, rec))

    selected: list[tuple[int, ManifestRecord]] = []
    for cls_idx in (0, 1, 2, 3):
        pool = list(by_idx[cls_idx])
        rng = random.Random(seed + cls_idx * 101)
        rng.shuffle(pool)
        selected.extend(pool[:per_class])
    return selected


def benchmark_cpu_gradcam_latency(
    model_cpu: nn.Module,
    arch: str,
    test_ds: FundusManifestDataset,
    eval_transform: Any,
    workspace_root: Path,
    input_size: int = DEFAULT_INPUT_SIZE,
    use_fov_crop: bool = False,
    fov_threshold: int = DEFAULT_FOV_THRESHOLD,
    use_circular_mask: bool = False,
    circular_mask_ratio: float = DEFAULT_CIRCULAR_MASK_RATIO,
    use_tta: bool = False,
    num_samples: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Mengukur latensi CPU end-to-end aktual sesuai ``NFR-PER-01 <= 5000 ms``.

    Cakupan Pipeline yang Diukur per Citra:
        1) Baca disk + komposisi alpha + ``crop_bbox`` + ``auto_crop_fundus_fov``
           + ``apply_circular_fov_mask``.
        2) Transformasi ``Resize((input_size, input_size))`` + normalisasi tensor.
        3) Bila ``use_tta=True``: forward pass ekstra pada ``horizontal_flip(tensor)``
           di CPU + rata-rata softmax ``TTA 2x``.
        4) Forward + backward pass ``GradCAM`` pada citra asli (menarget kelas
           prediksi final) + ``overlay_heatmap`` + **encode PNG utuh** ke buffer.
    """
    model_cpu = model_cpu.to("cpu")
    model_cpu.eval()
    target_layer = get_gradcam_target_layer(model_cpu, arch)

    per_cls = max(1, num_samples // 4)
    chosen = select_stratified_records(test_ds.records, per_class=per_cls, seed=seed)
    while len(chosen) < num_samples and len(chosen) < len(test_ds.records):
        chosen.append((len(chosen), test_ds.records[len(chosen)]))
    chosen = chosen[:num_samples]

    def _single_cpu_pass(rec: ManifestRecord) -> float:
        t0 = time.perf_counter()
        rgb_img = load_clean_fundus_rgb(
            workspace_root / rec.filepath,
            needs_alpha_composite=rec.needs_alpha_composite,
            crop_bbox=rec.crop_bbox,
            use_fov_crop=use_fov_crop,
            fov_threshold=fov_threshold,
            use_circular_mask=use_circular_mask,
            circular_mask_ratio=circular_mask_ratio,
        )
        tensor = eval_transform(rgb_img).unsqueeze(0)

        probs_flip: torch.Tensor | None = None
        if use_tta:
            with torch.no_grad():
                logits_flip = model_cpu(torch.flip(tensor, dims=[3]))
                probs_flip = torch.softmax(logits_flip, dim=1)

        gradcam = GradCAM(model_cpu, target_layer)
        try:
            cam_2d, pred_orig_idx, logits_orig = gradcam.generate(tensor)
            probs_orig = torch.softmax(logits_orig, dim=1)
            probs_final = (
                0.5 * (probs_orig + probs_flip)
                if (use_tta and probs_flip is not None)
                else probs_orig
            )
            pred_final_idx = int(probs_final.argmax(dim=1).item())
            if pred_final_idx != pred_orig_idx:
                cam_2d, _, _ = gradcam.generate(tensor, target_class=pred_final_idx)
        finally:
            gradcam.remove_hooks()

        _probs_list = probs_final.squeeze().tolist()
        resized_rgb = rgb_img.resize((input_size, input_size))
        blended_arr = overlay_heatmap(resized_rgb, cam_2d, alpha=0.45)

        # Sertakan waktu kompresi/penulisan berkas overlay PNG seperti di backend API
        png_buffer = io.BytesIO()
        Image.fromarray(blended_arr).save(png_buffer, format="PNG")
        _png_bytes = png_buffer.tell()
        return (time.perf_counter() - t0) * 1000.0

    for _, warm_rec in chosen[:2]:
        _single_cpu_pass(warm_rec)

    latencies_ms = [_single_cpu_pass(rec) for _, rec in chosen]
    arr_ms = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr_ms.mean())
    median_ms = float(np.median(arr_ms))
    p95_ms = float(np.percentile(arr_ms, 95))

    return {
        "device": "cpu",
        "input_size": int(input_size),
        "includes_fov_crop": bool(use_fov_crop),
        "includes_circular_mask": bool(use_circular_mask),
        "includes_tta_2x": bool(use_tta),
        "includes_gradcam_and_overlay": True,
        "includes_png_encode": True,
        "num_samples": len(latencies_ms),
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(median_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "min_ms": round(float(arr_ms.min()), 2),
        "max_ms": round(float(arr_ms.max()), 2),
        "srs_max_latency_ms": 5000.0,
        "meets_srs_latency_5000ms": p95_ms <= 5000.0,
    }


# =============================================================================
# VISUALISASI CONFUSION MATRIX & 4x5 GRAD-CAM EXPLAINABILITY GRID
# =============================================================================
def save_confusion_matrix_plot(
    cm: np.ndarray,
    labels_srs: list[str],
    model_version: str,
    test_acc: float,
    macro_f1: float,
    out_png: Path,
) -> None:
    """Menyimpan plot Confusion Matrix lengkap dengan jumlah absolut & persentase recall baris."""
    cm_norm = cm.astype(np.float64) / np.maximum(1, cm.sum(axis=1, keepdims=True))

    fig, ax = plt.subplots(figsize=(7.4, 6.4), dpi=160)
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Proporsi Recall Baris", fontsize=10)

    ax.set_title(
        f"Confusion Matrix (Gold Test N={int(cm.sum()):,d}) — {model_version}\n"
        f"Test Acc: {test_acc*100:.2f}% | Macro-F1: {macro_f1*100:.2f}%",
        fontsize=11.2,
        fontweight="bold",
        pad=12,
    )
    ticks = np.arange(len(labels_srs))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels_srs, fontsize=10, fontweight="bold")
    ax.set_yticklabels(labels_srs, fontsize=10, fontweight="bold")
    ax.set_xlabel("Kelas Prediksi Model", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Kelas Ground-Truth Klinis (OIA-ODIR)", fontsize=10.5, fontweight="bold")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cnt = int(cm[i, j])
            pct = cm_norm[i, j] * 100.0
            txt_color = "white" if cm_norm[i, j] > 0.52 else "#111111"
            ax.text(
                j,
                i,
                f"{cnt}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9.5,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def save_gradcam_grid_plot(
    model: nn.Module,
    arch: str,
    model_version: str,
    test_ds: FundusManifestDataset,
    eval_transform: Any,
    device: torch.device,
    workspace_root: Path,
    out_png: Path,
    input_size: int = DEFAULT_INPUT_SIZE,
    use_fov_crop: bool = False,
    fov_threshold: int = DEFAULT_FOV_THRESHOLD,
    use_circular_mask: bool = False,
    circular_mask_ratio: float = DEFAULT_CIRCULAR_MASK_RATIO,
    use_tta: bool = False,
    per_class: int = 5,
    seed: int = 42,
) -> None:
    """Merender grid ``4 x per_class`` (default ``4x5 = 20`` overlay Grad-CAM deterministik)."""
    model_dev = model.to(device)
    model_dev.eval()
    target_layer = get_gradcam_target_layer(model_dev, arch)

    chosen_records = select_stratified_records(
        test_ds.records, per_class=per_class, seed=seed
    )
    n_cols = per_class
    tta_tag = " [TTA 2x]" if use_tta else ""
    fig, axes = plt.subplots(4, n_cols, figsize=(3.35 * n_cols, 13.9), dpi=155)
    fig.suptitle(
        f"Grad-CAM Explainability Grid (4 Kelas × {n_cols} Sampel = {4*n_cols} Uji Gold Test) — "
        f"{model_version}{tta_tag}\n"
        "Catatan FR-AI-04: Area perhatian model (Grad-CAM), bukan lokasi lesi pasti.",
        fontsize=12.6,
        fontweight="bold",
        y=0.992,
    )

    gradcam = GradCAM(model_dev, target_layer)
    try:
        for tile_idx, (_pos, rec) in enumerate(chosen_records):
            row_i = tile_idx // n_cols
            col_j = tile_idx % n_cols
            ax = axes[row_i, col_j]

            rgb_img = load_clean_fundus_rgb(
                workspace_root / rec.filepath,
                needs_alpha_composite=rec.needs_alpha_composite,
                crop_bbox=rec.crop_bbox,
                use_fov_crop=use_fov_crop,
                fov_threshold=fov_threshold,
                use_circular_mask=use_circular_mask,
                circular_mask_ratio=circular_mask_ratio,
            )
            resized_rgb = rgb_img.resize((input_size, input_size))
            tensor = eval_transform(rgb_img).unsqueeze(0).to(device)

            probs_flip_np: np.ndarray | None = None
            if use_tta:
                with torch.no_grad():
                    logits_flip = model_dev(torch.flip(tensor, dims=[3]))
                    probs_flip_np = (
                        torch.softmax(logits_flip, dim=1).squeeze().detach().cpu().numpy()
                    )

            cam_2d, pred_orig_idx, logits_orig = gradcam.generate(tensor)
            probs_orig_np = (
                torch.softmax(logits_orig, dim=1).squeeze().detach().cpu().numpy()
            )
            probs = (
                0.5 * (probs_orig_np + probs_flip_np)
                if (use_tta and probs_flip_np is not None)
                else probs_orig_np
            )
            pred_idx = int(probs.argmax())
            if pred_idx != pred_orig_idx:
                cam_2d, _, _ = gradcam.generate(tensor, target_class=pred_idx)

            conf_pct = float(probs[pred_idx]) * 100.0
            pred_srs = IDX_TO_SRS_LABEL[pred_idx]
            blended = overlay_heatmap(resized_rgb, cam_2d, alpha=0.42)

            is_correct = pred_idx == rec.class_idx
            title_color = "#1b7837" if is_correct else "#c51b1b"
            fname_short = Path(rec.filepath).name

            ax.imshow(blended)
            ax.set_title(
                f"GT: {rec.srs_label} → Pred: {pred_srs} ({conf_pct:.1f}%)\n{fname_short}",
                fontsize=8.5,
                fontweight="bold",
                color=title_color,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(title_color)
                spine.set_linewidth(2.0)
    finally:
        gradcam.remove_hooks()

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.962))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================
def parse_args() -> argparse.Namespace:
    """Mem-parsing argumen CLI evaluasi model secara 100% backward-compatible."""
    parser = argparse.ArgumentParser(
        description="Evaluasi best_model.pt pada Gold Test OIA-ODIR + TTA 2x + Grad-CAM + Latensi CPU."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path menuju best_model.pt yang akan dievaluasi.",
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
        default=None,
        help="Direktori penyimpanan metrics.json & PNG (default: folder induk --checkpoint).",
    )
    parser.add_argument(
        "--use-tta",
        action="store_true",
        default=False,
        help="Aktifkan Test-Time Augmentation 2x (asli + horizontal flip) & simpan ablasi No-TTA.",
    )
    parser.add_argument(
        "--alpha-max",
        type=float,
        default=3.00,
        help="Batas atas pengali kalibrasi alpha pada split val (default v2.2: 3.00).",
    )
    parser.add_argument(
        "--min-val-normal-recall",
        type=float,
        default=0.75,
        help="Guardrail minimum recall NORMAL pada split val (default v2.2: 0.75).",
    )
    parser.add_argument(
        "--min-val-glaucoma-precision",
        type=float,
        default=0.40,
        help="Guardrail minimum presisi GLAUKOMA pada split val (default v2.2: 0.40).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=24,
        help="Ukuran batch evaluasi GPU pada split val/test (default: 24).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Jumlah worker DataLoader (default: 4).",
    )
    parser.add_argument(
        "--latency-samples",
        type=int,
        default=20,
        help="Jumlah sampel uji benchmark latensi CPU + Grad-CAM (default: 20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed pemilihan sampel Grad-CAM & latensi (default: 42).",
    )
    return parser.parse_args()


def main() -> None:
    """Mengorkestrasi evaluasi metrik test emas, ablasi TTA, Grad-CAM grid, dan benchmark CPU."""
    t0 = time.perf_counter()
    args = parse_args()

    ckpt_path = (
        args.checkpoint.resolve()
        if args.checkpoint.is_absolute()
        else (WORKSPACE_ROOT / args.checkpoint).resolve()
    )
    manifest_path = (
        args.manifest.resolve()
        if args.manifest.is_absolute()
        else (WORKSPACE_ROOT / args.manifest).resolve()
    )
    out_dir = (
        (
            args.out_dir.resolve()
            if args.out_dir.is_absolute()
            else (WORKSPACE_ROOT / args.out_dir).resolve()
        )
        if args.out_dir is not None
        else ckpt_path.parent
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ckpt_meta = load_and_verify_checkpoint(ckpt_path)
    ckpt_sha256 = compute_file_sha256(ckpt_path)
    arch = str(ckpt_meta["architecture"])
    model_version = str(ckpt_meta["model_version"])
    input_size = int(ckpt_meta.get("input_size", DEFAULT_INPUT_SIZE))
    use_fov_crop = bool(ckpt_meta.get("use_fov_crop", False))
    fov_threshold = int(ckpt_meta.get("fov_threshold", DEFAULT_FOV_THRESHOLD))
    use_circular_mask = bool(ckpt_meta.get("use_circular_mask", False))
    circular_mask_ratio = float(
        ckpt_meta.get("circular_mask_ratio", DEFAULT_CIRCULAR_MASK_RATIO)
    )
    dropout_val = float(ckpt_meta.get("dropout", 0.0))
    mean_t = tuple(float(x) for x in ckpt_meta.get("train_mean", IMAGENET_MEAN))
    std_t = tuple(float(x) for x in ckpt_meta.get("train_std", IMAGENET_STD))

    eval_tf = build_fundus_transforms(
        split="test",
        input_size=input_size,
        mean=mean_t,  # type: ignore[arg-type]
        std=std_t,  # type: ignore[arg-type]
    )
    val_ds = FundusManifestDataset(
        manifest_path,
        split="val",
        workspace_root=WORKSPACE_ROOT,
        transform=eval_tf,
        input_size=input_size,
        use_fov_crop=use_fov_crop,
        fov_threshold=fov_threshold,
        use_circular_mask=use_circular_mask,
        circular_mask_ratio=circular_mask_ratio,
    )
    test_ds = FundusManifestDataset(
        manifest_path,
        split="test",
        workspace_root=WORKSPACE_ROOT,
        transform=eval_tf,
        input_size=input_size,
        use_fov_crop=use_fov_crop,
        fov_threshold=fov_threshold,
        use_circular_mask=use_circular_mask,
        circular_mask_ratio=circular_mask_ratio,
    )

    eval_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 88)
    print(
        f"EVALUASI GOLD TEST SET | {model_version} ({arch}) | input={input_size}x{input_size} | "
        f"fov_crop={use_fov_crop} | circ_mask={use_circular_mask} ({circular_mask_ratio}) | "
        f"tta_2x={args.use_tta} | N_test={len(test_ds):,d}"
    )
    print("=" * 88)

    # 1) Ekstrak probabilitas split val (N=747) & kalibrasi multiplier alpha (0% test access!)
    print(
        f"[Val Calibration] Mengekstrak probabilitas & mencari alpha* eksklusif di split val "
        f"(N={len(val_ds):,d}, bounds=[0.50, {args.alpha_max:.2f}], "
        f"NormRec>={args.min_val_normal_recall*100:.0f}%, GlauPrec>={args.min_val_glaucoma_precision*100:.0f}%)..."
    )
    y_val_true, y_val_probs_no_tta, y_val_probs_tta = collect_split_probabilities_with_tta(
        model=model,
        dataset=val_ds,
        device=eval_device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        compute_tta=args.use_tta,
    )
    y_val_probs_active = (
        y_val_probs_tta
        if (args.use_tta and y_val_probs_tta is not None)
        else y_val_probs_no_tta
    )

    val_cal_info = fit_val_screening_multipliers(
        val_probs=y_val_probs_active,
        val_true=y_val_true,
        alpha_min=0.50,
        alpha_max=float(args.alpha_max),
        min_val_normal_recall=float(args.min_val_normal_recall),
        min_val_glaucoma_precision=float(args.min_val_glaucoma_precision),
    )
    val_cal_info["used_tta_2x"] = bool(args.use_tta)
    alpha_vec = val_cal_info["alpha_vector"]
    print(
        f"  Alpha* (val)       : {val_cal_info['alpha_by_srs_label']} | "
        f"Val Normal Rec={val_cal_info['guardrails']['achieved_val_normal_recall']*100:.2f}% "
        f"(>={args.min_val_normal_recall*100:.0f}%), "
        f"Val Glau Prec={val_cal_info['guardrails']['achieved_val_glaucoma_precision']*100:.2f}% "
        f"(>={args.min_val_glaucoma_precision*100:.0f}%)"
    )

    # 2) Evaluasi sekali jalan pada Gold Test (N=2,067) — simpan TTA dan No-TTA secara transparan!
    subsets = [rec.source_subset for rec in test_ds.records]
    y_test_true, y_test_probs_no_tta, y_test_probs_tta = collect_split_probabilities_with_tta(
        model=model,
        dataset=test_ds,
        device=eval_device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        compute_tta=args.use_tta,
    )
    y_test_probs_active = (
        y_test_probs_tta
        if (args.use_tta and y_test_probs_tta is not None)
        else y_test_probs_no_tta
    )

    cls_metrics, _ = compute_classification_report_from_probs(
        y_true=y_test_true,
        y_probs=y_test_probs_active,
        subsets=subsets,
    )
    y_test_probs_cal = apply_screening_multipliers(y_test_probs_active, alpha_vec)
    cal_cls_metrics, _ = compute_classification_report_from_probs(
        y_true=y_test_true,
        y_probs=y_test_probs_cal,
        subsets=subsets,
    )

    # Bila --use-tta aktif, hitung pula metrik No-TTA (Raw & Val-Calibrated No-TTA) untuk audit dampak TTA
    tta_comparison_block: dict[str, Any] | None = None
    no_tta_raw_metrics: dict[str, Any] | None = None
    no_tta_cal_metrics: dict[str, Any] | None = None
    if args.use_tta:
        no_tta_raw_metrics, _ = compute_classification_report_from_probs(
            y_true=y_test_true,
            y_probs=y_test_probs_no_tta,
            subsets=subsets,
        )
        val_cal_no_tta = fit_val_screening_multipliers(
            val_probs=y_val_probs_no_tta,
            val_true=y_val_true,
            alpha_min=0.50,
            alpha_max=float(args.alpha_max),
            min_val_normal_recall=float(args.min_val_normal_recall),
            min_val_glaucoma_precision=float(args.min_val_glaucoma_precision),
        )
        y_test_no_tta_cal = apply_screening_multipliers(
            y_test_probs_no_tta, val_cal_no_tta["alpha_vector"]
        )
        no_tta_cal_metrics, _ = compute_classification_report_from_probs(
            y_true=y_test_true,
            y_probs=y_test_no_tta_cal,
            subsets=subsets,
        )
        tta_comparison_block = {
            "tta_enabled_as_primary": True,
            "tta_mode": "2x_horizontal_flip_prob_average",
            "raw_delta_tta_minus_no_tta": {
                "test_accuracy_pp": round(
                    (cls_metrics["test_accuracy"] - no_tta_raw_metrics["test_accuracy"]) * 100.0, 4
                ),
                "macro_f1_pp": round(
                    (cls_metrics["macro_f1"] - no_tta_raw_metrics["macro_f1"]) * 100.0, 4
                ),
                "cataract_recall_pp": round(
                    (cls_metrics["cataract_recall"] - no_tta_raw_metrics["cataract_recall"]) * 100.0, 4
                ),
                "dr_recall_pp": round(
                    (cls_metrics["dr_recall"] - no_tta_raw_metrics["dr_recall"]) * 100.0, 4
                ),
                "glaucoma_recall_pp": round(
                    (cls_metrics["glaucoma_recall"] - no_tta_raw_metrics["glaucoma_recall"]) * 100.0, 4
                ),
                "normal_recall_pp": round(
                    (cls_metrics["normal_recall"] - no_tta_raw_metrics["normal_recall"]) * 100.0, 4
                ),
            },
            "val_calibration_no_tta": val_cal_no_tta,
        }

    tta_suffix = " + TTA 2×" if args.use_tta else ""
    cm_path = out_dir / "confusion_matrix.png"
    save_confusion_matrix_plot(
        cm=np.asarray(cls_metrics["confusion_matrix"]["counts"], dtype=np.int64),
        labels_srs=cls_metrics["confusion_matrix"]["labels_srs"],
        model_version=f"{model_version} (Raw Argmax{tta_suffix})",
        test_acc=cls_metrics["test_accuracy"],
        macro_f1=cls_metrics["macro_f1"],
        out_png=cm_path,
    )

    cm_cal_path = out_dir / "confusion_matrix_calibrated.png"
    save_confusion_matrix_plot(
        cm=np.asarray(cal_cls_metrics["confusion_matrix"]["counts"], dtype=np.int64),
        labels_srs=cal_cls_metrics["confusion_matrix"]["labels_srs"],
        model_version=f"{model_version} (Val-Calibrated α{tta_suffix})",
        test_acc=cal_cls_metrics["test_accuracy"],
        macro_f1=cal_cls_metrics["macro_f1"],
        out_png=cm_cal_path,
    )

    gradcam_path = out_dir / "gradcam_grid.png"
    print("[Grad-CAM] Merender grid 4x5 (20 sampel uji deterministik identik, NFR-ML-05)...")
    save_gradcam_grid_plot(
        model=model,
        arch=arch,
        model_version=model_version,
        test_ds=test_ds,
        eval_transform=eval_tf,
        device=eval_device,
        workspace_root=WORKSPACE_ROOT,
        out_png=gradcam_path,
        input_size=input_size,
        use_fov_crop=use_fov_crop,
        fov_threshold=fov_threshold,
        use_circular_mask=use_circular_mask,
        circular_mask_ratio=circular_mask_ratio,
        use_tta=args.use_tta,
        per_class=5,
        seed=args.seed,
    )

    print(
        f"[Benchmark CPU] Mengukur latensi aktual CPU + Auto-FOV + CircularMask + "
        f"{'TTA 2x + ' if args.use_tta else ''}Grad-CAM + PNG ({args.latency_samples} sampel)..."
    )
    latency_stats = benchmark_cpu_gradcam_latency(
        model_cpu=model,
        arch=arch,
        test_ds=test_ds,
        eval_transform=eval_tf,
        workspace_root=WORKSPACE_ROOT,
        input_size=input_size,
        use_fov_crop=use_fov_crop,
        fov_threshold=fov_threshold,
        use_circular_mask=use_circular_mask,
        circular_mask_ratio=circular_mask_ratio,
        use_tta=args.use_tta,
        num_samples=args.latency_samples,
        seed=args.seed,
    )

    ckpt_size_mb = round(ckpt_path.stat().st_size / (1024.0 * 1024.0), 2)
    total_params = sum(p.numel() for p in model.parameters())

    full_metrics: dict[str, Any] = {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "model_version": model_version,
        "architecture": arch,
        "checkpoint_path": ckpt_path.relative_to(WORKSPACE_ROOT).as_posix(),
        "checkpoint_sha256": ckpt_sha256,
        "checkpoint_size_mb": ckpt_size_mb,
        "total_parameters": total_params,
        "use_tta": bool(args.use_tta),
        "preprocessing_contract": {
            "input_size": input_size,
            "use_fov_crop": use_fov_crop,
            "fov_threshold": fov_threshold,
            "use_circular_mask": use_circular_mask,
            "circular_mask_ratio": circular_mask_ratio,
            "use_tta_2x": bool(args.use_tta),
            "dropout": dropout_val,
            "normalize_mean": list(mean_t),
            "normalize_std": list(std_t),
        },
        "best_epoch": int(ckpt_meta["best_epoch"]),
        "best_val_macro_f1": float(ckpt_meta["best_val_macro_f1"]),
        "best_val_acc": float(ckpt_meta["best_val_acc"]),
        "gold_test_metrics": cls_metrics,
        "val_calibration": val_cal_info,
        "gold_test_metrics_val_calibrated": cal_cls_metrics,
        "cpu_gradcam_latency": latency_stats,
        "artifacts": {
            "confusion_matrix_png": cm_path.relative_to(WORKSPACE_ROOT).as_posix(),
            "confusion_matrix_calibrated_png": cm_cal_path.relative_to(WORKSPACE_ROOT).as_posix(),
            "gradcam_grid_png": gradcam_path.relative_to(WORKSPACE_ROOT).as_posix(),
            "gradcam_samples_count": 20,
        },
        "evaluation_elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    if args.use_tta and no_tta_raw_metrics is not None and no_tta_cal_metrics is not None:
        full_metrics["tta_ablation"] = tta_comparison_block
        full_metrics["gold_test_metrics_no_tta"] = no_tta_raw_metrics
        full_metrics["gold_test_metrics_no_tta_val_calibrated"] = no_tta_cal_metrics

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(full_metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n--- RINGKASAN HASIL EVALUASI TEST EMAS (OIA-ODIR N=2,067) ---")
    if args.use_tta and no_tta_raw_metrics is not None:
        print(
            f"  [0] BASELINE NO-TTA (RAW ARGMAX): Acc={no_tta_raw_metrics['test_accuracy']*100:.2f}% | "
            f"Macro-F1={no_tta_raw_metrics['macro_f1']*100:.2f}% | "
            f"KAT={no_tta_raw_metrics['cataract_recall']*100:.2f}% | "
            f"DR={no_tta_raw_metrics['dr_recall']*100:.2f}% | "
            f"GLAU={no_tta_raw_metrics['glaucoma_recall']*100:.2f}% | "
            f"NORM={no_tta_raw_metrics['normal_recall']*100:.2f}% | "
            f"NORM->GLAU={no_tta_raw_metrics['key_clinical_confusions']['normal_to_glaucoma_fp']} | "
            f"DR->NORM={no_tta_raw_metrics['key_clinical_confusions']['dr_to_normal_fn']}"
        )
    print(f"  [A] MODE 1 — RAW ARGMAX{tta_suffix}:")
    print(
        f"      Test Accuracy  : {cls_metrics['test_accuracy']*100:.2f}% "
        f"(Target >=85%: {'LULUS' if cls_metrics['srs_compliance']['meets_accuracy_85'] else 'BELUM LULUS'}) | "
        f"Macro-F1: {cls_metrics['macro_f1']*100:.2f}%"
    )
    print(
        f"      Recall Kelas   : KAT={cls_metrics['cataract_recall']*100:.2f}% | "
        f"DR={cls_metrics['dr_recall']*100:.2f}% | "
        f"GLAU={cls_metrics['glaucoma_recall']*100:.2f}% (Prec={cls_metrics['per_class']['GLAUKOMA']['precision']*100:.2f}%) | "
        f"NORM={cls_metrics['normal_recall']*100:.2f}%"
    )
    print(
        f"      Confusions     : NORM->GLAU FP={cls_metrics['key_clinical_confusions']['normal_to_glaucoma_fp']} | "
        f"DR->NORM FN={cls_metrics['key_clinical_confusions']['dr_to_normal_fn']}"
    )
    print(f"  [B] MODE 2 — VAL-CALIBRATED SCREENING MULTIPLIERS (0% TEST LEAKAGE){tta_suffix}:")
    print(
        f"      Test Accuracy  : {cal_cls_metrics['test_accuracy']*100:.2f}% "
        f"(Target >=85%: {'LULUS' if cal_cls_metrics['srs_compliance']['meets_accuracy_85'] else 'BELUM LULUS'}) | "
        f"Macro-F1: {cal_cls_metrics['macro_f1']*100:.2f}%"
    )
    print(
        f"      Recall Kelas   : KAT={cal_cls_metrics['cataract_recall']*100:.2f}% | "
        f"DR={cal_cls_metrics['dr_recall']*100:.2f}% | "
        f"GLAU={cal_cls_metrics['glaucoma_recall']*100:.2f}% (Prec={cal_cls_metrics['per_class']['GLAUKOMA']['precision']*100:.2f}%) | "
        f"NORM={cal_cls_metrics['normal_recall']*100:.2f}%"
    )
    print(
        f"      Confusions     : NORM->GLAU FP={cal_cls_metrics['key_clinical_confusions']['normal_to_glaucoma_fp']} | "
        f"DR->NORM FN={cal_cls_metrics['key_clinical_confusions']['dr_to_normal_fn']}"
    )
    print(
        f"      Prob Sum Check : min={cal_cls_metrics['triage_confidence_audit']['prob_sum_min']:.6f} "
        f"max={cal_cls_metrics['triage_confidence_audit']['prob_sum_max']:.6f} | "
        f"T-4 (<0.50): Raw={cls_metrics['triage_confidence_audit']['t4_low_confidence_rate']*100:.2f}% -> "
        f"Cal={cal_cls_metrics['triage_confidence_audit']['t4_low_confidence_rate']*100:.2f}%"
    )
    print(
        f"  Latensi CPU Aktual : mean={latency_stats['mean_ms']:.1f} ms | "
        f"p95={latency_stats['p95_ms']:.1f} ms "
        f"(Target <= 5000 ms: {'LULUS' if latency_stats['meets_srs_latency_5000ms'] else 'BELUM LULUS'})"
    )
    print(f"  Ukuran Model (.pt) : {ckpt_size_mb:.2f} MB ({total_params:,d} params) | SHA256={ckpt_sha256[:16]}...")
    print(f"  Disimpan ke        : {metrics_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()
