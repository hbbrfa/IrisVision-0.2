"""Evaluate best_mobilenetv2.pt on test split, benchmark CPU latency, and export 20 Grad-CAM samples."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from gradcam import GradCAM, overlay_heatmap

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset2_balanced"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
CKPT_PATH = OUTPUT_DIR / "best_mobilenetv2.pt"
GRADCAM_DIR = OUTPUT_DIR / "gradcam_samples"


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="MobileNetV2 (From Scratch) - Test Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")

    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    class_to_idx: dict[str, int] = ckpt["class_to_idx"]
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]
    srs_names = [ckpt["srs_label_map"][c] for c in class_names]

    eval_tf = transforms.Compose([
        transforms.Resize((ckpt["input_size"], ckpt["input_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=ckpt["train_mean"], std=ckpt["train_std"]),
    ])

    test_ds = datasets.ImageFolder(DATASET_DIR / "test", transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.mobilenet_v2(weights=None, num_classes=len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    all_preds: list[int] = []
    all_targets: list[int] = []
    with torch.no_grad():
        for images, targets in test_loader:
            logits = model(images.to(device))
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(targets.tolist())

    acc = float(accuracy_score(all_targets, all_preds))
    report = classification_report(
        all_targets,
        all_preds,
        target_names=srs_names,
        output_dict=True,
        digits=4,
    )
    cm = confusion_matrix(all_targets, all_preds)
    save_confusion_matrix(cm, srs_names, OUTPUT_DIR / "confusion_matrix.png")

    # Subset without aug_* files in test (for transparency on cataract aug_ files)
    non_aug_idx = [
        i for i, (path_str, _) in enumerate(test_ds.samples)
        if not Path(path_str).name.startswith("aug_")
    ]
    non_aug_targets = [all_targets[i] for i in non_aug_idx]
    non_aug_preds = [all_preds[i] for i in non_aug_idx]
    non_aug_acc = float(accuracy_score(non_aug_targets, non_aug_preds))
    non_aug_report = classification_report(
        non_aug_targets,
        non_aug_preds,
        target_names=srs_names,
        output_dict=True,
        digits=4,
    )

    # Benchmark CPU inference + Grad-CAM on 20 samples (5 per class) - NFR-PER-01 & NFR-ML-05
    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    cpu_model = models.mobilenet_v2(weights=None, num_classes=len(class_names))
    cpu_model.load_state_dict(ckpt["model_state_dict"])
    cpu_model.eval()
    gradcam = GradCAM(cpu_model, cpu_model.features[-1])

    samples_by_class: dict[int, list[tuple[str, int]]] = {i: [] for i in range(len(class_names))}
    for path_str, label_idx in test_ds.samples:
        if len(samples_by_class[label_idx]) < 5:
            samples_by_class[label_idx].append((path_str, label_idx))

    latencies_ms: list[float] = []
    gradcam_records: list[dict[str, object]] = []

    for label_idx, items in samples_by_class.items():
        for sample_num, (path_str, _) in enumerate(items, start=1):
            img_path = Path(path_str)
            pil_img = Image.open(img_path).convert("RGB")
            tensor = eval_tf(pil_img).unsqueeze(0)

            t0 = time.perf_counter()
            cam_2d, pred_idx, logits = gradcam.generate(tensor)
            probs = torch.softmax(logits, dim=1).squeeze().tolist()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            overlay = overlay_heatmap(pil_img.resize((ckpt["input_size"], ckpt["input_size"])), cam_2d)
            out_name = f"{srs_names[label_idx]}_{sample_num:02d}_pred_{srs_names[pred_idx]}.png"
            Image.fromarray(overlay).save(GRADCAM_DIR / out_name)

            gradcam_records.append({
                "file": img_path.name,
                "true_label": srs_names[label_idx],
                "pred_label": srs_names[pred_idx],
                "confidence": round(float(probs[pred_idx]), 4),
                "cpu_latency_ms": round(elapsed_ms, 2),
                "gradcam_file": out_name,
            })

    gradcam.remove_hooks()

    metrics = {
        "model_version": ckpt["model_version"],
        "checkpoint_sha256": compute_sha256(CKPT_PATH),
        "best_epoch": ckpt["best_epoch"],
        "best_val_macro_f1": round(float(ckpt["best_val_macro_f1"]), 4),
        "best_val_acc": round(float(ckpt["best_val_acc"]), 4),
        "test_total_samples": len(all_targets),
        "test_accuracy": round(acc, 4),
        "test_classification_report": report,
        "test_confusion_matrix": cm.tolist(),
        "test_non_aug_samples": len(non_aug_targets),
        "test_non_aug_accuracy": round(non_aug_acc, 4),
        "test_non_aug_report": non_aug_report,
        "cpu_inference_plus_gradcam_latency_ms": {
            "mean": round(float(np.mean(latencies_ms)), 2),
            "max": round(float(np.max(latencies_ms)), 2),
            "min": round(float(np.min(latencies_ms)), 2),
        },
        "gradcam_samples": gradcam_records,
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Test Accuracy (all {len(all_targets)}): {acc:.4f}")
    print(f"Test Accuracy (non-aug {len(non_aug_targets)}): {non_aug_acc:.4f}")
    print(f"CPU Inference + Grad-CAM mean latency: {np.mean(latencies_ms):.2f} ms (max {np.max(latencies_ms):.2f} ms)")
    print("Per-class recall (all test):")
    for name in srs_names:
        print(f"  {name:10s}: recall={report[name]['recall']:.4f}, precision={report[name]['precision']:.4f}, f1={report[name]['f1-score']:.4f}")


if __name__ == "__main__":
    main()
