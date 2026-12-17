"""Train MobileNetV2 from scratch (weights=None) on dataset2_balanced."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset2_balanced"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

TRAIN_MEAN = [0.5773, 0.3808, 0.2381]
TRAIN_STD = [0.3007, 0.2228, 0.2011]
INPUT_SIZE = 224
SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 60
PATIENCE = 12
LR = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.05
MODEL_VERSION = "MobileNetV2-scratch-v1.0.0"

SRS_LABEL_MAP = {
    "cataract": "KATARAK",
    "diabetic_retinopathy": "DR",
    "glaucoma": "GLAUKOMA",
    "normal": "NORMAL",
}


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_dataloaders(num_workers: int = 2) -> tuple[DataLoader, DataLoader, dict[str, int]]:
    train_tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=TRAIN_MEAN, std=TRAIN_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=TRAIN_MEAN, std=TRAIN_STD),
    ])

    train_ds = datasets.ImageFolder(DATASET_DIR / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(DATASET_DIR / "val", transform=eval_tf)
    if train_ds.class_to_idx != val_ds.class_to_idx:
        raise RuntimeError("Class index mismatch between train and val splits.")

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, train_ds.class_to_idx


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, targets)
            total_loss += float(loss.item()) * images.size(0)
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(targets.cpu().tolist())

    avg_loss = total_loss / len(all_targets)
    acc = float(np.mean(np.array(all_preds) == np.array(all_targets)))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro"))
    return avg_loss, acc, macro_f1


def main() -> None:
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_loader, val_loader, class_to_idx = build_dataloaders()
    num_classes = len(class_to_idx)

    # Strictly random initialization (weights=None) — NO pretrained weights
    model = models.mobilenet_v2(weights=None, num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    config = {
        "model_version": MODEL_VERSION,
        "architecture": "mobilenet_v2",
        "pretrained": False,
        "weights": None,
        "num_classes": num_classes,
        "class_to_idx": class_to_idx,
        "srs_label_map": SRS_LABEL_MAP,
        "input_size": INPUT_SIZE,
        "train_mean": TRAIN_MEAN,
        "train_std": TRAIN_STD,
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "optimizer": "AdamW",
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "label_smoothing": LABEL_SMOOTHING,
        "scheduler": "CosineAnnealingLR",
        "device": str(device),
    }
    (OUTPUT_DIR / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    best_val_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    history: list[dict[str, float | int]] = []
    start_time = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * images.size(0)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += images.size(0)

        scheduler.step()
        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc, val_f1 = evaluate_epoch(model, val_loader, criterion, device)
        ep_sec = time.time() - ep_start

        record = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "val_macro_f1": round(val_f1, 5),
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f} ({ep_sec:.1f}s)"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            no_improve = 0
            ckpt = {
                "model_version": MODEL_VERSION,
                "architecture": "mobilenet_v2",
                "pretrained": False,
                "model_state_dict": model.state_dict(),
                "class_to_idx": class_to_idx,
                "srs_label_map": SRS_LABEL_MAP,
                "input_size": INPUT_SIZE,
                "train_mean": TRAIN_MEAN,
                "train_std": TRAIN_STD,
                "best_epoch": best_epoch,
                "best_val_macro_f1": best_val_f1,
                "best_val_acc": val_acc,
            }
            torch.save(ckpt, OUTPUT_DIR / "best_mobilenetv2.pt")
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}, val_f1={best_val_f1:.4f}).")
                break

    total_min = (time.time() - start_time) / 60.0
    (OUTPUT_DIR / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training finished in {total_min:.2f} min. Best epoch={best_epoch}, best val_macro_f1={best_val_f1:.4f}")


if __name__ == "__main__":
    main()
