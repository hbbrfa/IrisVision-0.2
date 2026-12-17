"""MobileNetV2 (from scratch, weights=None) + Grad-CAM inference service."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..config import settings

try:
    import torch
    import torch.nn.functional as F
    from torchvision import models, transforms

    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False

DEFAULT_CLASS_TO_IDX = {
    "cataract": 0,
    "diabetic_retinopathy": 1,
    "glaucoma": 2,
    "normal": 3,
}
DEFAULT_SRS_LABEL_MAP = {
    "cataract": "KATARAK",
    "diabetic_retinopathy": "DR",
    "glaucoma": "GLAUKOMA",
    "normal": "NORMAL",
}
DEFAULT_MEAN = [0.5773, 0.3808, 0.2381]
DEFAULT_STD = [0.3007, 0.2228, 0.2011]
DEFAULT_INPUT_SIZE = 224


@dataclass(frozen=True)
class InferenceOutput:
    model_version: str
    kelas_prediksi: str
    confidence: float
    probabilitas: dict[str, float]
    heatmap_path: str
    latency_ms: int


class _GradCAM:
    def __init__(self, model, target_layer) -> None:
        self.model = model
        self.activations = None
        self.gradients = None
        self._handles = [
            target_layer.register_forward_hook(self._on_forward),
            target_layer.register_full_backward_hook(self._on_backward),
        ]

    def _on_forward(self, _m, _inp, out) -> None:
        self.activations = out.detach()

    def _on_backward(self, _m, _grad_in, grad_out) -> None:
        self.gradients = grad_out[0].detach()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(self, tensor):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(tensor)
        pred_idx = int(logits.argmax(dim=1).item())
        logits[:, pred_idx].sum().backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=tensor.shape[2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
        cmin, cmax = float(cam_np.min()), float(cam_np.max())
        if cmax - cmin > 1e-8:
            cam_np = (cam_np - cmin) / (cmax - cmin)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)
        return cam_np, pred_idx, logits.detach()


class MobileNetV2InferenceService:
    """Thread-safe singleton loader & runner for MobileNetV2 + Grad-CAM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._model = None
        self._model_version = "MobileNetV2-scratch-v1.0.0"
        self._idx_to_srs: dict[int, str] = {}
        self._transform = None
        self._input_size = DEFAULT_INPUT_SIZE
        self._device = "cpu"

    def is_ready(self) -> bool:
        return TORCH_AVAILABLE and settings.MODEL_PATH.exists()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            if not TORCH_AVAILABLE:
                raise RuntimeError("PyTorch tidak tersedia di server.")
            if not settings.MODEL_PATH.exists():
                raise RuntimeError(f"Berkas model AI tidak ditemukan: {settings.MODEL_PATH}")

            ckpt = torch.load(settings.MODEL_PATH, map_location="cpu", weights_only=False)
            class_to_idx = ckpt.get("class_to_idx", DEFAULT_CLASS_TO_IDX)
            srs_map = ckpt.get("srs_label_map", DEFAULT_SRS_LABEL_MAP)
            self._idx_to_srs = {idx: srs_map[cls_name] for cls_name, idx in class_to_idx.items()}
            self._model_version = str(ckpt.get("model_version", "MobileNetV2-scratch-v1.0.0"))
            self._input_size = int(ckpt.get("input_size", DEFAULT_INPUT_SIZE))
            mean = ckpt.get("train_mean", DEFAULT_MEAN)
            std = ckpt.get("train_std", DEFAULT_STD)

            model = models.mobilenet_v2(weights=None, num_classes=len(class_to_idx))
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()

            self._model = model
            self._transform = transforms.Compose([
                transforms.Resize((self._input_size, self._input_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ])
            self._loaded = True

    def predict_and_explain(
        self,
        image_path: Path,
        screening_id: uuid.UUID,
        sisi_mata: str,
    ) -> InferenceOutput:
        self._ensure_loaded()
        t0 = time.perf_counter()

        pil_img = Image.open(image_path).convert("RGB")
        tensor = self._transform(pil_img).unsqueeze(0)

        with self._lock:
            gradcam = _GradCAM(self._model, self._model.features[-1])
            try:
                cam_2d, pred_idx, logits = gradcam.generate(tensor)
            finally:
                gradcam.remove()

        probs_t = torch.softmax(logits, dim=1).squeeze().tolist()
        prob_dict = {
            self._idx_to_srs[i]: round(float(probs_t[i]), 4)
            for i in range(len(probs_t))
        }
        pred_label = self._idx_to_srs[pred_idx]
        confidence = round(float(probs_t[pred_idx]), 3)

        # Save Grad-CAM overlay PNG
        img_resized = np.array(pil_img.resize((self._input_size, self._input_size)), dtype=np.uint8)
        cam_resized = cv2.resize(cam_2d, (self._input_size, self._input_size), interpolation=cv2.INTER_LINEAR)
        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        blended = cv2.addWeighted(img_resized, 0.55, heatmap_rgb, 0.45, 0.0)

        heatmap_dir = settings.STORAGE_DIR / "heatmaps" / str(screening_id)
        heatmap_dir.mkdir(parents=True, exist_ok=True)
        heatmap_filename = f"{sisi_mata}_gradcam_{uuid.uuid4().hex[:10]}.png"
        heatmap_abs = heatmap_dir / heatmap_filename
        Image.fromarray(blended).save(heatmap_abs, format="PNG")

        latency_ms = int((time.perf_counter() - t0) * 1000)

        return InferenceOutput(
            model_version=self._model_version,
            kelas_prediksi=pred_label,
            confidence=confidence,
            probabilitas=prob_dict,
            heatmap_path=f"heatmaps/{screening_id}/{heatmap_filename}",
            latency_ms=latency_ms,
        )


ai_service = MobileNetV2InferenceService()
