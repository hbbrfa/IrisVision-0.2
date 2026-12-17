"""Image validation, EXIF stripping, SHA-256 hashing, and local non-public storage."""

from __future__ import annotations

import hashlib
import io
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException, status
from PIL import Image, ImageOps

from ..config import settings


@dataclass(frozen=True)
class SavedFundusImage:
    relative_path: str
    sha256: str
    format: str  # JPEG | PNG
    width: int
    height: int
    low_resolution_warning: bool


def detect_image_format_magic(data: bytes) -> str | None:
    """Verify file type using magic bytes (FR-IMG-03), ignoring filename extension."""
    if len(data) >= 3 and data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if len(data) >= 8 and data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    return None


def validate_and_save_fundus_image(
    raw_bytes: bytes,
    screening_id: uuid.UUID,
    sisi_mata: str,
) -> SavedFundusImage:
    # FR-IMG-01: Max 10 MB -> HTTP 413
    if len(raw_bytes) > settings.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Ukuran berkas melebihi batas maksimal 10 MB.",
        )

    # FR-IMG-01 / FR-IMG-03: Magic bytes JPEG/PNG -> HTTP 415
    detected_fmt = detect_image_format_magic(raw_bytes)
    if detected_fmt not in ("JPEG", "PNG"):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Format berkas tidak didukung. Unggah foto fundus berformat JPEG atau PNG yang valid.",
        )

    # Decode image and strip EXIF metadata (FR-IMG-04)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            img_transposed = ImageOps.exif_transpose(img)
            rgb_img = img_transposed.convert("RGB")
            width, height = rgb_img.size
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Berkas gambar rusak atau tidak dapat dibaca.",
        ) from exc

    clean_buf = io.BytesIO()
    if detected_fmt == "JPEG":
        rgb_img.save(clean_buf, format="JPEG", quality=95)
        ext = "jpg"
    else:
        rgb_img.save(clean_buf, format="PNG")
        ext = "png"

    clean_bytes = clean_buf.getvalue()
    sha256_hex = hashlib.sha256(clean_bytes).hexdigest()

    fundus_dir = settings.STORAGE_DIR / "fundus" / str(screening_id)
    fundus_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{sisi_mata}_{uuid.uuid4().hex[:12]}.{ext}"
    abs_path = fundus_dir / filename
    abs_path.write_bytes(clean_bytes)

    rel_path = f"fundus/{screening_id}/{filename}"
    low_res = min(width, height) < settings.MIN_RECOMMENDED_PX

    return SavedFundusImage(
        relative_path=rel_path,
        sha256=sha256_hex,
        format=detected_fmt,
        width=width,
        height=height,
        low_resolution_warning=low_res,
    )


def resolve_storage_path(relative_path: str) -> Path:
    base = settings.STORAGE_DIR.resolve()
    target = (base / relative_path).resolve()
    if not str(target).startswith(str(base)):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Path berkas tidak valid.")
    return target
