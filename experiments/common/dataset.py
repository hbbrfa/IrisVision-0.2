"""Modul Dataset & Transformasi PyTorch berbasis Manifest untuk IrisVision AI.

Modul ini membaca ``experiments/common/dataset_manifest.csv`` secara *read-only*
dan melakukan prapemrosesan citra fundus retina secara *on-the-fly* di memori:
1. Komposisi kanal Alpha (``RGBA -> RGB``) di atas latar belakang hitam
   ``(0, 0, 0)`` untuk berkas PNG transparan (seperti ``FD3611``).
2. Pemotongan koordinat ``crop_bbox`` (``x1,y1,x2,y2``) untuk membuang kotak
   putih anonimisasi pada citra klinis ``CSDI-main`` tanpa menyentuh file asli.
3. Pemotongan otomatis lingkaran FOV retina (``auto_crop_fundus_fov``) beserta
   *center square-padding* ``1:1`` yang tahan terhadap bintik noise tepi.
4. Masker lingkaran FOV seragam (``apply_circular_fov_mask``, Iterasi v2.2) untuk
   mengeliminasi artefak cincin/batas tepi antar-dataset (*edge shortcut* pada
   Grad-CAM ``KATARAK``) sebelum resize ke ``384x384``.
5. Subsampling *in-memory* deterministik pada ``EyePACS-AIROGS RG`` di split
   ``train`` (tanpa mengubah berkas ``dataset_manifest.csv``) serta augmentasi
   ramah katarak & mikroaneurisma (100% tanpa ``GaussianBlur``).
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# =============================================================================
# KONSTANTA KONTRAK MODEL, AUTO-FOV CROPPING, CIRCULAR MASK, & NORMALISASI
# =============================================================================
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
DEFAULT_INPUT_SIZE: int = 224
V21_INPUT_SIZE: int = 320
V22_INPUT_SIZE: int = 384
DEFAULT_FOV_THRESHOLD: int = 12
DEFAULT_FOV_MIN_LINE_FRAC: float = 0.015
DEFAULT_FOV_MIN_AREA_FRAC: float = 0.30
DEFAULT_CIRCULAR_MASK_RATIO: float = 0.96

CANONICAL_CLASS_TO_IDX: dict[str, int] = {
    "cataract": 0,
    "diabetic_retinopathy": 1,
    "glaucoma": 2,
    "normal": 3,
}
CANONICAL_SRS_LABEL_MAP: dict[str, str] = {
    "cataract": "KATARAK",
    "diabetic_retinopathy": "DR",
    "glaucoma": "GLAUKOMA",
    "normal": "NORMAL",
}
IDX_TO_CLASS_NAME: dict[int, str] = {v: k for k, v in CANONICAL_CLASS_TO_IDX.items()}
IDX_TO_SRS_LABEL: dict[int, str] = {
    idx: CANONICAL_SRS_LABEL_MAP[cls_name]
    for cls_name, idx in CANONICAL_CLASS_TO_IDX.items()
}


@dataclass(frozen=True)
class ManifestRecord:
    """Representasi bertipe kuat (*strongly-typed*) untuk satu baris manifest CSV."""

    filepath: str
    split: str
    class_name: str
    class_idx: int
    srs_label: str
    source_dataset: str
    source_subset: str
    patient_id: str
    eye_side: str
    crop_bbox: tuple[int, int, int, int] | None
    needs_alpha_composite: bool


def parse_crop_bbox(raw_bbox: str) -> tuple[int, int, int, int] | None:
    """Mengurai string koordinat ``"x1,y1,x2,y2"`` dari CSV menjadi tuple integer.

    Tujuan:
        Mengonversi teks ``crop_bbox`` pada manifest menjadi koordinat piksel
        siap pakai untuk ``PIL.Image.Image.crop()``.
    Cara Kerja:
        Memeriksa apakah string kosong; jika terisi, memecah berdasarkan koma,
        mengonversi ke 4 bilangan bulat, dan memvalidasi ``x2 > x1`` serta
        ``y2 > y1``.
    Alasan Pentingnya di Deep Learning:
        Memvalidasi bounding box sejak tahap inisialisasi Dataset mencegah crash
        di tengah epoch pelatihan GPU akibat format string yang tidak valid.
    Parameter:
        raw_bbox (str): Nilai kolom ``crop_bbox`` dari CSV (mis. ``"539,82,2197,1741"``).
    Return:
        tuple[int, int, int, int] | None: ``(x1, y1, x2, y2)`` atau ``None`` bila kosong.
    """
    cleaned = (raw_bbox or "").strip()
    if not cleaned:
        return None
    parts = [p.strip() for p in cleaned.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Format crop_bbox tidak valid (harus 4 angka): {raw_bbox!r}")
    x1, y1, x2, y2 = (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Koordinat crop_bbox terbalik/kosong: {raw_bbox!r}")
    return (x1, y1, x2, y2)


def detect_fundus_fov_bbox(
    img: Image.Image,
    threshold: int = DEFAULT_FOV_THRESHOLD,
    min_line_frac: float = DEFAULT_FOV_MIN_LINE_FRAC,
    min_area_frac: float = DEFAULT_FOV_MIN_AREA_FRAC,
) -> tuple[int, int, int, int] | None:
    """Mendeteksi kotak pembatas (*bounding box*) lingkaran FOV retina yang tahan noise tepi.

    Tujuan:
        Menemukan batas kiri, atas, kanan, dan bawah lingkaran *Field of View*
        (FOV) retina untuk membuang bilah hitam lebar pada foto persegi panjang
        (mis. ``OIA-ODIR`` ``2592x1728``) tanpa tertipu oleh 1–2 piksel debu/artefak
        kompresi JPEG terang di pinggir kanvas hitam.
    Cara Kerja:
        1. Mengonversi citra ke skala keabuan (``"L"``) dan membuat masker biner
           ``grayscale > threshold`` (default ``12``).
        2. Menghitung proyeksi jumlah piksel aktif per kolom dan per baris:
           suatu kolom dinyatakan bagian dari FOV retina hanya bila memiliki
           minimal ``>= min_line_frac * tinggi`` (``1.5%``) piksel terang, dan
           suatu baris dinyatakan aktif bila memiliki ``>= min_line_frac * lebar``
           piksel terang.
        3. Memeriksa *fallback guard*: jika tidak ditemukan baris/kolom aktif
           atau luas bbox ``< min_area_frac`` (``30%``) dari luas gambar asli
           (mis. foto katarak sangat gelap), mengembalikan ``None``.
    Alasan Pentingnya di Deep Learning:
        Deteksi naif berbasis ``Image.getbbox()`` piksel tunggal gagal memotong
        bilah hitam apabila terdapat satu titik *hot-pixel* atau noise JPEG di
        sudut gambar. Proyeksi fraksi baris/kolom ``1.5%`` kebal terhadap bintik
        noise tepi sekaligus akurat menangkap tepi lengkung bola mata.
    Parameter:
        img (Image.Image): Citra Pillow RGB bersih (pasca komposisi alpha & ``crop_bbox``).
        threshold (int): Ambang intensitas grayscale latar hitam (default ``12``).
        min_line_frac (float): Proporsi minimum piksel aktif per baris/kolom (default ``0.015``).
        min_area_frac (float): Proporsi luas minimum bbox valid terhadap gambar (default ``0.30``).
    Return:
        tuple[int, int, int, int] | None: ``(x1, y1, x2, y2)`` atau ``None`` jika fallback aktif.
    """
    w, h = img.size
    if w <= 0 or h <= 0:
        return None

    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    mask = gray > threshold

    min_col_pixels = max(1, int(math.ceil(min_line_frac * h)))
    min_row_pixels = max(1, int(math.ceil(min_line_frac * w)))

    active_xs = np.flatnonzero(mask.sum(axis=0) >= min_col_pixels)
    active_ys = np.flatnonzero(mask.sum(axis=1) >= min_row_pixels)
    if active_xs.size == 0 or active_ys.size == 0:
        return None

    x1 = int(active_xs[0])
    x2 = int(active_xs[-1]) + 1
    y1 = int(active_ys[0])
    y2 = int(active_ys[-1]) + 1

    bbox_area = (x2 - x1) * (y2 - y1)
    if bbox_area < min_area_frac * float(w * h):
        return None
    return (x1, y1, x2, y2)


def auto_crop_fundus_fov(
    img: Image.Image,
    threshold: int = DEFAULT_FOV_THRESHOLD,
) -> Image.Image:
    """Memotong bilah hitam di luar lingkaran FOV retina & mem-padding ke persegi ``1:1``.

    Tujuan:
        Menghilangkan ~45% ruang hitam mati di sisi kiri-kanan citra fundus
        persegi panjang (``3:2`` / ``4:3``) dan menjaga rasio aspek anatomis
        ``1:1`` sebelum citra di-resize ke resolusi CNN (``320x320`` / ``384x384``).
    Cara Kerja:
        1. Mendeteksi koordinat FOV tahan-noise lewat ``detect_fundus_fov_bbox()``.
        2. Bila bbox valid (luas ``>= 30%`` gambar), memotong citra ke ``bbox``;
           bila kurang dari ``30%``, mempertahankan citra penuh (*fallback guard*).
        3. Menempatkan hasil potong tepat di tengah kanvas persegi hitam ``(0, 0, 0)``
           berukuran ``max(cw, ch) x max(cw, ch)`` (*center square-padding*).
    Alasan Pentingnya di Deep Learning:
        Me-resize citra ``2592x1728`` langsung ke persegi tanpa memotong bilah
        hitam akan menekan cakram optik secara horizontal sebesar ``33%``
        (merusak fitur rasio *vertical Cup-to-Disc* pada ``GLAUKOMA``) dan
        menyusutkan mikroaneurisma ``DR`` ringan hingga di bawah ``1 piksel``.
    Parameter:
        img (Image.Image): Citra Pillow RGB bersih.
        threshold (int): Ambang intensitas grayscale latar hitam (default ``12``).
    Return:
        Image.Image: Citra RGB persegi ``1:1`` yang terpusat pada lingkaran retina.
    """
    rgb_img = img if img.mode == "RGB" else img.convert("RGB")
    fov_bbox = detect_fundus_fov_bbox(rgb_img, threshold=threshold)
    cropped = rgb_img.crop(fov_bbox) if fov_bbox is not None else rgb_img

    cw, ch = cropped.size
    if cw == ch:
        return cropped

    side = max(cw, ch)
    square_canvas = Image.new("RGB", (side, side), (0, 0, 0))
    offset_x = (side - cw) // 2
    offset_y = (side - ch) // 2
    square_canvas.paste(cropped, (offset_x, offset_y))
    return square_canvas


def apply_circular_fov_mask(
    img: Image.Image,
    radius_ratio: float = DEFAULT_CIRCULAR_MASK_RATIO,
) -> Image.Image:
    """Menghitamkan piksel di luar lingkaran terpusat berjari-jari ``radius_ratio * (side / 2)``.

    Tujuan:
        Menyeragamkan batas tepi lingkaran FOV pada seluruh sumber dataset
        (``OIA-ODIR``, ``CSDI-main``, ``FD3611``, ``EyePACS-AIROGS``, ``Kaggle``)
        setelah ``auto_crop_fundus_fov()`` dan tepat sebelum ``Resize((384, 384))``.
    Cara Kerja:
        1. Menghitung titik pusat kanvas ``(cx, cy) = ((w - 1) / 2, (h - 1) / 2)``
           dan jari-jari lingkaran ``r = radius_ratio * (min(w, h) / 2)``
           (default ``radius_ratio = 0.96``, memangkas ``4%`` pita transisi paling luar).
        2. Menggambar masker biner lingkaran bertipe ``"L"`` di level C menggunakan
           ``PIL.ImageDraw.Draw.ellipse()`` dan mengompositkannya di atas latar
           hitam murni ``(0, 0, 0)``.
    Alasan Pentingnya di Deep Learning:
        Pada audit visual Grad-CAM Iterasi v2.1, sebagian prediksi ``KATARAK``
        (seperti ``2254_right.jpg`` dan ``2278_left.jpg``) menunjukkan konsentrasi
        aktivasi di sepanjang cincin batas tepi lingkaran FOV (*edge/vignette
        shortcut*) akibat perbedaan profil kamera antara ``CSDI`` dan ``OIA-ODIR``.
        Memangkas ``4%`` tepi terluar secara melingkar memaksa CNN membaca kabut
        media lensa & pembuluh darah di bagian dalam retina, bukan bentuk tepi aperture.
    Parameter:
        img (Image.Image): Citra RGB persegi ``1:1`` (keluaran ``auto_crop_fundus_fov``).
        radius_ratio (float): Proporsi jari-jari masker terhadap setengah sisi
            persegi dalam rentang ``(0.5, 1.0]`` (default ``0.96``).
    Return:
        Image.Image: Citra RGB persegi dengan seluruh area di luar lingkaran
        bernilai hitam murni ``(0, 0, 0)``.
    """
    if not (0.50 < float(radius_ratio) <= 1.0):
        raise ValueError(f"radius_ratio harus berada pada (0.50, 1.0], diterima: {radius_ratio}")

    rgb_img = img if img.mode == "RGB" else img.convert("RGB")
    w, h = rgb_img.size
    if w <= 2 or h <= 2:
        return rgb_img

    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    radius = float(radius_ratio) * (min(w, h) / 2.0)

    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=255)

    black_bg = Image.new("RGB", (w, h), (0, 0, 0))
    return Image.composite(rgb_img, black_bg, mask)


def load_clean_fundus_rgb(
    img_path: Path,
    needs_alpha_composite: bool = False,
    crop_bbox: tuple[int, int, int, int] | None = None,
    use_fov_crop: bool = False,
    fov_threshold: int = DEFAULT_FOV_THRESHOLD,
    use_circular_mask: bool = False,
    circular_mask_ratio: float = DEFAULT_CIRCULAR_MASK_RATIO,
) -> Image.Image:
    """Membuka citra fundus secara aman menjadi ``PIL.Image`` RGB bersih (on-the-fly).

    Tujuan:
        Menyatukan logika prapemrosesan level-piksel sebelum transformasi tensor
        agar 100% identik antara tahap pelatihan (``train.py``) dan tahap evaluasi /
        visualisasi Grad-CAM (``evaluate.py``) sesuai mandat ``FR-AI-02``.
    Cara Kerja:
        1. Membuka berkas gambar dari disk dalam blok ``with Image.open(...)``.
        2. Bila ``needs_alpha_composite`` bernilai ``True`` atau gambar memiliki
           kanal transparansi (``RGBA``/``LA``/``P`` transparan), citra ditempel
           di atas kanvas hitam ``(0, 0, 0, 255)`` sebelum dikonversi ke ``RGB``.
        3. Bila ``crop_bbox`` tersedia, koordinat dipotong terlebih dahulu untuk
           membuang kotak putih anonimisasi ``CSDI-main``.
        4. Bila ``use_fov_crop=True``, menjalankan ``auto_crop_fundus_fov()``
           untuk memotong bilah hitam tepi dan menjaga rasio persegi ``1:1``.
        5. Bila ``use_circular_mask=True`` (Iterasi v2.2), menjalankan
           ``apply_circular_fov_mask()`` untuk menyeragamkan cincin tepi FOV.
    Parameter:
        img_path (Path): Path absolut menuju berkas citra di dalam ``datasets/``.
        needs_alpha_composite (bool): Flag dari kolom ``needs_alpha_composite`` CSV.
        crop_bbox (tuple[int, int, int, int] | None): Koordinat potong opsional.
        use_fov_crop (bool): Aktifkan Auto-FOV tight crop + square pad (default ``False``).
        fov_threshold (int): Ambang grayscale deteksi FOV (default ``12``).
        use_circular_mask (bool): Aktifkan masker lingkaran FOV (default ``False``).
        circular_mask_ratio (float): Rasio jari-jari masker lingkaran (default ``0.96``).
    Return:
        Image.Image: Citra Pillow dalam mode ``RGB`` yang siap ditransformasi.
    """
    with Image.open(img_path) as raw_img:
        has_alpha = (
            needs_alpha_composite
            or "A" in raw_img.mode
            or (raw_img.mode == "P" and "transparency" in raw_img.info)
        )
        if has_alpha:
            rgba = raw_img.convert("RGBA")
            black_bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            rgb_img = Image.alpha_composite(black_bg, rgba).convert("RGB")
        else:
            rgb_img = raw_img.convert("RGB")

        if crop_bbox is not None:
            w, h = rgb_img.size
            x1, y1, x2, y2 = crop_bbox
            cx1 = max(0, min(w - 1, x1))
            cy1 = max(0, min(h - 1, y1))
            cx2 = max(cx1 + 1, min(w, x2))
            cy2 = max(cy1 + 1, min(h, y2))
            rgb_img = rgb_img.crop((cx1, cy1, cx2, cy2))

        if use_fov_crop:
            rgb_img = auto_crop_fundus_fov(rgb_img, threshold=fov_threshold)

        if use_circular_mask:
            rgb_img = apply_circular_fov_mask(
                rgb_img, radius_ratio=circular_mask_ratio
            )

        return rgb_img


def subsample_airogs_rg_records(
    records: list[ManifestRecord],
    max_airogs_rg: int,
    seed: int = 42,
) -> tuple[list[ManifestRecord], dict[str, Any]]:
    """Melakukan subsampling deterministik ``EyePACS-AIROGS RG`` di memori tanpa mengubah CSV.

    Tujuan:
        Menurunkan dominasi domain kamera ``EyePACS-AIROGS`` (``512x512``) di
        dalam kelas ``GLAUKOMA`` pada split ``train`` (misal dari ``600/890``
        atau ``67.4%`` menjadi ``300/590`` atau ``50.8%``) secara seimbang ``50:50``
        antara ``EyePACS-DEV`` dan ``EyePACS-TRAIN``, tanpa menimpa berkas
        ``experiments/common/dataset_manifest.csv``.
    Cara Kerja:
        1. Memisahkan baris non-AIROGS dan baris ``EyePACS-AIROGS-light-V2`` (``RG``).
        2. Mengelompokkan ``AIROGS RG`` berdasarkan ``source_subset``
           (``EyePACS-DEV`` dan ``EyePACS-TRAIN``), mengurutkan ``filepath``, lalu
           mengacak secara deterministik memakai ``random.Random(seed)``.
        3. Mengambil ``max_airogs_rg // 2`` dari ``EyePACS-DEV`` dan sisanya dari
           ``EyePACS-TRAIN`` (dengan pelimpahan otomatis bila salah satu subset kurang).
    Alasan Pentingnya di Deep Learning:
        Pada Iterasi v2.1, porsi ``AIROGS RG`` yang mencapai ``67.4%`` dari kelas
        ``GLAUKOMA`` membuat model agak sensitif memprediksi mata ``NORMAL``
        ``OIA-ODIR`` sebagai ``GLAUKOMA`` (124 *false positive*). Menyeimbangkan
        porsi ``AIROGS`` menjadi ~50% memperkuat fokus model pada morfologi
        *optic disc* domain target ``OIA-ODIR`` sambil menjaga integritas split
        ``val`` dan ``test`` 100% tidak berubah.
    Parameter:
        records (list[ManifestRecord]): Daftar baris split ``train`` dari CSV.
        max_airogs_rg (int): Batas maksimum sampel ``AIROGS RG`` yang dipertahankan.
        seed (int): Seed pengacakan deterministik (default ``42``).
    Return:
        tuple[list[ManifestRecord], dict[str, Any]]: Daftar ``ManifestRecord``
        setelah subsampling dan ringkasan audit jumlah sebelum/sesudah.
    """
    if max_airogs_rg < 0:
        raise ValueError(f"max_airogs_rg tidak boleh negatif: {max_airogs_rg}")

    airogs_pool: list[ManifestRecord] = []
    other_records: list[ManifestRecord] = []
    for rec in records:
        if rec.source_dataset == "EyePACS-AIROGS-light-V2" and rec.class_name == "glaucoma":
            airogs_pool.append(rec)
        else:
            other_records.append(rec)

    original_count = len(airogs_pool)
    if max_airogs_rg >= original_count:
        info = {
            "enabled": True,
            "max_airogs_rg": int(max_airogs_rg),
            "original_airogs_rg": original_count,
            "kept_airogs_rg": original_count,
            "kept_by_subset": {
                "EyePACS-DEV": sum(1 for r in airogs_pool if r.source_subset == "EyePACS-DEV"),
                "EyePACS-TRAIN": sum(1 for r in airogs_pool if r.source_subset == "EyePACS-TRAIN"),
            },
        }
        return list(records), info

    dev_pool = sorted(
        [r for r in airogs_pool if r.source_subset == "EyePACS-DEV"],
        key=lambda r: r.filepath,
    )
    tr_pool = sorted(
        [r for r in airogs_pool if r.source_subset == "EyePACS-TRAIN"],
        key=lambda r: r.filepath,
    )
    misc_pool = sorted(
        [
            r
            for r in airogs_pool
            if r.source_subset not in {"EyePACS-DEV", "EyePACS-TRAIN"}
        ],
        key=lambda r: r.filepath,
    )

    random.Random(seed).shuffle(dev_pool)
    random.Random(seed + 1).shuffle(tr_pool)

    half_target = max_airogs_rg // 2
    take_dev = min(len(dev_pool), half_target)
    take_tr = min(len(tr_pool), max_airogs_rg - take_dev)
    chosen_airogs = dev_pool[:take_dev] + tr_pool[:take_tr]

    rem = max_airogs_rg - len(chosen_airogs)
    if rem > 0 and len(dev_pool) > take_dev:
        chosen_airogs.extend(dev_pool[take_dev : take_dev + rem])
        rem = max_airogs_rg - len(chosen_airogs)
    if rem > 0 and len(tr_pool) > take_tr:
        chosen_airogs.extend(tr_pool[take_tr : take_tr + rem])
        rem = max_airogs_rg - len(chosen_airogs)
    if rem > 0 and misc_pool:
        chosen_airogs.extend(misc_pool[:rem])

    chosen_set = {r.filepath for r in chosen_airogs}
    filtered_records = [
        rec
        for rec in records
        if not (
            rec.source_dataset == "EyePACS-AIROGS-light-V2"
            and rec.class_name == "glaucoma"
        )
        or (rec.filepath in chosen_set)
    ]

    info = {
        "enabled": True,
        "seed": int(seed),
        "max_airogs_rg": int(max_airogs_rg),
        "original_airogs_rg": original_count,
        "kept_airogs_rg": len(chosen_airogs),
        "dropped_airogs_rg": original_count - len(chosen_airogs),
        "kept_by_subset": {
            "EyePACS-DEV": sum(1 for r in chosen_airogs if r.source_subset == "EyePACS-DEV"),
            "EyePACS-TRAIN": sum(1 for r in chosen_airogs if r.source_subset == "EyePACS-TRAIN"),
        },
        "other_train_records_untouched": len(other_records),
    }
    return filtered_records, info


def build_fundus_transforms(
    split: str,
    input_size: int = DEFAULT_INPUT_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    aug_version: str = "v2.1",
) -> transforms.Compose:
    """Menyusun pipeline transformasi & augmentasi citra fundus ramah-katarak.

    Alasan Pentingnya di Deep Learning:
        **DILARANG menggunakan ``GaussianBlur``** pada klasifikasi penyakit
        fundus 4 kelas ini karena kekeruhan blur artifisial pada citra ``NORMAL``
        atau ``DR`` meniru ciri kabut media lensa ``KATARAK`` dan menghapus
        mikroaneurisma halus berukuran beberapa piksel.
    """
    if split == "train":
        if aug_version == "v2.0":
            return transforms.Compose(
                [
                    transforms.Resize((input_size, input_size)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=15),
                    transforms.ColorJitter(
                        brightness=0.12,
                        contrast=0.12,
                        saturation=0.08,
                    ),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=mean, std=std),
                ]
            )
        return transforms.Compose(
            [
                transforms.Resize((input_size, input_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(
                    degrees=20,
                    translate=(0.05, 0.05),
                    scale=(0.90, 1.08),
                    fill=0,
                ),
                transforms.ColorJitter(
                    brightness=0.15,
                    contrast=0.15,
                    saturation=0.10,
                    hue=0.02,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    if split in {"val", "test"}:
        return transforms.Compose(
            [
                transforms.Resize((input_size, input_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    raise ValueError(f"Split tidak dikenal: {split!r} (gunakan 'train', 'val', atau 'test').")


class FundusManifestDataset(Dataset[tuple[torch.Tensor, int]]):
    """Custom PyTorch ``Dataset`` yang membaca citra fundus berdasarkan CSV manifest."""

    def __init__(
        self,
        manifest_csv: Path,
        split: str,
        workspace_root: Path | None = None,
        transform: transforms.Compose | None = None,
        input_size: int = DEFAULT_INPUT_SIZE,
        use_fov_crop: bool = False,
        fov_threshold: int = DEFAULT_FOV_THRESHOLD,
        use_circular_mask: bool = False,
        circular_mask_ratio: float = DEFAULT_CIRCULAR_MASK_RATIO,
        max_airogs_rg: int | None = None,
        subsample_seed: int = 42,
    ) -> None:
        self.manifest_csv = manifest_csv.resolve()
        self.split = split
        self.input_size = int(input_size)
        self.use_fov_crop = bool(use_fov_crop)
        self.fov_threshold = int(fov_threshold)
        self.use_circular_mask = bool(use_circular_mask)
        self.circular_mask_ratio = float(circular_mask_ratio)
        self.workspace_root = (
            workspace_root.resolve()
            if workspace_root is not None
            else self.manifest_csv.parent.parent.parent.resolve()
        )
        self.transform = (
            transform
            if transform is not None
            else build_fundus_transforms(split, input_size=self.input_size)
        )

        records: list[ManifestRecord] = []
        with self.manifest_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["split"] != split:
                    continue
                cls_name = row["class_name"].strip()
                cls_idx = int(row["class_idx"])
                srs_lbl = row["srs_label"].strip()
                if CANONICAL_CLASS_TO_IDX.get(cls_name) != cls_idx:
                    raise ValueError(
                        f"Ketidakcocokan kontrak class_idx pada {row['filepath']}: "
                        f"{cls_name} -> {cls_idx}"
                    )
                records.append(
                    ManifestRecord(
                        filepath=row["filepath"].strip(),
                        split=split,
                        class_name=cls_name,
                        class_idx=cls_idx,
                        srs_label=srs_lbl,
                        source_dataset=row["source_dataset"].strip(),
                        source_subset=row["source_subset"].strip(),
                        patient_id=row["patient_id"].strip(),
                        eye_side=row["eye_side"].strip(),
                        crop_bbox=parse_crop_bbox(row["crop_bbox"]),
                        needs_alpha_composite=int(row["needs_alpha_composite"]) == 1,
                    )
                )

        if not records:
            raise RuntimeError(
                f"Tidak ada baris untuk split={split!r} di dalam {self.manifest_csv}"
            )

        if split == "train" and max_airogs_rg is not None:
            records, sub_info = subsample_airogs_rg_records(
                records, max_airogs_rg=int(max_airogs_rg), seed=int(subsample_seed)
            )
            self.subsample_summary: dict[str, Any] = sub_info
        else:
            self.subsample_summary = {"enabled": False}

        self.records: list[ManifestRecord] = records

    def __len__(self) -> int:
        """Mengembalikan jumlah sampel aktif pada split ini."""
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        """Memuat dan mentransformasi satu citra fundus beserta indeks kelasnya."""
        rec = self.records[index]
        img_abs_path = self.workspace_root / rec.filepath
        rgb_img = load_clean_fundus_rgb(
            img_path=img_abs_path,
            needs_alpha_composite=rec.needs_alpha_composite,
            crop_bbox=rec.crop_bbox,
            use_fov_crop=self.use_fov_crop,
            fov_threshold=self.fov_threshold,
            use_circular_mask=self.use_circular_mask,
            circular_mask_ratio=self.circular_mask_ratio,
        )
        tensor: torch.Tensor = self.transform(rgb_img)
        return tensor, rec.class_idx

    def class_counts(self) -> dict[str, int]:
        """Menghitung jumlah sampel efektif per kelas kanonik pada split ini."""
        counts = {cls_name: 0 for cls_name in CANONICAL_CLASS_TO_IDX}
        for rec in self.records:
            counts[rec.class_name] += 1
        return counts


def _seed_dataloader_worker(worker_id: int) -> None:
    """Menginisialisasi seed RNG Python & NumPy di setiap proses worker DataLoader."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_manifest_dataloader(
    dataset: FundusManifestDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 4,
    pin_memory: bool = True,
    seed: int = 42,
) -> DataLoader[tuple[torch.Tensor, int]]:
    """Membangun ``DataLoader`` PyTorch berkinerja tinggi yang aman untuk Windows + GPU."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    use_persistent = num_workers > 0
    use_pin = pin_memory and torch.cuda.is_available()

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        persistent_workers=use_persistent,
        pin_memory=use_pin,
        worker_init_fn=_seed_dataloader_worker if num_workers > 0 else None,
        generator=generator if shuffle else None,
    )
