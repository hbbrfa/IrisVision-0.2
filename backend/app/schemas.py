"""Pydantic v2 schemas with SRS v2.1 validation rules."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

PATIENT_NAME_RE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ\s\.,'\-]{2,100}$")
NO_RM_RE = re.compile(r"^[A-Za-z0-9\-]{1,30}$")

ALLOWED_KELUHAN = {
    "kabur_bertahap",
    "turun_mendadak",
    "nyeri_mata",
    "mata_merah",
    "kilatan_tirai",
    "floaters",
    "tidak_ada",
}


def validate_password_strength(value: str) -> str:
    if len(value) < 8:
        raise ValueError("Kata sandi minimal 8 karakter.")
    if not re.search(r"[A-Za-z]", value) or not re.search(r"\d", value):
        raise ValueError("Kata sandi harus mengandung kombinasi huruf dan angka.")
    return value


class SetupRequest(BaseModel):
    nama_faskes: str = Field(..., min_length=2, max_length=150)
    jenis_faskes: Literal["rumah_sakit", "klinik", "puskesmas"]
    alamat: str | None = Field(default=None, max_length=255)
    nama_admin: str = Field(..., min_length=2, max_length=100)
    email: EmailStr
    password: str
    konfirmasi_password: str

    @field_validator("password")
    @classmethod
    def check_pwd(cls, v: str) -> str:
        return validate_password_strength(v)

    @field_validator("konfirmasi_password")
    @classmethod
    def check_confirm(cls, v: str, info) -> str:
        if "password" in info.data and v != info.data["password"]:
            raise ValueError("Konfirmasi kata sandi tidak cocok.")
        return v


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    user_id: uuid.UUID
    nama_lengkap: str
    email: str
    role: str
    status: str
    no_str: str | None = None
    created_at: datetime


class UpdateProfileRequest(BaseModel):
    nama_lengkap: str = Field(..., min_length=2, max_length=100)
    no_str: str | None = Field(default=None, max_length=30)


class ChangePasswordRequest(BaseModel):
    password_lama: str = Field(..., min_length=1)
    password_baru: str
    konfirmasi_password: str

    @field_validator("password_baru")
    @classmethod
    def check_pwd(cls, v: str) -> str:
        return validate_password_strength(v)

    @field_validator("konfirmasi_password")
    @classmethod
    def check_confirm(cls, v: str, info) -> str:
        if "password_baru" in info.data and v != info.data["password_baru"]:
            raise ValueError("Konfirmasi kata sandi baru tidak cocok.")
        return v


class AdminCreateUserRequest(BaseModel):
    nama_lengkap: str = Field(..., min_length=2, max_length=100)
    email: EmailStr
    role: Literal["admin", "petugas", "dokter"]
    password_sementara: str
    no_str: str | None = Field(default=None, max_length=30)

    @field_validator("password_sementara")
    @classmethod
    def check_pwd(cls, v: str) -> str:
        return validate_password_strength(v)


class AdminUpdateUserRequest(BaseModel):
    nama_lengkap: str | None = Field(default=None, min_length=2, max_length=100)
    role: Literal["admin", "petugas", "dokter"] | None = None
    status: Literal["aktif", "nonaktif"] | None = None
    password_baru: str | None = None
    no_str: str | None = Field(default=None, max_length=30)

    @field_validator("password_baru")
    @classmethod
    def check_pwd(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return validate_password_strength(v)


class FaskesPublicOut(BaseModel):
    setup_required: bool
    nama_faskes: str | None = None
    jenis_faskes: str | None = None
    zona_waktu: str = "Asia/Jakarta"


class FaskesOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    faskes_id: uuid.UUID
    nama_faskes: str
    jenis_faskes: str
    alamat: str | None = None
    rs_rujukan: str | None = None
    ambang_confidence: float
    zona_waktu: str


class FaskesUpdateRequest(BaseModel):
    nama_faskes: str = Field(..., min_length=2, max_length=150)
    jenis_faskes: Literal["rumah_sakit", "klinik", "puskesmas"]
    alamat: str | None = Field(default=None, max_length=255)
    rs_rujukan: str | None = None
    ambang_confidence: float = Field(default=0.50, ge=0.30, le=0.90)
    zona_waktu: Literal["Asia/Jakarta", "Asia/Makassar", "Asia/Jayapura"] = "Asia/Jakarta"


class PatientSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    patient_id: uuid.UUID
    nama_pasien: str
    no_rm: str | None = None
    tahun_lahir: int
    jenis_kelamin: str
    last_screening_date: datetime | None = None
    last_screening_level: str | None = None


class ScreeningCreateUpdateRequest(BaseModel):
    patient_id: uuid.UUID | None = None
    nama_pasien: str | None = None
    no_rm: str | None = None
    tahun_lahir: int | None = None
    jenis_kelamin: Literal["L", "P"] | None = None
    force_new_patient: bool = False

    status_dm: Literal["ya", "tidak", "tidak_tahu"]
    lama_dm_tahun: int | None = Field(default=None, ge=0, le=100)
    gula_darah_mgdl: int | None = Field(default=None, ge=20, le=1000)
    jenis_gula_darah: Literal["GDS", "GDP"] | None = None
    keluhan: list[str] = Field(default_factory=list)
    catatan_petugas: str | None = Field(default=None, max_length=500)

    @field_validator("nama_pasien")
    @classmethod
    def check_nama_pasien(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = " ".join(v.strip().split())
        if not PATIENT_NAME_RE.match(cleaned):
            raise ValueError(
                "Nama pasien wajib 2-100 karakter (huruf, spasi, titik, koma, apostrof, tanda hubung; tanpa angka)."
            )
        return cleaned

    @field_validator("no_rm")
    @classmethod
    def check_no_rm(cls, v: str | None) -> str | None:
        if v is None or v.strip() == "":
            return None
        cleaned = v.strip()
        if not NO_RM_RE.match(cleaned):
            raise ValueError("No. RM maksimal 30 karakter (huruf, angka, tanda hubung).")
        return cleaned

    @field_validator("tahun_lahir")
    @classmethod
    def check_tahun_lahir(cls, v: int | None) -> int | None:
        if v is None:
            return None
        current_year = datetime.now(timezone.utc).year
        if v < 1900 or v > current_year:
            raise ValueError(f"Tahun lahir harus antara 1900 dan {current_year}.")
        return v

    @field_validator("keluhan")
    @classmethod
    def check_keluhan(cls, v: list[str]) -> list[str]:
        for item in v:
            if item not in ALLOWED_KELUHAN:
                raise ValueError(f"Kode keluhan tidak valid: {item}")
        if "tidak_ada" in v and len(v) > 1:
            return ["tidak_ada"]
        return list(dict.fromkeys(v))


class AIResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    result_id: uuid.UUID
    model_version: str
    kelas_prediksi: str
    confidence: float
    probabilitas: dict[str, float]
    heatmap_path: str | None = None
    latency_ms: int | None = None
    created_at: datetime


class FundusImageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    image_id: uuid.UUID
    sisi_mata: str
    sha256: str
    format: str
    lebar_px: int
    tinggi_px: int
    uploaded_at: datetime
    low_resolution_warning: bool = False
    ai_result: AIResultOut | None = None


class DoctorReviewRequest(BaseModel):
    keputusan: Literal["setuju", "ubah"]
    triase_final: Literal["rendah", "sedang", "darurat"]
    rekomendasi: Literal["pantau_rutin", "rujuk_terjadwal", "rujuk_segera"]
    rs_tujuan: str | None = Field(default=None, max_length=150)
    catatan_dokter: str | None = Field(default=None, max_length=1000)


class DoctorReviewOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    review_id: uuid.UUID
    reviewer_id: uuid.UUID
    reviewer_nama: str | None = None
    reviewer_no_str: str | None = None
    keputusan: str
    triase_final: str
    rekomendasi: str
    rs_tujuan: str | None = None
    catatan_dokter: str | None = None
    reviewed_at: datetime
    updated_at: datetime | None = None


class ActivityLogOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    log_id: uuid.UUID
    user_id: uuid.UUID | None = None
    actor_name: str | None = None
    kode_aksi: str
    jenis_target: str | None = None
    target_id: uuid.UUID | None = None
    hasil: str
    keterangan: str | None = None
    ip_address: str | None = None
    created_at: datetime
