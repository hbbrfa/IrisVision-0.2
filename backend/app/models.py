"""SQLAlchemy ORM models for the 8 IrisVision AI v2.1 tables."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    CHAR,
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


JSONVariant = JSON().with_variant(JSONB(), "postgresql")
StringListVariant = JSON().with_variant(ARRAY(Text()), "postgresql")


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    nama_lengkap: Mapped[str] = mapped_column(String(100), nullable=False)
    email: Mapped[str] = mapped_column(String(254), nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(10), nullable=False)
    status: Mapped[str] = mapped_column(String(10), nullable=False, default="aktif")
    no_str: Mapped[str | None] = mapped_column(String(30), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class FaskesProfile(Base):
    __tablename__ = "faskes_profile"

    faskes_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    nama_faskes: Mapped[str] = mapped_column(String(150), nullable=False)
    jenis_faskes: Mapped[str] = mapped_column(String(15), nullable=False)
    alamat: Mapped[str | None] = mapped_column(String(255), nullable=True)
    rs_rujukan: Mapped[str | None] = mapped_column(Text, nullable=True)
    ambang_confidence: Mapped[float] = mapped_column(Numeric(3, 2), nullable=False, default=0.50)
    zona_waktu: Mapped[str] = mapped_column(String(30), nullable=False, default="Asia/Jakarta")


class Patient(Base):
    __tablename__ = "patients"

    patient_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    nama_pasien: Mapped[str] = mapped_column(String(100), nullable=False)
    no_rm: Mapped[str | None] = mapped_column(String(30), nullable=True, unique=True)
    tahun_lahir: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    jenis_kelamin: Mapped[str] = mapped_column(CHAR(1), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    screenings: Mapped[list["Screening"]] = relationship(back_populates="patient")


class Screening(Base):
    __tablename__ = "screenings"

    screening_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("patients.patient_id"), nullable=False)
    created_by: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.user_id"), nullable=False)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="draft")
    status_dm: Mapped[str] = mapped_column(String(10), nullable=False)
    lama_dm_tahun: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)
    gula_darah_mgdl: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)
    jenis_gula_darah: Mapped[str | None] = mapped_column(String(5), nullable=True)
    keluhan: Mapped[list[str]] = mapped_column(StringListVariant, nullable=False, default=list)
    catatan_petugas: Mapped[str | None] = mapped_column(String(500), nullable=True)
    triase_otomatis: Mapped[str | None] = mapped_column(String(10), nullable=True)
    alasan_triase: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    patient: Mapped["Patient"] = relationship(back_populates="screenings")
    creator: Mapped["User"] = relationship(foreign_keys=[created_by])
    images: Mapped[list["FundusImage"]] = relationship(back_populates="screening", cascade="all, delete-orphan")
    review: Mapped["DoctorReview | None"] = relationship(back_populates="screening", uselist=False)


class FundusImage(Base):
    __tablename__ = "fundus_images"
    __table_args__ = (UniqueConstraint("screening_id", "sisi_mata", name="uq_screening_sisi_mata"),)

    image_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    screening_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("screenings.screening_id"), nullable=False)
    sisi_mata: Mapped[str] = mapped_column(CHAR(2), nullable=False)
    file_path: Mapped[str] = mapped_column(String(255), nullable=False)
    sha256: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    format: Mapped[str] = mapped_column(String(4), nullable=False)
    lebar_px: Mapped[int] = mapped_column(Integer, nullable=False)
    tinggi_px: Mapped[int] = mapped_column(Integer, nullable=False)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    screening: Mapped["Screening"] = relationship(back_populates="images")
    ai_result: Mapped["AIResult | None"] = relationship(back_populates="image", uselist=False, cascade="all, delete-orphan")


class AIResult(Base):
    __tablename__ = "ai_results"

    result_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    image_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("fundus_images.image_id"), nullable=False, unique=True)
    model_version: Mapped[str] = mapped_column(String(30), nullable=False)
    kelas_prediksi: Mapped[str] = mapped_column(String(10), nullable=False)
    confidence: Mapped[float] = mapped_column(Numeric(4, 3), nullable=False)
    probabilitas: Mapped[dict[str, float]] = mapped_column(JSONVariant, nullable=False)
    heatmap_path: Mapped[str | None] = mapped_column(String(255), nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    image: Mapped["FundusImage"] = relationship(back_populates="ai_result")


class DoctorReview(Base):
    __tablename__ = "doctor_reviews"

    review_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    screening_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("screenings.screening_id"), nullable=False, unique=True)
    reviewer_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.user_id"), nullable=False)
    keputusan: Mapped[str] = mapped_column(String(10), nullable=False)
    triase_final: Mapped[str] = mapped_column(String(10), nullable=False)
    rekomendasi: Mapped[str] = mapped_column(String(20), nullable=False)
    rs_tujuan: Mapped[str | None] = mapped_column(String(150), nullable=True)
    catatan_dokter: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    screening: Mapped["Screening"] = relationship(back_populates="review")
    reviewer: Mapped["User"] = relationship(foreign_keys=[reviewer_id])


class ActivityLog(Base):
    __tablename__ = "activity_logs"

    log_id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.user_id"), nullable=True)
    kode_aksi: Mapped[str] = mapped_column(String(40), nullable=False)
    jenis_target: Mapped[str | None] = mapped_column(String(30), nullable=True)
    target_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    hasil: Mapped[str] = mapped_column(String(10), nullable=False)
    keterangan: Mapped[str | None] = mapped_column(String(255), nullable=True)
    ip_address: Mapped[str | None] = mapped_column(String(45), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    actor: Mapped["User | None"] = relationship(foreign_keys=[user_id])
