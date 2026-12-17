"""Screening, fundus upload, AI analysis, triage, doctor review, PDF & CSV export (API-09 to API-14)."""

from __future__ import annotations

import asyncio
import csv
import io
import uuid
from datetime import datetime, time, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import case, func, select
from sqlalchemy.orm import Session, joinedload

from ..config import settings
from ..database import get_db
from ..models import (
    AIResult,
    DoctorReview,
    FaskesProfile,
    FundusImage,
    Patient,
    Screening,
    User,
)
from ..schemas import (
    AIResultOut,
    DoctorReviewOut,
    DoctorReviewRequest,
    FundusImageOut,
    ScreeningCreateUpdateRequest,
)
from ..security import get_client_ip, log_activity, require_roles
from ..services.ai_service import ai_service
from ..services.image_service import resolve_storage_path, validate_and_save_fundus_image
from ..services.pdf_service import generate_referral_pdf
from ..services.triage import EyeAIInput, TriageEngine

router = APIRouter(prefix="/api", tags=["Screenings & AI"])


def _calc_age(tahun_lahir: int) -> int:
    return max(0, datetime.now(timezone.utc).year - tahun_lahir)


def _serialize_screening_detail(s: Screening, db: Session) -> dict:
    prev_rows = db.scalars(
        select(Screening)
        .options(joinedload(Screening.review), joinedload(Screening.images).joinedload(FundusImage.ai_result))
        .where(Screening.patient_id == s.patient_id, Screening.screening_id != s.screening_id)
        .order_by(Screening.created_at.desc())
        .limit(3)
    ).unique().all()

    prev_history = []
    for pr in prev_rows:
        main_ai = None
        for img in pr.images:
            if img.ai_result:
                main_ai = f"{img.sisi_mata}: {img.ai_result.kelas_prediksi} ({float(img.ai_result.confidence)*100:.0f}%)"
                break
        prev_history.append({
            "screening_id": pr.screening_id,
            "created_at": pr.created_at,
            "status": pr.status,
            "level": pr.review.triase_final if pr.review else pr.triase_otomatis,
            "ringkasan_ai": main_ai or "-",
        })

    images_out = []
    for img in sorted(s.images, key=lambda x: x.sisi_mata):
        ai_out = None
        if img.ai_result:
            ai_out = AIResultOut(
                result_id=img.ai_result.result_id,
                model_version=img.ai_result.model_version,
                kelas_prediksi=img.ai_result.kelas_prediksi,
                confidence=float(img.ai_result.confidence),
                probabilitas=img.ai_result.probabilitas,
                heatmap_path=img.ai_result.heatmap_path,
                latency_ms=img.ai_result.latency_ms,
                created_at=img.ai_result.created_at,
            )
        images_out.append(
            FundusImageOut(
                image_id=img.image_id,
                sisi_mata=img.sisi_mata,
                sha256=img.sha256,
                format=img.format,
                lebar_px=img.lebar_px,
                tinggi_px=img.tinggi_px,
                uploaded_at=img.uploaded_at,
                low_resolution_warning=min(img.lebar_px, img.tinggi_px) < settings.MIN_RECOMMENDED_PX,
                ai_result=ai_out,
            )
        )

    review_out = None
    if s.review:
        review_out = DoctorReviewOut(
            review_id=s.review.review_id,
            reviewer_id=s.review.reviewer_id,
            reviewer_nama=s.review.reviewer.nama_lengkap if s.review.reviewer else None,
            reviewer_no_str=s.review.reviewer.no_str if s.review.reviewer else None,
            keputusan=s.review.keputusan,
            triase_final=s.review.triase_final,
            rekomendasi=s.review.rekomendasi,
            rs_tujuan=s.review.rs_tujuan,
            catatan_dokter=s.review.catatan_dokter,
            reviewed_at=s.review.reviewed_at,
            updated_at=s.review.updated_at,
        )

    return {
        "screening_id": s.screening_id,
        "status": s.status,
        "created_at": s.created_at,
        "completed_at": s.completed_at,
        "created_by_name": s.creator.nama_lengkap if s.creator else "-",
        "patient": {
            "patient_id": s.patient.patient_id,
            "nama_pasien": s.patient.nama_pasien,
            "no_rm": s.patient.no_rm,
            "tahun_lahir": s.patient.tahun_lahir,
            "usia": _calc_age(s.patient.tahun_lahir),
            "jenis_kelamin": s.patient.jenis_kelamin,
        },
        "anamnesis": {
            "status_dm": s.status_dm,
            "lama_dm_tahun": s.lama_dm_tahun,
            "gula_darah_mgdl": s.gula_darah_mgdl,
            "jenis_gula_darah": s.jenis_gula_darah,
            "keluhan": s.keluhan or [],
            "catatan_petugas": s.catatan_petugas,
        },
        "triase_otomatis": s.triase_otomatis,
        "alasan_triase": s.alasan_triase,
        "images": images_out,
        "review": review_out,
        "previous_screenings": prev_history,
    }


def _apply_screening_filters(stmt, q: str | None, triase: str | None, status_f: str | None, date_from: str | None, date_to: str | None):
    if q and q.strip():
        pat = f"%{q.strip().lower()}%"
        stmt = stmt.where(
            func.lower(Patient.nama_pasien).like(pat) | func.lower(func.coalesce(Patient.no_rm, "")).like(pat)
        )
    if triase in ("rendah", "sedang", "darurat"):
        effective_level = func.coalesce(DoctorReview.triase_final, Screening.triase_otomatis)
        stmt = stmt.where(effective_level == triase)
    if status_f in ("draft", "menunggu_dokter", "selesai"):
        stmt = stmt.where(Screening.status == status_f)
    if date_from:
        dt_from = datetime.combine(datetime.fromisoformat(date_from).date(), time.min, tzinfo=timezone.utc)
        stmt = stmt.where(Screening.created_at >= dt_from)
    if date_to:
        dt_to = datetime.combine(datetime.fromisoformat(date_to).date(), time.max, tzinfo=timezone.utc)
        stmt = stmt.where(Screening.created_at <= dt_to)
    return stmt


@router.get("/screenings")
def list_screenings(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=50),
    q: str | None = Query(default=None),
    triase: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    _user: User = Depends(require_roles("petugas", "dokter")),
    db: Session = Depends(get_db),
):
    """Priority queue & screening history (FR-HIS-01..04)."""
    status_rank = case((Screening.status == "menunggu_dokter", 0), else_=1)
    effective_level = func.coalesce(DoctorReview.triase_final, Screening.triase_otomatis)
    risk_rank = case(
        (effective_level == "darurat", 1),
        (effective_level == "sedang", 2),
        (effective_level == "rendah", 3),
        else_=4,
    )
    waiting_asc = case((Screening.status == "menunggu_dokter", Screening.created_at), else_=None)

    base_stmt = (
        select(Screening)
        .join(Patient, Screening.patient_id == Patient.patient_id)
        .outerjoin(DoctorReview, Screening.screening_id == DoctorReview.screening_id)
        .options(
            joinedload(Screening.patient),
            joinedload(Screening.creator),
            joinedload(Screening.review),
            joinedload(Screening.images).joinedload(FundusImage.ai_result),
        )
    )
    base_stmt = _apply_screening_filters(base_stmt, q, triase, status_filter, date_from, date_to)
    ordered_stmt = base_stmt.order_by(
        status_rank.asc(),
        risk_rank.asc(),
        waiting_asc.asc(),
        Screening.created_at.desc(),
    )

    count_stmt = (
        select(func.count(Screening.screening_id))
        .join(Patient, Screening.patient_id == Patient.patient_id)
        .outerjoin(DoctorReview, Screening.screening_id == DoctorReview.screening_id)
    )
    count_stmt = _apply_screening_filters(count_stmt, q, triase, status_filter, date_from, date_to)
    total = db.scalar(count_stmt) or 0

    rows = db.scalars(ordered_stmt.offset((page - 1) * page_size).limit(page_size)).unique().all()

    items = []
    for s in rows:
        eyes_summary = []
        for img in sorted(s.images, key=lambda x: x.sisi_mata):
            eyes_summary.append({
                "sisi_mata": img.sisi_mata,
                "kelas_prediksi": img.ai_result.kelas_prediksi if img.ai_result else None,
                "confidence": float(img.ai_result.confidence) if img.ai_result else None,
            })
        items.append({
            "screening_id": s.screening_id,
            "created_at": s.created_at,
            "nama_pasien": s.patient.nama_pasien,
            "no_rm": s.patient.no_rm,
            "status": s.status,
            "triase_otomatis": s.triase_otomatis,
            "triase_final": s.review.triase_final if s.review else None,
            "level_risiko": s.review.triase_final if s.review else s.triase_otomatis,
            "pembuat": s.creator.nama_lengkap if s.creator else "-",
            "eyes": eyes_summary,
        })

    # Summary cards from real data (FR-HIS-04)
    menunggu_count = db.scalar(
        select(func.count()).select_from(Screening).where(Screening.status == "menunggu_dokter")
    ) or 0
    darurat_count = db.scalar(
        select(func.count())
        .select_from(Screening)
        .where(Screening.status == "menunggu_dokter", Screening.triase_otomatis == "darurat")
    ) or 0
    today_start = datetime.combine(datetime.now(timezone.utc).date(), time.min, tzinfo=timezone.utc)
    selesai_today = db.scalar(
        select(func.count())
        .select_from(Screening)
        .where(Screening.status == "selesai", Screening.completed_at >= today_start)
    ) or 0

    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "summary": {
            "menunggu_dokter": menunggu_count,
            "darurat_menunggu": darurat_count,
            "selesai_hari_ini": selesai_today,
        },
    }


@router.get("/screenings/export.csv")
def export_screenings_csv(
    request: Request,
    q: str | None = Query(default=None),
    triase: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    dokter: User = Depends(require_roles("dokter")),
    db: Session = Depends(get_db),
):
    """Export filtered screenings to UTF-8 CSV (Dokter only, max 5000 rows, FR-HIS-05)."""
    stmt = (
        select(Screening)
        .join(Patient, Screening.patient_id == Patient.patient_id)
        .outerjoin(DoctorReview, Screening.screening_id == DoctorReview.screening_id)
        .options(
            joinedload(Screening.patient),
            joinedload(Screening.review),
            joinedload(Screening.images).joinedload(FundusImage.ai_result),
        )
    )
    stmt = _apply_screening_filters(stmt, q, triase, status_filter, date_from, date_to)
    rows = db.scalars(stmt.order_by(Screening.created_at.desc()).limit(5000)).unique().all()

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["waktu_iso", "nama_pasien", "no_rm", "mata", "kelas_ai", "confidence", "level_otomatis", "level_final", "status"])

    row_count = 0
    for s in rows:
        level_final = s.review.triase_final if s.review else ""
        if not s.images:
            writer.writerow([
                s.created_at.isoformat(),
                s.patient.nama_pasien,
                s.patient.no_rm or "",
                "",
                "",
                "",
                s.triase_otomatis or "",
                level_final,
                s.status,
            ])
            row_count += 1
        else:
            for img in sorted(s.images, key=lambda x: x.sisi_mata):
                ai = img.ai_result
                writer.writerow([
                    s.created_at.isoformat(),
                    s.patient.nama_pasien,
                    s.patient.no_rm or "",
                    img.sisi_mata,
                    ai.kelas_prediksi if ai else "",
                    f"{float(ai.confidence):.3f}" if ai else "",
                    s.triase_otomatis or "",
                    level_final,
                    s.status,
                ])
                row_count += 1

    log_activity(
        db,
        user_id=dokter.user_id,
        kode_aksi="EKSPOR_CSV",
        jenis_target="screening",
        hasil="berhasil",
        keterangan=f"Ekspor CSV {row_count} baris",
        ip_address=get_client_ip(request),
    )
    db.commit()

    return Response(
        content=buf.getvalue().encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="riwayat_screening_irisvision.csv"'},
    )


def _resolve_or_create_patient(payload: ScreeningCreateUpdateRequest, db: Session) -> Patient:
    if payload.patient_id is not None:
        patient = db.get(Patient, payload.patient_id)
        if not patient:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Data pasien tidak ditemukan.")
        return patient

    if not payload.nama_pasien or payload.tahun_lahir is None or not payload.jenis_kelamin:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Nama pasien, tahun lahir, dan jenis kelamin wajib diisi untuk pasien baru.",
        )

    if payload.no_rm:
        existing_rm = db.scalar(select(Patient).where(Patient.no_rm == payload.no_rm))
        if existing_rm:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="No. RM sudah terdaftar pada pasien lain. Gunakan tombol Cari Pasien.",
            )

    # FR-PAS-07: Prevent accidental merging of same-name patients
    if not payload.force_new_patient:
        same_name = db.scalar(
            select(Patient).where(func.lower(Patient.nama_pasien) == payload.nama_pasien.lower()).limit(1)
        )
        if same_name:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Nama pasien sudah terdaftar. Pilih pasien dari hasil Cari Pasien atau konfirmasi daftarkan sebagai pasien baru.",
            )

    patient = Patient(
        nama_pasien=payload.nama_pasien,
        no_rm=payload.no_rm,
        tahun_lahir=payload.tahun_lahir,
        jenis_kelamin=payload.jenis_kelamin,
    )
    db.add(patient)
    db.flush()
    return patient


@router.post("/screenings", status_code=status.HTTP_201_CREATED)
def create_screening(
    payload: ScreeningCreateUpdateRequest,
    request: Request,
    user: User = Depends(require_roles("petugas", "dokter")),
    db: Session = Depends(get_db),
):
    patient = _resolve_or_create_patient(payload, db)
    screening = Screening(
        patient_id=patient.patient_id,
        created_by=user.user_id,
        status="draft",
        status_dm=payload.status_dm,
        lama_dm_tahun=payload.lama_dm_tahun if payload.status_dm == "ya" else None,
        gula_darah_mgdl=payload.gula_darah_mgdl,
        jenis_gula_darah=payload.jenis_gula_darah,
        keluhan=payload.keluhan,
        catatan_petugas=payload.catatan_petugas,
    )
    db.add(screening)
    db.flush()

    log_activity(
        db,
        user_id=user.user_id,
        kode_aksi="SCREENING_DIBUAT",
        jenis_target="screening",
        target_id=screening.screening_id,
        hasil="berhasil",
        keterangan="Pendaftaran screening baru",
        ip_address=get_client_ip(request),
    )
    db.commit()
    return {"screening_id": screening.screening_id, "patient_id": patient.patient_id, "status": screening.status}


@router.put("/screenings/{screening_id}")
def update_screening_draft(
    screening_id: uuid.UUID,
    payload: ScreeningCreateUpdateRequest,
    user: User = Depends(require_roles("petugas", "dokter")),
    db: Session = Depends(get_db),
):
    screening = db.get(Screening, screening_id)
    if not screening:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Screening tidak ditemukan.")
    if screening.status != "draft":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Hanya screening berstatus draft yang dapat diubah.")

    screening.status_dm = payload.status_dm
    screening.lama_dm_tahun = payload.lama_dm_tahun if payload.status_dm == "ya" else None
    screening.gula_darah_mgdl = payload.gula_darah_mgdl
    screening.jenis_gula_darah = payload.jenis_gula_darah
    screening.keluhan = payload.keluhan
    screening.catatan_petugas = payload.catatan_petugas
    db.commit()
    return {"screening_id": screening.screening_id, "status": screening.status}


@router.get("/screenings/{screening_id}")
def get_screening_detail(
    screening_id: uuid.UUID,
    _user: User = Depends(require_roles("petugas", "dokter")),
    db: Session = Depends(get_db),
):
    screening = db.scalar(
        select(Screening)
        .options(
            joinedload(Screening.patient),
            joinedload(Screening.creator),
            joinedload(Screening.review).joinedload(DoctorReview.reviewer),
            joinedload(Screening.images).joinedload(FundusImage.ai_result),
        )
        .where(Screening.screening_id == screening_id)
    )
    if not screening:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Screening tidak ditemukan.")
    return _serialize_screening_detail(screening, db)


@router.post("/screenings/{screening_id}/images", response_model=FundusImageOut, status_code=status.HTTP_201_CREATED)
async def upload_fundus_image(
    screening_id: uuid.UUID,
    request: Request,
    sisi_mata: str = Form(...),
    file: UploadFile = File(...),
    user: User = Depends(require_roles("petugas", "dokter")),
    db: Session = Depends(get_db),
):
    if sisi_mata not in ("OD", "OS"):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Sisi mata harus OD atau OS.")

    screening = db.get(Screening, screening_id)
    if not screening:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Screening tidak ditemukan.")
    if screening.status != "draft":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Foto hanya dapat diunggah pada screening berstatus draft.")

    raw_bytes = await file.read()
    saved = validate_and_save_fundus_image(raw_bytes, screening_id, sisi_mata)

    existing = db.scalar(
        select(FundusImage).where(FundusImage.screening_id == screening_id, FundusImage.sisi_mata == sisi_mata)
    )
    if existing:
        existing.file_path = saved.relative_path
        existing.sha256 = saved.sha256
        existing.format = saved.format
        existing.lebar_px = saved.width
        existing.tinggi_px = saved.height
        existing.uploaded_at = datetime.now(timezone.utc)
        img_row = existing
    else:
        img_row = FundusImage(
            screening_id=screening_id,
            sisi_mata=sisi_mata,
            file_path=saved.relative_path,
            sha256=saved.sha256,
            format=saved.format,
            lebar_px=saved.width,
            tinggi_px=saved.height,
        )
        db.add(img_row)

    log_activity(
        db,
        user_id=user.user_id,
        kode_aksi="FOTO_DIUNGGAH",
        jenis_target="screening",
        target_id=screening_id,
        hasil="berhasil",
        keterangan=f"Unggah foto fundus {sisi_mata}",
        ip_address=get_client_ip(request),
    )
    db.commit()
    db.refresh(img_row)

    return FundusImageOut(
        image_id=img_row.image_id,
        sisi_mata=img_row.sisi_mata,
        sha256=img_row.sha256,
        format=img_row.format,
        lebar_px=img_row.lebar_px,
        tinggi_px=img_row.tinggi_px,
        uploaded_at=img_row.uploaded_at,
        low_resolution_warning=saved.low_resolution_warning,
        ai_result=None,
    )


@router.delete("/screenings/{screening_id}/images/{sisi_mata}")
def delete_fundus_image(
    screening_id: uuid.UUID,
    sisi_mata: str,
    user: User = Depends(require_roles("petugas", "dokter")),
    db: Session = Depends(get_db),
):
    if sisi_mata not in ("OD", "OS"):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Sisi mata harus OD atau OS.")
    screening = db.get(Screening, screening_id)
    if not screening or screening.status != "draft":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Foto hanya dapat dihapus pada screening draft.")

    img = db.scalar(
        select(FundusImage).where(FundusImage.screening_id == screening_id, FundusImage.sisi_mata == sisi_mata)
    )
    if not img:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Foto tidak ditemukan.")
    db.delete(img)
    db.commit()
    return {"message": f"Foto {sisi_mata} dihapus."}


@router.post("/screenings/{screening_id}/analyze")
async def analyze_screening(
    screening_id: uuid.UUID,
    request: Request,
    user: User = Depends(require_roles("petugas", "dokter")),
    db: Session = Depends(get_db),
):
    """Run MobileNetV2 + Grad-CAM on uploaded eyes and compute TriageEngine T-1..T-5."""
    screening = db.scalar(
        select(Screening)
        .options(joinedload(Screening.images).joinedload(FundusImage.ai_result))
        .where(Screening.screening_id == screening_id)
    )
    if not screening:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Screening tidak ditemukan.")
    if not screening.images:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unggah minimal 1 foto fundus (OD atau OS) sebelum analisis.")
    if not ai_service.is_ready():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model AI belum tersedia di server. Hubungi administrator sistem.",
        )

    faskes = db.scalar(select(FaskesProfile).limit(1))
    ambang = float(faskes.ambang_confidence) if faskes else 0.50

    def _run_all_eyes():
        outputs = []
        for img in sorted(screening.images, key=lambda x: x.sisi_mata):
            abs_path = resolve_storage_path(img.file_path)
            res = ai_service.predict_and_explain(abs_path, screening_id, img.sisi_mata)
            outputs.append((img, res))
        return outputs

    try:
        eye_outputs = await asyncio.wait_for(
            asyncio.to_thread(_run_all_eyes),
            timeout=settings.AI_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        log_activity(
            db,
            user_id=user.user_id,
            kode_aksi="ANALISIS_GAGAL",
            jenis_target="screening",
            target_id=screening_id,
            hasil="gagal",
            keterangan="Analisis AI melebihi batas waktu 30 detik",
            ip_address=get_client_ip(request),
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Analisis AI melebihi batas waktu 30 detik. Silakan coba lagi.",
        ) from exc
    except Exception as exc:
        log_activity(
            db,
            user_id=user.user_id,
            kode_aksi="ANALISIS_GAGAL",
            jenis_target="screening",
            target_id=screening_id,
            hasil="gagal",
            keterangan="Gagal menjalankan inferensi AI",
            ip_address=get_client_ip(request),
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Gagal menjalankan analisis AI. Silakan coba lagi.",
        ) from exc

    triage_inputs: list[EyeAIInput] = []
    for img, out in eye_outputs:
        if img.ai_result:
            img.ai_result.model_version = out.model_version
            img.ai_result.kelas_prediksi = out.kelas_prediksi
            img.ai_result.confidence = out.confidence
            img.ai_result.probabilitas = out.probabilitas
            img.ai_result.heatmap_path = out.heatmap_path
            img.ai_result.latency_ms = out.latency_ms
        else:
            db.add(
                AIResult(
                    image_id=img.image_id,
                    model_version=out.model_version,
                    kelas_prediksi=out.kelas_prediksi,
                    confidence=out.confidence,
                    probabilitas=out.probabilitas,
                    heatmap_path=out.heatmap_path,
                    latency_ms=out.latency_ms,
                )
            )
        triage_inputs.append(
            EyeAIInput(sisi_mata=img.sisi_mata, kelas_prediksi=out.kelas_prediksi, confidence=out.confidence)
        )

    triage_res = TriageEngine(ambang_confidence=ambang).calculate(screening.keluhan or [], triage_inputs)
    screening.triase_otomatis = triage_res.level
    screening.alasan_triase = "\n".join(triage_res.reasons)
    screening.status = "menunggu_dokter"

    log_activity(
        db,
        user_id=user.user_id,
        kode_aksi="ANALISIS_SELESAI",
        jenis_target="screening",
        target_id=screening_id,
        hasil="berhasil",
        keterangan=f"Analisis AI selesai; triase otomatis: {triage_res.level}",
        ip_address=get_client_ip(request),
    )
    db.commit()

    return {
        "screening_id": screening.screening_id,
        "status": screening.status,
        "triase_otomatis": screening.triase_otomatis,
        "alasan_triase": triage_res.reasons,
        "default_rekomendasi": triage_res.default_rekomendasi,
    }


@router.put("/screenings/{screening_id}/review", response_model=DoctorReviewOut)
def submit_doctor_review(
    screening_id: uuid.UUID,
    payload: DoctorReviewRequest,
    request: Request,
    dokter: User = Depends(require_roles("dokter")),
    db: Session = Depends(get_db),
):
    """Doctor verification & referral recommendation (Dokter only, FR-REV-02..07)."""
    screening = db.scalar(
        select(Screening).options(joinedload(Screening.review)).where(Screening.screening_id == screening_id)
    )
    if not screening:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Screening tidak ditemukan.")
    if screening.status == "draft" or not screening.triase_otomatis:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Screening belum dianalisis AI sehingga belum dapat diverifikasi.",
        )

    # FR-REV-05: Mandatory reason if triase_final differs from triase_otomatis
    if payload.triase_final != screening.triase_otomatis:
        if not payload.catatan_dokter or not payload.catatan_dokter.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Catatan alasan perubahan wajib diisi karena level final berbeda dari triase otomatis.",
            )

    now = datetime.now(timezone.utc)
    if screening.review:
        rev = screening.review
        rev.reviewer_id = dokter.user_id
        rev.keputusan = payload.keputusan
        rev.triase_final = payload.triase_final
        rev.rekomendasi = payload.rekomendasi
        rev.rs_tujuan = payload.rs_tujuan.strip() if payload.rs_tujuan else None
        rev.catatan_dokter = payload.catatan_dokter.strip() if payload.catatan_dokter else None
        rev.updated_at = now
    else:
        rev = DoctorReview(
            screening_id=screening_id,
            reviewer_id=dokter.user_id,
            keputusan=payload.keputusan,
            triase_final=payload.triase_final,
            rekomendasi=payload.rekomendasi,
            rs_tujuan=payload.rs_tujuan.strip() if payload.rs_tujuan else None,
            catatan_dokter=payload.catatan_dokter.strip() if payload.catatan_dokter else None,
            reviewed_at=now,
        )
        db.add(rev)

    screening.status = "selesai"
    if screening.completed_at is None:
        screening.completed_at = now

    log_activity(
        db,
        user_id=dokter.user_id,
        kode_aksi="VERIFIKASI_DOKTER",
        jenis_target="screening",
        target_id=screening_id,
        hasil="berhasil",
        keterangan=f"Verifikasi dokter: {payload.keputusan}, level final {payload.triase_final}",
        ip_address=get_client_ip(request),
    )
    db.commit()
    db.refresh(rev)

    return DoctorReviewOut(
        review_id=rev.review_id,
        reviewer_id=rev.reviewer_id,
        reviewer_nama=dokter.nama_lengkap,
        reviewer_no_str=dokter.no_str,
        keputusan=rev.keputusan,
        triase_final=rev.triase_final,
        rekomendasi=rev.rekomendasi,
        rs_tujuan=rev.rs_tujuan,
        catatan_dokter=rev.catatan_dokter,
        reviewed_at=rev.reviewed_at,
        updated_at=rev.updated_at,
    )


@router.get("/screenings/{screening_id}/report.pdf")
def download_referral_pdf(
    screening_id: uuid.UUID,
    request: Request,
    user: User = Depends(require_roles("petugas", "dokter")),
    db: Session = Depends(get_db),
):
    """Generate A4 referral & summary PDF (only available after doctor verification, UC-08)."""
    screening = db.scalar(
        select(Screening)
        .options(
            joinedload(Screening.patient),
            joinedload(Screening.review).joinedload(DoctorReview.reviewer),
            joinedload(Screening.images).joinedload(FundusImage.ai_result),
        )
        .where(Screening.screening_id == screening_id)
    )
    if not screening:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Screening tidak ditemukan.")
    if not screening.review or screening.status != "selesai":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Belum diverifikasi dokter. Surat rujukan hanya tersedia setelah verifikasi.",
        )

    faskes = db.scalar(select(FaskesProfile).limit(1))
    ai_eyes = [
        {
            "sisi_mata": img.sisi_mata,
            "kelas_prediksi": img.ai_result.kelas_prediksi,
            "confidence": float(img.ai_result.confidence),
            "model_version": img.ai_result.model_version,
        }
        for img in sorted(screening.images, key=lambda x: x.sisi_mata)
        if img.ai_result
    ]

    pdf_bytes = generate_referral_pdf(
        faskes_nama=faskes.nama_faskes if faskes else "Faskes IrisVision",
        faskes_jenis=faskes.jenis_faskes if faskes else "puskesmas",
        faskes_alamat=faskes.alamat if faskes else None,
        zona_waktu=faskes.zona_waktu if faskes else "Asia/Jakarta",
        nama_pasien=screening.patient.nama_pasien,
        no_rm=screening.patient.no_rm,
        usia=_calc_age(screening.patient.tahun_lahir),
        jenis_kelamin=screening.patient.jenis_kelamin,
        screening_date=screening.created_at,
        status_dm=screening.status_dm,
        lama_dm_tahun=screening.lama_dm_tahun,
        gula_darah_mgdl=screening.gula_darah_mgdl,
        jenis_gula_darah=screening.jenis_gula_darah,
        keluhan=screening.keluhan or [],
        ai_eyes=ai_eyes,
        triase_final=screening.review.triase_final,
        rekomendasi=screening.review.rekomendasi,
        rs_tujuan=screening.review.rs_tujuan,
        catatan_dokter=screening.review.catatan_dokter,
        dokter_nama=screening.review.reviewer.nama_lengkap if screening.review.reviewer else "-",
        dokter_no_str=screening.review.reviewer.no_str if screening.review.reviewer else None,
    )

    log_activity(
        db,
        user_id=user.user_id,
        kode_aksi="CETAK_PDF",
        jenis_target="screening",
        target_id=screening_id,
        hasil="berhasil",
        keterangan="Unduh/cetak surat rujukan PDF",
        ip_address=get_client_ip(request),
    )
    db.commit()

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="surat_rujukan_{screening_id}.pdf"'},
    )


@router.get("/images/{image_id}/file")
def get_fundus_file(
    image_id: uuid.UUID,
    _user: User = Depends(require_roles("petugas", "dokter")),
    db: Session = Depends(get_db),
):
    img = db.get(FundusImage, image_id)
    if not img:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Gambar tidak ditemukan.")
    abs_path = resolve_storage_path(img.file_path)
    if not abs_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Berkas gambar tidak ditemukan.")
    media = "image/jpeg" if img.format == "JPEG" else "image/png"
    return FileResponse(abs_path, media_type=media)


@router.get("/images/{image_id}/heatmap")
def get_heatmap_file(
    image_id: uuid.UUID,
    _user: User = Depends(require_roles("petugas", "dokter")),
    db: Session = Depends(get_db),
):
    img = db.scalar(
        select(FundusImage).options(joinedload(FundusImage.ai_result)).where(FundusImage.image_id == image_id)
    )
    if not img or not img.ai_result or not img.ai_result.heatmap_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Heatmap tidak ditemukan.")
    abs_path = resolve_storage_path(img.ai_result.heatmap_path)
    if not abs_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Berkas heatmap tidak ditemukan.")
    return FileResponse(abs_path, media_type="image/png")
