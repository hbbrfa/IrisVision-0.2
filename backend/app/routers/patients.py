"""Patient search endpoint (API-08, FR-PAS-01..09). Blocked for Admin Faskes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import Patient, Screening, User
from ..schemas import PatientSummaryOut
from ..security import require_roles

router = APIRouter(prefix="/api", tags=["Patients"])


@router.get("/patients", response_model=list[PatientSummaryOut])
def search_patients(
    nama: str | None = Query(default=None),
    no_rm: str | None = Query(default=None),
    _user: User = Depends(require_roles("petugas", "dokter")),
    db: Session = Depends(get_db),
):
    """Search existing patients by exact No. RM or case-insensitive name (FR-PAS-01)."""
    stmt = select(Patient)
    if no_rm and no_rm.strip():
        stmt = stmt.where(Patient.no_rm == no_rm.strip())
    elif nama and nama.strip():
        norm = " ".join(nama.strip().lower().split())
        stmt = stmt.where(func.lower(Patient.nama_pasien).like(f"%{norm}%"))
    else:
        return []

    patients = db.scalars(stmt.order_by(Patient.created_at.desc()).limit(20)).all()
    results: list[PatientSummaryOut] = []
    for p in patients:
        last_scr = db.scalar(
            select(Screening)
            .where(Screening.patient_id == p.patient_id)
            .order_by(Screening.created_at.desc())
            .limit(1)
        )
        level = None
        if last_scr:
            level = last_scr.review.triase_final if last_scr.review else last_scr.triase_otomatis
        results.append(
            PatientSummaryOut(
                patient_id=p.patient_id,
                nama_pasien=p.nama_pasien,
                no_rm=p.no_rm,
                tahun_lahir=p.tahun_lahir,
                jenis_kelamin=p.jenis_kelamin,
                last_screening_date=last_scr.created_at if last_scr else None,
                last_screening_level=level,
            )
        )
    return results
