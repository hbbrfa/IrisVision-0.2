"""Admin Faskes endpoints: users, faskes settings, and read-only activity logs (API-05 to API-07)."""

from __future__ import annotations

import uuid
from datetime import datetime, time, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from ..database import get_db
from ..models import ActivityLog, FaskesProfile, User
from ..schemas import (
    ActivityLogOut,
    AdminCreateUserRequest,
    AdminUpdateUserRequest,
    FaskesOut,
    FaskesPublicOut,
    FaskesUpdateRequest,
    UserOut,
)
from ..security import get_client_ip, hash_password, log_activity, require_roles

router = APIRouter(prefix="/api", tags=["Admin Faskes"])


@router.get("/faskes", response_model=FaskesPublicOut)
def get_public_faskes(db: Session = Depends(get_db)):
    """Public endpoint for login/setup screen (FR-AUTH-01, API-06)."""
    user_count = db.scalar(select(func.count()).select_from(User)) or 0
    faskes = db.scalar(select(FaskesProfile).limit(1))
    return FaskesPublicOut(
        setup_required=(user_count == 0),
        nama_faskes=faskes.nama_faskes if faskes else None,
        jenis_faskes=faskes.jenis_faskes if faskes else None,
        zona_waktu=faskes.zona_waktu if faskes else "Asia/Jakarta",
    )


@router.get("/admin/faskes", response_model=FaskesOut)
def get_admin_faskes(
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    faskes = db.scalar(select(FaskesProfile).limit(1))
    if not faskes:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Profil Faskes belum dikonfigurasi.")
    return FaskesOut(
        faskes_id=faskes.faskes_id,
        nama_faskes=faskes.nama_faskes,
        jenis_faskes=faskes.jenis_faskes,
        alamat=faskes.alamat,
        rs_rujukan=faskes.rs_rujukan,
        ambang_confidence=float(faskes.ambang_confidence),
        zona_waktu=faskes.zona_waktu,
    )


@router.put("/admin/faskes", response_model=FaskesOut)
def update_admin_faskes(
    payload: FaskesUpdateRequest,
    request: Request,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    faskes = db.scalar(select(FaskesProfile).limit(1))
    if not faskes:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Profil Faskes belum dikonfigurasi.")

    faskes.nama_faskes = payload.nama_faskes.strip()
    faskes.jenis_faskes = payload.jenis_faskes
    faskes.alamat = payload.alamat.strip() if payload.alamat else None
    faskes.rs_rujukan = payload.rs_rujukan.strip() if payload.rs_rujukan else None
    faskes.ambang_confidence = payload.ambang_confidence
    faskes.zona_waktu = payload.zona_waktu

    log_activity(
        db,
        user_id=admin.user_id,
        kode_aksi="UBAH_PENGATURAN",
        jenis_target="faskes_profile",
        target_id=faskes.faskes_id,
        hasil="berhasil",
        keterangan="Pembaruan pengaturan Faskes",
        ip_address=get_client_ip(request),
    )
    db.commit()
    db.refresh(faskes)
    return FaskesOut(
        faskes_id=faskes.faskes_id,
        nama_faskes=faskes.nama_faskes,
        jenis_faskes=faskes.jenis_faskes,
        alamat=faskes.alamat,
        rs_rujukan=faskes.rs_rujukan,
        ambang_confidence=float(faskes.ambang_confidence),
        zona_waktu=faskes.zona_waktu,
    )


@router.get("/admin/users", response_model=list[UserOut])
def list_users(
    q: str | None = Query(default=None),
    role: str | None = Query(default=None),
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    stmt = select(User).order_by(User.created_at.asc())
    if role in ("admin", "petugas", "dokter"):
        stmt = stmt.where(User.role == role)
    if q and q.strip():
        pattern = f"%{q.strip().lower()}%"
        stmt = stmt.where(func.lower(User.nama_lengkap).like(pattern) | func.lower(User.email).like(pattern))
    return list(db.scalars(stmt).all())


@router.post("/admin/users", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def create_user(
    payload: AdminCreateUserRequest,
    request: Request,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    email_norm = payload.email.lower().strip()
    exists = db.scalar(select(User).where(func.lower(User.email) == email_norm))
    if exists:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email sudah terdaftar. Gunakan email lain.",
        )

    new_user = User(
        nama_lengkap=" ".join(payload.nama_lengkap.strip().split()),
        email=email_norm,
        password_hash=hash_password(payload.password_sementara),
        role=payload.role,
        status="aktif",
        no_str=payload.no_str.strip() if (payload.role == "dokter" and payload.no_str) else None,
    )
    db.add(new_user)
    db.flush()

    log_activity(
        db,
        user_id=admin.user_id,
        kode_aksi="KELOLA_AKUN",
        jenis_target="user",
        target_id=new_user.user_id,
        hasil="berhasil",
        keterangan=f"Tambah akun baru ({new_user.role})",
        ip_address=get_client_ip(request),
    )
    db.commit()
    db.refresh(new_user)
    return new_user


@router.patch("/admin/users/{user_id}", response_model=UserOut)
def update_user(
    user_id: uuid.UUID,
    payload: AdminUpdateUserRequest,
    request: Request,
    admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    target = db.get(User, user_id)
    if not target:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Pengguna tidak ditemukan.")

    # FR-ADM-04: Last active admin cannot be deactivated or have role changed
    if target.role == "admin" and target.status == "aktif":
        active_admin_count = db.scalar(
            select(func.count()).select_from(User).where(User.role == "admin", User.status == "aktif")
        ) or 0
        demoting = payload.role is not None and payload.role != "admin"
        deactivating = payload.status is not None and payload.status != "aktif"
        if active_admin_count <= 1 and (demoting or deactivating):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Admin aktif terakhir tidak dapat dinonaktifkan atau diubah rolenya.",
            )

    if payload.nama_lengkap is not None:
        target.nama_lengkap = " ".join(payload.nama_lengkap.strip().split())
    if payload.role is not None:
        target.role = payload.role
    if payload.status is not None:
        target.status = payload.status
    if payload.no_str is not None:
        target.no_str = payload.no_str.strip() or None
    if payload.password_baru is not None:
        target.password_hash = hash_password(payload.password_baru)

    log_activity(
        db,
        user_id=admin.user_id,
        kode_aksi="KELOLA_AKUN",
        jenis_target="user",
        target_id=target.user_id,
        hasil="berhasil",
        keterangan=f"Pembaruan akun ({target.role}, status {target.status})",
        ip_address=get_client_ip(request),
    )
    db.commit()
    db.refresh(target)
    return target


@router.get("/admin/logs")
def list_activity_logs(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    user_id: uuid.UUID | None = Query(default=None),
    kode_aksi: str | None = Query(default=None),
    hasil: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    _admin: User = Depends(require_roles("admin")),
    db: Session = Depends(get_db),
):
    stmt = select(ActivityLog).options(joinedload(ActivityLog.actor)).order_by(ActivityLog.created_at.desc())
    count_stmt = select(func.count()).select_from(ActivityLog)

    filters = []
    if user_id is not None:
        filters.append(ActivityLog.user_id == user_id)
    if kode_aksi and kode_aksi.strip():
        filters.append(ActivityLog.kode_aksi == kode_aksi.strip())
    if hasil in ("berhasil", "gagal"):
        filters.append(ActivityLog.hasil == hasil)
    if date_from:
        dt_from = datetime.combine(datetime.fromisoformat(date_from).date(), time.min, tzinfo=timezone.utc)
        filters.append(ActivityLog.created_at >= dt_from)
    if date_to:
        dt_to = datetime.combine(datetime.fromisoformat(date_to).date(), time.max, tzinfo=timezone.utc)
        filters.append(ActivityLog.created_at <= dt_to)

    for f in filters:
        stmt = stmt.where(f)
        count_stmt = count_stmt.where(f)

    total = db.scalar(count_stmt) or 0
    rows = db.scalars(stmt.offset((page - 1) * page_size).limit(page_size)).all()

    items = [
        ActivityLogOut(
            log_id=r.log_id,
            user_id=r.user_id,
            actor_name=r.actor.nama_lengkap if r.actor else "Tidak diketahui",
            kode_aksi=r.kode_aksi,
            jenis_target=r.jenis_target,
            target_id=r.target_id,
            hasil=r.hasil,
            keterangan=r.keterangan,
            ip_address=r.ip_address,
            created_at=r.created_at,
        )
        for r in rows
    ]

    # Summary stats
    total_all = db.scalar(select(func.count()).select_from(ActivityLog)) or 0
    success_all = db.scalar(select(func.count()).select_from(ActivityLog).where(ActivityLog.hasil == "berhasil")) or 0
    failed_all = db.scalar(select(func.count()).select_from(ActivityLog).where(ActivityLog.hasil == "gagal")) or 0

    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "summary": {
            "total_events": total_all,
            "success_count": success_all,
            "failed_count": failed_all,
            "success_rate": round((success_all / total_all * 100.0), 1) if total_all > 0 else 100.0,
        },
    }
