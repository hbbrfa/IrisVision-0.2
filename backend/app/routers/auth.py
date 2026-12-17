"""Authentication, initial setup, and profile endpoints (API-01 to API-04)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..config import settings
from ..database import get_db
from ..models import FaskesProfile, User
from ..schemas import (
    ChangePasswordRequest,
    LoginRequest,
    SetupRequest,
    UpdateProfileRequest,
    UserOut,
)
from ..security import (
    create_access_token,
    get_client_ip,
    get_current_user,
    hash_password,
    log_activity,
    login_rate_limiter,
    verify_password,
)

router = APIRouter(prefix="/api", tags=["Auth & Profile"])


@router.post("/setup", status_code=status.HTTP_201_CREATED)
def initial_setup(payload: SetupRequest, request: Request, db: Session = Depends(get_db)):
    """One-time initial setup: creates faskes_profile and first Admin Faskes (FR-AUTH-01)."""
    user_count = db.scalar(select(func.count()).select_from(User)) or 0
    if user_count > 0:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Setup awal sudah selesai dan tidak dapat diakses lagi.",
        )

    faskes = FaskesProfile(
        nama_faskes=payload.nama_faskes.strip(),
        jenis_faskes=payload.jenis_faskes,
        alamat=payload.alamat.strip() if payload.alamat else None,
        ambang_confidence=0.50,
        zona_waktu="Asia/Jakarta",
    )
    admin_user = User(
        nama_lengkap=payload.nama_lengkap if hasattr(payload, "nama_lengkap") else payload.nama_admin.strip(),
        email=payload.email.lower().strip(),
        password_hash=hash_password(payload.password),
        role="admin",
        status="aktif",
    )
    db.add(faskes)
    db.add(admin_user)
    db.flush()

    log_activity(
        db,
        user_id=admin_user.user_id,
        kode_aksi="SETUP_AWAL",
        jenis_target="faskes_profile",
        target_id=faskes.faskes_id,
        hasil="berhasil",
        keterangan="Setup awal Faskes dan akun Admin pertama",
        ip_address=get_client_ip(request),
    )
    db.commit()
    return {"message": "Setup awal berhasil. Silakan masuk dengan akun Admin Anda."}


@router.post("/auth/login")
def login(payload: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)):
    """Authenticate user via email + password and issue 8-hour JWT (FR-AUTH-02..05)."""
    email_norm = payload.email.lower().strip()
    ip = get_client_ip(request)

    if login_rate_limiter.is_blocked(email_norm, ip):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Terlalu banyak percobaan, coba lagi beberapa menit lagi.",
        )

    user = db.scalar(select(User).where(func.lower(User.email) == email_norm))
    if not user or user.status != "aktif" or not verify_password(payload.password, user.password_hash):
        login_rate_limiter.record_failure(email_norm, ip)
        log_activity(
            db,
            user_id=user.user_id if user else None,
            kode_aksi="LOGIN_GAGAL",
            jenis_target="user",
            target_id=user.user_id if user else None,
            hasil="gagal",
            keterangan="Percobaan masuk gagal",
            ip_address=ip,
        )
        db.commit()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Email atau kata sandi tidak sesuai.",
        )

    login_rate_limiter.clear(email_norm, ip)
    token = create_access_token(user)

    log_activity(
        db,
        user_id=user.user_id,
        kode_aksi="LOGIN_BERHASIL",
        jenis_target="user",
        target_id=user.user_id,
        hasil="berhasil",
        keterangan=f"Masuk sistem sebagai {user.role}",
        ip_address=ip,
    )
    db.commit()

    response.set_cookie(
        key=settings.COOKIE_NAME,
        value=token,
        httponly=True,
        secure=settings.COOKIE_SECURE,
        samesite="lax",
        max_age=settings.JWT_EXPIRE_HOURS * 3600,
    )

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": UserOut.model_validate(user),
    }


@router.post("/auth/logout")
def logout(response: Response):
    response.delete_cookie(key=settings.COOKIE_NAME)
    return {"message": "Berhasil keluar."}


@router.get("/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)):
    return current_user


@router.patch("/me", response_model=UserOut)
def update_me(
    payload: UpdateProfileRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    current_user.nama_lengkap = " ".join(payload.nama_lengkap.strip().split())
    if current_user.role == "dokter":
        current_user.no_str = payload.no_str.strip() if payload.no_str else None

    log_activity(
        db,
        user_id=current_user.user_id,
        kode_aksi="UBAH_PROFIL",
        jenis_target="user",
        target_id=current_user.user_id,
        hasil="berhasil",
        keterangan="Pembaruan profil akun",
        ip_address=get_client_ip(request),
    )
    db.commit()
    db.refresh(current_user)
    return current_user


@router.patch("/me/password")
def change_password(
    payload: ChangePasswordRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not verify_password(payload.password_lama, current_user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Kata sandi lama tidak sesuai.",
        )
    if payload.password_baru == payload.password_lama:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Kata sandi baru harus berbeda dari kata sandi lama.",
        )

    current_user.password_hash = hash_password(payload.password_baru)
    log_activity(
        db,
        user_id=current_user.user_id,
        kode_aksi="UBAH_PASSWORD",
        jenis_target="user",
        target_id=current_user.user_id,
        hasil="berhasil",
        keterangan="Pengguna memperbarui kata sandi",
        ip_address=get_client_ip(request),
    )
    db.commit()
    return {"message": "Kata sandi diperbarui."}
