"""Authentication, password hashing, JWT, rate limiting, RBAC, and append-only audit logging."""

from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from .config import settings
from .database import get_db
from .models import ActivityLog, User


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


def create_access_token(user: User) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user.user_id),
        "role": user.role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=settings.JWT_EXPIRE_HOURS)).timestamp()),
    }
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def decode_access_token(token: str) -> dict:
    try:
        return jwt.decode(token, settings.JWT_SECRET_KEY, algorithms=[settings.JWT_ALGORITHM])
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sesi Anda telah berakhir. Silakan masuk kembali.",
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token autentikasi tidak valid.",
        ) from exc


class LoginRateLimiter:
    """In-memory sliding-window rate limiter: max 5 failed attempts per 15 minutes per email/IP (FR-AUTH-05)."""

    def __init__(self, max_attempts: int = 5, window_seconds: int = 15 * 60) -> None:
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._attempts: dict[str, deque[float]] = defaultdict(deque)

    def _prune(self, key: str, now: float) -> None:
        q = self._attempts[key]
        cutoff = now - self.window_seconds
        while q and q[0] < cutoff:
            q.popleft()

    def is_blocked(self, email: str, ip: str) -> bool:
        now = time.time()
        for key in (f"email:{email.lower()}", f"ip:{ip}"):
            self._prune(key, now)
            if len(self._attempts[key]) >= self.max_attempts:
                return True
        return False

    def record_failure(self, email: str, ip: str) -> None:
        now = time.time()
        self._attempts[f"email:{email.lower()}"].append(now)
        self._attempts[f"ip:{ip}"].append(now)

    def clear(self, email: str, ip: str) -> None:
        self._attempts.pop(f"email:{email.lower()}", None)
        self._attempts.pop(f"ip:{ip}", None)


login_rate_limiter = LoginRateLimiter()


def extract_token_from_request(request: Request) -> str | None:
    cookie_token = request.cookies.get(settings.COOKIE_NAME)
    if cookie_token:
        return cookie_token
    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.lower().startswith("bearer "):
        return auth_header.split(" ", 1)[1].strip()
    return None


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User:
    token = extract_token_from_request(request)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Silakan masuk terlebih dahulu.",
        )
    payload = decode_access_token(token)
    user_id_str = payload.get("sub")
    try:
        user_uuid = uuid.UUID(str(user_id_str))
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token tidak valid.",
        ) from exc

    user = db.get(User, user_uuid)
    if not user or user.status != "aktif":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Akun tidak aktif atau tidak ditemukan.",
        )
    return user


def require_roles(*allowed_roles: str):
    def _checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Anda tidak memiliki hak akses untuk fitur ini.",
            )
        return current_user

    return _checker


def get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()[:45]
    if request.client:
        return request.client.host[:45]
    return "unknown"


def log_activity(
    db: Session,
    *,
    user_id: uuid.UUID | None,
    kode_aksi: str,
    hasil: str,
    jenis_target: str | None = None,
    target_id: uuid.UUID | None = None,
    keterangan: str | None = None,
    ip_address: str | None = None,
) -> None:
    """Append-only audit log writer. Never stores passwords, tokens, or patient names/NIK."""
    safe_desc = (keterangan or "")[:255] if keterangan else None
    entry = ActivityLog(
        user_id=user_id,
        kode_aksi=kode_aksi,
        jenis_target=jenis_target,
        target_id=target_id,
        hasil=hasil,
        keterangan=safe_desc,
        ip_address=ip_address,
    )
    db.add(entry)
