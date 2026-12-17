"""Integration & functional end-to-end API tests per SRS v2.1."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.models import ActivityLog


@pytest.fixture()
def client(tmp_path: Path):
    db_path = tmp_path / "test_irisvision.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    orig_storage = settings.STORAGE_DIR
    settings.STORAGE_DIR = tmp_path / "storage"

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c, TestingSession
    app.dependency_overrides.clear()
    settings.STORAGE_DIR = orig_storage


def _make_sample_jpeg(width: int = 224, height: int = 224) -> bytes:
    img = Image.new("RGB", (width, height), color=(180, 70, 40))
    exif = Image.Exif()
    exif[0x010F] = "FakeCameraMake"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


def test_full_srs_workflow_setup_rbac_upload_ai_review_pdf_csv(client):
    c, SessionMaker = client

    # 1. Public faskes shows setup_required=True
    r = c.get("/api/faskes")
    assert r.status_code == 200
    assert r.json()["setup_required"] is True

    # 2. Initial setup creates Faskes + first Admin
    r = c.post(
        "/api/setup",
        json={
            "nama_faskes": "Puskesmas Gondokusuman",
            "jenis_faskes": "puskesmas",
            "alamat": "Jl. Herman Yohanes No. 54",
            "nama_admin": "Taufiq Hakim",
            "email": "admin@faskes.go.id",
            "password": "Password123",
            "konfirmasi_password": "Password123",
        },
    )
    assert r.status_code == 201

    # Second setup attempt is blocked (403)
    r = c.post(
        "/api/setup",
        json={
            "nama_faskes": "Faskes Kedua",
            "jenis_faskes": "klinik",
            "nama_admin": "Admin Kedua",
            "email": "x@faskes.go.id",
            "password": "Password123",
            "konfirmasi_password": "Password123",
        },
    )
    assert r.status_code == 403

    # 3. Login as Admin
    r = c.post("/api/auth/login", json={"email": "admin@faskes.go.id", "password": "Password123"})
    assert r.status_code == 200

    # Admin cannot access clinical endpoints (FR-ADM-09)
    assert c.get("/api/patients?nama=Budi").status_code == 403
    assert c.get("/api/screenings").status_code == 403

    # Admin creates Petugas and Dokter
    r = c.post(
        "/api/admin/users",
        json={
            "nama_lengkap": "Prasetya Rafi",
            "email": "petugas@faskes.go.id",
            "role": "petugas",
            "password_sementara": "Petugas123",
        },
    )
    assert r.status_code == 201

    r = c.post(
        "/api/admin/users",
        json={
            "nama_lengkap": "dr. Alodia Naya, Sp.M",
            "email": "dokter@faskes.go.id",
            "role": "dokter",
            "password_sementara": "Dokter123",
            "no_str": "31.2.1.100.2.19.123456",
        },
    )
    assert r.status_code == 201

    # 4. Login as Petugas
    c.post("/api/auth/logout")
    r = c.post("/api/auth/login", json={"email": "petugas@faskes.go.id", "password": "Petugas123"})
    assert r.status_code == 200

    # Create screening + new patient
    r = c.post(
        "/api/screenings",
        json={
            "nama_pasien": "Joko Susilo",
            "no_rm": "RM-000518",
            "tahun_lahir": 1962,
            "jenis_kelamin": "L",
            "status_dm": "ya",
            "lama_dm_tahun": 12,
            "gula_darah_mgdl": 245,
            "jenis_gula_darah": "GDS",
            "keluhan": ["kabur_bertahap"],
        },
    )
    assert r.status_code == 201
    screening_id = r.json()["screening_id"]

    # Invalid file upload (magic bytes) -> 415
    r = c.post(
        f"/api/screenings/{screening_id}/images",
        data={"sisi_mata": "OD"},
        files={"file": ("fake.jpg", b"not-an-image", "image/jpeg")},
    )
    assert r.status_code == 415

    # Valid JPEG upload -> 201 + EXIF stripped + low_resolution_warning (224 < 512)
    r = c.post(
        f"/api/screenings/{screening_id}/images",
        data={"sisi_mata": "OD"},
        files={"file": ("od.jpg", _make_sample_jpeg(224, 224), "image/jpeg")},
    )
    assert r.status_code == 201
    img_data = r.json()
    assert img_data["low_resolution_warning"] is True
    assert len(img_data["sha256"]) == 64

    # Check stored file has no EXIF
    stored_file = c.get(f"/api/images/{img_data['image_id']}/file")
    assert stored_file.status_code == 200
    with Image.open(io.BytesIO(stored_file.content)) as stripped_img:
        assert len(stripped_img.getexif()) == 0

    # Run AI analysis (uses MobileNetV2 best_mobilenetv2.pt + Grad-CAM)
    r = c.post(f"/api/screenings/{screening_id}/analyze")
    assert r.status_code == 200
    analyze_out = r.json()
    assert analyze_out["status"] == "menunggu_dokter"
    assert analyze_out["triase_otomatis"] in ("rendah", "sedang", "darurat")

    # Petugas cannot verify (403), cannot export CSV (403), cannot download PDF before review (409)
    assert c.put(
        f"/api/screenings/{screening_id}/review",
        json={"keputusan": "setuju", "triase_final": "sedang", "rekomendasi": "rujuk_terjadwal"},
    ).status_code == 403
    assert c.get("/api/screenings/export.csv").status_code == 403
    assert c.get(f"/api/screenings/{screening_id}/report.pdf").status_code == 409

    # 5. Login as Dokter
    c.post("/api/auth/logout")
    r = c.post("/api/auth/login", json={"email": "dokter@faskes.go.id", "password": "Dokter123"})
    assert r.status_code == 200

    # Doctor changes level without reason -> 422
    other_level = "darurat" if analyze_out["triase_otomatis"] != "darurat" else "sedang"
    r = c.put(
        f"/api/screenings/{screening_id}/review",
        json={"keputusan": "ubah", "triase_final": other_level, "rekomendasi": "rujuk_segera"},
    )
    assert r.status_code == 422

    # Doctor approves/saves review with note -> 200
    r = c.put(
        f"/api/screenings/{screening_id}/review",
        json={
            "keputusan": "ubah",
            "triase_final": other_level,
            "rekomendasi": "rujuk_segera",
            "rs_tujuan": "RSUD Kota",
            "catatan_dokter": "Perlu evaluasi dokter mata segera.",
        },
    )
    assert r.status_code == 200

    # PDF & CSV export work after verification
    pdf_res = c.get(f"/api/screenings/{screening_id}/report.pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content[:4] == b"%PDF"

    csv_res = c.get("/api/screenings/export.csv")
    assert csv_res.status_code == 200
    assert "Joko Susilo" in csv_res.text

    # 6. Verify activity_logs contain no patient name (FR-PAS-09)
    with SessionMaker() as db:
        logs = db.scalars(select(ActivityLog)).all()
        assert len(logs) >= 5
        for log in logs:
            assert "Joko Susilo" not in (log.keterangan or "")
