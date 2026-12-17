-- IrisVision AI v2.1 PostgreSQL 14+ Schema (8 Core Tables)
-- Enforces UUID primary keys, partial unique index on patients.no_rm,
-- and append-only protection on activity_logs for the application DB role.

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- 1. users
CREATE TABLE IF NOT EXISTS users (
    user_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    nama_lengkap VARCHAR(100) NOT NULL,
    email VARCHAR(254) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(10) NOT NULL CHECK (role IN ('admin', 'petugas', 'dokter')),
    status VARCHAR(10) NOT NULL DEFAULT 'aktif' CHECK (status IN ('aktif', 'nonaktif')),
    no_str VARCHAR(30) NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. faskes_profile (single row)
CREATE TABLE IF NOT EXISTS faskes_profile (
    faskes_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    nama_faskes VARCHAR(150) NOT NULL,
    jenis_faskes VARCHAR(15) NOT NULL CHECK (jenis_faskes IN ('rumah_sakit', 'klinik', 'puskesmas')),
    alamat VARCHAR(255) NULL,
    rs_rujukan TEXT NULL,
    ambang_confidence NUMERIC(3, 2) NOT NULL DEFAULT 0.50 CHECK (ambang_confidence >= 0.30 AND ambang_confidence <= 0.90),
    zona_waktu VARCHAR(30) NOT NULL DEFAULT 'Asia/Jakarta'
);

-- 3. patients (nama_pasien + optional no_rm; no NIK/address/phone)
CREATE TABLE IF NOT EXISTS patients (
    patient_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    nama_pasien VARCHAR(100) NOT NULL,
    no_rm VARCHAR(30) NULL,
    tahun_lahir SMALLINT NOT NULL CHECK (tahun_lahir >= 1900 AND tahun_lahir <= EXTRACT(YEAR FROM CURRENT_DATE)::INT),
    jenis_kelamin CHAR(1) NOT NULL CHECK (jenis_kelamin IN ('L', 'P')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_patients_nama_lower ON patients (LOWER(nama_pasien));
CREATE UNIQUE INDEX IF NOT EXISTS uq_patients_no_rm_not_null ON patients (no_rm) WHERE no_rm IS NOT NULL;

-- 4. screenings
CREATE TABLE IF NOT EXISTS screenings (
    screening_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    patient_id UUID NOT NULL REFERENCES patients(patient_id),
    created_by UUID NOT NULL REFERENCES users(user_id),
    status VARCHAR(20) NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'menunggu_dokter', 'selesai')),
    status_dm VARCHAR(10) NOT NULL CHECK (status_dm IN ('ya', 'tidak', 'tidak_tahu')),
    lama_dm_tahun SMALLINT NULL CHECK (lama_dm_tahun >= 0 AND lama_dm_tahun <= 100),
    gula_darah_mgdl SMALLINT NULL CHECK (gula_darah_mgdl >= 20 AND gula_darah_mgdl <= 1000),
    jenis_gula_darah VARCHAR(5) NULL CHECK (jenis_gula_darah IN ('GDS', 'GDP')),
    keluhan TEXT[] NOT NULL DEFAULT '{}',
    catatan_petugas VARCHAR(500) NULL,
    triase_otomatis VARCHAR(10) NULL CHECK (triase_otomatis IN ('rendah', 'sedang', 'darurat')),
    alasan_triase TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ NULL
);

CREATE INDEX IF NOT EXISTS idx_screenings_status ON screenings (status);
CREATE INDEX IF NOT EXISTS idx_screenings_created_at ON screenings (created_at DESC);

-- 5. fundus_images
CREATE TABLE IF NOT EXISTS fundus_images (
    image_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    screening_id UUID NOT NULL REFERENCES screenings(screening_id),
    sisi_mata CHAR(2) NOT NULL CHECK (sisi_mata IN ('OD', 'OS')),
    file_path VARCHAR(255) NOT NULL,
    sha256 CHAR(64) NOT NULL,
    format VARCHAR(4) NOT NULL CHECK (format IN ('JPEG', 'PNG')),
    lebar_px INTEGER NOT NULL CHECK (lebar_px > 0),
    tinggi_px INTEGER NOT NULL CHECK (tinggi_px > 0),
    uploaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (screening_id, sisi_mata)
);

-- 6. ai_results
CREATE TABLE IF NOT EXISTS ai_results (
    result_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    image_id UUID NOT NULL UNIQUE REFERENCES fundus_images(image_id),
    model_version VARCHAR(30) NOT NULL,
    kelas_prediksi VARCHAR(10) NOT NULL CHECK (kelas_prediksi IN ('NORMAL', 'KATARAK', 'DR', 'GLAUKOMA')),
    confidence NUMERIC(4, 3) NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    probabilitas JSONB NOT NULL,
    heatmap_path VARCHAR(255) NULL,
    latency_ms INTEGER NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 7. doctor_reviews
CREATE TABLE IF NOT EXISTS doctor_reviews (
    review_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    screening_id UUID NOT NULL UNIQUE REFERENCES screenings(screening_id),
    reviewer_id UUID NOT NULL REFERENCES users(user_id),
    keputusan VARCHAR(10) NOT NULL CHECK (keputusan IN ('setuju', 'ubah')),
    triase_final VARCHAR(10) NOT NULL CHECK (triase_final IN ('rendah', 'sedang', 'darurat')),
    rekomendasi VARCHAR(20) NOT NULL CHECK (rekomendasi IN ('pantau_rutin', 'rujuk_terjadwal', 'rujuk_segera')),
    rs_tujuan VARCHAR(150) NULL,
    catatan_dokter VARCHAR(1000) NULL,
    reviewed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NULL
);

-- 8. activity_logs (append-only for application user)
CREATE TABLE IF NOT EXISTS activity_logs (
    log_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NULL REFERENCES users(user_id),
    kode_aksi VARCHAR(40) NOT NULL,
    jenis_target VARCHAR(30) NULL,
    target_id UUID NULL,
    hasil VARCHAR(10) NOT NULL CHECK (hasil IN ('berhasil', 'gagal')),
    keterangan VARCHAR(255) NULL,
    ip_address VARCHAR(45) NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_activity_logs_created_at ON activity_logs (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_activity_logs_kode_aksi ON activity_logs (kode_aksi);

-- Create restricted application DB role (NFR-SEC-06: no UPDATE/DELETE on activity_logs)
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'irisvision_app') THEN
        CREATE ROLE irisvision_app LOGIN PASSWORD 'irisvision_app_secret';
    END IF;
END
$$;

GRANT USAGE ON SCHEMA public TO irisvision_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON users, faskes_profile, patients, screenings, fundus_images, ai_results, doctor_reviews TO irisvision_app;
GRANT SELECT, INSERT ON activity_logs TO irisvision_app;
REVOKE UPDATE, DELETE, TRUNCATE ON activity_logs FROM irisvision_app;
