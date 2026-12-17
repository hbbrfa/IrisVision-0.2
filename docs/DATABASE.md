# Dokumentasi Skema Database PostgreSQL 14+ (SRS v2.1)

Skema lengkap didefinisikan pada `db/init.sql` dengan **8 tabel utama** dan seluruh primary key bertipe `UUID`.

| No | Tabel | Deskripsi & Aturan Kunci |
| :--- | :--- | :--- |
| 1 | `users` | Akun pengguna (`admin`, `petugas`, `dokter`), `email` unik, `password_hash` bcrypt, `status` (`aktif`/`nonaktif`), `no_str` opsional. |
| 2 | `faskes_profile` | Satu baris konfigurasi Faskes (`nama_faskes`, `jenis_faskes`, `rs_rujukan`, `ambang_confidence` 0.30–0.90, `zona_waktu`). |
| 3 | `patients` | Data minimal pasien: `nama_pasien` (2–100 karakter), `no_rm` (partial unique index `WHERE no_rm IS NOT NULL`), `tahun_lahir`, `jenis_kelamin`. Tanpa NIK/alamat/telepon. |
| 4 | `screenings` | Transaksi screening: relasi ke `patients` dan `users`, `status` (`draft`/`menunggu_dokter`/`selesai`), data anamnesis DM & `keluhan` (`TEXT[]`), `triase_otomatis`, `alasan_triase`. |
| 5 | `fundus_images` | Metadata foto fundus (`OD`/`OS` unik per `screening_id`), `file_path` lokal non-publik, `sha256`, `format` (`JPEG`/`PNG`), `lebar_px`, `tinggi_px`. |
| 6 | `ai_results` | Hasil inferensi AI per foto (`1:0..1` dengan `fundus_images`), `model_version`, `kelas_prediksi` (`NORMAL`/`KATARAK`/`DR`/`GLAUKOMA`), `confidence`, `probabilitas` (`JSONB`), `heatmap_path`, `latency_ms`. |
| 7 | `doctor_reviews` | Verifikasi dokter (`1:0..1` dengan `screenings`), `keputusan` (`setuju`/`ubah`), `triase_final`, `rekomendasi`, `rs_tujuan`, `catatan_dokter`. |
| 8 | `activity_logs` | Log audit *append-only* (`user_id` nullable, `kode_aksi`, `jenis_target`, `target_id`, `hasil`, `keterangan`, `ip_address`). Role `irisvision_app` hanya memiliki hak `SELECT, INSERT` (hak `UPDATE, DELETE, TRUNCATE` dicabut). |
