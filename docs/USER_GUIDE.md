# Panduan Pengguna IrisVision AI v2.1 (Per Role)

> **Disclaimer Regulasi:** IrisVision AI adalah purwarupa edukatif dan alat bantu keputusan klinis (CDSS), **bukan** alat diagnosis medis final.

## 1. Setup Awal & Login (Semua Role)
1. Saat sistem baru diinstal dan belum ada akun, buka aplikasi untuk mengisi **Setup Awal Faskes** (nama Faskes, jenis Faskes, alamat opsional, dan akun Admin Faskes pertama). Setelah selesai, halaman setup otomatis ditutup.
2. Masuk menggunakan **Email** dan **Kata Sandi** yang terdaftar (sesi berlaku 8 jam).
3. Menu **Profil Saya** tersedia untuk mengubah nama lengkap, No. STR (khusus Dokter), dan memperbarui kata sandi.

## 2. Role: Petugas (Perawat / Staf Poli)
- **Antrian & Riwayat:** Melihat daftar screening dengan prioritas kasus **Darurat** di bagian paling atas.
- **Screening Baru (Langkah 1 — Pasien & Anamnesis):**
  1. Masukkan nama pasien (dan No. RM bila ada), lalu klik **Cari Pasien** untuk mencegah duplikasi atau penggabungan pasien bernama sama.
  2. **Privasi:** Dilarang memasukkan NIK, alamat, atau nomor telepon pada kolom mana pun.
  3. Isi riwayat Diabetes Melitus, gula darah terakhir (opsional), dan keluhan mata.
- **Screening Baru (Langkah 2 — Foto Fundus & Analisis):**
  1. Unggah foto fundus mata kanan (`OD`) dan/atau mata kiri (`OS`) berformat JPEG/PNG (maks. 10 MB).
  2. Klik **Analisis Sekarang** untuk menjalankan inferensi MobileNetV2, peta perhatian Grad-CAM, dan aturan triase otomatis (`T-1` s.d. `T-5`).
- **Ringkasan & Cetak Surat Rujukan:** Petugas dapat melihat ringkasan dalam mode baca dan mengunduh/mencetak **Surat Rujukan PDF** setelah hasil diverifikasi oleh Dokter.

## 3. Role: Dokter
- Memiliki seluruh hak akses Petugas, ditambah:
  1. **Verifikasi Klinis:** Pada halaman Ringkasan Pasien, Dokter meninjau foto fundus, toggle heatmap Grad-CAM, probabilitas 4 kelas AI, anamnesis, dan alasan triase otomatis.
  2. Pilih **Setuju** atau **Ubah Level** (wajib mengisi catatan alasan jika level final berbeda dari triase otomatis), pilih rekomendasi tindak lanjut & RS tujuan, lalu klik **Simpan Verifikasi**.
  3. **Ekspor CSV:** Pada halaman Antrian & Riwayat, Dokter dapat menekan **Export CSV** untuk mengunduh riwayat screening sesuai filter aktif (maks. 5.000 baris).

## 4. Role: Admin Faskes
- **Pembatasan Privasi:** Admin Faskes **tidak dapat** mengakses nama pasien, anamnesis, foto fundus, maupun hasil AI.
- **Administrasi Faskes:**
  - Tab **Manajemen Pengguna:** Menambah akun (`admin`, `petugas`, `dokter`), mengubah role/status aktif-nonaktif, dan reset kata sandi. Admin aktif terakhir tidak dapat dinonaktifkan.
  - Tab **Pengaturan Faskes & Rujukan:** Mengubah nama/jenis/alamat Faskes, daftar RS rujukan, ambang confidence (`0.30–0.90`), dan zona waktu (`WIB/WITA/WIT`).
- **Log Aktivitas:** Memantau rekaman audit *append-only* dengan filter tanggal, aksi, dan hasil (tanpa fitur ubah/hapus).
