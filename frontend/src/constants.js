export const LVL = { rendah: 'Rendah', sedang: 'Sedang', darurat: 'Darurat' }
export const STATUS = { draft: 'Draft', menunggu_dokter: 'Menunggu Dokter', selesai: 'Selesai' }
export const ROLE = { admin: 'Admin Faskes', petugas: 'Petugas', dokter: 'Dokter' }
export const KELAS = { NORMAL: 'Normal', KATARAK: 'Katarak', DR: 'Diabetic Retinopathy', GLAUKOMA: 'Glaukoma' }
export const KELAS_KEYS = ['NORMAL', 'KATARAK', 'DR', 'GLAUKOMA']
export const KELAS_COLOR = { NORMAL: '#10b981', KATARAK: '#0ea5e9', DR: '#f97316', GLAUKOMA: '#dc2626' }
export const REK = { pantau_rutin: 'Pantau rutin di Faskes', rujuk_terjadwal: 'Rujuk terjadwal', rujuk_segera: 'Rujuk segera / CITO' }
export const REK_DEFAULT = { rendah: 'pantau_rutin', sedang: 'rujuk_terjadwal', darurat: 'rujuk_segera' }
export const TZ = { 'Asia/Jakarta': 'WIB', 'Asia/Makassar': 'WITA', 'Asia/Jayapura': 'WIT' }
export const JENIS_FASKES = { puskesmas: 'Puskesmas', klinik: 'Klinik', rumah_sakit: 'Rumah Sakit' }

// [kunci, judul, deskripsi, tanda bahaya]
export const KELUHAN_LIST = [
  ['kabur_bertahap', 'Pandangan kabur bertahap', 'Visus perlahan menurun dalam hitungan minggu hingga bulan', false],
  ['turun_mendadak', 'Penurunan penglihatan mendadak', 'Gelap total atau hilang visus tiba-tiba dalam kurun 1–24 jam', true],
  ['nyeri_mata', 'Nyeri pada bola mata', 'Rasa berdenyut, tekanan, atau sakit kepala sesisi', false],
  ['mata_merah', 'Mata merah berulang', 'Injeksi konjungtiva/silier tanpa sekret purulen', false],
  ['kilatan_tirai', 'Kilatan cahaya atau bayangan seperti tirai', 'Fotopsia (kilatan petir) dan skotoma perifer progresif', true],
  ['floaters', 'Bintik melayang (floaters)', 'Bintik atau serat tiba-tiba yang bergerak mengikuti arah tatapan', false],
  ['tidak_ada', 'Tidak ada keluhan mata', 'Skrining preventif rutin (akan membatalkan keluhan lain di atas)', false],
]
export const KEL_LABEL = Object.fromEntries(KELUHAN_LIST.map((k) => [k[0], k[1]]))

export const AKSI = {
  LOGIN_BERHASIL: 'Masuk Sistem', LOGIN_GAGAL: 'Percobaan Masuk', LOGOUT: 'Keluar Sistem', SETUP_AWAL: 'Setup Awal Faskes',
  UBAH_PASSWORD: 'Ubah Kata Sandi', UBAH_PROFIL: 'Ubah Profil', SCREENING_DIBUAT: 'Pendaftaran Baru', FOTO_DITOLAK: 'Foto Ditolak (Validasi)',
  FOTO_DIUNGGAH: 'Unggah Foto Fundus', ANALISIS_SELESAI: 'Proses Inferensi AI', ANALISIS_GAGAL: 'Inferensi Gagal',
  VERIFIKASI_DOKTER: 'Verifikasi Dokter', CETAK_PDF: 'Cetak Surat Rujukan', EKSPOR_CSV: 'Ekspor CSV',
  KELOLA_AKUN: 'Kelola Akun Pengguna', UBAH_PENGATURAN: 'Ubah Pengaturan Faskes',
}
export const KLINIS = ['SCREENING_DIBUAT', 'FOTO_DIUNGGAH', 'ANALISIS_SELESAI', 'VERIFIKASI_DOKTER']

const pad = (n) => String(n).padStart(2, '0')
export const fmtDate = (iso) => new Date(iso).toLocaleDateString('id-ID', { day: '2-digit', month: 'short', year: 'numeric' })
export const fmtTime = (iso) => { const d = new Date(iso); return pad(d.getHours()) + ':' + pad(d.getMinutes()) }
export const fmtDT = (iso) => fmtDate(iso) + ' ' + fmtTime(iso)

/** Aturan verifikasi dokter — sama dengan backend (schemas.DoctorReviewRequest & screenings.py). */
export function validateReview({ auto, keputusan, final, rek, rs, catatan, hasRsOptions }) {
  if (final !== auto && !(catatan || '').trim()) return 'Catatan alasan perubahan level wajib diisi.'
  if (keputusan === 'ubah' && final === auto) return 'Pilih level final yang berbeda dari level otomatis, atau pilih “Setuju”.'
  if (rek !== 'pantau_rutin' && hasRsOptions && !rs) return 'Pilih RS tujuan rujukan.'
  if ((catatan || '').length > 1000) return 'Catatan maksimal 1000 karakter.'
  return ''
}
export const normName = (s) => (s || '').trim().replace(/\s+/g, ' ')
export const NAME_RE = /^[\p{L}][\p{L} .,'’-]{1,99}$/u
export const RM_RE = /^[A-Za-z0-9-]{1,30}$/
