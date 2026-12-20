import { Link } from 'react-router-dom'
export default function NotFound() {
  return <div className="card" style={{ maxWidth: 560 }}><div className="eyebrow">404</div><h2>Halaman tidak ditemukan</h2><p>Alamat yang Anda buka tidak tersedia.</p><Link className="btn" to="/">Kembali ke beranda</Link></div>
}
