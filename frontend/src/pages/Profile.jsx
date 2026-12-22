import { useState } from 'react'
import { api, ApiError } from '../api.js'
import Icon from '../components/Icon.jsx'
import { Alert, FieldError, useTitle } from '../ui.jsx'
import { useAuth } from '../auth.jsx'
import { useToast } from '../toast.jsx'
import { ROLE } from '../constants.js'

// F7 (bagian profil): PATCH /api/me, PATCH /api/me/password.
export default function Profile() {
  useTitle('Profil Saya')
  const { user, faskes, setUser } = useAuth()
  const toast = useToast()
  const [p, setP] = useState({ nama: user.nama_lengkap, str: user.no_str || '' })
  const [pe, setPe] = useState('')
  const [pw, setPw] = useState({ lama: '', baru: '', konfirmasi: '' })
  const [we, setWe] = useState({})
  const crit = [['Minimal 8 karakter', pw.baru.length >= 8], ['Mengandung kombinasi huruf dan angka', /[A-Za-z]/.test(pw.baru) && /\d/.test(pw.baru)], ['Berbeda dari kata sandi lama', pw.baru !== '' && pw.baru !== pw.lama]]

  async function saveProfile(e) {
    e.preventDefault(); setPe('')
    if (!p.nama.trim()) { setPe('Nama wajib diisi.'); return }
    try {
      const updated = await api('/api/me', {
        method: 'PATCH',
        json: { nama_lengkap: p.nama, no_str: user.role === 'dokter' ? (p.str.trim() || null) : null },
      })
      setUser(updated)
      toast('Profil diperbarui.')
    } catch (x) { setPe(x.message) }
  }
  async function savePw(e) {
    e.preventDefault(); const er = {}
    if (!pw.lama) er.lama = 'Kata sandi lama wajib diisi.'
    if (!crit.every((c) => c[1])) er.baru = 'Kata sandi baru belum memenuhi kriteria.'
    if (pw.baru !== pw.konfirmasi) er.konfirmasi = 'Konfirmasi tidak sama dengan kata sandi baru.'
    setWe(er); if (Object.keys(er).length) return
    try {
      await api('/api/me/password', {
        method: 'PATCH',
        json: { password_lama: pw.lama, password_baru: pw.baru, konfirmasi_password: pw.konfirmasi },
      })
      setPw({ lama: '', baru: '', konfirmasi: '' })
      toast('Kata sandi berhasil diubah.')
    }
    catch (x) { if (x instanceof ApiError && x.field === 'password_lama') setWe({ lama: x.message }); else setWe({ baru: x.message }) }
  }
  return (
    <>
      <div className="eyebrow">Beranda › Profil</div>
      <h1>Profil Pengguna &amp; Keamanan Akun</h1>
      <p className="small">Perbarui nama dan kata sandi Anda. Perubahan role atau Faskes hanya dapat dilakukan Admin Faskes.</p>
      <div className="grid g2" style={{ marginTop: 14 }}>
        <form className="card" onSubmit={saveProfile}>
          <div style={{ display: 'flex', justifyContent: 'space-between' }}><h2>Informasi Akun &amp; Faskes</h2><span className="badge b-gr">Akun Aktif</span></div>
          <label className="l" htmlFor="p-nama">Nama lengkap &amp; gelar *</label><input id="p-nama" className="inp" value={p.nama} onChange={(e) => setP({ ...p, nama: e.target.value })} />
          <label className="l" htmlFor="p-email">Email terdaftar</label><input id="p-email" className="inp" value={user.email} disabled />
          <div className="small">Hubungi Admin Faskes untuk ubah email.</div>
          <div className="grid g2">
            <div><label className="l" htmlFor="p-role">Peran (role)</label><input id="p-role" className="inp" value={ROLE[user.role]} disabled /></div>
            <div><label className="l" htmlFor="p-fk">Faskes</label><input id="p-fk" className="inp" value={faskes?.nama_faskes || ''} disabled /></div>
          </div>
          {user.role === 'dokter' && (<><label className="l" htmlFor="p-str">Nomor STR <span className="badge b-bl">KHUSUS DOKTER</span></label>
            <input id="p-str" className="inp mono" value={p.str} onChange={(e) => setP({ ...p, str: e.target.value })} /><div className="small">Nomor STR akan dicantumkan pada surat rujukan PDF.</div></>)}
          <FieldError msg={pe} />
          <button className="btn" style={{ marginTop: 14 }}><Icon name="save" /> Simpan Perubahan Profil</button>
        </form>
        <form className="card" onSubmit={savePw}>
          <h2>Perbarui Kata Sandi</h2><div className="small">Kredensial autentikasi klinis IrisVision</div>
          <label className="l" htmlFor="w-lama">Kata sandi lama *</label><input id="w-lama" className={'inp' + (we.lama ? ' err' : '')} type="password" autoComplete="current-password" value={pw.lama} onChange={(e) => setPw({ ...pw, lama: e.target.value })} /><FieldError msg={we.lama} />
          <label className="l" htmlFor="w-baru">Kata sandi baru *</label><input id="w-baru" className={'inp' + (we.baru ? ' err' : '')} type="password" autoComplete="new-password" placeholder="Minimal 8 karakter" value={pw.baru} onChange={(e) => setPw({ ...pw, baru: e.target.value })} /><FieldError msg={we.baru} />
          <label className="l" htmlFor="w-konf">Konfirmasi kata sandi baru *</label><input id="w-konf" className={'inp' + (we.konfirmasi ? ' err' : '')} type="password" autoComplete="new-password" value={pw.konfirmasi} onChange={(e) => setPw({ ...pw, konfirmasi: e.target.value })} /><FieldError msg={we.konfirmasi} />
          <Alert icon="shield" style={{ marginTop: 12 }}><b>KRITERIA KEAMANAN SANDI:</b>
            {crit.map(([t, ok]) => <div key={t} style={{ color: ok ? 'var(--p)' : undefined }}><Icon name={ok ? 'check' : 'circle'} /> {t}</div>)}</Alert>
          <button className="btn" style={{ marginTop: 14 }}><Icon name="key" /> Simpan Kata Sandi</button>
        </form>
      </div>
    </>
  )
}
