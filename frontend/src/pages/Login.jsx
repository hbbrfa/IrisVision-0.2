import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import Icon from '../components/Icon.jsx'
import { api, ApiError } from '../api.js'
import { useAuth } from '../auth.jsx'
import { JENIS_FASKES } from '../constants.js'

export default function Login() {
  const { login, faskes: ctxFaskes, refreshFaskes } = useAuth()
  const nav = useNavigate()
  const [needsSetup, setNeedsSetup] = useState(!!ctxFaskes?.setup_required)
  const [tab, setTab] = useState(ctxFaskes?.setup_required ? 'setup' : 'masuk')
  const [faskesName, setFaskesName] = useState(ctxFaskes?.nama_faskes || '')
  const [f, setF] = useState({ email: '', password: '' })
  const [s, setS] = useState({
    nama_faskes: '',
    jenis_faskes: 'puskesmas',
    alamat: '',
    nama_admin: '',
    email: '',
    password: '',
    konfirmasi_password: '',
  })
  const [err, setErr] = useState('')
  const [info, setInfo] = useState('')
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    api('/api/faskes').then((d) => {
      setNeedsSetup(!!d.setup_required)
      if (d.setup_required) setTab('setup')
      setFaskesName(d.nama_faskes || '')
    }).catch(() => {})
  }, [])

  async function submitLogin(e) {
    e.preventDefault(); setErr(''); setInfo(''); setBusy(true)
    try {
      const u = await login(f.email, f.password)
      nav(u.role === 'admin' ? '/admin' : '/')
    } catch (x) {
      setErr(x instanceof ApiError ? x.message : 'Tidak dapat terhubung ke server.')
    } finally {
      setBusy(false)
    }
  }

  async function submitSetup(e) {
    e.preventDefault(); setErr(''); setInfo(''); setBusy(true)
    try {
      await api('/api/setup', { method: 'POST', json: s })
      await refreshFaskes()
      setNeedsSetup(false)
      setTab('masuk')
      setF({ email: s.email, password: '' })
      setInfo('Setup awal berhasil. Silakan masuk dengan akun Admin Anda.')
    } catch (x) {
      setErr(x instanceof ApiError ? x.message : 'Gagal menyelesaikan setup awal.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="login2"><span className="circ" />
      <div className="lhero">
        <span className="lchip"><Icon name="shield" /> Secure Practitioner Access</span>
        <h1>Welcome Back, <span>Doctor</span></h1>
        <p className="lsub">Access diagnostic triage models and fundus image assessment pipelines for real-time clinical screening.</p>
        <img className="lphoto" src="/assets/group.webp" alt="Tim dokter IrisVision AI" />
        <span className="lbadge"><Icon name="check" /> Prototipe Edukatif — Bukan Alat Diagnosis Klinis</span>
        <p className="ltag">Sistem analisis citra fundus berbasis CNN untuk mendukung keputusan dokter.</p>
      </div>
      <div className="lright">
        <img className="llogo" src="/assets/logo.webp" alt="IrisVision AI — Decision Support System" />
        <div className="lcard2">
          {faskesName && <div style={{ textAlign: 'center' }}><span className="badge b-bl"><Icon name="building" /> {faskesName}</span></div>}
          <div className="seg tabs" style={{ margin: '16px 0 18px' }}>
            <button type="button" className={tab === 'masuk' ? 'on' : ''} onClick={() => setTab('masuk')}>Masuk Akun</button>
            {needsSetup && <button type="button" className={tab === 'setup' ? 'on' : ''} onClick={() => setTab('setup')}>Setup Awal Faskes Baru</button>}
          </div>
          {info && <div className="alert a-ok" style={{ marginBottom: 12 }}><div><Icon name="check" /></div><div>{info}</div></div>}
          {err && <div className="alert a-err" style={{ marginBottom: 12 }}><div><Icon name="alert" /></div><div>{err}</div></div>}
          {tab === 'masuk' ? (
            <form onSubmit={submitLogin}>
              <label className="l">Email Faskes Terdaftar <span className="req">*</span></label>
              <input className="inp" type="email" required value={f.email} onChange={(e) => setF({ ...f, email: e.target.value })} placeholder="nama@faskes.go.id" />
              <label className="l">Kata Sandi <span className="req">*</span></label>
              <input className="inp" type="password" required value={f.password} onChange={(e) => setF({ ...f, password: e.target.value })} placeholder="Masukkan kata sandi" />
              <button className="btn block" style={{ marginTop: 18 }} disabled={busy}>{busy ? 'Memproses…' : 'Masuk →'}</button>
              <p className="small" style={{ textAlign: 'center', marginTop: 12 }}>Lupa kata sandi? Hubungi <b>Admin Faskes Anda</b> untuk reset kata sandi akun.</p>
            </form>
          ) : (
            <form onSubmit={submitSetup}>
              <label className="l">Nama Faskes <span className="req">*</span></label>
              <input className="inp" required value={s.nama_faskes} onChange={(e) => setS({ ...s, nama_faskes: e.target.value })} placeholder="mis. Puskesmas Sehat" />
              <label className="l">Jenis Faskes <span className="req">*</span></label>
              <select className="inp" value={s.jenis_faskes} onChange={(e) => setS({ ...s, jenis_faskes: e.target.value })}>
                {Object.entries(JENIS_FASKES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
              <label className="l">Alamat</label>
              <input className="inp" value={s.alamat} onChange={(e) => setS({ ...s, alamat: e.target.value })} placeholder="Alamat Faskes (opsional)" />
              <label className="l">Nama Admin <span className="req">*</span></label>
              <input className="inp" required value={s.nama_admin} onChange={(e) => setS({ ...s, nama_admin: e.target.value })} />
              <label className="l">Email Admin <span className="req">*</span></label>
              <input className="inp" type="email" required value={s.email} onChange={(e) => setS({ ...s, email: e.target.value })} />
              <label className="l">Kata Sandi Admin <span className="req">*</span> <span className="small">(min. 8 karakter, huruf + angka)</span></label>
              <input className="inp" type="password" required value={s.password} onChange={(e) => setS({ ...s, password: e.target.value })} />
              <label className="l">Konfirmasi Kata Sandi <span className="req">*</span></label>
              <input className="inp" type="password" required value={s.konfirmasi_password} onChange={(e) => setS({ ...s, konfirmasi_password: e.target.value })} />
              <button className="btn block" style={{ marginTop: 18 }} disabled={busy}>{busy ? 'Menyimpan…' : 'Buat Faskes & Akun Admin'}</button>
            </form>
          )}
        </div>
        <p className="lnote"><span className="badge b-ye"><Icon name="info" /> Prototipe edukatif — Bukan alat diagnosis klinis mandiri.</span></p>
      </div>
    </div>
  )
}
