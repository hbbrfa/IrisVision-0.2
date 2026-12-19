import { useCallback, useEffect, useState } from 'react'
import { api, ApiError, parseRsList } from '../api.js'
import Icon from '../components/Icon.jsx'
import { Alert, FieldError, Loading, Modal, useTitle } from '../ui.jsx'
import { useAuth } from '../auth.jsx'
import { useToast } from '../toast.jsx'
import { JENIS_FASKES, ROLE, TZ } from '../constants.js'

function generateTempPassword() {
  const chars = 'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789'
  let rand = ''
  for (let i = 0; i < 6; i++) rand += chars[Math.floor(Math.random() * chars.length)]
  return `Iris${rand}9`
}

function UserForm({ user, onClose, onSaved }) {
  const edit = !!user
  const [f, setF] = useState(user
    ? { nama_lengkap: user.nama_lengkap, email: user.email, role: user.role, no_str: user.no_str || '', password_sementara: '' }
    : { nama_lengkap: '', email: '', role: 'petugas', no_str: '', password_sementara: '' })
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  async function save(e) {
    e.preventDefault(); setErr(''); setBusy(true)
    try {
      if (edit) {
        await api(`/api/admin/users/${user.user_id}`, {
          method: 'PATCH',
          json: {
            nama_lengkap: f.nama_lengkap,
            role: f.role,
            no_str: f.role === 'dokter' ? (f.no_str.trim() || null) : null,
          },
        })
      } else {
        await api('/api/admin/users', {
          method: 'POST',
          json: {
            nama_lengkap: f.nama_lengkap,
            email: f.email,
            role: f.role,
            password_sementara: f.password_sementara,
            no_str: f.role === 'dokter' ? (f.no_str.trim() || null) : null,
          },
        })
      }
      onSaved()
    } catch (x) { setErr(x instanceof ApiError ? x.message : 'Tidak dapat terhubung ke server.') } finally { setBusy(false) }
  }
  const s = (k) => (e) => setF({ ...f, [k]: e.target.value })
  return (
    <Modal onClose={onClose} label={edit ? 'Ubah pengguna' : 'Tambah pengguna'}>
      <form onSubmit={save}>
        <h2>{edit ? 'Ubah Pengguna' : 'Tambah Pengguna Baru'}</h2>
        <label className="l" htmlFor="u-nama">Nama lengkap &amp; gelar *</label><input id="u-nama" className="inp" required value={f.nama_lengkap} onChange={s('nama_lengkap')} />
        <label className="l" htmlFor="u-email">Email *</label><input id="u-email" className="inp" type="email" required disabled={edit} value={f.email} onChange={s('email')} />
        <label className="l" htmlFor="u-role">Peran (role) *</label>
        <select id="u-role" className="inp" value={f.role} onChange={s('role')}>{Object.entries(ROLE).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
        {f.role === 'dokter' && (<><label className="l" htmlFor="u-str">Nomor STR</label><input id="u-str" className="inp mono" value={f.no_str} onChange={s('no_str')} /></>)}
        {!edit && (<><label className="l" htmlFor="u-pw">Kata sandi awal * <span className="small" style={{ fontWeight: 400 }}>(min. 8 karakter, huruf + angka)</span></label>
          <input id="u-pw" className="inp" type="password" required autoComplete="new-password" value={f.password_sementara} onChange={s('password_sementara')} /></>)}
        {err && <Alert kind="err" icon="alert" style={{ marginTop: 10 }}>{err}</Alert>}
        <div style={{ display: 'flex', gap: 10, justifyContent: 'flex-end', marginTop: 14 }}>
          <button type="button" className="btn sec" onClick={onClose}>Batal</button><button className="btn" disabled={busy}>{busy ? 'Menyimpan…' : 'Simpan'}</button>
        </div>
      </form>
    </Modal>)
}

function Users() {
  const { user: me } = useAuth()
  const toast = useToast()
  const [q, setQ] = useState(''); const [role, setRole] = useState('')
  const [rows, setRows] = useState(null); const [err, setErr] = useState('')
  const [form, setForm] = useState(null)      // null | 'new' | user
  const [temp, setTemp] = useState(null)
  const load = useCallback(() => {
    const p = new URLSearchParams(); if (q.trim()) p.set('q', q.trim()); if (role) p.set('role', role)
    api('/api/admin/users?' + p)
      .then((d) => { setRows(Array.isArray(d) ? d : (d.items || [])); setErr('') })
      .catch((e) => setErr(e.message))
  }, [q, role])
  useEffect(() => { const t = setTimeout(load, 200); return () => clearTimeout(t) }, [load])

  async function toggle(u) {
    if (!window.confirm(u.status === 'aktif' ? `Nonaktifkan akun ${u.nama_lengkap}?` : `Aktifkan kembali akun ${u.nama_lengkap}?`)) return
    try { await api(`/api/admin/users/${u.user_id}`, { method: 'PATCH', json: { status: u.status === 'aktif' ? 'nonaktif' : 'aktif' } }); toast('Status akun diperbarui.'); load() } catch (x) { toast(x.message) }
  }
  async function reset(u) {
    if (!window.confirm(`Reset kata sandi ${u.nama_lengkap}? Kata sandi sementara akan ditampilkan satu kali.`)) return
    const pw = generateTempPassword()
    try {
      await api(`/api/admin/users/${u.user_id}`, { method: 'PATCH', json: { password_baru: pw } })
      setTemp({ u, pw })
    } catch (x) { toast(x.message) }
  }
  return (
    <>
      <div className="card" style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center', marginBottom: 12 }}>
        <input className="inp" style={{ maxWidth: 280 }} aria-label="Cari pengguna" placeholder="Cari berdasarkan nama atau surel..." value={q} onChange={(e) => setQ(e.target.value)} />
        <select className="inp" style={{ maxWidth: 170 }} aria-label="Filter peran" value={role} onChange={(e) => setRole(e.target.value)}><option value="">Semua Peran</option>{Object.entries(ROLE).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
        <button type="button" className="btn" style={{ marginLeft: 'auto' }} onClick={() => setForm('new')}><Icon name="plus" /> Tambah Pengguna</button>
      </div>
      {err && <Alert kind="err" icon="alert">{err}</Alert>}
      {!rows ? <Loading /> : (
        <div className="card" style={{ overflow: 'auto' }}>
          <table className="t"><thead><tr><th>Nama Pengguna</th><th>Alamat Surel</th><th>Peran</th><th>Status</th><th style={{ textAlign: 'right' }}>Aksi</th></tr></thead><tbody>
            {rows.length === 0 && <tr><td colSpan="5" className="small">Tidak ada pengguna yang cocok.</td></tr>}
            {rows.map((u) => (
              <tr key={u.user_id}>
                <td><b>{u.nama_lengkap}</b>{u.user_id === me.user_id && <div className="small">Anda</div>}</td><td className="mono">{u.email}</td><td><span className="chip">{ROLE[u.role]}</span></td>
                <td><span className={'badge ' + (u.status === 'aktif' ? 'b-gr' : 'b-gy')}>{u.status === 'aktif' ? 'AKTIF' : 'NONAKTIF'}</span></td>
                <td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                  <button type="button" className="btn sec sm" onClick={() => setForm(u)}><Icon name="edit" /> Ubah</button>{' '}
                  <button type="button" className="btn red sm" disabled={u.user_id === me.user_id} onClick={() => toggle(u)}><Icon name="ban" /> {u.status === 'aktif' ? 'Nonaktifkan' : 'Aktifkan'}</button>{' '}
                  <button type="button" className="btn soft sm" onClick={() => reset(u)}><Icon name="key" /> Reset Sandi</button></td>
              </tr>))}
          </tbody></table>
          <div className="small" style={{ marginTop: 10 }}>Menampilkan {rows.length} pengguna. Akun tidak dihapus permanen (jejak audit); gunakan Nonaktifkan.</div>
        </div>)}
      {form && <UserForm user={form === 'new' ? null : form} onClose={() => setForm(null)} onSaved={() => { setForm(null); toast('Pengguna disimpan.'); load() }} />}
      {temp && (
        <Modal onClose={() => setTemp(null)} label="Kata sandi sementara">
          <h2>Kata Sandi Sementara</h2>
          <p>Untuk <b>{temp.u.nama_lengkap}</b>. Tampil <b>satu kali</b> — salin dan sampaikan langsung. Pengguna wajib menggantinya di menu Profil.</p>
          <div className="alert a-info"><div><Icon name="key" /></div><div><code style={{ fontSize: 18 }}>{temp.pw}</code></div></div>
          <div style={{ textAlign: 'right', marginTop: 12 }}><button type="button" className="btn" onClick={() => setTemp(null)}>Tutup</button></div>
        </Modal>)}
    </>)
}

function Settings() {
  const toast = useToast()
  const { refreshFaskes } = useAuth()
  const [f, setF] = useState(null); const [rs, setRs] = useState(''); const [err, setErr] = useState('')
  useEffect(() => {
    api('/api/admin/faskes')
      .then((d) => setF({ ...d, rs_rujukan: parseRsList(d.rs_rujukan) }))
      .catch((e) => setErr(e.message))
  }, [])
  if (err) return <Alert kind="err" icon="alert">{err}</Alert>
  if (!f) return <Loading />
  const set = (k, v) => setF({ ...f, [k]: v })
  async function save(e) {
    e.preventDefault(); setErr('')
    if (!f.nama_faskes.trim()) { setErr('Nama Faskes wajib diisi.'); return }
    try {
      const updated = await api('/api/admin/faskes', {
        method: 'PUT',
        json: {
          nama_faskes: f.nama_faskes.trim(),
          jenis_faskes: f.jenis_faskes,
          alamat: f.alamat?.trim() || null,
          rs_rujukan: f.rs_rujukan.length ? f.rs_rujukan.join('\n') : null,
          ambang_confidence: Number(f.ambang_confidence),
          zona_waktu: f.zona_waktu,
        },
      })
      setF({ ...updated, rs_rujukan: parseRsList(updated.rs_rujukan) })
      await refreshFaskes('admin')
      toast('Pengaturan Faskes disimpan.')
    } catch (x) { setErr(x.message) }
  }
  const addRs = () => { const v = rs.trim(); if (v && !f.rs_rujukan.includes(v)) set('rs_rujukan', [...f.rs_rujukan, v]); setRs('') }
  return (
    <form className="grid g2" onSubmit={save}>
      <div className="card">
        <h2>Profil Faskes</h2>
        <label className="l" htmlFor="fk-nama">Nama Faskes *</label><input id="fk-nama" className="inp" value={f.nama_faskes} onChange={(e) => set('nama_faskes', e.target.value)} />
        <label className="l" htmlFor="fk-jenis">Jenis Faskes</label>
        <select id="fk-jenis" className="inp" value={f.jenis_faskes} onChange={(e) => set('jenis_faskes', e.target.value)}>{Object.entries(JENIS_FASKES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select>
        <label className="l" htmlFor="fk-alamat">Alamat (tampil pada kop surat rujukan)</label><textarea id="fk-alamat" className="inp" rows={3} value={f.alamat || ''} onChange={(e) => set('alamat', e.target.value)} />
        <label className="l" htmlFor="fk-tz">Zona waktu</label>
        <select id="fk-tz" className="inp" value={f.zona_waktu} onChange={(e) => set('zona_waktu', e.target.value)}>{Object.entries(TZ).map(([k, v]) => <option key={k} value={k}>{v} ({k})</option>)}</select>
        <label className="l" htmlFor="fk-amb">Ambang confidence AI: <b>{Math.round(f.ambang_confidence * 100)}%</b></label>
        <input id="fk-amb" type="range" min="0.3" max="0.9" step="0.05" value={f.ambang_confidence} onChange={(e) => set('ambang_confidence', Number(e.target.value))} style={{ width: '100%' }} />
        <div className="small">Di bawah ambang ini hasil dinilai “tidak pasti” (aturan T-4).</div>
      </div>
      <div className="card">
        <h2>RS Rekanan Rujukan</h2>
        <ul style={{ listStyle: 'none', padding: 0 }}>
          {f.rs_rujukan.map((x) => (
            <li key={x} style={{ display: 'flex', justifyContent: 'space-between', padding: '6px 0', borderBottom: '1px solid #e5edf5' }}>{x}
              <button type="button" className="btn red sm" aria-label={`Hapus ${x}`} onClick={() => set('rs_rujukan', f.rs_rujukan.filter((y) => y !== x))}><Icon name="x" /></button></li>))}
          {f.rs_rujukan.length === 0 && <li className="small">Belum ada RS rujukan.</li>}
        </ul>
        <div style={{ display: 'flex', gap: 8 }}>
          <input className="inp" aria-label="Nama RS rujukan baru" placeholder="mis. RSUP Dr. Kariadi, Semarang" value={rs} onChange={(e) => setRs(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); addRs() } }} />
          <button type="button" className="btn sec" onClick={addRs}>Tambah</button>
        </div>
        <FieldError msg={err} />
        <button className="btn" style={{ marginTop: 16 }}><Icon name="save" /> Simpan Pengaturan</button>
      </div>
    </form>)
}

export default function Admin() {
  useTitle('Administrasi Faskes')
  const [tab, setTab] = useState('users')
  return (
    <>
      <div className="eyebrow">Panel pengelola sistem Faskes</div>
      <h1>Administrasi Faskes</h1>
      <Alert icon="shield" style={{ margin: '10px 0 14px' }}><b>Pembatasan hak akses &amp; privasi medis:</b> Admin Faskes hanya memiliki hak akses manajerial akun dan konfigurasi sistem. Administrator tidak memiliki akses ke nama pasien, rekam klinis, atau citra fundus pasien.</Alert>
      <div className="seg tabs" style={{ marginBottom: 14, maxWidth: 520 }} role="tablist">
        <button type="button" role="tab" aria-selected={tab === 'users'} className={tab === 'users' ? 'on' : ''} onClick={() => setTab('users')}>Manajemen Pengguna</button>
        <button type="button" role="tab" aria-selected={tab === 'faskes'} className={tab === 'faskes' ? 'on' : ''} onClick={() => setTab('faskes')}>Pengaturan Faskes &amp; Rujukan</button>
      </div>
      {tab === 'users' ? <Users /> : <Settings />}
    </>)
}
