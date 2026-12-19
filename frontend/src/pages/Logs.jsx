import { useCallback, useEffect, useState } from 'react'
import { api } from '../api.js'
import Icon from '../components/Icon.jsx'
import { Alert, Loading, useTitle } from '../ui.jsx'
import { AKSI, KLINIS, fmtDate, fmtTime } from '../constants.js'

export default function Logs() {
  useTitle('Log Aktivitas')
  const [flt, setFlt] = useState({ aksi: '', hasil: '', dari: '', sampai: '', user_id: '' })
  const [page, setPage] = useState(1)
  const [data, setData] = useState(null)
  const [users, setUsers] = useState([])
  const [err, setErr] = useState('')
  useEffect(() => {
    api('/api/admin/users').then((d) => setUsers(Array.isArray(d) ? d : (d.items || []))).catch(() => {})
  }, [])
  const load = useCallback(() => {
    const p = new URLSearchParams({ page, page_size: 20 })
    if (flt.aksi) p.set('kode_aksi', flt.aksi)
    if (flt.hasil) p.set('hasil', flt.hasil)
    if (flt.dari) p.set('date_from', flt.dari)
    if (flt.sampai) p.set('date_to', flt.sampai)
    if (flt.user_id) p.set('user_id', flt.user_id)
    api('/api/admin/logs?' + p)
      .then((d) => { setData(d); setErr('') })
      .catch((e) => setErr(e.message))
  }, [flt, page])
  useEffect(load, [load])
  const set = (k) => (e) => { setFlt({ ...flt, [k]: e.target.value }); setPage(1) }
  const failedCount = data?.summary?.failed_count ?? 0
  return (
    <>
      <div className="eyebrow">Administrasi › Log aktivitas</div>
      <h1>Log Aktivitas Sistem</h1>
      <p className="small">Seluruh aktivitas operasional pengguna. Data tercatat otomatis dan tidak dapat diubah atau dihapus melalui aplikasi.</p>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2,1fr)', gap: 14, margin: '12px 0' }}>
        <div className="card"><div className="small">TOTAL EVENT (FILTER AKTIF)</div><h2>{data?.total ?? '…'}</h2></div>
        <div className="card"><div className="small">GAGAL AKSES / PROSES</div><h2 style={{ color: 'var(--red)' }}>{failedCount}</h2><div className="small">Percobaan masuk &amp; analisis gagal</div></div>
      </div>
      <div className="card" style={{ marginBottom: 12 }}>
        <div className="grid g4" style={{ gap: 10 }}>
          <div><label className="l" htmlFor="lg-dari">Dari tanggal</label><input id="lg-dari" className="inp" type="date" value={flt.dari} onChange={set('dari')} /></div>
          <div><label className="l" htmlFor="lg-sampai">Sampai tanggal</label><input id="lg-sampai" className="inp" type="date" value={flt.sampai} onChange={set('sampai')} /></div>
          <div><label className="l" htmlFor="lg-user">Pengguna</label><select id="lg-user" className="inp" value={flt.user_id} onChange={set('user_id')}><option value="">Semua pengguna</option>{users.map((u) => <option key={u.user_id} value={u.user_id}>{u.nama_lengkap}</option>)}</select></div>
          <div><label className="l" htmlFor="lg-aksi">Kode aksi</label><select id="lg-aksi" className="inp" value={flt.aksi} onChange={set('aksi')}><option value="">Semua aksi</option>{Object.entries(AKSI).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></div>
        </div>
        <div style={{ display: 'flex', gap: 10, marginTop: 10, alignItems: 'center' }}>
          <select className="inp" style={{ maxWidth: 160 }} aria-label="Hasil" value={flt.hasil} onChange={set('hasil')}><option value="">Semua hasil</option><option value="berhasil">Berhasil</option><option value="gagal">Gagal</option></select>
          <button type="button" className="btn sec" onClick={() => { setFlt({ aksi: '', hasil: '', dari: '', sampai: '', user_id: '' }); setPage(1) }}><Icon name="refresh" /> Reset Filter</button>
          <span className="badge b-gy" style={{ marginLeft: 'auto' }}>append-only</span>
        </div>
      </div>
      <Alert icon="shield" style={{ marginBottom: 12 }}><b>Kebijakan privasi &amp; keamanan data log:</b> kata sandi, token, nama pasien, dan isi klinis (anamnesis, citra) tidak ditampilkan pada log; pasien dirujuk dengan referensi netral (mis. #0042). Tidak ada tombol ubah/hapus.</Alert>
      {err && <Alert kind="err" icon="alert">{err}</Alert>}
      {!data ? <Loading /> : (
        <div className="card" style={{ overflow: 'auto' }}>
          <table className="t"><thead><tr><th>Waktu</th><th>Pengguna</th><th>Aksi</th><th>Target / Referensi</th><th>Hasil</th><th>Alamat IP</th></tr></thead><tbody>
            {data.items.length === 0 && <tr><td colSpan="6" className="small">Tidak ada event pada filter ini.</td></tr>}
            {data.items.map((r) => (
              <tr key={r.log_id}>
                <td>{fmtDate(r.created_at)}<div className="small">{fmtTime(r.created_at)}</div></td>
                <td>{r.actor_name && r.actor_name !== 'Tidak diketahui' ? r.actor_name : <i style={{ color: 'var(--red)' }}>Tidak diketahui</i>}</td>
                <td><span className="mono"><b>{r.kode_aksi}</b></span><div className="small">{AKSI[r.kode_aksi] || r.kode_aksi}</div></td>
                <td>{r.keterangan || '—'}</td>
                <td><span className={'badge ' + (r.hasil === 'berhasil' ? 'b-gr' : 'b-r')}>{r.hasil === 'berhasil' ? <><Icon name="check" /> Berhasil</> : <><Icon name="x" /> Gagal</>}</span>{KLINIS.includes(r.kode_aksi) ? <div className="small">klinis</div> : null}</td>
                <td className="mono">{r.ip_address || '—'}</td></tr>))}
          </tbody></table>
          <div className="small" style={{ marginTop: 10, display: 'flex', justifyContent: 'space-between' }}>
            <span>Menampilkan {data.items.length ? (page - 1) * 20 + 1 : 0}–{(page - 1) * 20 + data.items.length} dari {data.total} event</span>
            <span><button type="button" className="btn sec sm" disabled={page <= 1} onClick={() => setPage(page - 1)} aria-label="Halaman sebelumnya">‹</button> Hal. {page}{' '}
              <button type="button" className="btn sec sm" disabled={page * 20 >= data.total} onClick={() => setPage(page + 1)} aria-label="Halaman berikutnya">›</button></span>
          </div>
        </div>)}
    </>)
}
