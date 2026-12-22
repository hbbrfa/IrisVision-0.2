import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, downloadFile } from '../api.js'
import Icon from '../components/Icon.jsx'
import { LevelBadge, StatusBadge } from '../components/Badges.jsx'
import { Alert, useTitle } from '../ui.jsx'
import { useAuth } from '../auth.jsx'
import { useToast } from '../toast.jsx'
import { KELAS, fmtDate, fmtTime } from '../constants.js'

const PAGE = 10
export default function Queue({ mode }) {
  const verif = mode === 'verifikasi'
  useTitle(verif ? 'Verifikasi Dokter' : 'Antrian & Riwayat')
  const { user } = useAuth()
  const toast = useToast()
  const [rows, setRows] = useState(null)
  const [flt, setFlt] = useState({ q: '', level: '', status: '', dari: '', sampai: '' })
  const [page, setPage] = useState(1)
  const [err, setErr] = useState('')

  const params = useCallback(() => {
    const p = new URLSearchParams()
    if (flt.q.trim()) p.set('q', flt.q.trim())
    if (flt.level) p.set('triase', flt.level)
    const st = verif ? 'menunggu_dokter' : flt.status
    if (st) p.set('status', st)
    if (flt.dari) p.set('date_from', flt.dari)
    if (flt.sampai) p.set('date_to', flt.sampai)
    return p
  }, [flt, verif])

  const load = useCallback(() => {
    const p = params(); p.set('page', page); p.set('page_size', PAGE)
    api('/api/screenings?' + p)
      .then((r) => { setRows(r); setErr('') })
      .catch((e) => setErr(e.message))
  }, [params, page])
  useEffect(() => { const t = setTimeout(load, 180); return () => clearTimeout(t) }, [load])
  const set = (k) => (e) => { setFlt({ ...flt, [k]: e.target.value }); setPage(1) }
  const csv = () => downloadFile('/api/screenings/export.csv?' + params(), 'riwayat_screening.csv').then(() => toast('CSV diunduh. Berkas memuat nama pasien — simpan dengan aman.')).catch((e) => toast(e.message))

  const sum = rows?.summary
  const items = rows?.items || []
  const total = rows?.total || 0
  return (
    <>
      <div className="eyebrow">Pusat layanan oftalmologi • Triage real-time</div>
      <h1>{verif ? 'Verifikasi Dokter' : 'Antrian & Riwayat Screening'}</h1>
      <p className="small">{verif ? 'Screening yang menunggu verifikasi dokter; kasus darurat selalu tampil paling atas.' : 'Monitoring antrian screening retina dan riwayat. Kasus darurat selalu tampil paling atas.'}</p>
      {sum && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit,minmax(200px,1fr))', gap: 14, margin: '14px 0' }}>
          <div className="card"><div className="small">PERLU TINDAKAN KLINIS</div><h2>{sum.menunggu_dokter} Pasien</h2><div className="small">Menunggu verifikasi dokter</div></div>
          <div className="card"><div className="small" style={{ color: 'var(--red)' }}><Icon name="alert" /> SEGERA TANGANI / RUJUK</div><h2>{sum.darurat_menunggu} Pasien</h2><div className="small" style={{ color: 'var(--red)' }}>Darurat menunggu</div></div>
          <div className="card"><div className="small">SESI HARI INI</div><h2>{sum.selesai_hari_ini} Pasien</h2><div className="small">Selesai diverifikasi hari ini</div></div>
        </div>)}
      <div className="card" style={{ marginBottom: 12 }}>
        <form className="grid g4" style={{ gap: 10, alignItems: 'end' }} onSubmit={(e) => e.preventDefault()} role="search">
          <div><label className="l" htmlFor="q-q">Pencarian pasien</label><input id="q-q" className="inp" placeholder="Cari nama pasien atau no. RM" value={flt.q} onChange={set('q')} /></div>
          <div><label className="l" htmlFor="q-lv">Level risiko</label><select id="q-lv" className="inp" value={flt.level} onChange={set('level')}><option value="">Semua risiko</option><option value="rendah">Rendah</option><option value="sedang">Sedang</option><option value="darurat">Darurat</option></select></div>
          {!verif && <div><label className="l" htmlFor="q-st">Status</label><select id="q-st" className="inp" value={flt.status} onChange={set('status')}><option value="">Semua status</option><option value="draft">Draft</option><option value="menunggu_dokter">Menunggu dokter</option><option value="selesai">Selesai</option></select></div>}
          <div><label className="l" htmlFor="q-d1">Dari tanggal</label><input id="q-d1" className="inp" type="date" value={flt.dari} onChange={set('dari')} /></div>
          <div><label className="l" htmlFor="q-d2">Sampai tanggal</label><input id="q-d2" className="inp" type="date" value={flt.sampai} onChange={set('sampai')} /></div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button type="button" className="btn sec" onClick={() => { setFlt({ q: '', level: '', status: '', dari: '', sampai: '' }); setPage(1) }}>Reset</button>
            {user.role === 'dokter' && <button type="button" className="btn soft" onClick={csv}><Icon name="download" /> CSV</button>}
          </div>
        </form>
      </div>
      {err && <Alert kind="err" icon="alert">{err}</Alert>}
      <div className="card" style={{ overflow: 'auto' }}>
        <table className="t">
          <thead><tr><th>Waktu</th><th>Nama Pasien</th><th>Hasil Prediksi AI</th><th>Level Risiko</th><th>Status</th><th>Pembuat</th><th><span className="sr-only">Aksi</span></th></tr></thead>
          <tbody>
            {rows && items.length === 0 && <tr><td colSpan="7" className="small">Belum ada screening{flt.q || flt.level || flt.dari ? ' yang cocok dengan filter' : '. Klik “+ Screening Baru”'}.</td></tr>}
            {!rows && <tr><td colSpan="7" className="small">Memuat…</td></tr>}
            {items.map((r) => {
              const lvl = r.triase_final || r.triase_otomatis || r.level_risiko
              const hot = r.triase_otomatis === 'darurat' && r.status === 'menunggu_dokter'
              const eyes = r.eyes || []
              return (
                <tr key={r.screening_id} style={hot ? { background: '#fff1f0' } : undefined}>
                  <td>{hot && <span style={{ color: 'var(--red)' }}><Icon name="alertc" /> </span>}<b>{fmtTime(r.created_at)}</b><div className="small">{fmtDate(r.created_at)}</div></td>
                  <td><b>{r.nama_pasien}</b>{r.no_rm && <div className="small mono">{r.no_rm}</div>}</td>
                  <td>
                    {eyes.length === 0 || eyes.every((h) => !h.kelas_prediksi)
                      ? <span className="small">Belum dianalisis</span>
                      : eyes.map((h) => (
                        <div key={h.sisi_mata}>
                          <span className="chip">{h.sisi_mata}</span>{' '}
                          {h.kelas_prediksi
                            ? <><b>{KELAS[h.kelas_prediksi] || h.kelas_prediksi}</b> <span className="small">{((h.confidence || 0) * 100).toFixed(1)}%</span></>
                            : <span className="small">Belum dianalisis</span>}
                        </div>
                      ))}
                  </td>
                  <td><LevelBadge level={lvl} /></td>
                  <td><StatusBadge status={r.status} /></td>
                  <td>{r.pembuat}</td>
                  <td><Link className="btn sm" to={r.status === 'draft' ? `/baru/${r.screening_id}` : `/screening/${r.screening_id}`}>{r.status === 'draft' ? 'Lanjutkan ›' : 'Buka ›'}</Link></td>
                </tr>)
            })}
          </tbody>
        </table>
        <div className="small" style={{ marginTop: 10, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span>Menampilkan {items.length ? (page - 1) * PAGE + 1 : 0}–{(page - 1) * PAGE + items.length} dari {total} screening</span>
          <span>
            <button type="button" className="btn sec sm" disabled={page <= 1} aria-label="Halaman sebelumnya" onClick={() => setPage(page - 1)}>‹</button>{' '}Hal. {page}{' '}
            <button type="button" className="btn sec sm" disabled={page * PAGE >= total} aria-label="Halaman berikutnya" onClick={() => setPage(page + 1)}>›</button>
          </span>
        </div>
      </div>
    </>
  )
}
