import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api.js'
import { LevelBadge } from '../components/Badges.jsx'
import { Alert, Loading, useTitle } from '../ui.jsx'
import { KELAS, fmtDT } from '../constants.js'

// Daftar screening yang sudah diverifikasi -> surat rujukan siap dicetak (nav "Surat Rujukan").
export default function Letters() {
  useTitle('Surat Rujukan')
  const [rows, setRows] = useState(null)
  const [err, setErr] = useState('')
  useEffect(() => { api('/api/screenings?status=selesai&page_size=50').then((d) => setRows(d.items)).catch((e) => setErr(e.message)) }, [])
  if (err) return <Alert kind="err" icon="alert">{err}</Alert>
  if (!rows) return <Loading />
  return (
    <>
      <div className="eyebrow">Rekam medis digital</div>
      <h1>Surat Rujukan</h1>
      <div className="card" style={{ overflow: 'auto' }}>
        <table className="t"><thead><tr><th>Waktu</th><th>Nama Pasien</th><th>Hasil AI</th><th>Level Final</th><th /></tr></thead><tbody>
          {rows.length === 0 && <tr><td colSpan="5" className="small">Belum ada screening yang diverifikasi.</td></tr>}
          {rows.map((r) => (
            <tr key={r.screening_id}><td>{fmtDT(r.created_at)}</td><td><b>{r.nama_pasien}</b>{r.no_rm && <div className="small mono">{r.no_rm}</div>}</td>
              <td>{(r.eyes || []).map((h) => <div key={h.sisi_mata}>{h.sisi_mata}: {KELAS[h.kelas_prediksi] || h.kelas_prediksi}</div>)}</td><td><LevelBadge level={r.triase_final || r.level_risiko} /></td>
              <td><Link className="btn sm" to={`/screening/${r.screening_id}/surat`}>Buka surat ›</Link></td></tr>))}
        </tbody></table>
      </div>
    </>
  )
}
