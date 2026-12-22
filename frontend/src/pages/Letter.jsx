import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { api, downloadFile } from '../api.js'
import Icon from '../components/Icon.jsx'
import { Alert, Loading, useTitle } from '../ui.jsx'
import { useToast } from '../toast.jsx'

// F6: surat rujukan PDF dari backend (reportlab). Token dikirim lewat fetch -> blob (tidak bisa lewat <iframe src> langsung).
export default function Letter() {
  useTitle('Surat Rujukan')
  const { id } = useParams()
  const toast = useToast()
  const [url, setUrl] = useState(null)
  const [err, setErr] = useState('')
  useEffect(() => {
    let made = null
    api(`/api/screenings/${id}/report.pdf`, { raw: true }).then(async (r) => { made = URL.createObjectURL(await r.blob()); setUrl(made) }).catch((e) => setErr(e.message))
    return () => { if (made) URL.revokeObjectURL(made) }
  }, [id])
  if (err) return <><Alert kind="err" icon="alert">{err}</Alert><Link className="btn sec" style={{ marginTop: 12 }} to={`/screening/${id}`}>← Kembali ke Ringkasan</Link></>
  if (!url) return <Loading text="Membuat surat rujukan…" />
  return (
    <>
      <div className="eyebrow">Rekam medis digital • E-Rujukan</div>
      <h1>Pratinjau Surat Rujukan &amp; Ringkasan Screening</h1>
      <div style={{ display: 'flex', gap: 10, margin: '12px 0', flexWrap: 'wrap' }}>
        <Link className="btn sec" to={`/screening/${id}`}>← Kembali ke Ringkasan</Link>
        <button type="button" className="btn" onClick={() => downloadFile(`/api/screenings/${id}/report.pdf`, 'surat_rujukan.pdf').then(() => toast('PDF diunduh.')).catch((e) => toast(e.message))}><Icon name="download" /> Unduh PDF</button>
        <button type="button" className="btn soft" onClick={() => document.getElementById('pdf-frame')?.contentWindow?.print()}><Icon name="printer" /> Cetak</button>
      </div>
      <iframe id="pdf-frame" title="Surat rujukan (PDF)" src={url} style={{ width: '100%', height: '78vh', border: '1px solid #d9e2ec', borderRadius: 12, background: '#fff' }} />
    </>
  )
}
