import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { api, ApiError } from '../api.js'
import Icon from '../components/Icon.jsx'
import { Alert, Loading, Modal, Stepper, useBlobUrl, useTitle } from '../ui.jsx'
import { useToast } from '../toast.jsx'

// Port dari wizard langkah 2 di prototype (slot, pick, upErrHtml, analisis). Rute: /baru/:id/foto
const MAX_MB = 10
const SIDE = { OD: 'Mata Kanan', OS: 'Mata Kiri' }

function Slot({ sid, side, image, onChanged }) {
  const [err, setErr] = useState(null)
  const [warn, setWarn] = useState([])
  const [sharp, setSharp] = useState(null)
  const [busy, setBusy] = useState(false)
  const [over, setOver] = useState(false)
  const input = useRef(null)
  const preview = useBlobUrl(image ? `/api/images/${image.image_id}/file?v=${image.sha256}` : null)

  async function pick(file) {
    if (!file) return
    setErr(null); setWarn([])
    if (!/^image\/(jpeg|png)$/.test(file.type))
      return setErr({ title: 'Foto ditolak: format tidak didukung', message: `Format berkas ${file.type || file.name.split('.').pop()} tidak dapat diproses (HTTP 415). Unggah foto fundus berformat JPEG atau PNG.` })
    if (file.size > MAX_MB * 1024 * 1024)
      return setErr({ title: `Foto ditolak: ukuran melebihi ${MAX_MB} MB`, message: `Ukuran berkas ${(file.size / 1048576).toFixed(1)} MB melebihi batas ${MAX_MB} MB (HTTP 413). Ekspor ulang atau kompres foto.` })
    setBusy(true)
    try {
      const fd = new FormData(); fd.append('sisi_mata', side); fd.append('file', file)
      const r = await api(`/api/screenings/${sid}/images`, { method: 'POST', form: fd })
      setSharp(null)
      setWarn(r.low_resolution_warning ? ['Resolusi foto tergolong rendah (< 512 px). Disarankan mengunggah foto yang lebih tajam.'] : [])
      await onChanged()
    } catch (x) {
      if (x instanceof ApiError) setErr({ title: x.title || 'Foto ditolak', message: x.message }); else setErr({ title: 'Unggah gagal', message: 'Tidak dapat terhubung ke server. Coba lagi.' })
    } finally { setBusy(false); if (input.current) input.current.value = '' }
  }
  async function remove() {
    setErr(null); setBusy(true)
    try { await api(`/api/screenings/${sid}/images/${side}`, { method: 'DELETE' }); setSharp(null); await onChanged() } catch (x) { setErr({ title: 'Gagal menghapus', message: x.message }) } finally { setBusy(false) }
  }
  const drop = (e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files?.[0]) }

  return (
    <div className="card">
      <div className="eyebrow">Foto fundus</div>
      <h2>Mata {side === 'OD' ? 'Kanan (OD)' : 'Kiri (OS)'}</h2>
      {err && <Alert kind="err" icon="alert" style={{ margin: '6px 0 10px' }}><b>{err.title}</b><br /><span style={{ fontSize: 12.5 }}>{err.message}</span></Alert>}
      <div className={'drop' + (over ? ' over' : '')} onDragOver={(e) => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)} onDrop={drop}>
        {image ? (
          <>
            {preview ? <img src={preview} alt={`Foto fundus ${SIDE[side]}`} style={{ maxWidth: '100%', maxHeight: 260, borderRadius: 12 }} /> : <span className="small">Memuat foto…</span>}
            <div className="small" style={{ textAlign: 'left', width: '100%' }}><b>{image.format}</b> • {image.lebar_px}×{image.tinggi_px} px</div>
            <div className="small" style={{ width: '100%', textAlign: 'left', color: 'var(--pd)' }}><Icon name="check" /> Terverifikasi fundus{sharp != null ? ` • ketajaman ${sharp}` : ''}</div>
            {warn.map((w) => <Alert key={w} kind="warn" icon="alert" style={{ width: '100%', margin: 0 }}>{w}</Alert>)}
            <div style={{ display: 'flex', gap: 8 }}>
              <label className="btn sec sm" style={{ cursor: 'pointer' }}>Ganti<input ref={input} className="hide" type="file" accept="image/jpeg,image/png" onChange={(e) => pick(e.target.files[0])} /></label>
              <button type="button" className="btn red sm" disabled={busy} onClick={remove}>Hapus</button>
            </div>
          </>
        ) : (
          <>
            <div className="dropic"><Icon name="upload" /></div>
            <b>{busy ? 'Memeriksa & mengunggah…' : 'Tarik & lepas foto di sini'}</b>
            <span className="small">JPEG/PNG, maks. {MAX_MB} MB</span>
            <label className="btn sm" style={{ cursor: 'pointer' }}>{busy ? 'Mohon tunggu' : 'Pilih Berkas'}
              <input ref={input} className="hide" type="file" accept="image/jpeg,image/png" disabled={busy} onChange={(e) => pick(e.target.files[0])} /></label>
          </>)}
      </div>
    </div>
  )
}

const STEPS = ['Memeriksa kualitas citra', 'Praproses citra (224×224)', 'Inferensi model AI', 'Menghitung aturan triase']

export default function UploadFundus() {
  useTitle('Foto Fundus & Analisis')
  const { id } = useParams()
  const nav = useNavigate()
  const toast = useToast()
  const [s, setS] = useState(null)
  const [err, setErr] = useState('')
  const [running, setRunning] = useState(false)
  const [tick, setTick] = useState(0)
  const [aErr, setAErr] = useState('')
  const abort = useRef(null)

  const load = useCallback(() => api(`/api/screenings/${id}`).then((d) => {
    if (d.status !== 'draft' && d.status !== 'menunggu_dokter') { nav(`/screening/${id}`, { replace: true }); return }
    setS(d)
  }).catch((e) => setErr(e.message)), [id, nav])
  useEffect(() => { load() }, [load])
  useEffect(() => {
    if (!running) return undefined
    setTick(0); const t = setInterval(() => setTick((x) => Math.min(x + 1, STEPS.length - 1)), 700)
    return () => clearInterval(t)
  }, [running])

  async function analyze() {
    setAErr(''); setRunning(true); abort.current = new AbortController()
    try {
      await api(`/api/screenings/${id}/analyze`, { method: 'POST', signal: abort.current.signal })
      toast('Analisis selesai.'); nav(`/screening/${id}`)
    } catch (x) {
      if (x.name === 'AbortError') { setRunning(false); return }
      setAErr(x instanceof ApiError ? x.message : 'Tidak dapat terhubung ke server.')
    }
  }
  const cancel = () => { abort.current?.abort(); setRunning(false); setAErr('') }

  if (err) return <Alert kind="err" icon="alert">{err}</Alert>
  if (!s) return <Loading />
  const img = (side) => s.images.find((i) => i.sisi_mata === side)
  const count = s.images.length
  return (
    <>
      <div className="eyebrow">Alur kerja klinis</div>
      <h1>Foto Fundus &amp; Analisis</h1>
      <Stepper step={2} />
      <div className="card" style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap', marginBottom: 16 }}>
        <b style={{ fontSize: 17, color: 'var(--p)' }}>{s.patient.nama_pasien}</b>
        {s.patient.no_rm && <span className="chip mono">{s.patient.no_rm}</span>}
        <span>{s.patient.usia} th • {s.patient.jenis_kelamin === 'L' ? 'Laki-laki' : 'Perempuan'}</span>
        <span className="small">DM: {s.anamnesis.status_dm === 'ya' ? `Ya, ${s.anamnesis.lama_dm_tahun} th` : s.anamnesis.status_dm === 'tidak' ? 'Tidak' : 'Tidak tahu'}</span>
      </div>
      <div className="grid g2">
        <Slot sid={id} side="OD" image={img('OD')} onChanged={load} />
        <Slot sid={id} side="OS" image={img('OS')} onChanged={load} />
      </div>
      <Alert icon="info" style={{ marginTop: 16 }}>
        Format <b>JPEG/PNG</b>, maksimal <b>{MAX_MB} MB</b> per berkas. Minimal 1 foto (satu OD dan/atau satu OS). Metadata EXIF dihapus saat disimpan.{' '}
        <b>Hanya foto fundus retina yang diterima; gambar lain dan foto yang buram akan ditolak.</b>
      </Alert>
      <div style={{ display: 'flex', gap: 10, marginTop: 16 }}>
        <button type="button" className="btn sec" onClick={() => nav(`/baru/${id}`)}>← Kembali</button>
        <button type="button" className="btn" disabled={count === 0 || running} onClick={analyze}><Icon name="activity" /> Analisis Sekarang</button>
      </div>
      {running && (
        <Modal label="Proses analisis AI">
          <div className="eyebrow">Inferensi aktif</div>
          <h2>{aErr ? 'Analisis gagal' : 'Menganalisis citra fundus…'}</h2>
          {aErr ? <Alert kind="err" icon="alert">{aErr}</Alert> : (
            <>
              <div className="bar" aria-hidden="true"><i style={{ width: `${((tick + 1) / STEPS.length) * 92}%`, background: 'var(--p)', transition: 'width .6s' }} /></div>
              <ul style={{ listStyle: 'none', padding: 0, margin: '14px 0' }}>
                {STEPS.map((t, i) => (
                  <li key={t} style={{ display: 'flex', gap: 10, alignItems: 'center', margin: '8px 0', opacity: i > tick ? 0.45 : 1 }}>
                    <span className={'tick ' + (i < tick ? 'tk-ok' : i === tick ? 'tk-run' : 'tk-wait')}>{i < tick ? <Icon name="check" /> : i === tick ? <Icon name="loader" /> : ''}</span>{t}
                  </li>))}
              </ul>
            </>)}
          <div style={{ display: 'flex', gap: 10, justifyContent: 'flex-end' }}>
            {aErr && <button type="button" className="btn" onClick={analyze}>Coba Lagi</button>}
            <button type="button" className="btn sec" onClick={cancel}>{aErr ? 'Tutup' : 'Batalkan'}</button>
          </div>
        </Modal>)}
    </>
  )
}
