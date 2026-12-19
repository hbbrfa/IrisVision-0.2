import { useCallback, useEffect, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { api, ApiError, parseRsList } from '../api.js'
import Icon from '../components/Icon.jsx'
import { LevelBadge, StatusBadge } from '../components/Badges.jsx'
import { Alert, Loading, useBlobUrl, useTitle } from '../ui.jsx'
import { useAuth } from '../auth.jsx'
import { useToast } from '../toast.jsx'
import { KELAS, KELAS_COLOR, KELAS_KEYS, KEL_LABEL, LVL, REK, REK_DEFAULT, fmtDT, fmtDate, validateReview } from '../constants.js'

const DISCLAIMER = 'Pemberitahuan Regulasi Klinis (CDSS): alat ini memberikan bantuan inferensi machine learning, bukan diagnosis medis final. Tanggung jawab keputusan klinis sepenuhnya berada pada dokter pemeriksa. Hasil Normal tidak menyingkirkan penyakit mata; lakukan pemeriksaan sesuai gejala.'

function parseTriageReasons(alasanStr) {
  if (!alasanStr) return []
  return String(alasanStr)
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const m = line.match(/^(T-\d+)\s+(.*)$/)
      return m ? { id: m[1], t: m[2] } : { id: 'TRIASE', t: line }
    })
}

function Fundus({ s, side }) {
  const [showHeatmap, setShowHeatmap] = useState(false)
  const im = s.images.find((i) => i.sisi_mata === side)
  const hasHeatmap = !!im?.ai_result?.heatmap_path
  const imgPath = im
    ? (showHeatmap && hasHeatmap
      ? `/api/images/${im.image_id}/heatmap?v=${im.sha256}`
      : `/api/images/${im.image_id}/file?v=${im.sha256}`)
    : null
  const url = useBlobUrl(imgPath)
  if (!im) return <div className="small">Tidak ada foto.</div>
  return (
    <>
      <div className="fx">{url ? <img src={url} alt={`Foto fundus ${side}`} /> : <div style={{ color: '#fff', padding: 40, lineHeight: 1.4 }}>Memuat foto…</div>}</div>
      <label className="kel" style={{ marginTop: 12, opacity: hasHeatmap ? 1 : 0.6 }}>
        <input
          type="checkbox"
          checked={showHeatmap && hasHeatmap}
          disabled={!hasHeatmap}
          onChange={(e) => setShowHeatmap(e.target.checked)}
        />
        <div><b>Tampilkan area perhatian (heatmap)</b>
          <small>{hasHeatmap ? 'Area perhatian model (Grad-CAM), bukan lokasi lesi pasti.' : 'Heatmap belum tersedia pada model yang aktif.'}</small></div>
      </label>
      <div className="small">Format {im.format} • {im.lebar_px}×{im.tinggi_px} px</div>
    </>)
}

function ResultCard({ im, ambang, dim }) {
  const r = im.ai_result; if (!r) return null
  const low = r.confidence < ambang
  return (
    <div className="card" style={dim ? { opacity: 0.8 } : undefined}>
      <div className="eyebrow">Hasil utama inferensi AI — {im.sisi_mata === 'OD' ? 'mata kanan (OD)' : 'mata kiri (OS)'}</div>
      <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
        <span style={{ fontSize: 26, fontWeight: 800, color: r.kelas_prediksi === 'NORMAL' ? 'var(--p)' : 'var(--red)' }}>{KELAS[r.kelas_prediksi] || r.kelas_prediksi}</span>
        <span className={'badge ' + (low ? 'b-ye' : 'b-rd')}>{(r.confidence * 100).toFixed(1)}% {low ? '(Rendah)' : '(Tinggi)'}</span>
      </div>
      <div className="small" style={{ marginTop: 4 }}>Model: {r.model_version} • Latency {r.latency_ms ?? '-'} ms</div>
      {low && <Alert kind="warn" icon="alert" style={{ marginTop: 10 }}>Keyakinan rendah — tinjauan manual sangat disarankan.</Alert>}
      <div className="small" style={{ display: 'flex', justifyContent: 'space-between', marginTop: 10 }}><b>DISTRIBUSI PROBABILITAS 4 KELAS</b><span>TOTAL = 100%</span></div>
      {[...KELAS_KEYS].sort((a, b) => (r.probabilitas?.[b] || 0) - (r.probabilitas?.[a] || 0)).map((k) => {
        const val = r.probabilitas?.[k] || 0
        return (
          <div key={k} style={{ margin: '8px 0' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13 }}>
              <span><span style={{ display: 'inline-block', width: 9, height: 9, borderRadius: '50%', background: KELAS_COLOR[k] }} /> {KELAS[k]}</span><b>{(val * 100).toFixed(1)}%</b></div>
            <div className="bar"><i style={{ width: `${val * 100}%`, background: KELAS_COLOR[k] }} /></div>
          </div>
        )
      })}
      <Alert icon="info" style={{ margin: '10px 0 0', fontSize: 12.5 }}>
        {r.kelas_prediksi === 'NORMAL' ? 'Hasil Normal tidak menyingkirkan penyakit mata; lakukan pemeriksaan sesuai gejala.' : 'Hasil AI bersifat indikatif dan tidak menyingkirkan kemungkinan kelainan lain yang tidak masuk dalam cakupan kelas model.'}
      </Alert>
    </div>)
}

function ReviewPanel({ s, faskes, onSaved }) {
  const toast = useToast()
  const r = s.review, auto = s.triase_otomatis
  const rsOptions = parseRsList(faskes?.rs_rujukan)
  const [f, setF] = useState(r
    ? { keputusan: r.keputusan, final: r.triase_final, rek: r.rekomendasi, rs: r.rs_tujuan || '', catatan: r.catatan_dokter || '' }
    : { keputusan: 'setuju', final: auto, rek: REK_DEFAULT[auto] || 'pantau_rutin', rs: '', catatan: '' })
  const [err, setErr] = useState('')
  const [busy, setBusy] = useState(false)
  const set = (k, v) => { setF((o) => ({ ...o, [k]: v })); setErr('') }
  const setKeputusan = (v) => setF((o) => ({ ...o, keputusan: v, final: v === 'setuju' ? auto : (o.final === auto ? (auto === 'darurat' ? 'sedang' : 'darurat') : o.final), rek: v === 'setuju' ? (REK_DEFAULT[auto] || 'pantau_rutin') : o.rek }))
  const setFinal = (l) => setF((o) => ({ ...o, final: l, rek: REK_DEFAULT[l] || 'pantau_rutin' }))

  async function save() {
    const msg = validateReview({ auto, ...f, hasRsOptions: rsOptions.length > 0 })
    if (msg) { setErr(msg); return }
    setBusy(true)
    try {
      await api(`/api/screenings/${s.screening_id}/review`, {
        method: 'PUT',
        json: {
          keputusan: f.keputusan,
          triase_final: f.final,
          rekomendasi: f.rek,
          rs_tujuan: f.rek === 'pantau_rutin' ? null : (f.rs.trim() || null),
          catatan_dokter: f.catatan.trim() || null,
        },
      })
      toast(r ? 'Verifikasi diperbarui.' : 'Verifikasi dokter tersimpan.'); onSaved()
    } catch (x) { setErr(x instanceof ApiError ? x.message : 'Tidak dapat terhubung ke server.') } finally { setBusy(false) }
  }
  const same = f.keputusan === 'setuju'
  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between' }}><h2>Panel Verifikasi Klinis Dokter</h2><span className="badge b-gr">{r ? 'Sudah diverifikasi' : 'Mode Verifikasi Aktif'}</span></div>
      <div className="small">Level otomatis sistem: <LevelBadge level={auto} /></div>
      <span className="l" id="l-kep">1. Keputusan kesesuaian terhadap prediksi AI</span>
      <div className="grid g2" role="radiogroup" aria-labelledby="l-kep">
        <label className={'opt' + (same ? ' on' : '')}><input type="radio" name="kep" checked={same} onChange={() => setKeputusan('setuju')} /> Setuju dengan level AI ({LVL[auto]})</label>
        <label className={'opt' + (!same ? ' on' : '')}><input type="radio" name="kep" checked={!same} onChange={() => setKeputusan('ubah')} /> Ubah level risiko triase</label>
      </div>
      <span className="l" id="l-lvl">2. Tetapkan level risiko final</span>
      <div className="lvl3" role="radiogroup" aria-labelledby="l-lvl">
        {['rendah', 'sedang', 'darurat'].map((l) => (
          <label key={l} className={'opt' + (f.final === l ? ' on' + (l === 'darurat' ? ' d' : '') : '') + (same ? ' dis' : '')} style={{ justifyContent: 'center' }}>
            <input type="radio" name="fl" checked={f.final === l} disabled={same} onChange={() => setFinal(l)} />{LVL[l]}</label>))}
      </div>
      <span className="l" id="l-rek">3. Rekomendasi tindak lanjut klinis</span>
      <div className="lvl3" role="radiogroup" aria-labelledby="l-rek">
        {Object.entries(REK).map(([k, t]) => (
          <label key={k} className={'opt' + (f.rek === k ? ' on' : '')}><input type="radio" name="rek" checked={f.rek === k} onChange={() => set('rek', k)} /> {t}</label>))}
      </div>
      {f.rek !== 'pantau_rutin' && (
        <>
          <label className="l" htmlFor="rs">RS rekanan rujukan {rsOptions.length > 0 ? <span className="req">*</span> : <span className="small" style={{ fontWeight: 400 }}>(opsional)</span>}</label>
          {rsOptions.length > 0 ? (
            <select id="rs" className="inp" value={f.rs} onChange={(e) => set('rs', e.target.value)}>
              <option value="">— Pilih RS rujukan —</option>
              {rsOptions.map((x) => <option key={x} value={x}>{x}</option>)}
            </select>
          ) : (
            <input id="rs" className="inp" value={f.rs} onChange={(e) => set('rs', e.target.value)} placeholder="Nama RS tujuan rujukan (mis. RSUP Dr. Kariadi)" />
          )}
        </>)}
      <label className="l" htmlFor="cat">Catatan medis &amp; instruksi rujukan dokter <span className="small" style={{ float: 'right', fontWeight: 400 }}>Karakter: {f.catatan.length}/1000</span></label>
      <textarea id="cat" className="inp" rows={4} maxLength={1000} value={f.catatan} onChange={(e) => set('catatan', e.target.value)} />
      {err && <Alert kind="err" icon="alert" style={{ marginTop: 10 }}>{err}</Alert>}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 12 }}>
        <span className="small"><Icon name="lock" /> Tercatat otomatis pada log aktivitas.</span>
        <button type="button" className="btn" disabled={busy} onClick={save}><Icon name="check" /> {r ? 'Perbarui Verifikasi' : 'Simpan Verifikasi Dokter'}</button>
      </div>
    </div>)
}

export default function ScreeningDetail() {
  const { id } = useParams()
  const nav = useNavigate()
  const { user, faskes } = useAuth()
  const [s, setS] = useState(null)
  const [side, setSide] = useState(null)
  const [err, setErr] = useState('')
  useTitle('Ringkasan Pasien')

  const load = useCallback(() => api(`/api/screenings/${id}`).then((d) => {
    if (d.status === 'draft') { nav(`/baru/${id}`, { replace: true }); return }
    setS(d); setSide((x) => x || d.images[0]?.sisi_mata)
  }).catch((e) => setErr(e.message)), [id, nav])
  useEffect(() => { load() }, [load])

  if (err) return <Alert kind="err" icon="alert">{err}</Alert>
  if (!s) return <Loading />
  const top = s.review?.triase_final || s.triase_otomatis
  const ambang = faskes?.ambang_confidence ?? 0.5
  const waiting = s.status === 'menunggu_dokter'
  const reasons = parseTriageReasons(s.alasan_triase)
  const hist = s.previous_screenings || []
  return (
    <>
      <div className="card" style={{ display: 'flex', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap', alignItems: 'center', marginBottom: 16 }}>
        <div style={{ display: 'flex', gap: 12, alignItems: 'center', flexWrap: 'wrap' }}>
          <b style={{ fontSize: 20, color: 'var(--p)' }}>{s.patient.nama_pasien}</b>
          {s.patient.no_rm && <span className="chip mono">{s.patient.no_rm}</span>}
          <span>{s.patient.usia} Th ({s.patient.jenis_kelamin === 'L' ? 'Laki-laki' : 'Perempuan'})</span>
          <span className="small"><Icon name="clock" /> {fmtDT(s.created_at)}</span>
        </div>
        <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}><StatusBadge status={s.status} /></div>
        <div className="small" style={{ width: '100%' }}>LEVEL OTOMATIS: <LevelBadge level={s.triase_otomatis} /> &nbsp; LEVEL FINAL: {s.review ? <LevelBadge level={top} /> : <span className="badge b-gy">Belum Diverifikasi</span>}</div>
      </div>
      <div className="grid g21">
        <div>
          <div className="card">
            <h2>Citra Retina Fundus</h2>
            <div className="seg tabs" style={{ marginBottom: 12 }} role="tablist">
              {['OD', 'OS'].map((sd) => {
                const has = s.images.some((i) => i.sisi_mata === sd)
                return <button key={sd} type="button" role="tab" aria-selected={side === sd} className={side === sd ? 'on' : ''} disabled={!has} style={has ? undefined : { opacity: 0.5 }} onClick={() => setSide(sd)}>{sd === 'OD' ? 'Mata Kanan (OD)' : 'Mata Kiri (OS)'}{has ? ' – Ada Foto' : ' – Nihil'}</button>
              })}
            </div>
            <Fundus s={s} side={side} key={side} />
          </div>
          <div className="card" style={{ marginTop: 16 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}><h2>Aturan Triase Otomatis</h2>
              <span className="badge b-rd">{[...new Set(reasons.map((r) => r.id))].join(' · ') || '—'}</span></div>
            <div style={{ background: '#f4f8fb', borderRadius: 12, padding: 14, marginTop: 10 }}>
              <div className="small">Level otomatis: <LevelBadge level={s.triase_otomatis} /></div>
              <div style={{ marginTop: 8 }}><b>Alasan klinis sistem:</b></div>
              <ul style={{ margin: '6px 0 0', paddingLeft: 18 }}>{reasons.map((r, i) => <li key={i} style={{ marginBottom: 4 }}><span className="mono"><b>{r.id}</b></span> {r.t}</li>)}</ul>
            </div>
          </div>
          <div className="card" style={{ marginTop: 16 }}>
            <h3>Riwayat Singkat</h3>
            {hist.length === 0 ? <div className="small">Belum ada riwayat sebelumnya.</div> : (
              <table className="t"><tbody>{hist.map((h) => (
                <tr key={h.screening_id}><td>{fmtDate(h.created_at)}</td><td>{h.ringkasan_ai || '—'}</td><td><LevelBadge level={h.level} /></td>
                  <td><Link className="btn sm sec" to={`/screening/${h.screening_id}`}>Buka</Link></td></tr>))}</tbody></table>)}
          </div>
        </div>
        <div>
          {s.images.map((im) => <div key={im.sisi_mata} style={{ marginBottom: 16 }}><ResultCard im={im} ambang={ambang} dim={im.sisi_mata !== side && s.images.length > 1} /></div>)}
          <div className="card">
            <h2>Anamnesis Ringkas</h2>
            <div className="chips" style={{ margin: '10px 0' }}>
              <span className="cp">DM: <b>{s.anamnesis.status_dm === 'ya' ? `Ya, ${s.anamnesis.lama_dm_tahun} Tahun` : s.anamnesis.status_dm === 'tidak' ? 'Tidak' : 'Tidak tahu'}</b></span>
              {s.anamnesis.gula_darah_mgdl && <span className="cp">{s.anamnesis.jenis_gula_darah}: <b>{s.anamnesis.gula_darah_mgdl} mg/dL</b></span>}
            </div>
            <div className="chips">{s.anamnesis.keluhan.map((k) => <span key={k} className={'cp' + (['turun_mendadak', 'kilatan_tirai'].includes(k) ? ' dg' : '')}>{k === 'tidak_ada' ? <>Keluhan: <b>Tidak ada</b></> : <b>{KEL_LABEL[k] || k}</b>}</span>)}</div>
            {s.anamnesis.catatan_petugas && <Alert icon="file" style={{ margin: '12px 0 0' }}><b>Catatan Petugas:</b> “{s.anamnesis.catatan_petugas}”</Alert>}
          </div>
        </div>
      </div>

      <div style={{ marginTop: 16 }}>
        {user.role === 'dokter' ? <ReviewPanel key={s.review ? 'r' + (s.review.updated_at || s.review.reviewed_at) : 'new'} s={s} faskes={faskes} onSaved={load} /> : (
          <div className="card"><h2>Verifikasi Dokter</h2>
            {s.review ? <p>Diverifikasi oleh <b>{s.review.reviewer_nama || 'Dokter'}</b> — level final <LevelBadge level={s.review.triase_final} />, rekomendasi <b>{REK[s.review.rekomendasi] || s.review.rekomendasi}</b>{s.review.rs_tujuan ? <> ke <b>{s.review.rs_tujuan}</b></> : null}.</p>
              : <p className="small">Menunggu verifikasi dokter. Petugas tidak dapat mengubah hasil klinis.</p>}</div>)}
      </div>
      <div style={{ display: 'flex', gap: 10, marginTop: 16, flexWrap: 'wrap' }}>
        <button type="button" className="btn sec" onClick={() => nav('/')}>← Kembali ke Antrian</button>
        {s.status === 'selesai' && <Link className="btn soft" to={`/screening/${id}/surat`}><Icon name="file" /> Surat Rujukan</Link>}
        {waiting && user.role !== 'dokter' && <span className="small" style={{ alignSelf: 'center' }}>Status: menunggu dokter.</span>}
      </div>
      <Alert kind="warn" icon="scale" style={{ marginTop: 16 }}>{DISCLAIMER}</Alert>
    </>
  )
}
