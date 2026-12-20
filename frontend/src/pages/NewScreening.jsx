import { useEffect, useMemo, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { api, ApiError } from '../api.js'
import Icon from '../components/Icon.jsx'
import { LevelBadge } from '../components/Badges.jsx'
import { Alert, FieldError, Loading, Stepper, useTitle } from '../ui.jsx'
import { useToast } from '../toast.jsx'
import { KELUHAN_LIST, NAME_RE, RM_RE, fmtDate, normName } from '../constants.js'

// Port dari wizard langkah 1 di prototype (newScreening/cariPasien/step1). Rute: /baru (baru) dan /baru/:id (ubah draft).
const EMPTY = { patient_id: null, nama: '', rm: '', tahun: '', jk: '', dm: '', lama: '', gula: '', jg: 'GDS', keluhan: [], catatan: '' }
const FIELD = { nama_pasien: 'nama', no_rm: 'rm', tahun_lahir: 'tahun', jenis_kelamin: 'jk', status_dm: 'dm', lama_dm_tahun: 'lama', gula_darah_mgdl: 'gula', jenis_gula_darah: 'jg', keluhan: 'keluhan' }

function anamCategory(k) {
  if (k.includes('turun_mendadak') || k.includes('kilatan_tirai') || (k.includes('nyeri_mata') && k.includes('mata_merah'))) return 'darurat'
  if (k.includes('kabur_bertahap') || k.includes('floaters')) return 'sedang'
  return k.length ? 'rendah' : null
}

export default function NewScreening() {
  useTitle('Screening Baru')
  const { id } = useParams()
  const nav = useNavigate()
  const toast = useToast()
  const [f, setF] = useState(EMPTY)
  const [cands, setCands] = useState(null)         // null = belum dicari; [] = dikonfirmasi pasien baru
  const [errs, setErrs] = useState({})
  const [busy, setBusy] = useState(false)
  const [loading, setLoading] = useState(!!id)
  const [banner, setBanner] = useState('')

  useEffect(() => {
    if (!id) return
    api(`/api/screenings/${id}`).then((s) => {
      if (s.status !== 'draft') { nav(`/screening/${id}`, { replace: true }); return }
      const a = s.anamnesis, p = s.patient
      setF({ patient_id: p.patient_id, nama: p.nama_pasien, rm: p.no_rm || '', tahun: String(p.tahun_lahir), jk: p.jenis_kelamin, dm: a.status_dm,
        lama: a.lama_dm_tahun ?? '', gula: a.gula_darah_mgdl ?? '', jg: a.jenis_gula_darah || 'GDS', keluhan: a.keluhan || [], catatan: a.catatan_petugas || '' })
    }).catch((e) => setBanner(e.message)).finally(() => setLoading(false))
  }, [id, nav])

  const set = (k, v) => { setF((o) => ({ ...o, [k]: v })); setErrs((o) => ({ ...o, [k]: undefined })) }
  const setNama = (v) => { setF((o) => ({ ...o, nama: v, patient_id: null })); setCands(null); setErrs((o) => ({ ...o, nama: undefined })) }
  const age = f.tahun ? new Date().getFullYear() - Number(f.tahun) : null
  const cat = useMemo(() => anamCategory(f.keluhan), [f.keluhan])

  async function searchPatients(auto) {
    const nama = normName(f.nama), rm = f.rm.trim()
    if (!nama && !rm) { setErrs((o) => ({ ...o, nama: 'Isi nama pasien atau No. RM terlebih dahulu.' })); return null }
    const p = new URLSearchParams(); if (nama) p.set('nama', nama); if (rm) p.set('no_rm', rm)
    const items = await api('/api/patients?' + p)
    if (rm && items.length === 1 && !auto) { choose(items[0]); return items }
    setCands(items); return items
  }
  const choose = (p) => { setF((o) => ({ ...o, patient_id: p.patient_id, nama: p.nama_pasien, rm: p.no_rm || '', tahun: String(p.tahun_lahir), jk: p.jenis_kelamin })); setCands(null); setErrs({}) }
  const toggleKel = (k) => {
    let next
    if (k === 'tidak_ada') next = f.keluhan.includes(k) ? [] : [k]
    else if (f.keluhan.includes(k)) next = f.keluhan.filter((x) => x !== k)
    else next = [...f.keluhan.filter((x) => x !== 'tidak_ada'), k]
    set('keluhan', next)
  }

  function validate() {
    const e = {}, nama = normName(f.nama)
    if (!nama) e.nama = 'Nama pasien wajib diisi.'
    else if (!NAME_RE.test(nama)) e.nama = 'Nama 2–100 karakter: huruf, spasi, titik, koma, apostrof, dan strip (tanpa angka).'
    if (f.rm.trim() && !RM_RE.test(f.rm.trim())) e.rm = 'No. RM maks. 30 karakter: huruf, angka, tanda hubung.'
    const y = Number(f.tahun), now = new Date().getFullYear()
    if (!f.tahun || !Number.isInteger(y) || y < 1900 || y > now) e.tahun = `Tahun lahir harus antara 1900 dan ${now}.`
    if (!f.jk) e.jk = 'Jenis kelamin wajib dipilih.'
    if (!f.dm) e.dm = 'Riwayat diabetes wajib dipilih.'
    if (f.dm === 'ya' && (f.lama === '' || Number(f.lama) < 0 || Number(f.lama) > 80)) e.lama = 'Lama DM wajib diisi (0–80 tahun).'
    if (f.gula !== '' && (Number(f.gula) < 20 || Number(f.gula) > 1000)) e.gula = 'Kadar gula darah harus 20–1000 mg/dL.'
    if (!f.keluhan.length) e.keluhan = "Pilih minimal satu keluhan (atau 'Tidak ada keluhan')."
    return e
  }

  async function submit(toPhoto) {
    setBanner('')
    const e = validate(); setErrs(e)
    if (Object.keys(e).length) { setBanner('Periksa kembali isian yang ditandai merah.'); return }
    setBusy(true)
    try {
      if (!f.patient_id && cands === null) {                       // FR-PAS-07: nama kembar wajib dicek dulu
        const items = await searchPatients(true)
        const same = (items || []).filter((p) => p.nama_pasien.toLowerCase() === normName(f.nama).toLowerCase())
        if (same.length) { setErrs({ nama: 'Nama ini sudah terdaftar. Pilih pasien lama dari daftar di bawah, atau “Daftarkan sebagai pasien baru”.' }); setBanner('Periksa kembali isian yang ditandai merah.'); return }
      }
      const forceNew = !f.patient_id && Array.isArray(cands) && cands.length === 0
      const body = {
        patient_id: f.patient_id || null,
        nama_pasien: normName(f.nama),
        no_rm: f.rm.trim() || null,
        tahun_lahir: Number(f.tahun),
        jenis_kelamin: f.jk,
        force_new_patient: forceNew,
        status_dm: f.dm,
        lama_dm_tahun: f.dm === 'ya' ? Number(f.lama) : null,
        gula_darah_mgdl: f.gula === '' ? null : Number(f.gula),
        jenis_gula_darah: f.gula === '' ? null : f.jg,
        keluhan: f.keluhan,
        catatan_petugas: f.catatan.trim() || null,
      }
      const s = await api(id ? `/api/screenings/${id}` : '/api/screenings', { method: id ? 'PUT' : 'POST', json: body })
      if (toPhoto) nav(`/baru/${s.screening_id}/foto`); else { toast('Draft screening disimpan.'); nav('/') }
    } catch (x) {
      if (x instanceof ApiError) { if (x.field && FIELD[x.field]) setErrs({ [FIELD[x.field]]: x.message }); setBanner(x.message) } else setBanner('Tidak dapat terhubung ke server.')
    } finally { setBusy(false) }
  }

  if (loading) return <Loading />
  const E = (k) => errs[k]
  return (
    <>
      <div className="eyebrow">Alur kerja klinis</div>
      <h1>{id ? 'Ubah Draft Screening' : 'Screening Baru'}</h1>
      <Stepper step={1} />
      <Alert kind="warn" icon="shield">
        <b>PERHATIAN PRIVASI DATA PRIBADI KESEHATAN</b> <span className="badge b-bl">UU PDP</span><br />
        Isi <b>nama pasien saja</b>. <b>DILARANG</b> memasukkan NIK, alamat domisili, atau nomor telepon pasien pada kolom mana pun, termasuk catatan.
        Nama hanya tampil untuk Petugas dan Dokter; Admin Faskes tidak dapat melihatnya.
      </Alert>
      {banner && <Alert kind="err" icon="alert" style={{ marginTop: 10 }}>{banner}</Alert>}
      <div className="grid g21" style={{ marginTop: 16 }}>
        <div>
          <div className="card">
            <div className="eyebrow">Identifikasi rekam medis</div><h2>Data Demografi Pasien</h2>

            <label className="l" htmlFor="f-nama">Nama Pasien <span className="req">*</span> <span className="small" style={{ float: 'right', fontWeight: 400 }}>2–100 karakter, tanpa angka</span></label>
            <div style={{ display: 'flex', gap: 10 }}>
              <input id="f-nama" className={'inp' + (E('nama') ? ' err' : '')} value={f.nama} maxLength={100} placeholder="mis. Budi Santoso" autoComplete="off"
                aria-invalid={!!E('nama')} aria-describedby={E('nama') ? 'e-nama' : undefined} onChange={(e) => setNama(e.target.value)} />
              <button type="button" className="btn" onClick={() => searchPatients(false).catch((x) => setBanner(x.message))}><Icon name="search" /> Cari Pasien</button>
            </div>
            <FieldError id="e-nama" msg={E('nama')} />

            <label className="l" htmlFor="f-rm">No. Rekam Medis <span className="small" style={{ fontWeight: 400 }}>(opsional — membedakan pasien bernama sama)</span></label>
            <input id="f-rm" className={'inp' + (E('rm') ? ' err' : '')} value={f.rm} maxLength={30} placeholder="mis. RM-000518" onChange={(e) => set('rm', e.target.value)} />
            <FieldError msg={E('rm')} />

            {f.patient_id && (
              <Alert kind="info" icon="clock" style={{ marginTop: 12 }}>
                <b>Pasien lama: {f.nama}{f.rm ? ` (${f.rm})` : ''}</b> <span className="badge b-gr">PASIEN LAMA</span>{' '}
                <a href="#ganti" style={{ marginLeft: 8 }} onClick={(e) => { e.preventDefault(); setF((o) => ({ ...o, patient_id: null })) }}>Ganti pasien</a>
              </Alert>)}
            {!f.patient_id && cands && cands.length > 0 && (
              <div className="card" style={{ marginTop: 12, padding: 12 }}>
                <b>Ditemukan {cands.length} pasien dengan nama serupa</b>
                <div className="small" style={{ margin: '4px 0 8px' }}>Pilih pasien yang sesuai agar riwayat tidak tercampur (bedakan dengan no. RM, tahun lahir, dan jenis kelamin).</div>
                <div style={{ overflow: 'auto' }}><table className="t"><thead><tr><th>Nama</th><th>No. RM</th><th>Lahir / JK</th><th>Screening terakhir</th><th /></tr></thead><tbody>
                  {cands.map((p) => (
                    <tr key={p.patient_id}><td><b>{p.nama_pasien}</b></td><td className="mono">{p.no_rm || '–'}</td><td>{p.tahun_lahir} / {p.jenis_kelamin}</td>
                      <td>{p.last_screening_date ? <>{fmtDate(p.last_screening_date)} · <LevelBadge level={p.last_screening_level} /></> : <span className="small">belum ada</span>}</td>
                      <td style={{ textAlign: 'right' }}><button type="button" className="btn sm" onClick={() => choose(p)}>Pilih</button></td></tr>))}
                </tbody></table></div>
                <button type="button" className="btn soft" style={{ marginTop: 10 }} onClick={() => setCands([])}><Icon name="plus" /> Daftarkan sebagai pasien baru</button>
              </div>)}
            {!f.patient_id && cands && cands.length === 0 && (
              <Alert kind="ok" icon="plus" style={{ marginTop: 12 }}>Nama belum terdaftar — <b>pasien baru</b> akan dibuat saat screening disimpan.</Alert>)}

            <div className="grid g2" style={{ marginTop: 6 }}>
              <div>
                <label className="l" htmlFor="f-tahun">Tahun Lahir <span className="req">*</span> {age !== null && age >= 0 && age < 130 && <span className="badge b-gr" style={{ float: 'right' }}>USIA: {age} TAHUN</span>}</label>
                <input id="f-tahun" className={'inp' + (E('tahun') ? ' err' : '')} inputMode="numeric" value={f.tahun} placeholder="mis. 1962" onChange={(e) => set('tahun', e.target.value.replace(/\D/g, '').slice(0, 4))} />
                <FieldError msg={E('tahun')} />
              </div>
              <div>
                <span className="l" id="l-jk">Jenis Kelamin <span className="req">*</span></span>
                <div className="seg" role="radiogroup" aria-labelledby="l-jk">
                  {[['L', 'Laki-laki'], ['P', 'Perempuan']].map(([v, t]) => (
                    <button key={v} type="button" role="radio" aria-checked={f.jk === v} className={f.jk === v ? 'on' : ''} onClick={() => set('jk', v)}>{t}</button>))}
                </div>
                <FieldError msg={E('jk')} />
              </div>
            </div>
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <div className="eyebrow">Faktor risiko metabolik</div>
            <h2>Riwayat Diabetes Melitus (DM) <span className="badge b-ye" style={{ marginLeft: 8 }}>FAKTOR TRIASE</span></h2>
            <span className="l" id="l-dm">Apakah pasien memiliki riwayat diabetes melitus? <span className="req">*</span></span>
            <div className="seg" role="radiogroup" aria-labelledby="l-dm">
              {[['ya', 'Ya'], ['tidak', 'Tidak'], ['tidak_tahu', 'Tidak Tahu']].map(([v, t]) => (
                <button key={v} type="button" role="radio" aria-checked={f.dm === v} className={f.dm === v ? 'on' : ''} onClick={() => { set('dm', v); if (v !== 'ya') set('lama', '') }}>{t}</button>))}
            </div>
            <FieldError msg={E('dm')} />
            <div className="grid g2" style={{ marginTop: 6 }}>
              {f.dm === 'ya' && (
                <div>
                  <label className="l" htmlFor="f-lama">Lama menderita DM (tahun) <span className="req">*</span></label>
                  <input id="f-lama" className={'inp' + (E('lama') ? ' err' : '')} inputMode="numeric" value={f.lama} onChange={(e) => set('lama', e.target.value.replace(/\D/g, '').slice(0, 2))} />
                  <FieldError msg={E('lama')} />
                </div>)}
              <div>
                <label className="l" htmlFor="f-gula">Kadar gula darah terakhir (mg/dL) <span className="small" style={{ fontWeight: 400 }}>(opsional)</span></label>
                <div style={{ display: 'flex', gap: 8 }}>
                  <input id="f-gula" className={'inp' + (E('gula') ? ' err' : '')} inputMode="numeric" value={f.gula} onChange={(e) => set('gula', e.target.value.replace(/\D/g, '').slice(0, 4))} />
                  <div className="seg" role="radiogroup" aria-label="Jenis gula darah">
                    {['GDS', 'GDP'].map((v) => <button key={v} type="button" role="radio" aria-checked={f.jg === v} className={f.jg === v ? 'on' : ''} onClick={() => set('jg', v)}>{v}</button>)}
                  </div>
                </div>
                <FieldError msg={E('gula')} />
              </div>
            </div>
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <div className="eyebrow">Anamnesis khusus</div>
            <div style={{ display: 'flex', justifyContent: 'space-between' }}><h2>Keluhan Gejala Penglihatan <span className="req">*</span></h2><span className="small">Pilih semua yang dirasakan</span></div>
            <div className={E('keluhan') ? 'err' : ''} style={{ borderRadius: 12 }}>
              {KELUHAN_LIST.map(([k, t, d, danger]) => {
                const on = f.keluhan.includes(k)
                return (
                  <label key={k} className={'kel' + (danger ? ' danger' : '')} style={on ? { borderColor: 'var(--p)', background: '#e6f6f3' } : undefined}>
                    <input type="checkbox" checked={on} onChange={() => toggleKel(k)} />
                    <div><b>{t}</b> {danger && <span className="badge b-r"><Icon name="alert" /> RISIKO TINGGI / DARURAT</span>}<br /><small>{d}</small></div>
                  </label>)
              })}
            </div>
            <FieldError msg={E('keluhan')} />
          </div>
        </div>

        <div>
          <div className="card">
            <h3>Catatan Petugas <span className="small" style={{ float: 'right', fontWeight: 400 }}>Opsional</span></h3>
            <label className="l" htmlFor="f-cat" style={{ marginTop: 6 }}>Catatan tambahan</label>
            <textarea id="f-cat" className="inp" rows={4} maxLength={500} placeholder="Tuliskan keluhan penyerta pasien (tanpa data pribadi)..." value={f.catatan} onChange={(e) => set('catatan', e.target.value)} />
            <div className="small" style={{ textAlign: 'right' }}>{f.catatan.length} / 500 karakter</div>
          </div>
          <div className="card" style={{ marginTop: 16 }}>
            <div className="eyebrow">Ringkasan anamnesis (untuk triase)</div>
            <table style={{ width: '100%' }}><tbody>
              <tr><td className="small">Status diabetes</td><td style={{ textAlign: 'right' }}><b>{f.dm === 'ya' ? `DM Positif (${f.lama || '?'} Thn)` : f.dm === 'tidak' ? 'Tidak ada DM' : f.dm === 'tidak_tahu' ? 'Tidak diketahui' : '—'}</b></td></tr>
              <tr><td className="small">Kategori triase anamnesis</td><td style={{ textAlign: 'right' }}>{cat ? <LevelBadge level={cat} /> : '—'}</td></tr>
            </tbody></table>
            <div className="small" style={{ marginTop: 8 }}>Anamnesis hanya dipakai pada aturan triase; ia bukan masukan model AI.</div>
          </div>
          <div className="card" style={{ marginTop: 16, display: 'grid', gap: 10 }}>
            <button type="button" className="btn block" disabled={busy} onClick={() => submit(true)}>{busy ? 'Menyimpan…' : <>Lanjut ke Foto Fundus →</>}</button>
            <button type="button" className="btn soft block" disabled={busy} onClick={() => submit(false)}><Icon name="bookmark" /> Simpan Draft</button>
            <button type="button" className="btn sec block" onClick={() => nav('/')}>Batal</button>
          </div>
        </div>
      </div>
    </>
  )
}
