import { useEffect, useState } from 'react'
import Icon from './components/Icon.jsx'
import { fetchBlobUrl } from './api.js'

export const Alert = ({ kind = 'info', icon = 'info', children, style }) => (
  <div className={'alert a-' + kind} style={style} role={kind === 'err' ? 'alert' : undefined}><div><Icon name={icon} /></div><div>{children}</div></div>
)
export const FieldError = ({ msg, id }) => (msg ? <div className="errt" id={id} role="alert">{msg}</div> : null)

export function Modal({ children, onClose, label }) {
  useEffect(() => {
    const h = (e) => e.key === 'Escape' && onClose && onClose()
    document.addEventListener('keydown', h)
    return () => document.removeEventListener('keydown', h)
  }, [onClose])
  return (
    <div className="overlay" onMouseDown={(e) => e.target === e.currentTarget && onClose && onClose()}>
      <div className="modal" role="dialog" aria-modal="true" aria-label={label}>{children}</div>
    </div>
  )
}

export const Stepper = ({ step }) => (
  <div className="steps" aria-label="Langkah screening">
    {[['Pasien & Anamnesis', 'LANGKAH 1'], ['Foto Fundus & Analisis', 'LANGKAH 2'], ['Ringkasan & Verifikasi', 'LANGKAH 3']].map(([t, l], i) => (
      <div key={t} className={'step' + (step === i + 1 ? ' on' : '')} aria-current={step === i + 1 ? 'step' : undefined}>
        <span className="n">{i + 1}</span><div><div className="small">{step === i + 1 ? `${l} AKTIF` : l}</div><b>{t}</b></div>
      </div>))}
  </div>
)

/** Muat foto privat (butuh token) sebagai blob URL. */
export function useBlobUrl(path) {
  const [url, setUrl] = useState(null)
  useEffect(() => {
    if (!path) { setUrl(null); return undefined }
    let live = true, made = null
    fetchBlobUrl(path).then((u) => { made = u; if (live) setUrl(u) }).catch(() => live && setUrl(null))
    return () => { live = false; if (made) URL.revokeObjectURL(made) }
  }, [path])
  return url
}

export function useTitle(t) { useEffect(() => { document.title = t + ' — IrisVision AI' }, [t]) }

export const Loading = ({ text = 'Memuat…' }) => <div className="card" role="status" aria-live="polite"><span className="small">{text}</span></div>
