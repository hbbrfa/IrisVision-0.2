// Klien API. Token JWT disimpan di sessionStorage dan didukung bersama cookie HttpOnly.
const KEY = 'iris_token'
export const getToken = () => sessionStorage.getItem(KEY)
export const setToken = (t) => (t ? sessionStorage.setItem(KEY, t) : sessionStorage.removeItem(KEY))

export class ApiError extends Error {
  constructor(status, body) {
    super(body?.error?.message || body?.detail || `Terjadi kesalahan pada server (HTTP ${status}).`)
    this.status = status
    this.code = body?.error?.code
    this.title = body?.error?.title
    this.field = body?.error?.field
  }
}

/** api('/api/screenings', {method:'POST', json:{...}})  |  {form: FormData}  |  {raw:true} untuk Response mentah */
export async function api(path, { method = 'GET', json, form, raw, signal } = {}) {
  const headers = {}
  const t = getToken()
  if (t) headers.Authorization = `Bearer ${t}`
  let body
  if (json !== undefined) { headers['Content-Type'] = 'application/json'; body = JSON.stringify(json) }
  if (form) body = form
  const res = await fetch(path, { method, headers, body, signal, credentials: 'include' })
  if (res.status === 401 && t) { setToken(null); window.dispatchEvent(new Event('iris:unauth')) }
  if (!res.ok) {
    let data = null
    try { data = await res.json() } catch { /* bukan JSON */ }
    throw new ApiError(res.status, data)
  }
  if (raw) return res
  if (res.status === 204) return null
  return res.json()
}

/** Foto privat butuh autentikasi -> ambil sebagai blob lalu pakai URL.createObjectURL */
export async function fetchBlobUrl(path) {
  const res = await api(path, { raw: true })
  return URL.createObjectURL(await res.blob())
}

/** Ambil berkas (PDF/CSV) dengan autentikasi lalu picu unduhan. */
export async function downloadFile(path, filename) {
  const res = await api(path, { raw: true })
  const url = URL.createObjectURL(await res.blob())
  const a = document.createElement('a'); a.href = url; a.download = filename; document.body.appendChild(a); a.click(); a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 5000)
}

export function parseRsList(raw) {
  if (Array.isArray(raw)) return raw.map((s) => String(s).trim()).filter(Boolean)
  if (!raw) return []
  return String(raw).split('\n').map((s) => s.trim()).filter(Boolean)
}
