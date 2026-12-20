import { createContext, useCallback, useContext, useEffect, useState } from 'react'
import { api, setToken } from './api.js'

const Ctx = createContext(null)
export const useAuth = () => useContext(Ctx)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  const [faskes, setFaskes] = useState(null)
  const [ready, setReady] = useState(false)

  const refreshFaskes = useCallback(async (role) => {
    try {
      const pub = await api('/api/faskes')
      if (role === 'admin') {
        try {
          const full = await api('/api/admin/faskes')
          setFaskes({ ...pub, ...full })
          return
        } catch { /* fallback ke publik */ }
      }
      setFaskes(pub)
    } catch {
      setFaskes({ setup_required: false, nama_faskes: 'IrisVision AI', zona_waktu: 'Asia/Jakarta' })
    }
  }, [])

  useEffect(() => {
    const out = () => { setUser(null) }
    window.addEventListener('iris:unauth', out)
    async function boot() {
      let currentUser = null
      try {
        currentUser = await api('/api/me')
        setUser(currentUser)
      } catch {
        setToken(null)
        setUser(null)
      }
      await refreshFaskes(currentUser?.role)
      setReady(true)
    }
    boot()
    return () => window.removeEventListener('iris:unauth', out)
  }, [refreshFaskes])

  const login = useCallback(async (email, password) => {
    const d = await api('/api/auth/login', { method: 'POST', json: { email, password } })
    setToken(d.access_token)
    setUser(d.user)
    await refreshFaskes(d.user?.role)
    return d.user
  }, [refreshFaskes])

  const logout = useCallback(async () => {
    try { await api('/api/auth/logout', { method: 'POST' }) } catch { /* abaikan */ }
    setToken(null)
    setUser(null)
  }, [])

  return (
    <Ctx.Provider value={{ user, faskes, ready, login, logout, setUser, setFaskes, refreshFaskes }}>
      {children}
    </Ctx.Provider>
  )
}
