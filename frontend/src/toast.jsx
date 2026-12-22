import { createContext, useCallback, useContext, useRef, useState } from 'react'

const Ctx = createContext(() => {})
export const useToast = () => useContext(Ctx)

export function ToastProvider({ children }) {
  const [msg, setMsg] = useState('')
  const timer = useRef(null)
  const toast = useCallback((m) => {
    setMsg(m); clearTimeout(timer.current); timer.current = setTimeout(() => setMsg(''), 3600)
  }, [])
  return (
    <Ctx.Provider value={toast}>
      {children}
      {msg && <div className="toast" role="status" aria-live="polite">{msg}</div>}
    </Ctx.Provider>
  )
}
