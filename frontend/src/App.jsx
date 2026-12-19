import { Navigate, Route, Routes } from 'react-router-dom'
import Layout from './components/Layout.jsx'
import { useAuth } from './auth.jsx'
import Login from './pages/Login.jsx'
import Queue from './pages/Queue.jsx'
import NewScreening from './pages/NewScreening.jsx'
import UploadFundus from './pages/UploadFundus.jsx'
import ScreeningDetail from './pages/ScreeningDetail.jsx'
import Letter from './pages/Letter.jsx'
import Letters from './pages/Letters.jsx'
import Profile from './pages/Profile.jsx'
import Admin from './pages/Admin.jsx'
import Logs from './pages/Logs.jsx'
import NotFound from './pages/NotFound.jsx'

const STAFF = ['petugas', 'dokter']
const home = (u) => (u.role === 'admin' ? '/admin' : '/')

function Protected({ roles, children }) {
  const { user, ready } = useAuth()
  if (!ready) return null
  if (!user) return <Navigate to="/login" replace />
  if (roles && !roles.includes(user.role)) return <Navigate to={home(user)} replace />
  return children
}

export default function App() {
  const { user } = useAuth()
  const only = (roles, el) => <Protected roles={roles}>{el}</Protected>
  return (
    <Routes>
      <Route path="/login" element={user ? <Navigate to={home(user)} replace /> : <Login />} />
      <Route element={<Protected><Layout /></Protected>}>
        <Route path="/" element={only(STAFF, <Queue />)} />
        <Route path="/verifikasi" element={only(['dokter'], <Queue mode="verifikasi" />)} />
        <Route path="/surat" element={only(STAFF, <Letters />)} />
        <Route path="/baru" element={only(STAFF, <NewScreening />)} />
        <Route path="/baru/:id" element={only(STAFF, <NewScreening />)} />
        <Route path="/baru/:id/foto" element={only(STAFF, <UploadFundus />)} />
        <Route path="/screening/:id" element={only(STAFF, <ScreeningDetail />)} />
        <Route path="/screening/:id/surat" element={only(STAFF, <Letter />)} />
        <Route path="/profil" element={<Profile />} />
        <Route path="/admin" element={only(['admin'], <Admin />)} />
        <Route path="/admin/logs" element={only(['admin'], <Logs />)} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  )
}
