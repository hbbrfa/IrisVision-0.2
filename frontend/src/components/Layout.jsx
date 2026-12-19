import { useEffect, useState } from 'react'
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import Icon from './Icon.jsx'
import { useAuth } from '../auth.jsx'
import { ROLE } from '../constants.js'

const NAV = {
  admin: [['/admin', 'Administrasi Faskes', 'building'], ['/admin/logs', 'Log Aktivitas', 'clipboard'], ['/profil', 'Profil Saya', 'user']],
  petugas: [['/', 'Antrian & Riwayat', 'clipboard'], ['/surat', 'Surat Rujukan', 'file'], ['/profil', 'Profil Saya', 'user']],
  dokter: [['/', 'Antrian & Riwayat', 'clipboard'], ['/verifikasi', 'Verifikasi Dokter', 'check'], ['/surat', 'Surat Rujukan', 'file'], ['/profil', 'Profil Saya', 'user']],
}
const initials = (n) => n.replace(/^dr\.\s*/i, '').split(/\s+/).map((w) => w[0]).slice(0, 2).join('').toUpperCase()

export default function Layout() {
  const { user, faskes, logout } = useAuth()
  const nav = useNavigate()
  const loc = useLocation()
  const [open, setOpen] = useState(false)
  useEffect(() => { setOpen(false) }, [loc.pathname])
  return (
    <div className="shell">
      <a className="skip" href="#konten">Lewati ke konten</a>
      <aside className={'side' + (open ? ' open' : '')} aria-label="Navigasi utama">
        <div className="logo"><img src="/assets/emblem.webp" alt="" style={{ width: 40, height: 40, borderRadius: '50%', flex: 'none' }} />
          <div><b>IrisVision AI</b><small>CDSS V2.1 OCULAR</small></div></div>
        {user.role !== 'admin' && <button type="button" className="btn block" onClick={() => nav('/baru')}><Icon name="plus" /> Screening Baru</button>}
        <div className="nav-label">{user.role === 'admin' ? 'Manajemen & Sistem' : 'Klinis & Layanan'}</div>
        <nav className="nav" aria-label="Menu">
          {NAV[user.role].map(([to, label, icon]) => (
            <NavLink key={to} to={to} end={to === '/'} className={({ isActive }) => (isActive ? 'on' : undefined)}><Icon name={icon} /> {label}</NavLink>))}
        </nav>
      </aside>
      <div className="main">
        <div className="top">
          <button type="button" className="menu-btn" aria-label="Buka menu" aria-expanded={open} onClick={() => setOpen(!open)}><Icon name={open ? 'x' : 'clipboard'} /></button>
          <span className="fk"><Icon name="building" /> {faskes?.nama_faskes}</span>
          <div className="usr"><div><b>{user.nama_lengkap}</b><span className="chip">{ROLE[user.role]}</span></div>
            <div className="av" aria-hidden="true">{initials(user.nama_lengkap)}</div>
            <button type="button" className="btn red sm" onClick={async () => { await logout(); nav('/login') }}>Keluar</button></div>
        </div>
        <main className="page" id="konten" tabIndex={-1}><Outlet /></main>
      </div>
    </div>
  )
}
