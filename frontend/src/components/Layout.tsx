import { useEffect, useState } from 'react'
import { NavLink, Outlet } from 'react-router-dom'
import {
  Camera,
  ChevronRight,
  CircleUserRound,
  Cpu,
  History,
  LayoutDashboard,
  Menu,
  Settings as SettingsIcon,
  ShieldCheck,
  X,
  Activity,
  Combine,
} from 'lucide-react'
import { motion } from 'framer-motion'
import { checkHealth } from '../api'

const navigation = [
  { to: '/overview', label: 'Overview', icon: LayoutDashboard },
  { to: '/sensor', label: 'Sensor Monitoring', icon: Activity },
  { to: '/camera', label: 'Camera Monitoring', icon: Camera },
  { to: '/combined', label: 'Combined Monitoring', icon: Combine },
  { to: '/history', label: 'Detection History', icon: History },
  { to: '/model', label: 'Model Information', icon: Cpu },
  { to: '/settings', label: 'Settings', icon: SettingsIcon },
]

export function Layout() {
  const [mobileOpen, setMobileOpen] = useState(false)
  const [connected, setConnected] = useState(false)
  const [now, setNow] = useState<Date | null>(null)

  useEffect(() => {
    const initialClock = window.setTimeout(() => setNow(new Date()), 0)
    const clock = window.setInterval(() => setNow(new Date()), 30_000)
    const probe = () => checkHealth().then(() => setConnected(true)).catch(() => setConnected(false))
    probe()
    const connection = window.setInterval(probe, 30_000)
    return () => {
      window.clearTimeout(initialClock)
      window.clearInterval(clock)
      window.clearInterval(connection)
    }
  }, [])

  return (
    <div className="shell-grid">
      {mobileOpen && <button aria-label="Close navigation" className="mobile-overlay" onClick={() => setMobileOpen(false)} />}
      <aside className={`sidebar ${mobileOpen ? 'open' : ''}`}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 11, marginBottom: 24, padding: '0 4px' }}>
          <div style={{ width: 42, height: 42, borderRadius: 12, display: 'grid', placeItems: 'center', background: 'linear-gradient(145deg,#70c2b9,#2a817d)' }}>
            <ShieldCheck size={24} />
          </div>
          <div>
            <div style={{ fontWeight: 800, letterSpacing: '-.02em', fontSize: 18 }}>FallGuard</div>
            <div style={{ color: '#91a7b9', fontSize: 10, marginTop: 2 }}>Intelligent Fall Detection</div>
            <div style={{ color: '#91a7b9', fontSize: 10 }}>& Safety Monitoring</div>
          </div>
          <button className="mobile-menu" style={{ marginLeft: 'auto', border: 0, background: 'transparent', color: 'white' }} onClick={() => setMobileOpen(false)}>
            <X size={20} />
          </button>
        </div>
        <nav>
          {navigation.map(item => {
            const Icon = item.icon
            return (
              <NavLink key={item.to} to={item.to} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`} onClick={() => setMobileOpen(false)}>
                <Icon size={18} />
                <span>{item.label}</span>
                <ChevronRight size={14} style={{ marginLeft: 'auto', opacity: .55 }} />
              </NavLink>
            )
          })}
        </nav>
        <div style={{ marginTop: 'auto', padding: '14px', borderRadius: 12, background: 'rgba(255,255,255,.055)', border: '1px solid rgba(255,255,255,.07)' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: '#cedae6' }}>
            <span style={{ width: 8, height: 8, borderRadius: '99px', background: connected ? '#6bd1a8' : '#e09a86', boxShadow: connected ? '0 0 12px #6bd1a8' : 'none' }} />
            {connected ? 'Backend connected' : 'Backend unavailable'}
          </div>
          <div style={{ fontSize: 10, color: '#91a7b9', marginTop: 7 }}>FastAPI · local service</div>
        </div>
      </aside>

      <main>
        <header className="topbar">
          <button className="mobile-menu btn btn-secondary" style={{ padding: '8px 10px', minHeight: 36 }} onClick={() => setMobileOpen(true)}>
            <Menu size={18} />
          </button>
          <div className="topbar-date" style={{ color: '#748399', fontSize: 13 }}>
            {now?.toLocaleDateString(undefined, { weekday: 'long', month: 'long', day: 'numeric', year: 'numeric' }) ?? 'Loading date'}
            <span style={{ margin: '0 8px', color: '#c4cfd6' }}>·</span>
            {now?.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' }) ?? 'Loading time'}
          </div>
          <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 12 }}>
            <span className={`pill ${connected ? 'pill-good' : 'pill-danger'}`}>
              <span style={{ width: 7, height: 7, borderRadius: '99px', background: connected ? '#49a88e' : '#c65c56' }} />
              {connected ? 'System online' : 'Offline'}
            </span>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, borderLeft: '1px solid #e5ecee', paddingLeft: 12 }}>
              <CircleUserRound size={30} color="#718498" />
              <div style={{ lineHeight: 1.1 }}>
                <div style={{ fontSize: 12, fontWeight: 760 }}>Research Operator</div>
                <div style={{ fontSize: 10, color: '#8290a0', marginTop: 4 }}>FallGuard Studio</div>
              </div>
            </div>
          </div>
        </header>
        <motion.div className="page-content" initial={{ opacity: 0, y: 5 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: .22 }}>
          <Outlet />
        </motion.div>
      </main>
    </div>
  )
}
