import { useEffect, useState } from 'react'
import { CheckCircle2, Globe2, RefreshCw, Server } from 'lucide-react'
import { api, apiErrorMessage, getStatus } from '../api'
import type { StatusResponse } from '../types'

export function Settings() {
  const [status, setStatus] = useState<StatusResponse | null>(null)
  const [error, setError] = useState('')

  const refresh = async () => {
    try { setStatus(await getStatus()) } catch (caught) { setError(apiErrorMessage(caught)) }
  }

  useEffect(() => {
    const timer = window.setTimeout(() => { void refresh() }, 0)
    return () => window.clearTimeout(timer)
  }, [])
  const baseUrl = api.defaults.baseURL || 'http://127.0.0.1:8000'

  return (
    <>
      <div className="page-header">
        <div><h1>Settings</h1><p>Frontend and backend connection information</p></div>
        <button className="btn btn-secondary" onClick={refresh}><RefreshCw size={15} />Refresh status</button>
      </div>
      {error && <div className="card card-pad" style={{ marginBottom: 16, color: '#a54e49' }}>{error}</div>}
      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(280px,.75fr) minmax(320px,1.25fr)', gap: 16 }}>
        <div className="card card-pad">
          <h2 className="card-title">Backend connection</h2>
          <p className="card-subtitle">Configured through VITE_API_BASE_URL</p>
          <label style={{ display: 'block', marginTop: 14, color: '#7a8999', fontSize: 12 }}>API base URL</label>
          <input className="field" value={baseUrl} readOnly style={{ marginTop: 6 }} />
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 12, color: status ? '#2e7b69' : '#a45d55', fontSize: 12 }}>
            {status ? <CheckCircle2 size={16} /> : <Server size={16} />}{status ? 'FastAPI status endpoint reachable' : 'Status unavailable'}
          </div>
        </div>
        <div className="card card-pad">
          <h2 className="card-title">Service capabilities</h2>
          <p className="card-subtitle">Actual values reported by the backend</p>
          {status ? (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginTop: 14 }}>
              {[
                ['Sensor inference', status.sensor_ready],
                ['Camera feature extraction', status.camera_feature_extraction_ready],
                ['Camera fall classifier', status.camera_classification_available],
              ].map(([label, available]) => (
                <div key={String(label)} className="card card-pad" style={{ borderRadius: 12 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 12, color: '#405268' }}>
                    {available ? <CheckCircle2 size={16} color="#438c78" /> : <Server size={16} color="#a55a54" />}
                    <b>{String(label)}</b>
                  </div>
                  <div style={{ marginTop: 7, color: '#8493a2', fontSize: 11 }}>{available ? 'Available' : 'Unavailable'}</div>
                </div>
              ))}
            </div>
          ) : (
            <div style={{ marginTop: 14, color: '#8796a5', fontSize: 12 }}>No status response has been received.</div>
          )}
          <div style={{ marginTop: 14, display: 'flex', gap: 8, color: '#7d8a99', fontSize: 11 }}>
            <Globe2 size={14} />Process-local history and local-loopback development are active.
          </div>
        </div>
      </div>
    </>
  )
}
