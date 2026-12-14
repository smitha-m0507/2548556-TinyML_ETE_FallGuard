import { useEffect, useState } from 'react'
import { Activity, AlertTriangle, Camera, CheckCircle2, Link2 } from 'lucide-react'
import { Link } from 'react-router-dom'
import { apiErrorMessage, getHistory, getStatus } from '../api'
import type { HistoryResponse, StatusResponse } from '../types'

export function CombinedMonitoring() {
  const [status, setStatus] = useState<StatusResponse | null>(null)
  const [history, setHistory] = useState<HistoryResponse | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    Promise.all([getStatus(), getHistory(1)])
      .then(([statusData, historyData]) => {
        setStatus(statusData)
        setHistory(historyData)
      })
      .catch(caught => setError(apiErrorMessage(caught)))
  }, [])

  const latest = history?.entries[0] ?? null

  return (
    <>
      <div className="page-header">
        <div><h1>Combined Monitoring</h1><p>Independent sensor and camera capabilities in one view</p></div>
        <span className="pill pill-neutral"><Link2 size={14} />Not synchronized</span>
      </div>

      {error && <div className="card card-pad" style={{ marginBottom: 16, color: '#a54e49' }}>{error}</div>}

      <div className="card card-pad" style={{ marginBottom: 16, background: '#fff9ee', borderColor: '#eee1c7', color: '#806b48', lineHeight: 1.55, fontSize: 13 }}>
        <div style={{ display: 'flex', gap: 9 }}>
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <span><b>Separate evidence streams.</b> Sensor and camera analyses are not synchronized and are never combined into an unsupported fall prediction.</span>
        </div>
      </div>

      <div className="combined-grid">
        <div className="card card-pad">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div><h2 className="card-title">Sensor evidence</h2><p className="card-subtitle">UMAFall recording-level classifier</p></div>
            <Activity size={22} color="#25827b" />
          </div>
          <div style={{ marginTop: 16 }}>
            <span className={`pill ${status?.sensor_ready ? 'pill-good' : 'pill-danger'}`}>
              {status?.sensor_ready ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
              {status ? (status.sensor_ready ? 'Model available' : 'Model unavailable') : 'Checking'}
            </span>
          </div>
          {latest ? (
            <div style={{ marginTop: 16, padding: 14, borderRadius: 12, background: '#f5f8f8' }}>
              <div style={{ color: '#7b8998', fontSize: 11 }}>Latest sensor result</div>
              <b style={{ display: 'block', marginTop: 5, fontSize: 22 }}>{latest.predicted_label}</b>
              <div style={{ marginTop: 8, color: '#617184', fontSize: 12 }}>{latest.input_name}</div>
              <div style={{ marginTop: 5, color: '#617184', fontSize: 12 }}>FALL {(latest.probability_fall * 100).toFixed(2)}% · threshold {latest.threshold.toFixed(2)}</div>
              <div style={{ marginTop: 5, color: '#8493a2', fontSize: 11 }}>{new Date(latest.created_at).toLocaleString()}</div>
            </div>
          ) : (
            <div style={{ marginTop: 16, color: '#8796a5', fontSize: 12 }}>No sensor prediction exists in the active backend process.</div>
          )}
          <Link className="btn btn-secondary" to="/sensor" style={{ marginTop: 16, textDecoration: 'none' }}>Open sensor monitoring</Link>
        </div>

        <div className="card card-pad">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div><h2 className="card-title">Camera evidence</h2><p className="card-subtitle">MediaPipe pose-feature extraction</p></div>
            <Camera size={22} color="#6e8499" />
          </div>
          <div style={{ marginTop: 16 }}>
            <span className={`pill ${status?.camera_feature_extraction_ready ? 'pill-warn' : 'pill-danger'}`}>
              {status?.camera_feature_extraction_ready ? <AlertTriangle size={14} /> : <AlertTriangle size={14} />}
              {status ? (status.camera_feature_extraction_ready ? 'Pose extraction ready; no classifier' : 'Camera unavailable') : 'Checking'}
            </span>
          </div>
          <div style={{ marginTop: 16, padding: 14, borderRadius: 12, background: '#f5f8f8' }}>
            <div style={{ color: '#7b8998', fontSize: 11 }}>Camera result type</div>
            <b style={{ display: 'block', marginTop: 5, fontSize: 16 }}>Pose features and movement metrics</b>
            <div style={{ marginTop: 8, color: '#617184', fontSize: 12 }}>ADL/FALL camera classification is not available.</div>
          </div>
          <Link className="btn btn-secondary" to="/camera" style={{ marginTop: 16, textDecoration: 'none' }}>Open camera monitoring</Link>
        </div>
      </div>

      <div className="card card-pad" style={{ marginTop: 16 }}>
        <h2 className="card-title">Overall system status</h2>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0,1fr))', gap: 10, marginTop: 12 }}>
          <div className="card card-pad"><div className="metric-label">Sensor</div><div className="metric-value" style={{ fontSize: 18 }}>{status?.sensor_ready ? 'Available' : 'Unavailable'}</div></div>
          <div className="card card-pad"><div className="metric-label">Camera</div><div className="metric-value" style={{ fontSize: 18 }}>{status?.camera_feature_extraction_ready ? 'Available' : 'Unavailable'}</div></div>
          <div className="card card-pad"><div className="metric-label">Combined prediction</div><div className="metric-value" style={{ fontSize: 18 }}>Not supported</div></div>
        </div>
      </div>
    </>
  )
}
