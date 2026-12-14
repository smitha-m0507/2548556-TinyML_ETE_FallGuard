import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Activity, ArrowRight, Camera, Cpu, ShieldCheck } from 'lucide-react'
import { getHistory, getStatus, apiErrorMessage } from '../api'
import type { HistoryResponse, StatusResponse } from '../types'

export function Overview() {
  const [status, setStatus] = useState<StatusResponse | null>(null)
  const [history, setHistory] = useState<HistoryResponse | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    Promise.all([getStatus(), getHistory(5)])
      .then(([statusData, historyData]) => {
        setStatus(statusData)
        setHistory(historyData)
      })
      .catch(error => setError(apiErrorMessage(error)))
  }, [])

  return (
    <>
      <div className="page-header">
        <div>
          <h1>FallGuard Overview</h1>
          <p>Research workspace and live system availability</p>
        </div>
        <span className={`pill ${status ? 'pill-good' : 'pill-neutral'}`}>
          <ShieldCheck size={14} />
          {status ? 'Services available' : 'Checking services'}
        </span>
      </div>

      {error && <div className="card card-pad" style={{ marginBottom: 16, color: '#a54e49' }}>{error}</div>}

      <div className="metric-grid" style={{ marginBottom: 16 }}>
        <div className="card card-pad metric-card">
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <div className="metric-label">Sensor model</div>
            <Activity size={18} color="#25827b" />
          </div>
          <div className="metric-value">{status ? (status.sensor_ready ? 'Available' : 'Unavailable') : 'Checking'}</div>
          <div className="metric-note">INT8 TensorFlow Lite</div>
        </div>
        <div className="card card-pad metric-card">
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <div className="metric-label">Camera pipeline</div>
            <Camera size={18} color="#6e8499" />
          </div>
          <div className="metric-value">{status ? (status.camera_feature_extraction_ready ? 'Experimental' : 'Unavailable') : 'Checking'}</div>
          <div className="metric-note">Pose features only</div>
        </div>
        <div className="card card-pad metric-card">
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <div className="metric-label">Recent predictions</div>
            <Cpu size={18} color="#6e8499" />
          </div>
          <div className="metric-value">{history?.count ?? '—'}</div>
          <div className="metric-note">Process-local history</div>
        </div>
        <div className="card card-pad metric-card">
          <div style={{ display: 'flex', justifyContent: 'space-between' }}>
            <div className="metric-label">Camera classifier</div>
            <ShieldCheck size={18} color="#6e8499" />
          </div>
          <div className="metric-value">Not available</div>
          <div className="metric-note">No invented prediction</div>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0,1.35fr) minmax(280px,.65fr)', gap: 16 }}>
        <div className="card card-pad">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
            <div>
              <h2 className="card-title">Sensor monitoring summary</h2>
              <p className="card-subtitle">Recording-level UMAFall accelerometer inference</p>
            </div>
            <Link className="btn btn-secondary" to="/sensor">Open monitor <ArrowRight size={15} /></Link>
          </div>
          {history && history.entries.length > 0 ? (
            <div className="table-wrap" style={{ marginTop: 16 }}>
              <table>
                <thead><tr><th>Recording</th><th>Result</th><th>FALL</th><th>Time</th></tr></thead>
                <tbody>
                  {history.entries.slice(0, 5).map((entry, index) => (
                    <tr key={`${entry.created_at}-${index}`}>
                      <td>{entry.input_name}</td>
                      <td><span className={`pill ${entry.predicted_label === 'FALL' ? 'pill-danger' : 'pill-good'}`}>{entry.predicted_label}</span></td>
                      <td>{(entry.probability_fall * 100).toFixed(2)}%</td>
                      <td>{new Date(entry.created_at).toLocaleString()}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div style={{ minHeight: 180, display: 'grid', placeItems: 'center', color: '#8796a5', textAlign: 'center' }}>
              <div>No predictions yet.<br /><span style={{ fontSize: 12 }}>Upload a genuine UMAFall CSV to begin.</span></div>
            </div>
          )}
        </div>

        <div className="card card-pad">
          <h2 className="card-title">Quick access</h2>
          <p className="card-subtitle">Supported current workflows</p>
          <div style={{ display: 'grid', gap: 10, marginTop: 16 }}>
            <Link className="card card-pad" to="/sensor" style={{ textDecoration: 'none', borderRadius: 12 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <Activity size={19} color="#247f7d" /><div><b style={{ color: '#2d4057', fontSize: 13 }}>Sensor monitoring</b><div style={{ color: '#82909e', fontSize: 11 }}>Upload or replay a CSV</div></div>
              </div>
            </Link>
            <Link className="card card-pad" to="/camera" style={{ textDecoration: 'none', borderRadius: 12 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <Camera size={19} color="#247f7d" /><div><b style={{ color: '#2d4057', fontSize: 13 }}>Camera analysis</b><div style={{ color: '#82909e', fontSize: 11 }}>Experimental pose features</div></div>
              </div>
            </Link>
            <Link className="card card-pad" to="/combined" style={{ textDecoration: 'none', borderRadius: 12 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <ShieldCheck size={19} color="#247f7d" /><div><b style={{ color: '#2d4057', fontSize: 13 }}>Combined monitoring</b><div style={{ color: '#82909e', fontSize: 11 }}>Separate modality status</div></div>
              </div>
            </Link>
          </div>
          <div style={{ marginTop: 16, padding: '11px 12px', borderRadius: 10, background: '#f3f7f7', color: '#728399', fontSize: 11, lineHeight: 1.55 }}>
            Sensor scores are recording-level research predictions, not medical alerts or live hardware measurements.
          </div>
        </div>
      </div>
    </>
  )
}
