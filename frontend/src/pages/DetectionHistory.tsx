import { useEffect, useState } from 'react'
import { AlertCircle, History, LoaderCircle, Trash2 } from 'lucide-react'
import { apiErrorMessage, clearHistory, getHistory } from '../api'
import type { SensorPrediction } from '../types'

export function DetectionHistory() {
  const [entries, setEntries] = useState<SensorPrediction[]>([])
  const [count, setCount] = useState(0)
  const [loading, setLoading] = useState(true)
  const [clearing, setClearing] = useState(false)
  const [error, setError] = useState('')

  const load = async () => {
    setError('')
    try {
      const response = await getHistory(500)
      setEntries(response.entries)
      setCount(response.count)
    } catch (caught) {
      setError(apiErrorMessage(caught))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    const timer = window.setTimeout(() => { void load() }, 0)
    return () => window.clearTimeout(timer)
  }, [])

  const clear = async () => {
    setClearing(true)
    setError('')
    try {
      await clearHistory()
      setEntries([])
      setCount(0)
    } catch (caught) {
      setError(apiErrorMessage(caught))
    } finally {
      setClearing(false)
    }
  }

  return (
    <>
      <div className="page-header">
        <div><h1>Detection History</h1><p>Sensor predictions stored by the active backend process</p></div>
        <button className="btn btn-danger" disabled={clearing || count === 0} onClick={clear}>
          {clearing ? <LoaderCircle className="animate-spin" size={15} /> : <Trash2 size={15} />}Clear history
        </button>
      </div>

      <div className="card card-pad" style={{ marginBottom: 16, color: '#728399', background: '#f8faf9', fontSize: 12 }}>
        <History size={15} style={{ marginRight: 7, verticalAlign: 'middle' }} />
        Backend history is process-local and resets when the FastAPI process restarts. It is not database-persistent.
      </div>
      {error && <div className="card card-pad" style={{ marginBottom: 16, color: '#a54e49', display: 'flex', gap: 8 }}><AlertCircle size={17} />{error}</div>}

      <div className="card">
        {loading ? (
          <div style={{ minHeight: 260, display: 'grid', placeItems: 'center', color: '#7c8b9b' }}><LoaderCircle className="animate-spin" size={24} /></div>
        ) : entries.length === 0 ? (
          <div style={{ minHeight: 260, display: 'grid', placeItems: 'center', color: '#8796a5', textAlign: 'center' }}>
            <div><History size={28} style={{ margin: '0 auto 8px' }} />No sensor predictions in this process.</div>
          </div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead><tr><th>Timestamp</th><th>Recording / source</th><th>Source type</th><th>Prediction</th><th>ADL</th><th>FALL</th><th>Threshold</th></tr></thead>
              <tbody>
                {entries.map((entry, index) => (
                  <tr key={`${entry.created_at}-${index}`}>
                    <td>{new Date(entry.created_at).toLocaleString()}</td>
                    <td>{entry.input_name}</td>
                    <td>{entry.source_type}</td>
                    <td><span className={`pill ${entry.predicted_label === 'FALL' ? 'pill-danger' : 'pill-good'}`}>{entry.predicted_label}</span></td>
                    <td>{(entry.probability_adl * 100).toFixed(2)}%</td>
                    <td>{(entry.probability_fall * 100).toFixed(2)}%</td>
                    <td>{entry.threshold.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  )
}
