import { useRef, useState } from 'react'
import { Activity, AlertCircle, CheckCircle2, LoaderCircle, Upload } from 'lucide-react'
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, CartesianGrid } from 'recharts'
import { apiErrorMessage, predictSensor, replaySensor } from '../api'
import type { SensorPrediction, SensorReplay } from '../types'
import { downloadCsv, downloadJson } from '../utils/download'

type Reading = { index: number; x: number | null; y: number | null; z: number | null }

function parseSensorCsv(text: string): Reading[] {
  const readings: Reading[] = []
  for (const line of text.split(/\r?\n/)) {
    if (!line.trim() || line.trim().startsWith('%')) continue
    const fields = line.split(';').map(field => field.trim())
    if (fields.length < 7) continue
    const sensorType = Number(fields[5])
    const sensorId = Number(fields[6])
    if (sensorType !== 0 || sensorId !== 0) continue
    readings.push({
      index: readings.length,
      x: Number.isFinite(Number(fields[2])) ? Number(fields[2]) : null,
      y: Number.isFinite(Number(fields[3])) ? Number(fields[3]) : null,
      z: Number.isFinite(Number(fields[4])) ? Number(fields[4]) : null,
    })
  }
  const step = Math.max(1, Math.ceil(readings.length / 500))
  return readings.filter((_, index) => index % step === 0)
}

export function SensorMonitoring() {
  const inputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [readings, setReadings] = useState<Reading[]>([])
  const [prediction, setPrediction] = useState<SensorPrediction | null>(null)
  const [replay, setReplay] = useState<SensorReplay | null>(null)
  const [windows, setWindows] = useState(10)
  const [progress, setProgress] = useState(0)
  const [loading, setLoading] = useState<'predict' | 'replay' | null>(null)
  const [error, setError] = useState('')
  const [dragging, setDragging] = useState(false)

  const selectFile = (selected: File | undefined) => {
    if (!selected) return
    setFile(selected)
    setPrediction(null)
    setReplay(null)
    setError('')
    setProgress(0)
    selected.text().then(text => setReadings(parseSensorCsv(text))).catch(() => setReadings([]))
  }

  const runPrediction = async () => {
    if (!file) return
    setLoading('predict')
    setError('')
    setProgress(0)
    try {
      setPrediction(await predictSensor(file, setProgress))
    } catch (caught) {
      setError(apiErrorMessage(caught))
    } finally {
      setLoading(null)
    }
  }

  const runReplay = async () => {
    if (!file) return
    setLoading('replay')
    setError('')
    setProgress(0)
    try {
      setReplay(await replaySensor(file, windows, setProgress))
    } catch (caught) {
      setError(apiErrorMessage(caught))
    } finally {
      setLoading(null)
    }
  }

  const exportSensorJson = () => {
    downloadJson('fallguard-sensor-results.json', { prediction, replay })
  }

  const exportSensorCsv = () => {
    const headers = [
      'result_type',
      'input_name',
      'created_at',
      'window',
      'source_rows',
      'recording_progress',
      'predicted_label',
      'probability_adl',
      'probability_fall',
      'threshold',
    ]
    const rows: unknown[][] = []
    if (prediction) {
      rows.push([
        'recording_prediction',
        prediction.input_name,
        prediction.created_at,
        '',
        '',
        '',
        prediction.predicted_label,
        prediction.probability_adl,
        prediction.probability_fall,
        prediction.threshold,
      ])
    }
    if (replay) {
      replay.predictions.forEach(item => rows.push([
        'replay_window',
        replay.input_name,
        replay.created_at,
        item.window,
        item.source_rows,
        item.recording_progress,
        item.predicted_label,
        item.probability_adl,
        item.probability_fall,
        item.threshold,
      ]))
    }
    downloadCsv('fallguard-sensor-results.csv', headers, rows)
  }

  return (
    <>
      <div className="page-header">
        <div><h1>Sensor Monitoring</h1><p>UMAFall accelerometer upload and replay</p></div>
        <span className="pill pill-good"><Activity size={14} />INT8 sensor model</span>
      </div>

      {error && <div className="card card-pad" style={{ marginBottom: 16, display: 'flex', gap: 9, color: '#a54e49' }}><AlertCircle size={18} />{error}</div>}

      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(280px,.75fr) minmax(360px,1.25fr)', gap: 16 }}>
        <div className="card card-pad">
          <h2 className="card-title">Recording input</h2>
          <p className="card-subtitle">Accepted format: semicolon-separated UMAFall CSV</p>
          <input ref={inputRef} type="file" accept=".csv,text/csv" hidden onChange={event => selectFile(event.target.files?.[0])} />
          <div
            className={`drop-zone ${dragging ? 'dragging' : ''}`}
            style={{ marginTop: 14 }}
            onDragOver={event => { event.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={event => { event.preventDefault(); setDragging(false); selectFile(event.dataTransfer.files?.[0]) }}
          >
            <Upload size={24} color="#6e9694" />
            <b style={{ marginTop: 8, color: '#405268', fontSize: 13 }}>{file ? file.name : 'Choose or drop a sensor CSV'}</b>
            <span style={{ color: '#8a99a8', fontSize: 11, marginTop: 5 }}>{file ? `${(file.size / 1024).toFixed(1)} KB` : 'CSV only · smartphone accelerometer type 0, ID 0'}</span>
            <button className="btn btn-secondary" style={{ marginTop: 12 }} onClick={() => inputRef.current?.click()}><Upload size={14} />Browse file</button>
          </div>

          {(loading || progress > 0) && (
            <div style={{ marginTop: 14 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: '#7b8998', marginBottom: 6 }}>
                <span>{loading ? 'Processing upload' : 'Upload complete'}</span><b>{progress}%</b>
              </div>
              <div className="progress-track"><div className="progress-fill" style={{ width: `${progress}%` }} /></div>
            </div>
          )}

          <div style={{ display: 'flex', gap: 8, marginTop: 14, flexWrap: 'wrap' }}>
            <button className="btn btn-primary" disabled={!file || loading !== null} onClick={runPrediction}>
              {loading === 'predict' ? <LoaderCircle className="animate-spin" size={15} /> : <CheckCircle2 size={15} />}Run prediction
            </button>
            <button className="btn btn-secondary" disabled={!file || loading !== null} onClick={runReplay}>
              {loading === 'replay' ? <LoaderCircle className="animate-spin" size={15} /> : <Activity size={15} />}Replay
            </button>
          </div>
          <label style={{ display: 'flex', alignItems: 'center', gap: 10, marginTop: 12, color: '#718096', fontSize: 12 }}>
            Replay windows
            <input className="field" style={{ width: 78, minHeight: 36 }} type="number" min={1} max={20} value={windows} onChange={event => setWindows(Math.max(1, Math.min(20, Number(event.target.value))))} />
          </label>

          {prediction && (
            <div className={`card card-pad ${prediction.predicted_label === 'FALL' ? 'pill-danger' : 'pill-good'}`} style={{ marginTop: 16 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <div>
                  <div style={{ fontSize: 11, textTransform: 'uppercase', letterSpacing: '.06em' }}>Recording classification</div>
                  <div style={{ fontSize: 27, fontWeight: 800, marginTop: 4 }}>{prediction.predicted_label}</div>
                </div>
                <CheckCircle2 size={28} />
              </div>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, marginTop: 12 }}>
                <div style={{ padding: 10, borderRadius: 9, background: 'rgba(255,255,255,.55)' }}><div style={{ fontSize: 10 }}>ADL probability</div><b>{(prediction.probability_adl * 100).toFixed(2)}%</b></div>
                <div style={{ padding: 10, borderRadius: 9, background: 'rgba(255,255,255,.55)' }}><div style={{ fontSize: 10 }}>FALL probability</div><b>{(prediction.probability_fall * 100).toFixed(2)}%</b></div>
              </div>
              <div style={{ fontSize: 11, marginTop: 9 }}>Classification threshold: {prediction.threshold.toFixed(2)}</div>
              <div style={{ fontSize: 11, marginTop: 5 }}>Source: {prediction.input_name}</div>
              <div style={{ fontSize: 11, marginTop: 5 }}>Timestamp: {new Date(prediction.created_at).toLocaleString()}</div>
            </div>
          )}
          {(prediction || replay) && (
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 12 }}>
              <button className="btn btn-secondary" onClick={exportSensorJson}>Download results JSON</button>
              <button className="btn btn-secondary" onClick={exportSensorCsv}>Download results CSV</button>
            </div>
          )}
        </div>

        <div className="card card-pad">
          <h2 className="card-title">Genuine recording readings</h2>
          <p className="card-subtitle">Actual uploaded smartphone accelerometer values; no synthetic samples</p>
          {readings.length ? (
            <div style={{ height: 280, marginTop: 12 }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={readings}>
                  <CartesianGrid stroke="#edf2f3" vertical={false} />
                  <XAxis dataKey="index" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Line type="monotone" dataKey="x" stroke="#26847f" dot={false} strokeWidth={1.5} name="X axis" />
                  <Line type="monotone" dataKey="y" stroke="#8699aa" dot={false} strokeWidth={1.5} name="Y axis" />
                  <Line type="monotone" dataKey="z" stroke="#c18c67" dot={false} strokeWidth={1.5} name="Z axis" />
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div style={{ height: 280, display: 'grid', placeItems: 'center', color: '#8a99a7', fontSize: 12 }}>Select a valid UMAFall CSV to preview its readings.</div>
          )}

          {replay && (
            <>
              <h3 style={{ margin: '12px 0 4px', fontSize: 14 }}>Sequential replay probabilities</h3>
              <p style={{ margin: '0 0 10px', color: '#7e8c9b', fontSize: 11 }}>{replay.note}</p>
              <div style={{ height: 220 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={replay.predictions}>
                    <CartesianGrid stroke="#edf2f3" vertical={false} />
                    <XAxis dataKey="window" tick={{ fontSize: 10 }} name="Window" />
                    <YAxis domain={[0,1]} tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Line type="monotone" dataKey="probability_fall" stroke="#b85d55" dot={{ r: 3 }} strokeWidth={2} name="FALL probability" />
                    <Line type="monotone" dataKey="probability_adl" stroke="#2c8781" dot={{ r: 3 }} strokeWidth={2} name="ADL probability" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </>
          )}
        </div>
      </div>
    </>
  )
}
