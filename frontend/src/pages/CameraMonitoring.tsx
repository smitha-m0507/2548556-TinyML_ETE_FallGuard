import { useEffect, useRef, useState } from 'react'
import { AlertTriangle, Camera, CheckCircle2, LoaderCircle, Upload, Video, VideoOff } from 'lucide-react'
import { Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, CartesianGrid } from 'recharts'
import { analyzeCamera, analyzeCameraLive, apiErrorMessage, getCameraSampleFile, getCameraSamples, getStatus } from '../api'
import type { CameraAnalysis, CameraLiveAnalysis, CameraSample, StatusResponse } from '../types'
import { downloadCsv, downloadJson } from '../utils/download'

export function CameraMonitoring() {
  const inputRef = useRef<HTMLInputElement>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const [file, setFile] = useState<File | null>(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [analysis, setAnalysis] = useState<CameraAnalysis | null>(null)
  const [progress, setProgress] = useState(0)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [webcamOn, setWebcamOn] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [videoMetadata, setVideoMetadata] = useState<{ duration: number; width: number; height: number } | null>(null)
  const [cameraStatus, setCameraStatus] = useState<StatusResponse | null>(null)
  const [samples, setSamples] = useState<CameraSample[]>([])
  const [selectedSampleId, setSelectedSampleId] = useState('')
  const [sampleLoading, setSampleLoading] = useState(false)
  const [liveAnalysis, setLiveAnalysis] = useState<CameraLiveAnalysis | null>(null)
  const [liveError, setLiveError] = useState('')
  const liveFrameRef = useRef<HTMLCanvasElement | null>(null)
  const detectionActiveRef = useRef(false)
  const lastDetectionTimeRef = useRef(0)

  useEffect(() => () => {
    streamRef.current?.getTracks().forEach(track => track.stop())
  }, [])

  useEffect(() => {
    if (!previewUrl) return
    return () => URL.revokeObjectURL(previewUrl)
  }, [previewUrl])

  useEffect(() => {
    if (!webcamOn || !videoRef.current || !streamRef.current) return
    videoRef.current.srcObject = streamRef.current
    void videoRef.current.play().catch(caught => {
      setError(caught instanceof Error ? caught.message : 'The webcam preview could not start.')
    })
  }, [webcamOn])

  useEffect(() => {
    const canvas = liveFrameRef.current
    const video = videoRef.current
    if (!canvas || !video || !liveAnalysis?.bbox) {
      if (canvas) {
        const ctx = canvas.getContext('2d')
        if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height)
      }
      return
    }
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const [x1, y1, x2, y2] = liveAnalysis.bbox
    const isFall = liveAnalysis.experimental_label === 'FALL'
    ctx.strokeStyle = isFall ? '#a54e49' : '#167d86'
    ctx.lineWidth = 4
    ctx.beginPath()
    ctx.rect(x1 * canvas.width, y1 * canvas.height, (x2 - x1) * canvas.width, (y2 - y1) * canvas.height)
    ctx.stroke()
    ctx.fillStyle = isFall ? '#a54e49' : '#167d86'
    ctx.font = 'bold 14px sans-serif'
    ctx.textBaseline = 'top'
    ctx.fillRect(
      x1 * canvas.width,
      Math.max(0, y1 * canvas.height - 22),
      Math.min(150, (x2 - x1) * canvas.width),
      20
    )
    ctx.fillStyle = '#fff'
    ctx.fillText(
      `${liveAnalysis.experimental_label} F${(liveAnalysis.experimental_probability_fall * 100).toFixed(0)}% A${(liveAnalysis.experimental_probability_adl * 100).toFixed(0)}%`,
      x1 * canvas.width + 4,
      Math.max(2, y1 * canvas.height - 20)
    )
  }, [liveAnalysis])

  useEffect(() => {
    let active = true
    getStatus()
      .then(status => {
        if (active) setCameraStatus(status)
      })
      .catch(caught => {
        if (active) setError(apiErrorMessage(caught))
      })
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    let active = true
    getCameraSamples()
      .then(items => {
        if (active) setSamples(items)
      })
      .catch(caught => {
        if (active) setError(apiErrorMessage(caught))
      })
    return () => {
      active = false
    }
  }, [])

  const selectFile = (selected: File | undefined) => {
    if (!selected) return
    if (previewUrl) URL.revokeObjectURL(previewUrl)
    setFile(selected)
    setSelectedSampleId('')
    setPreviewUrl(URL.createObjectURL(selected))
    setVideoMetadata(null)
    setAnalysis(null)
    setError('')
    setProgress(0)
  }

  const selectSample = async (sampleId: string) => {
    const sample = samples.find(item => item.sample_id === sampleId)
    if (!sample) return
    setSampleLoading(true)
    setError('')
    try {
      const sampleFile = await getCameraSampleFile(sample)
      selectFile(sampleFile)
      setSelectedSampleId(sample.sample_id)
    } catch (caught) {
      setError(apiErrorMessage(caught))
    } finally {
      setSampleLoading(false)
    }
  }

  const runAnalysis = async () => {
    if (!file) return
    setLoading(true)
    setError('')
    setProgress(0)
    try {
      setAnalysis(await analyzeCamera(file, setProgress))
    } catch (caught) {
      setError(apiErrorMessage(caught))
    } finally {
      setLoading(false)
    }
  }

  const runLiveDetection = async () => {
    const video = videoRef.current
    if (!video || !video.videoWidth || !video.videoHeight) return
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.drawImage(video, 0, 0)
    const blob = await new Promise<Blob | null>(resolve =>
      canvas.toBlob(resolve, 'image/jpeg', 0.8)
    )
    if (!blob) return
    const file = new File([blob], 'live-frame.jpg', { type: 'image/jpeg' })
    setLiveError('')
    try {
      setLiveAnalysis(await analyzeCameraLive(file))
    } catch (caught) {
      setLiveError(apiErrorMessage(caught))
    }
  }

  const startLiveDetection = () => {
    if (detectionActiveRef.current) return
    detectionActiveRef.current = true
    const loop = async () => {
      if (!detectionActiveRef.current) return
      const now = Date.now()
      if (now - lastDetectionTimeRef.current > 500) {
        lastDetectionTimeRef.current = now
        void runLiveDetection()
      }
      requestAnimationFrame(loop)
    }
    requestAnimationFrame(loop)
  }

  const stopLiveDetection = () => {
    detectionActiveRef.current = false
    setLiveAnalysis(null)
    setLiveError('')
  }

  const exportLiveJson = () => {
    if (liveAnalysis) downloadJson('fallguard-camera-live.json', liveAnalysis)
  }

  const exportLiveCsv = () => {
    if (!liveAnalysis) return
    const row = liveAnalysis.frame_features[0] ?? {}
    const headers = ['experimental_label', 'experimental_probability_adl', 'experimental_probability_fall', ...liveAnalysis.feature_names]
    const values = [liveAnalysis.experimental_label, liveAnalysis.experimental_probability_adl, liveAnalysis.experimental_probability_fall, ...liveAnalysis.feature_names.map(name => row[name])]
    downloadCsv('fallguard-camera-live.csv', headers, [values])
  }

  const toggleWebcam = async () => {
    if (webcamOn) {
      streamRef.current?.getTracks().forEach(track => track.stop())
      streamRef.current = null
      setWebcamOn(false)
      stopLiveDetection()
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
      streamRef.current = stream
      setWebcamOn(true)
      setError('')
      startLiveDetection()
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Webcam access was not available.')
    }
  }

  const chartRows = analysis?.frame_features.slice(0, 300).map((row, index) => {
    const result: Record<string, number | null | string> = { index }
    analysis.feature_names.forEach((name, column) => {
      if (['body_vertical_position','body_tilt_degrees','hip_trajectory_y','joint_velocity_mean','mean_landmark_visibility'].includes(name)) {
        result[name] = row[column]
      }
    })
    return result
  }) ?? []

  const exportCameraJson = () => {
    if (analysis) downloadJson('fallguard-camera-analysis.json', analysis)
  }

  const exportCameraCsv = () => {
    if (!analysis) return
    const rows = analysis.frame_features.map((row, index) => [index, ...row])
    downloadCsv('fallguard-camera-frame-features.csv', ['sampled_frame_index', ...analysis.feature_names], rows)
  }

  return (
    <>
      <div className="page-header">
        <div><h1>Camera Monitoring</h1><p>Experimental pose and temporal feature analysis</p></div>
        <span className={`pill ${cameraStatus?.camera_feature_extraction_ready ? 'pill-good' : 'pill-warn'}`}>
          {cameraStatus?.camera_feature_extraction_ready ? <CheckCircle2 size={14} /> : <AlertTriangle size={14} />}
          {cameraStatus
            ? cameraStatus.camera_feature_extraction_ready ? 'Pose analysis ready' : 'Pose analysis unavailable'
            : 'Checking camera service'}
        </span>
      </div>

      <div className="card card-pad" style={{ marginBottom: 16, background: '#fff9ee', borderColor: '#eee1c7' }}>
        <div style={{ display: 'flex', gap: 9, color: '#806b48', lineHeight: 1.55, fontSize: 13 }}>
          <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
          <span><b>Camera pose analysis.</b> The MediaPipe service is {cameraStatus?.camera_feature_extraction_ready ? 'ready' : 'being checked'} and extracts body landmarks and movement features from uploaded video. Fall classification is not available; no ADL/FALL scores are produced.</span>
        </div>
      </div>

      {error && <div className="card card-pad" style={{ marginBottom: 16, color: '#a54e49' }}>{error}</div>}

      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(280px,.85fr) minmax(360px,1.15fr)', gap: 16 }}>
        <div className="card card-pad">
          <h2 className="card-title">Video input</h2>
          <p className="card-subtitle">Upload a supported recording or preview the webcam</p>
          <label htmlFor="camera-sample" style={{ display: 'block', marginTop: 14, color: '#7a8999', fontSize: 12 }}>Or choose a bundled demo video</label>
          <select
            id="camera-sample"
            className="field"
            style={{ marginTop: 6 }}
            value={selectedSampleId}
            disabled={sampleLoading || samples.length === 0}
            onChange={event => { void selectSample(event.target.value) }}
          >
            <option value="">{sampleLoading ? 'Loading demo video...' : 'Select an ADL or FALL dataset clip'}</option>
            {samples.map(sample => (
              <option key={sample.sample_id} value={sample.sample_id}>
                {sample.category} dataset · {sample.name}
              </option>
            ))}
          </select>
          <p style={{ color: '#8796a5', fontSize: 10, margin: '5px 0 0' }}>ADL/FALL identifies the source dataset folder only; it is not a model prediction.</p>
          <input ref={inputRef} type="file" accept=".mp4,.avi,.mov,.mkv,.mpeg,.mpg,.wmv,.webm,video/*" hidden onChange={event => selectFile(event.target.files?.[0])} />

          <div
            className={`drop-zone ${dragging ? 'dragging' : ''}`}
            style={{ marginTop: 14, minHeight: 120 }}
            onDragOver={event => { event.preventDefault(); setDragging(true) }}
            onDragLeave={() => setDragging(false)}
            onDrop={event => { event.preventDefault(); setDragging(false); selectFile(event.dataTransfer.files?.[0]) }}
          >
            <Upload size={23} color="#6e9694" />
            <b style={{ marginTop: 8, color: '#405268', fontSize: 13 }}>{file ? file.name : 'Choose or drop a video'}</b>
            <span style={{ color: '#8a99a8', fontSize: 11, marginTop: 5 }}>MP4, AVI, MOV, MKV, MPEG, MPG, WMV, or WEBM</span>
            <button className="btn btn-secondary" style={{ marginTop: 12 }} onClick={() => inputRef.current?.click()}><Upload size={14} />Browse video</button>
          </div>

          {previewUrl && (
            <>
              <video
                src={previewUrl}
                controls
                onLoadedMetadata={event => {
                  const video = event.currentTarget
                  setVideoMetadata({
                    duration: Number.isFinite(video.duration) ? video.duration : 0,
                    width: video.videoWidth,
                    height: video.videoHeight,
                  })
                }}
                style={{ width: '100%', maxHeight: 210, objectFit: 'contain', marginTop: 12, borderRadius: 12, background: '#111820' }}
              />
              {videoMetadata && (
                <div style={{ display: 'flex', gap: 7, flexWrap: 'wrap', marginTop: 8 }}>
                  <span className="pill pill-neutral">{videoMetadata.width} x {videoMetadata.height}</span>
                  <span className="pill pill-neutral">{videoMetadata.duration.toFixed(1)} sec</span>
                </div>
              )}
            </>
          )}

          {(loading || progress > 0) && (
            <div style={{ marginTop: 12 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: '#7b8998', marginBottom: 6 }}>
                <span>{loading ? (progress >= 100 ? 'Extracting pose features' : 'Uploading video') : 'Upload complete'}</span><b>{progress}%</b>
              </div>
              <div className="progress-track"><div className="progress-fill" style={{ width: `${progress}%` }} /></div>
            </div>
          )}

          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 14 }}>
            <button className="btn btn-primary" disabled={!file || loading} onClick={runAnalysis}>
              {loading ? <LoaderCircle className="animate-spin" size={15} /> : <Camera size={15} />}Analyze features
            </button>
            <button className="btn btn-secondary" onClick={toggleWebcam}>
              {webcamOn ? <VideoOff size={15} /> : <Video size={15} />}{webcamOn ? 'Stop webcam preview' : 'Start webcam preview'}
            </button>
          </div>
          <p style={{ color: '#8796a5', fontSize: 11, margin: '10px 0 0' }}>Webcam preview is browser-only. It is not uploaded or classified by this endpoint.</p>
        </div>

        <div className="card card-pad">
          <h2 className="card-title">Analysis results</h2>
          <p className="card-subtitle">Pose detection and extracted temporal feature summary</p>
          {!analysis ? (
            <div style={{ minHeight: 300, display: 'grid', placeItems: 'center', color: '#8796a5', textAlign: 'center', fontSize: 12 }}>
              Upload a supported video to run experimental pose analysis.
            </div>
          ) : (
            <>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0,1fr))', gap: 10, marginTop: 14 }}>
                <div className="card card-pad metric-card"><div className="metric-label">Sampled frames</div><div className="metric-value">{analysis.sampled_frame_count}</div></div>
                <div className="card card-pad metric-card"><div className="metric-label">Pose frames</div><div className="metric-value">{analysis.pose_detected_frames}</div></div>
                <div className="card card-pad metric-card"><div className="metric-label">Detection rate</div><div className="metric-value">{(analysis.pose_detection_rate * 100).toFixed(1)}%</div></div>
                <div className="card card-pad metric-card"><div className="metric-label">Visible landmarks</div><div className="metric-value">{analysis.mean_visible_landmarks.toFixed(2)}</div></div>
              </div>
              <div style={{ display: 'flex', gap: 8, marginTop: 10, flexWrap: 'wrap' }}>
                <span className="pill pill-neutral">Label: {analysis.label}</span>
                <span className="pill pill-neutral">{analysis.feature_names.length} features</span>
                <span className="pill pill-neutral">{analysis.frames_returned} preview frames</span>
                {analysis.source_width > 0 && <span className="pill pill-neutral">{analysis.source_width} x {analysis.source_height}</span>}
                <span className="pill pill-neutral">{analysis.source_fps.toFixed(1)} source FPS</span>
                <span className="pill pill-neutral">{analysis.duration_seconds.toFixed(1)} sec</span>
              </div>
              {chartRows.length > 0 && (
                <>
                  <div style={{ height: 250, marginTop: 14 }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={chartRows}>
                        <CartesianGrid stroke="#edf2f3" vertical={false} />
                        <XAxis dataKey="index" tick={{ fontSize: 10 }} />
                        <YAxis tick={{ fontSize: 10 }} />
                        <Tooltip />
                        {analysis.feature_names.includes('body_vertical_position') && <Line dataKey="body_vertical_position" dot={false} stroke="#27817c" strokeWidth={1.5} name="Vertical position" />}
                        {analysis.feature_names.includes('body_tilt_degrees') && <Line dataKey="body_tilt_degrees" dot={false} stroke="#b47758" strokeWidth={1.5} name="Body tilt" />}
                        {analysis.feature_names.includes('hip_trajectory_y') && <Line dataKey="hip_trajectory_y" dot={false} stroke="#8598aa" strokeWidth={1.5} name="Hip Y" />}
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                  <h3 style={{ margin: '14px 0 5px', fontSize: 13 }}>Frame-level feature preview</h3>
                  <p style={{ color: '#8796a5', fontSize: 10, margin: '0 0 6px' }}>
                    Showing up to 12 of {analysis.frames_returned} sampled frames. Missing or low-visibility values appear as dashes.
                  </p>
                  <div className="table-wrap" style={{ maxHeight: 260 }}>
                    <table>
                      <thead>
                        <tr>
                          <th>Sample</th>
                          {['body_vertical_position', 'body_tilt_degrees', 'hip_trajectory_y', 'joint_velocity_mean', 'mean_landmark_visibility'].map(name => (
                            analysis.feature_names.includes(name) && <th key={name}>{name.replaceAll('_', ' ')}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {chartRows.slice(0, 12).map((row, rowIndex) => (
                          <tr key={rowIndex}>
                            <td>{rowIndex}</td>
                            {['body_vertical_position', 'body_tilt_degrees', 'hip_trajectory_y', 'joint_velocity_mean', 'mean_landmark_visibility'].map(name => (
                              analysis.feature_names.includes(name) && (
                                <td key={name}>
                                  {typeof row[name] === 'number' ? row[name].toFixed(3) : '—'}
                                </td>
                              )
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                  <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 12 }}>
                    <button className="btn btn-secondary" onClick={exportCameraJson}>Download analysis JSON</button>
                    <button className="btn btn-secondary" onClick={exportCameraCsv}>Download frame features CSV</button>
                  </div>
                  {analysis.features_truncated && (
                    <p style={{ color: '#8796a5', fontSize: 10, marginTop: 7 }}>Exports contain the {analysis.frames_returned}-frame response preview; the analysis response is capped to limit size.</p>
                  )}
                </>
              )}
            </>
          )}
        </div>
      </div>

      <div style={{ maxWidth: 900, margin: '24px auto 0', padding: 0 }}>
        <div className="card card-pad" style={{ textAlign: 'center' }}>
          <h2 className="card-title" style={{ fontSize: 18, textAlign: 'center' }}>Live Camera Classification</h2>
          <p className="card-subtitle" style={{ textAlign: 'center', marginBottom: 14 }}>Continuous MediaPipe Pose + experimental heuristic on the webcam feed. Not medically validated.</p>
          <div style={{ display: 'flex', justifyContent: 'center', gap: 8, marginBottom: 12 }}>
            <button className="btn btn-secondary" onClick={toggleWebcam}>
              {webcamOn ? <VideoOff size={15} /> : <Video size={15} />}
              {webcamOn ? 'Stop camera' : 'Start camera'}
            </button>
          </div>
          <div style={{ position: 'relative', width: '100%', maxHeight: 420, borderRadius: 12, overflow: 'hidden', background: '#111820', margin: '0 auto', display: 'flex', justifyContent: 'center' }}>
            <canvas
              ref={liveFrameRef}
              style={{
                position: 'absolute',
                top: 0,
                left: 0,
                width: '100%',
                height: '100%',
                pointerEvents: 'none',
                zIndex: 10,
              }}
            />
            <video
              ref={videoRef}
              autoPlay
              muted
              playsInline
              style={{
                width: '100%',
                height: '100%',
                objectFit: 'cover',
                display: 'block',
              }}
            />
          </div>
          {liveAnalysis && (
            <div style={{ position: 'absolute', top: -30, left: '50%', transform: 'translateX(-50%)', zIndex: 20 }}>
              <span
                className={`pill ${liveAnalysis.experimental_label === 'FALL' ? 'pill-danger' : liveAnalysis.experimental_label === 'UNCERTAIN' ? 'pill-warn' : 'pill-good'}`}
                style={{ fontSize: 14, padding: '6px 14px', fontWeight: 800 }}
              >
                {liveAnalysis.experimental_label} ·
                {(liveAnalysis.experimental_probability_adl * 100).toFixed(1)}% ADL /
                {(liveAnalysis.experimental_probability_fall * 100).toFixed(1)}% FALL
              </span>
            </div>
          )}
          <div style={{ marginTop: 12, display: 'flex', gap: 12, justifyContent: 'center', flexWrap: 'wrap' }}>
            <span className="pill pill-neutral">Pose: {liveAnalysis?.pose_present ? 'detected' : 'not detected'}</span>
            <span className="pill pill-neutral">Landmarks: {(liveAnalysis?.mean_visible_landmarks ?? 0).toFixed(1)}</span>
            <span className="pill pill-neutral">Visibility: {((liveAnalysis?.mean_landmark_visibility ?? 0) * 100).toFixed(0)}%</span>
          </div>
          {liveError && <div style={{ color: '#a54e49', fontSize: 11, marginTop: 8 }}>{liveError}</div>}
          {liveAnalysis && (
            <div style={{ marginTop: 10, padding: 10, borderRadius: 9, background: '#eef7f6', display: 'inline-block' }}>
              <div style={{ fontSize: 9, color: '#7a8999', marginBottom: 3 }}>Raw pose features (experimental)</div>
              <div style={{ fontSize: 10, color: '#7a8999', textAlign: 'left' }}>
                {liveAnalysis.experimental_reasons.length > 0
                  ? liveAnalysis.experimental_reasons.join(' · ')
                  : 'No fall indicators triggered'}
              </div>
            </div>
          )}
          <div style={{ display: 'flex', gap: 8, justifyContent: 'center', marginTop: 10 }}>
            <button className="btn btn-secondary" onClick={exportLiveJson}>Download live JSON</button>
            <button className="btn btn-secondary" onClick={exportLiveCsv}>Download live CSV</button>
          </div>
        </div>
      </div>
    </>
  )
}
