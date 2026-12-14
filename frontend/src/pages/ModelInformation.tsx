import { useEffect, useState } from 'react'
import { AlertCircle, Cpu, LoaderCircle } from 'lucide-react'
import { apiErrorMessage, getModelInfo } from '../api'
import type { ModelInfo } from '../types'

export function ModelInformation() {
  const [model, setModel] = useState<ModelInfo | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    getModelInfo()
      .then(setModel)
      .catch(caught => setError(apiErrorMessage(caught)))
      .finally(() => setLoading(false))
  }, [])

  const metrics = model ? [
    ['Accuracy', model.metrics.accuracy],
    ['Precision', model.metrics.precision],
    ['FALL recall', model.metrics.recall],
    ['F1-score', model.metrics.f1_score],
    ['Specificity', model.metrics.specificity],
    ['ROC-AUC', model.metrics.roc_auc],
  ] as Array<[string, number | null]> : []

  const matrix = model?.confusion_matrix as { labels?: string[]; rows_true_columns_predicted?: number[][] } | undefined

  return (
    <>
      <div className="page-header">
        <div><h1>Model Information</h1><p>Verified sensor model metadata and held-out evaluation artifacts</p></div>
        {model && <span className={`pill ${model.model_available ? 'pill-good' : 'pill-danger'}`}><Cpu size={14} />{model.model_available ? 'TFLite available' : 'Unavailable'}</span>}
      </div>
      {error && <div className="card card-pad" style={{ marginBottom: 16, color: '#a54e49', display: 'flex', gap: 8 }}><AlertCircle size={17} />{error}</div>}
      {loading ? (
        <div className="card" style={{ minHeight: 300, display: 'grid', placeItems: 'center' }}><LoaderCircle className="animate-spin" size={24} color="#718498" /></div>
      ) : model && (
        <>
          <div className="metric-grid" style={{ marginBottom: 16 }}>
            <div className="card card-pad metric-card"><div className="metric-label">Input shape</div><div className="metric-value">{model.input_shape ? `[${model.input_shape.join(', ')}]` : 'Unavailable'}</div><div className="metric-note">Recording-level sensor sequence</div></div>
            <div className="card card-pad metric-card"><div className="metric-label">Trainable parameters</div><div className="metric-value">{model.trainable_parameters?.toLocaleString() ?? 'Unavailable'}</div><div className="metric-note">Original Keras model</div></div>
            <div className="card card-pad metric-card"><div className="metric-label">INT8 model size</div><div className="metric-value">{model.model_size_bytes ? `${(model.model_size_bytes / 1024).toFixed(1)} KB` : 'Unavailable'}</div><div className="metric-note">{model.size_reduction_percent ? `${model.size_reduction_percent.toFixed(2)}% reduction` : 'Quantized artifact'}</div></div>
            <div className="card card-pad metric-card"><div className="metric-label">Classification threshold</div><div className="metric-value">{model.threshold?.toFixed(2) ?? 'Unavailable'}</div><div className="metric-note">{model.input_dtype ?? 'dtype unavailable'} input</div></div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'minmax(300px,1fr) minmax(300px,.8fr)', gap: 16 }}>
            <div className="card card-pad">
              <h2 className="card-title">Architecture</h2>
              <p className="card-subtitle">Model layers described from the saved Keras artifact</p>
              <pre style={{ margin: '14px 0 0', whiteSpace: 'pre-wrap', wordBreak: 'break-word', color: '#43566d', background: '#f4f7f7', border: '1px solid #e5ecee', borderRadius: 10, padding: 14, fontSize: 12, lineHeight: 1.7 }}>{model.architecture}</pre>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginTop: 12 }}>
                {model.input_dtype && <span className="pill pill-neutral">Input: {model.input_dtype}</span>}
                {model.output_dtype && <span className="pill pill-neutral">Output: {model.output_dtype}</span>}
                {model.keras_model_size_bytes && <span className="pill pill-neutral">Keras: {(model.keras_model_size_bytes / 1024).toFixed(1)} KB</span>}
              </div>
            </div>

            <div className="card card-pad">
              <h2 className="card-title">Held-out test metrics</h2>
              <p className="card-subtitle">Existing evaluation results; no values are recalculated here</p>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8, marginTop: 14 }}>
                {metrics.map(([label, value]) => (
                  <div key={label} style={{ padding: 11, borderRadius: 10, background: '#f5f8f8', border: '1px solid #edf1f2' }}>
                    <div style={{ color: '#7b8998', fontSize: 11 }}>{label}</div>
                    <b style={{ color: '#31465d', fontSize: 16 }}>
                      {value == null
                        ? 'Unavailable'
                        : label === 'ROC-AUC'
                          ? value.toFixed(4)
                          : `${(value * 100).toFixed(2)}%`}
                    </b>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {matrix?.labels && matrix.rows_true_columns_predicted && (
            <div className="card card-pad" style={{ marginTop: 16 }}>
              <h2 className="card-title">Confusion matrix</h2>
              <p className="card-subtitle">Actual rows and predicted columns from the existing evaluation</p>
              <div className="table-wrap" style={{ marginTop: 12 }}>
                <table>
                  <thead><tr><th>Actual \\ Predicted</th>{matrix.labels.map(label => <th key={label}>{label}</th>)}</tr></thead>
                  <tbody>{matrix.rows_true_columns_predicted.map((row, rowIndex) => (
                    <tr key={rowIndex}><td><b>{matrix.labels?.[rowIndex]}</b></td>{row.map((value, columnIndex) => <td key={columnIndex}>{value}</td>)}</tr>
                  ))}</tbody>
                </table>
              </div>
            </div>
          )}
        </>
      )}
    </>
  )
}
