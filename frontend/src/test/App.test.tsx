import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it, vi } from 'vitest'
import App from '../App'

vi.mock('../api', () => ({
  api: { defaults: { baseURL: 'http://127.0.0.1:8000' } },
  checkHealth: vi.fn(async () => ({ status: 'ok', service: 'FallGuard API' })),
  getStatus: vi.fn(async () => ({
    sensor_ready: true,
    camera_feature_extraction_ready: true,
    camera_classification_available: false,
    sensor_artifacts: {
      tflite_model: true,
      keras_model: true,
      normalization: true,
      preprocessing_config: true,
      evaluation_report: true,
      quantisation_report: true,
    },
    camera_artifacts: {
      pose_model: true,
      feature_report: true,
      feature_dataset: true,
      visualizations: true,
    },
  })),
  getHistory: vi.fn(async () => ({ entries: [], count: 0 })),
  getModelInfo: vi.fn(async () => ({
    model_available: true,
    input_shape: [3000, 3],
    architecture: 'Conv1D -> GlobalAveragePooling1D -> Dense',
    trainable_parameters: 8801,
    keras_model_size_bytes: 159409,
    model_size_bytes: 20856,
    threshold: 0.5,
    input_dtype: 'int8',
    output_dtype: 'int8',
    size_reduction_percent: 86.916,
    metrics: {
      accuracy: 0.968,
      precision: 0.90625,
      recall: 0.9666667,
      f1_score: 0.9354839,
      specificity: 0.968421,
      roc_auc: 0.9915789,
    },
    confusion_matrix: {
      labels: ['NON-FALL', 'FALL'],
      rows_true_columns_predicted: [[92, 3], [1, 29]],
    },
  })),
  predictSensor: vi.fn(),
  replaySensor: vi.fn(),
  analyzeCamera: vi.fn(),
  getCameraSamples: vi.fn(async () => []),
  getCameraSampleFile: vi.fn(),
  clearHistory: vi.fn(async () => ({ deleted_count: 0, message: 'Prediction history cleared.' })),
  apiErrorMessage: (error: unknown) => error instanceof Error ? error.message : 'Request failed',
}))

const cases = [
  ['/overview', 'FallGuard Overview'],
  ['/sensor', 'Sensor Monitoring'],
  ['/camera', 'Camera Monitoring'],
  ['/combined', 'Combined Monitoring'],
  ['/history', 'Detection History'],
  ['/model', 'Model Information'],
  ['/settings', 'Settings'],
]

describe('FallGuard dashboard routes', () => {
  it.each(cases)('renders %s', async (route, heading) => {
    render(
      <MemoryRouter initialEntries={[route]}>
        <App />
      </MemoryRouter>,
    )
    expect(await screen.findByRole('heading', { name: heading })).toBeInTheDocument()
  }, 10_000)
})
