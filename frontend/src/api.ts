import axios, { AxiosError } from 'axios'
import type {
  CameraAnalysis,
  CameraLiveAnalysis,
  CameraSample,
  HistoryResponse,
  ModelInfo,
  SensorPrediction,
  SensorReplay,
  StatusResponse,
} from './types'

export const api = axios.create({
  baseURL: (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') || 'http://127.0.0.1:8000',
  timeout: 120_000,
  headers: { Accept: 'application/json' },
})

export function apiErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const axiosError = error as AxiosError<{ detail?: string }>
    if (axiosError.response?.data?.detail) return axiosError.response.data.detail
    if (axiosError.code === 'ECONNABORTED') return 'The backend request timed out.'
    if (!axiosError.response) return 'Cannot reach the FastAPI backend.'
  }
  return error instanceof Error ? error.message : 'An unexpected request error occurred.'
}

export async function checkHealth(): Promise<{ status: string; service: string }> {
  const { data } = await api.get('/health')
  return data
}

export async function getStatus(): Promise<StatusResponse> {
  const { data } = await api.get('/api/v1/status')
  return data
}

export async function predictSensor(file: File, onProgress: (percent: number) => void) {
  const form = new FormData()
  form.append('file', file)
  const { data } = await api.post<SensorPrediction>('/api/v1/sensor/predict', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: event => {
      if (event.total) onProgress(Math.round((event.loaded * 100) / event.total))
    },
  })
  return data
}

export async function replaySensor(file: File, windows: number, onProgress: (percent: number) => void) {
  const form = new FormData()
  form.append('file', file)
  const { data } = await api.post<SensorReplay>(`/api/v1/sensor/replay?windows=${windows}`, form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: event => {
      if (event.total) onProgress(Math.round((event.loaded * 100) / event.total))
    },
  })
  return data
}

export async function analyzeCamera(file: File, onProgress: (percent: number) => void) {
  const form = new FormData()
  form.append('file', file)
  const { data } = await api.post<CameraAnalysis>('/api/v1/camera/analyze', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: event => {
      if (event.total) onProgress(Math.round((event.loaded * 100) / event.total))
    },
  })
  return data
}

export async function analyzeCameraLive(file: File) {
  const form = new FormData()
  form.append('file', file)
  const { data } = await api.post<CameraLiveAnalysis>('/api/v1/camera/live-analyze', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data
}

export async function getCameraSamples(): Promise<CameraSample[]> {
  const { data } = await api.get<CameraSample[]>('/api/v1/camera/samples')
  return data
}

export async function getCameraSampleFile(sample: CameraSample): Promise<File> {
  const { data } = await api.get<Blob>(sample.video_url, { responseType: 'blob' })
  return new File([data], sample.name, { type: 'video/mp4' })
}

export async function getModelInfo(): Promise<ModelInfo> {
  const { data } = await api.get('/api/v1/models/sensor')
  return data
}

export async function getHistory(limit = 100): Promise<HistoryResponse> {
  const { data } = await api.get(`/api/v1/history?limit=${limit}`)
  return data
}

export async function clearHistory(): Promise<{ deleted_count: number; message: string }> {
  const { data } = await api.delete('/api/v1/history')
  return data
}
