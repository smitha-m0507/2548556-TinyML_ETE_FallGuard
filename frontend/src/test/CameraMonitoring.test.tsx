import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { CameraMonitoring } from '../pages/CameraMonitoring'
import { getCameraSampleFile, getCameraSamples } from '../api'

vi.mock('../api', () => ({
  analyzeCamera: vi.fn(),
  apiErrorMessage: (error: unknown) => error instanceof Error ? error.message : 'Request failed',
  getCameraSampleFile: vi.fn(),
  getCameraSamples: vi.fn(async () => []),
  getStatus: vi.fn(async () => ({ camera_feature_extraction_ready: true })),
}))

describe('CameraMonitoring webcam preview', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('attaches the acquired camera stream after the preview video mounts', async () => {
    const stopTrack = vi.fn()
    const stream = { getTracks: () => [{ stop: stopTrack }] } as unknown as MediaStream
    const getUserMedia = vi.fn(async () => stream)
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia },
    })
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue()

    const { unmount } = render(<CameraMonitoring />)
    fireEvent.click(screen.getByRole('button', { name: 'Start webcam preview' }))

    const video = await waitFor(() => {
      const element = document.querySelector('video')
      expect(element).not.toBeNull()
      expect(element?.srcObject).toBe(stream)
      return element
    })
    expect(getUserMedia).toHaveBeenCalledWith({ video: true, audio: false })
    expect(video).not.toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Stop webcam preview' }))
    expect(stopTrack).toHaveBeenCalled()
    unmount()
  })

  it('loads a bundled dataset clip into the normal video analysis flow', async () => {
    const sample = {
      sample_id: 'sample-1',
      name: 'ADL-Walking_.mp4',
      category: 'ADL' as const,
      size_bytes: 123,
      video_url: '/api/v1/camera/samples/sample-1/video',
    }
    const videoFile = new File(['video'], sample.name, { type: 'video/mp4' })
    vi.mocked(getCameraSamples).mockResolvedValue([sample])
    vi.mocked(getCameraSampleFile).mockResolvedValue(videoFile)

    render(<CameraMonitoring />)
    await screen.findByRole('option', { name: /ADL dataset.*ADL-Walking/ })
    fireEvent.change(screen.getByLabelText('Or choose a bundled demo video'), {
      target: { value: sample.sample_id },
    })

    expect(await screen.findByText(sample.name)).toBeInTheDocument()
    expect(getCameraSampleFile).toHaveBeenCalledWith(sample)
  })
})
