import type { Segmentation } from './types'

const base = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || 'http://localhost:8000'

export async function checkReady(signal?: AbortSignal) {
  const response = await fetch(`${base}/api/ready`, { signal })
  if (!response.ok) throw new Error('The model is still starting.')
  return response.json() as Promise<{ ready: boolean; model: string }>
}

export async function segmentImage(file: File) {
  const form = new FormData()
  form.append('file', file)
  const controller = new AbortController()
  const timeout = window.setTimeout(() => controller.abort(), 120_000)
  try {
    const response = await fetch(`${base}/api/segment`, { method: 'POST', body: form, signal: controller.signal })
    if (!response.ok) {
      const body = await response.json().catch(() => null) as { detail?: string } | null
      throw new Error(body?.detail || `The server could not process this image (${response.status}).`)
    }
    return await response.json() as Segmentation
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw new Error('The request timed out. The server may still be waking up; try again.')
    if (error instanceof TypeError) throw new Error('VisionLab could not reach its backend. Check the connection and try again.')
    throw error
  } finally {
    window.clearTimeout(timeout)
  }
}
