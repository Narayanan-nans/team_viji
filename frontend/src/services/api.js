import { Capacitor } from '@capacitor/core'

export const API = import.meta.env.VITE_API_URL || (Capacitor.getPlatform() === 'android' ? 'http://10.0.2.2:8000' : 'http://127.0.0.1:8000')
export const WS = API.replace(/^http/, 'ws')

export async function api(path, options = {}) {
  const response = await fetch(`${API}${path}`, { headers: { 'Content-Type': 'application/json', ...options.headers }, ...options })
  const data = await response.json().catch(() => ({}))
  if (!response.ok) {
    const error = new Error(typeof data.detail === 'string' ? data.detail : data.message || `Request failed (${response.status})`)
    error.status = response.status
    throw error
  }
  return data
}
export const post = (path, body) => api(path, { method: 'POST', body: JSON.stringify(body) })

