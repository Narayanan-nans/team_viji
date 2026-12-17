import { useEffect, useRef, useState } from 'react'
import { WS } from '../services/api'

export function useWebSocket(path, enabled = true) {
  const [message, setMessage] = useState(null), [connected, setConnected] = useState(false)
  const socket = useRef(null)
  useEffect(() => {
    setMessage(null)
    setConnected(false)
    if (!enabled) return
    let retry, disposed = false
    const connect = () => {
      socket.current = new WebSocket(`${WS}${path}`)
      socket.current.onopen = () => setConnected(true)
      socket.current.onmessage = event => { try { setMessage(JSON.parse(event.data)) } catch { /* ignore malformed */ } }
      socket.current.onclose = () => { if (!disposed) { setConnected(false); retry = setTimeout(connect, 1500) } }
    }
    connect()
    return () => { disposed = true; clearTimeout(retry); socket.current?.close() }
  }, [path, enabled])
  return { message, connected }
}

