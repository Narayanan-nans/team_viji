import React, { useEffect, useRef, useState } from 'react'
import { Activity, AlertTriangle, CheckCircle2, Play, Radio, RefreshCw, Sparkles } from 'lucide-react'
import { api } from '../services/api'

const WORKING_TYPES = [
  { id: 'TC01', label: 'Correct Form (Normal)' },
  { id: 'TC02', label: 'Incomplete ROM' },
  { id: 'TC03', label: 'Too Fast Movement' },
  { id: 'TC04', label: 'Wrong / Compensatory Form' },
  { id: 'TC05', label: 'Correct Form — Low Resistance' },
  { id: 'TC06', label: 'Correct Form — High Resistance' },
  { id: 'TC07', label: 'Excessive Pulling Force' },
  { id: 'TC08', label: 'Insufficient Pulling Force' },
  { id: 'TC09', label: 'Unfamiliar Movement' },
  { id: 'TC10', label: 'Sensor Disconnected / Fault' },
]

function LiveWaveChart({ title, series, unit, visibleCount, totalCount, height = 140 }) {
  const width = 460
  const pad = 24
  const fullVals = series.flatMap(s => s.data)
  const minV = fullVals.length ? Math.min(...fullVals) : 0
  const maxV = fullVals.length ? Math.max(...fullVals) : 1
  const span = Math.max(maxV - minV, 1e-4)
  const denom = Math.max(totalCount - 1, 1)

  return (
    <div className="panel" style={{ padding: '12px 14px' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
        <strong style={{ fontSize: 13 }}>{title}</strong>
        <div style={{ display: 'flex', gap: 10, fontSize: 11 }}>
          {series.map(s => {
            const curVal = visibleCount > 0 ? s.data[Math.min(visibleCount - 1, s.data.length - 1)] : 0
            return (
              <span key={s.name} style={{ color: s.color, fontWeight: 600 }}>
                ● {s.name}: {Number(curVal).toFixed(1)}
              </span>
            )
          })}
        </div>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height, display: 'block', background: '#0b1220', borderRadius: 8 }}>
        <line x1={pad} y1={height / 2} x2={width - pad} y2={height / 2} stroke="#1e293b" strokeDasharray="3 3" />
        {series.map(s => {
          const sliced = s.data.slice(0, visibleCount)
          if (!sliced.length) return null
          const pts = sliced
            .map((v, i) => {
              const x = pad + (i / denom) * (width - 2 * pad)
              const y = height - pad - ((v - minV) / span) * (height - 2 * pad)
              return `${x.toFixed(1)},${y.toFixed(1)}`
            })
            .join(' ')
          const lastX = pad + ((sliced.length - 1) / denom) * (width - 2 * pad)
          const lastY = height - pad - ((sliced[sliced.length - 1] - minV) / span) * (height - 2 * pad)
          return (
            <g key={s.name}>
              <polyline fill="none" stroke={s.color} strokeWidth="2.2" points={pts} />
              {visibleCount < totalCount && (
                <circle cx={lastX} cy={lastY} r="3.5" fill={s.color} />
              )}
            </g>
          )
        })}
        <text x={6} y={14} fill="#94a3b8" fontSize="10">{maxV.toFixed(1)} {unit}</text>
        <text x={6} y={height - 6} fill="#94a3b8" fontSize="10">{minV.toFixed(1)} {unit}</text>
      </svg>
    </div>
  )
}

export default function DemoPage() {
  const [caseId, setCaseId] = useState('TC01')
  const [liveResult, setLiveResult] = useState(null)
  const [phase, setPhase] = useState('idle') // 'idle' | 'streaming' | 'detected'
  const [streamIdx, setStreamIdx] = useState(0)
  const [repCounter, setRepCounter] = useState(0)
  const [error, setError] = useState('')
  const timerRef = useRef(null)

  const clearStream = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current)
      timerRef.current = null
    }
  }

  useEffect(() => () => clearStream(), [])

  const runInference = async (targetCase = caseId) => {
    clearStream()
    setError('')
    setPhase('streaming')
    setStreamIdx(1)

    try {
      const res = await api('/api/demo/predict', {
        method: 'POST',
        body: JSON.stringify({ case_id: targetCase }),
      })
      setLiveResult(res)
      const total = res.waveforms?.t_s?.length || 75
      let current = 1

      timerRef.current = setInterval(() => {
        current += 2
        if (current >= total) {
          setStreamIdx(total)
          clearStream()
          setPhase('detected')
          setRepCounter(prev => prev + (res.rep_count_delta || 0))
        } else {
          setStreamIdx(current)
        }
      }, 45)
    } catch (e) {
      setPhase('idle')
      setError(e.message)
    }
  }

  const badgeColor = cls => {
    if (cls === 'Correct_Form') return '#16a34a'
    if (cls === 'Incomplete_ROM' || cls === 'Too_Fast') return '#d97706'
    if (cls === 'Uncertain') return '#7c3aed'
    return '#dc2626'
  }

  const totalPts = liveResult?.waveforms?.t_s?.length || 75
  const progressPct = Math.min(100, Math.round((streamIdx / Math.max(totalPts, 1)) * 100))

  return (
    <div className="page" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div>
        <h1 style={{ margin: 0, display: 'flex', alignItems: 'center', gap: 8 }}>
          <Sparkles size={22} /> MF-TCAN Live Demo
        </h1>
        <p style={{ margin: '4px 0 0', opacity: 0.78, fontSize: 13 }}>
          Select a working type and run inference to stream continuous sensor data and detect exercise form.
        </p>
      </div>

      {/* Simple 2-control bar */}
      <div className="panel" style={{ display: 'flex', flexWrap: 'wrap', gap: 12, alignItems: 'end' }}>
        <div style={{ flex: '1 1 280px' }}>
          <label style={{ display: 'block', fontSize: 12, marginBottom: 6, opacity: 0.85 }}>Working Type</label>
          <select
            value={caseId}
            onChange={e => setCaseId(e.target.value)}
            disabled={phase === 'streaming'}
            style={{ width: '100%', padding: '10px 12px', borderRadius: 8, fontSize: 14 }}
          >
            {WORKING_TYPES.map(w => (
              <option key={w.id} value={w.id}>{w.label}</option>
            ))}
          </select>
        </div>

        <button
          className="btn"
          onClick={() => runInference(caseId)}
          disabled={phase === 'streaming'}
          style={{ padding: '10px 22px', fontSize: 14, display: 'flex', alignItems: 'center', gap: 8 }}
        >
          {phase === 'streaming'
            ? <><Radio size={16} /> Streaming Data ({progressPct}%)</>
            : <><Play size={16} /> Run Inference</>}
        </button>
      </div>

      {error && (
        <div className="panel" style={{ borderColor: '#ef4444', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span>{error}</span>
          <button className="btn ghost" onClick={() => runInference(caseId)}><RefreshCw size={14} /> Retry</button>
        </div>
      )}

      {/* Streaming progress bar */}
      {phase === 'streaming' && (
        <div className="panel" style={{ padding: '12px 16px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, marginBottom: 8 }}>
            <span style={{ display: 'flex', alignItems: 'center', gap: 8, color: '#38bdf8', fontWeight: 600 }}>
              <Activity size={16} /> Acquiring continuous MPU6050 + HX711 stream (50 Hz)...
            </span>
            <strong>{progressPct}%</strong>
          </div>
          <div style={{ height: 8, background: '#1e293b', borderRadius: 99, overflow: 'hidden' }}>
            <div style={{ width: `${progressPct}%`, height: '100%', background: 'linear-gradient(90deg, #38bdf8, #22c55e)', transition: 'width 45ms linear' }} />
          </div>
        </div>
      )}

      {/* Result Cards + Waveforms */}
      {liveResult && (
        <>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(215px, 1fr))', gap: 12 }}>
            <div className="panel" style={{ borderLeft: `4px solid ${phase === 'detected' ? badgeColor(liveResult.primary_class) : '#38bdf8'}` }}>
              <div style={{ fontSize: 12, opacity: 0.75 }}>Detected Action</div>
              <div style={{ fontSize: 20, fontWeight: 700, color: phase === 'detected' ? badgeColor(liveResult.primary_class) : '#38bdf8', marginTop: 4 }}>
                {phase === 'detected' ? liveResult.primary_class : 'Detecting...'}
              </div>
              <div style={{ fontSize: 12, marginTop: 4 }}>
                {phase === 'detected'
                  ? <>Confidence: <strong>{(liveResult.primary_confidence * 100).toFixed(1)}%</strong> | Latency: <strong>{liveResult.predictions['MF-TCAN']?.inference_ms?.toFixed(2)} ms</strong></>
                  : 'Buffering 150-sample window...'}
              </div>
            </div>

            <div className="panel" style={{ borderLeft: `4px solid ${phase === 'detected' ? (liveResult.force_monitoring.warning ? '#dc2626' : '#16a34a') : '#38bdf8'}` }}>
              <div style={{ fontSize: 12, opacity: 0.75 }}>Pulling Force Status</div>
              <div style={{ fontSize: 20, fontWeight: 700, color: phase === 'detected' ? (liveResult.force_monitoring.warning ? '#dc2626' : '#16a34a') : '#38bdf8', marginTop: 4 }}>
                {phase === 'detected' ? liveResult.force_monitoring.force_status : 'Measuring...'}
              </div>
              <div style={{ fontSize: 12, marginTop: 4 }}>
                {phase === 'detected'
                  ? <>Peak: <strong>{liveResult.peak_force_n} N</strong> | ROM: <strong>{liveResult.rom_deg}°</strong> | Reps: <strong>{repCounter}</strong></>
                  : `Live Force: ${Number(liveResult.waveforms.force_n[Math.min(streamIdx - 1, totalPts - 1)] || 0).toFixed(1)} N`}
              </div>
            </div>

            <div className="panel" style={{ background: '#0b1220', color: '#38bdf8', fontFamily: 'monospace', fontSize: 12 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4, color: '#94a3b8' }}>
                <span>ESP32 OLED</span>
                <span style={{ color: phase === 'detected' && liveResult.buzzer_active ? '#f87171' : '#4ade80' }}>
                  {phase === 'detected' ? (liveResult.buzzer_active ? 'BUZZER: BEEP' : 'BUZZER: OK') : 'LIVE'}
                </span>
              </div>
              {phase === 'detected'
                ? liveResult.oled_lines.map((line, i) => <div key={i}>{line}</div>)
                : (
                  <>
                    <div>MF-TCAN Physio Coach</div>
                    <div>Streaming 50 Hz...</div>
                    <div>Samples: {streamIdx * 2} / 150</div>
                    <div>Status: Acquiring</div>
                  </>
                )}
            </div>
          </div>

          {phase === 'detected' && (
            <div className="panel" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              {liveResult.primary_class === 'Correct_Form' && !liveResult.force_monitoring.warning
                ? <CheckCircle2 size={20} color="#16a34a" />
                : <AlertTriangle size={20} color="#d97706" />}
              <div>
                <div><strong>Result Feedback:</strong> {liveResult.feedback}</div>
                <div style={{ fontSize: 12, opacity: 0.85 }}><strong>Force Monitor:</strong> {liveResult.force_monitoring.message}</div>
              </div>
            </div>
          )}

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))', gap: 12 }}>
            <LiveWaveChart
              title="MPU6050 Accelerometer (m/s²)"
              unit="m/s²"
              visibleCount={streamIdx}
              totalCount={totalPts}
              series={[
                { name: 'Ax', color: '#38bdf8', data: liveResult.waveforms.ax },
                { name: 'Ay', color: '#4ade80', data: liveResult.waveforms.ay },
                { name: 'Az', color: '#fbbf24', data: liveResult.waveforms.az },
              ]}
            />
            <LiveWaveChart
              title="MPU6050 Gyroscope (deg/s)"
              unit="°/s"
              visibleCount={streamIdx}
              totalCount={totalPts}
              series={[
                { name: 'Gx', color: '#f472b6', data: liveResult.waveforms.gx },
                { name: 'Gy', color: '#a78bfa', data: liveResult.waveforms.gy },
                { name: 'Gz', color: '#2dd4bf', data: liveResult.waveforms.gz },
              ]}
            />
            <LiveWaveChart
              title="Limb Orientation (Pitch°)"
              unit="°"
              visibleCount={streamIdx}
              totalCount={totalPts}
              series={[{ name: 'Pitch', color: '#60a5fa', data: liveResult.waveforms.pitch_deg }]}
            />
            <LiveWaveChart
              title="HX711 Pulling Force (N)"
              unit="N"
              visibleCount={streamIdx}
              totalCount={totalPts}
              series={[{ name: 'Force', color: '#f87171', data: liveResult.waveforms.force_n }]}
            />
          </div>
        </>
      )}
    </div>
  )
}
