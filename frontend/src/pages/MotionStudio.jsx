import React, { useEffect, useRef, useState } from 'react'
import { Activity, ArrowDownRight, ArrowLeft, ArrowRight, AudioLines, Bluetooth, Check, ChevronRight, CircleAlert, CirclePlay, Crosshair, FlaskConical, Radio, Square, Waves } from 'lucide-react'
import { Haptics } from '@capacitor/haptics'
import { Capacitor } from '@capacitor/core'
import MotionFigure from '../components/MotionFigure'
import { useWebSocket } from '../hooks/useWebSocket'
import { api, post } from '../services/api'

const label = value => value?.replace(/_/g, ' ').replace(/\b\w/g, character => character.toUpperCase())
const angle = value => value == null ? '—' : `${Number(value).toFixed(1)}°`

export function ModeHome({ onNavigate }) {
  return <section className="studio-page studio-home">
    <div className="home-hero">
      <div className="home-hero-copy"><div className="studio-kicker"><Activity size={17}/> VITALIS MOTION STUDIO</div><h1>Movement, in focus.</h1><p>Record a movement reference, then follow it in real time with sensor-guided feedback.</p><button className="studio-button outline" onClick={() => onNavigate('recovery')}>View recovery <ArrowDownRight size={17}/></button></div>
      <div className="home-motion" aria-hidden="true"><div className="orbit orbit-outer"/><div className="orbit orbit-inner"/><MotionFigure part="elbow" exercise="flexion" angle={47}/><div className="home-axis"/><span className="home-motion-tag"><AudioLines size={19}/> Motion tracking</span></div>
    </div>
    <h2 className="mode-heading">Choose a mode</h2>
    <div className="mode-grid">
      <button className="mode-card" onClick={() => onNavigate('training')}><span className="mode-card-layout"><span className="mode-icon train"><Crosshair size={24}/></span><span><strong>Train mode</strong><small>Capture repetitions and save a reference for each exercise.</small></span><ArrowRight className="mode-arrow" size={20}/></span></button>
      <button className="mode-card" onClick={() => onNavigate('live')}><span className="mode-card-layout"><span className="mode-icon live"><CirclePlay size={25}/></span><span><strong>Live mode</strong><small>Compare your motion to the reference and see corrections as you move.</small></span><ArrowRight className="mode-arrow" size={20}/></span></button>
    </div>
  </section>
}

function useReference(selection) {
  const { patient_id, body_part, exercise, mode } = selection
  const key = new URLSearchParams({ patient_id, body_part, exercise, mode }).toString()
  const [snapshot, setSnapshot] = useState(null)
  const [version, setVersion] = useState(0)
  useEffect(() => {
    if (!patient_id || !body_part || !exercise) return
    const controller = new AbortController()
    api(`/api/coaching/reference?${key}`, { signal: controller.signal }).then(data => {
      setSnapshot({ key, version, data })
    }).catch(error => {
      if (error.name !== 'AbortError') setSnapshot({ key, version, error: error.message })
    })
    return () => controller.abort()
  }, [key, version, patient_id, body_part, exercise])
  return {
    data: snapshot?.key === key && snapshot?.version === version ? snapshot.data : null,
    error: snapshot?.key === key && snapshot?.version === version ? snapshot.error : '',
    refresh: () => setVersion(value => value + 1),
  }
}

function useSensorStatus(enabled) {
  const [connected, setConnected] = useState(false)
  useEffect(() => {
    if (!enabled) return
    let stopped = false
    let timeout
    const poll = async () => {
      try {
        const result = await api('/api/device')
        if (!stopped) setConnected(result.hardware_connected)
      } catch {
        if (!stopped) setConnected(false)
      }
      if (!stopped) timeout = setTimeout(poll, 1500)
    }
    poll()
    return () => { stopped = true; clearTimeout(timeout) }
  }, [enabled])
  return enabled && connected
}

function useSignalAge(message, active) {
  const received = useRef(0)
  const [stale, setStale] = useState(false)
  useEffect(() => {
    if (!active) return
    received.current = Date.now()
    setStale(false)
    const timer = setInterval(() => setStale(Date.now() - received.current > 2400), 400)
    return () => clearInterval(timer)
  }, [active])
  useEffect(() => { if (message) { received.current = Date.now(); setStale(false) } }, [message])
  return active && stale
}

function Trace({ samples, live }) {
  const limit = Math.max(90, ...samples.map(point => Math.max(Math.abs(point.angle || 0), Math.abs(point.target_angle || 0))))
  const points = key => samples.map((point, index) => `${(index + 80 - samples.length) * 5},${54 - (point[key] || 0) / limit * 39}`).join(' ')
  return <div className="studio-trace"><div className="trace-heading"><strong>Motion signal</strong><span><i/> Recorded {live && <><i className="trace-reference"/> Reference</>}</span></div><svg viewBox="0 0 395 70" preserveAspectRatio="none" role="img" aria-label="Recent motion angle trace"><path d="M0 15H395 M0 35H395 M0 55H395" className="trace-grid"/>{live && <polyline points={points('target_angle')} className="trace-target"/>}<polyline points={points('angle')} className="trace-actual"/></svg></div>
}

export function MotionStudio({ kind, patients, bodyParts, onNavigate, setLocked, refresh, selection, setSelection }) {
  const { patient_id, body_part, exercise, mode } = selection
  const patientId = patient_id || patients[0]?.id || ''
  const exercises = bodyParts.find(part => part.id === body_part)?.exercises || []
  const selectedExercise = exercises.includes(exercise) ? exercise : exercises[0] || ''
  const config = { patient_id: patientId, body_part, exercise: selectedExercise, mode }
  const reference = useReference(config)
  const hardwareConnected = useSensorStatus(mode === 'hardware')
  const [session, setSession] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [samples, setSamples] = useState([])
  const [result, setResult] = useState(null)
  const [variation, setVariation] = useState('correct')
  const alerted = useRef(false)
  const monitor = useRef(null)
  const train = kind === 'train'
  const active = !!session
  const { message, connected } = useWebSocket(session?.websocket || '', active)
  const stale = useSignalAge(message, active)
  const current = samples[samples.length - 1]
  const coaching = !stale && connected ? current?.coaching : null
  const ready = Boolean(patientId && selectedExercise && (mode === 'simulation' || hardwareConnected) && (train || reference.data?.model))
  const change = fields => {
    setSelection(previous => ({ ...previous, ...fields }))
    setError(''); setResult(null); setSamples([])
  }
  const selectPart = part => change({ body_part: part, exercise: bodyParts.find(item => item.id === part)?.exercises[0] || '' })

  useEffect(() => {
    if (!message || !active) return
    if (message.type === 'closed') {
      setSession(null); setLocked(false); setError('The session reached its time limit.'); refresh(); return
    }
    setSamples(previous => [...previous.slice(-79), message])
    if (message.coaching && !alerted.current) {
      if (Capacitor.isNativePlatform()) Haptics.vibrate({ duration: 140 }).catch(() => {})
      else navigator.vibrate?.(140)
    }
    alerted.current = Boolean(message.coaching)
  }, [message, active])

  async function start() {
    setBusy(true); setLocked(true); setError(''); setResult(null); setSamples([]); setVariation('correct'); alerted.current = false
    try { setSession(await post('/api/coaching/start', { ...config, kind })) }
    catch (error) { setError(error.message); setLocked(false) }
    finally { setBusy(false) }
  }

  async function finish() {
    setBusy(true); setError('')
    try {
      setResult(await post(`/api/coaching/${session.id}/finish`, {}))
      setSession(null); setLocked(false); reference.refresh(); refresh()
    } catch (error) {
      setError(error.message)
      if (error.status === 404 || error.status === 422) { setSession(null); setLocked(false); refresh() }
    } finally { setBusy(false) }
  }

  async function changeVariation(quality) {
    try {
      await post(`/api/coaching/${session.id}/variation`, { quality })
      setVariation(quality)
    } catch (error) { setError(error.message) }
  }

  const status = !active ? (train ? 'Ready to record' : 'Ready to coach')
    : !connected ? 'Connecting to stream' : stale ? 'Waiting for sensor data'
      : train ? (current ? 'Recording motion' : 'Hold still at your starting pose')
        : coaching ? 'Correction needed' : current?.status === 'correct' ? 'On reference' : 'Ready at starting pose'

  return <section className="studio-page studio-workspace">
    <button className="studio-back" onClick={() => onNavigate('dashboard')} disabled={active || busy}><ArrowLeft size={16}/> Overview</button>
    <div className="workspace-heading"><div><h1>{train ? 'Train mode' : 'Live mode'}</h1><p>{train ? 'Capture a reference movement for the selected exercise.' : 'Follow your saved movement and get feedback during each repetition.'}</p></div><span className={`studio-source ${mode === 'hardware' && !hardwareConnected ? 'offline' : ''}`}><i/>{mode === 'simulation' ? 'Simulator ready' : hardwareConnected ? 'Sensor connected' : 'Waiting for sensor'}</span></div>
    <div className="workspace-grid">
      <section className="studio-panel anatomy-panel" aria-label="Sensor placement">
        <div className="studio-panel-title"><span className="panel-icon"><Crosshair size={20}/></span><div><h2>Sensor placement</h2><p>Select the joint where the sensor is attached.</p></div></div>
        <div className="anatomy-stage"><MotionFigure part={body_part} exercise="select" onSelect={active || busy ? undefined : selectPart}/><span className="anatomy-view">FRONT VIEW</span></div>
        <div className="joint-options">{bodyParts.map(part => <button key={part.id} disabled={active || busy} onClick={() => selectPart(part.id)} aria-pressed={part.id === body_part}>{part.name}</button>)}</div>
      </section>
      <div className="workspace-right">
        <section className="studio-panel setup-panel"><div className="studio-panel-title"><span className="panel-icon"><Activity size={20}/></span><div><h2>Exercise setup</h2><p>{body_part ? `${label(body_part)} exercises` : 'Select a joint to see its exercises.'}</p></div></div>
          <div className="studio-fields"><label>Patient<select value={patientId} onChange={event => change({ patient_id: event.target.value })} disabled={active || busy || !patients.length}><option value="">Select a profile</option>{patients.map(patient => <option key={patient.id} value={patient.id}>{patient.name}</option>)}</select></label><label>Sensor source<select value={mode} onChange={event => change({ mode: event.target.value })} disabled={active || busy}><option value="simulation">Simulator</option><option value="hardware">MPU6050 device</option></select></label></div>
          {!patients.length && <button className="studio-link" onClick={() => onNavigate('patients')}>Create a patient profile <ChevronRight size={15}/></button>}
          <fieldset className="exercise-options" disabled={active || busy}><legend>Exercise</legend>{exercises.map(item => <button type="button" key={item} aria-pressed={item === selectedExercise} onClick={() => change({ exercise: item })}>{label(item)}</button>)}</fieldset>
          {patientId && selectedExercise && <div className="studio-reference"><span className="reference-icon">{reference.data?.model ? <Check size={17}/> : <Radio size={17}/>}</span><div><strong>{reference.error ? 'Reference unavailable' : reference.data?.model ? 'Reference ready' : reference.data ? 'No reference yet' : 'Checking reference…'}</strong><small>{reference.error || (reference.data?.model ? `${reference.data.model.metrics.repetitions} recorded repetitions · ±${reference.data.tolerance}° tolerance` : train ? 'Record at least two complete repetitions.' : 'Train this exercise with the selected sensor source.')}</small></div>{!train && reference.data && !reference.data.model && <button className="studio-link" onClick={() => onNavigate('training')}>Train <ArrowRight size={15}/></button>}</div>}
        </section>
        <section className="studio-panel controls-panel"><div className="studio-panel-title"><span className="panel-icon"><Waves size={20}/></span><div><h2>{train ? 'Record a demonstration' : 'Coaching session'}</h2><p>{train ? 'Begin at rest, then return to the same pose after each repetition.' : 'Start in the same pose and follow the recorded motion.'}</p></div></div>
          {error && <p role="alert" className="studio-error"><CircleAlert size={17}/>{error}</p>}
          <div className="studio-actions">{active ? <button className="studio-button stop" onClick={finish} disabled={busy || (train && (current?.elapsed || 0) < (mode === 'simulation' ? 7 : 2) && !stale)}><Square size={16}/>{busy ? 'Saving…' : train ? 'Save & train' : 'Finish session'}</button> : <button className="studio-button primary" onClick={start} disabled={busy || !ready}><CirclePlay size={19}/>{busy ? 'Starting…' : train ? 'Start recording' : 'Start live session'}</button>}{active && <span className="session-clock">{Math.floor(current?.elapsed || 0)}s {train && current ? ` · ${current.samples} samples` : ''}</span>}</div>
          {active && !train && mode === 'simulation' && <div className="studio-demo"><FlaskConical size={16}/><span>Simulated motion</span><button aria-pressed={variation === 'correct'} onClick={() => changeVariation('correct')}>On target</button><button aria-pressed={variation === 'incorrect'} onClick={() => changeVariation('incorrect')}>Deviation</button></div>}
          {active && <button className="studio-link studio-monitor-link" onClick={() => monitor.current?.scrollIntoView()}>View motion <ArrowDownRight size={15}/></button>}
          {result?.model && <div className="studio-success" role="status"><Check size={18}/> Reference saved <button className="studio-link" onClick={() => onNavigate('live')}>Open live mode <ArrowRight size={15}/></button></div>}
          {result?.summary && <div className="studio-success" role="status"><Check size={18}/> Session saved <button className="studio-link" onClick={() => onNavigate('recovery')}>View recovery <ArrowRight size={15}/></button></div>}
        </section>
      </div>
    </div>
    {(active || samples.length > 0) && <section ref={monitor} className="studio-panel studio-monitor"><div className="studio-panel-title"><span className="panel-icon"><Bluetooth size={20}/></span><div><h2>Motion monitor</h2><p>{label(body_part)} · {label(selectedExercise)}</p></div><span className={`monitor-status ${coaching ? 'warning' : ''}`} role="status">{active ? status : 'Session complete'}</span></div>
      {coaching && <div className="studio-alert" role="alert"><CircleAlert size={20}/><strong>{coaching}</strong><span>{angle(current.deviation)} from reference</span></div>}
      <div className="monitor-grid"><div className="pose-pair"><div><MotionFigure part={body_part} exercise={selectedExercise} angle={current?.angle}/><strong>Recorded motion</strong><small>{angle(current?.angle)}</small></div>{!train && <div><MotionFigure part={body_part} exercise={selectedExercise} angle={current?.target_angle} target/><strong>Reference motion</strong><small>{angle(current?.target_angle)}</small></div>}</div><div className="signal-panel"><Trace samples={samples} live={!train}/>{!train && <div className="coach-metrics"><div><small>Repetitions</small><strong>{current?.repetitions || 0}</strong></div><div><small>On reference</small><strong>{current?.matched || 0}</strong></div><div><small>With deviation</small><strong>{current?.corrections || 0}</strong></div></div>}</div></div>
    </section>}
    {coaching && active && <div className="studio-alert studio-alert-float" aria-hidden="true"><CircleAlert size={20}/><strong>{coaching}</strong><span>{angle(current.deviation)} off</span></div>}
  </section>
}
