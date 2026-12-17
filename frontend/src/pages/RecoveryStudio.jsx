import React, { useEffect, useState } from 'react'
import { ArrowLeft, BarChart3, CalendarDays } from 'lucide-react'
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../services/api'

const label = value => value?.replace(/_/g, ' ').replace(/\b\w/g, character => character.toUpperCase())

export default function RecoveryStudio({ patients, bodyParts, selection, onNavigate }) {
  const [patient, setPatient] = useState(selection.patient_id)
  const [part, setPart] = useState(selection.body_part)
  const [exercise, setExercise] = useState(selection.exercise)
  const [source, setSource] = useState(selection.mode)
  const [period, setPeriod] = useState('week')
  const [snapshot, setSnapshot] = useState(null)
  const patientId = patient || patients[0]?.id
  const exercises = bodyParts.find(item => item.id === part)?.exercises || []
  const query = new URLSearchParams({ source })
  if (part) query.set('body_part', part)
  if (exercise) query.set('exercise', exercise)
  const path = patientId && `/api/recovery/${patientId}?${query}`
  useEffect(() => {
    if (!path) return
    const controller = new AbortController()
    api(path, { signal: controller.signal }).then(data => setSnapshot({ path, data })).catch(error => {
      if (error.name !== 'AbortError') setSnapshot({ path, error: error.message })
    })
    return () => controller.abort()
  }, [path])
  const data = snapshot?.path === path ? snapshot.data : null
  const error = snapshot?.path === path ? snapshot.error : null
  const metrics = data?.[period]
  return <section className="studio-page">
    <button className="studio-back" onClick={() => onNavigate('dashboard')}><ArrowLeft size={16}/> Overview</button>
    <div className="workspace-heading"><div><h1>Recovery</h1><p>Review recorded sessions, reference matches and measured range of motion.</p></div></div>
    <section className="studio-panel"><div className="studio-fields recovery-filters">
      <label>Patient<select value={patientId || ''} onChange={event => setPatient(event.target.value)}>{!patients.length && <option value="">No patient profiles</option>}{patients.map(item => <option value={item.id} key={item.id}>{item.name}</option>)}</select></label>
      <label>Sensor source<select value={source} onChange={event => setSource(event.target.value)}><option value="simulation">Simulator</option><option value="hardware">MPU6050 device</option></select></label>
      <label>Body part<select value={part} onChange={event => { setPart(event.target.value); setExercise('') }}><option value="">All joints</option>{bodyParts.map(item => <option value={item.id} key={item.id}>{item.name}</option>)}</select></label>
      <label>Exercise<select value={exercise} onChange={event => setExercise(event.target.value)}><option value="">All exercises</option>{exercises.map(item => <option value={item} key={item}>{label(item)}</option>)}</select></label>
    </div></section>
    {error && <p className="studio-error" role="alert">{error}</p>}
    <section className="studio-panel recovery-panel"><div className="studio-panel-title"><span className="panel-icon"><BarChart3 size={20}/></span><div><h2>Movement summary</h2><p>Based on complete recorded sessions</p></div></div>
      <div className="studio-demo recovery-period">{[['today','Today'],['week','7 days'],['month','31 days']].map(([key, text]) => <button key={key} aria-pressed={period === key} onClick={() => setPeriod(key)}>{text}</button>)}</div>
      <div className="coach-metrics recovery-metrics"><div><small>Sessions</small><strong>{metrics?.sessions ?? '—'}</strong></div><div><small>Repetitions</small><strong>{metrics?.repetitions ?? '—'}</strong></div><div><small>On reference</small><strong>{metrics?.repetitions ? `${metrics.correct_percent.toFixed(0)}%` : '—'}</strong></div><div><small>Average range</small><strong>{metrics?.sessions ? `${metrics.average_rom.toFixed(1)}°` : '—'}</strong></div></div>
      {data?.trend.length > 0 && <div className="recovery-chart" role="img" aria-label="Daily reference match percentage"><ResponsiveContainer><AreaChart data={data.trend}><CartesianGrid vertical={false} stroke="#e1eafb"/><XAxis dataKey="date" tick={{ fill:'#576987', fontSize:11 }}/><YAxis domain={[0,100]} unit="%" width={40} tick={{ fill:'#576987', fontSize:11 }}/><Tooltip formatter={value => [`${value.toFixed(1)}%`, 'On reference']}/><Area type="monotone" dataKey="score" stroke="#315bd8" fill="#e5edff" dot={{ r: 3 }}/></AreaChart></ResponsiveContainer></div>}
    </section>
    <section className="studio-panel recovery-panel"><div className="studio-panel-title"><span className="panel-icon"><CalendarDays size={20}/></span><div><h2>Recent sessions</h2><p>Movement metrics for the selected filters</p></div></div>
      {data?.sessions.length ? <div className="recovery-table"><table><thead><tr><th>Exercise</th><th>Date</th><th>Repetitions</th><th>On reference</th><th>Range</th></tr></thead><tbody>{data.sessions.map(item => <tr key={item.id}><td><strong>{label(item.body_part)} · {label(item.exercise)}</strong></td><td>{new Date(item.start_time).toLocaleDateString()}</td><td>{item.total_repetitions}</td><td>{item.total_repetitions ? `${item.reliability.toFixed(0)}%` : '—'}</td><td>{item.range_of_motion}°</td></tr>)}</tbody></table></div> : <p className="muted">{data ? 'No finished sessions match these filters.' : patientId ? 'Loading sessions…' : 'Create a profile to track sessions.'}</p>}
    </section>
  </section>
}
