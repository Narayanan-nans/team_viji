import React from 'react'
import { Activity, Bluetooth, ShieldCheck, Radio } from 'lucide-react'
import BodyModel from '../components/BodyModel'
import { Card, Metric } from '../components/UI'

export default function Dashboard({ patients, sessions, models, onNavigate }) {
  const latest = sessions[0]
  return <div className="page dashboard-page">
    <div className="hero"><div><span className="eyebrow">CLINICAL WORKSPACE · SIMULATION READY</span><h1>Movement intelligence,<br/><em>made human.</em></h1><p>Collect motion, personalize therapy, and follow progress from one calm workspace.</p><button className="button primary" onClick={() => onNavigate('live')}>Start live therapy <span>→</span></button></div><div className="hero-orbit"><BodyModel selected="elbow" angle={48} compact/><span className="orbit-dot one"/><span className="orbit-dot two"/></div></div>
    <div className="metric-grid"><Metric label="Today's repetitions" value={latest?.total_repetitions || 0}/><Metric label="Latest reliability" value={latest?.reliability || 0} unit="%" tone="mint"/><Metric label="Active models" value={models.length}/><Metric label="Patients" value={patients.length}/></div>
    <div className="dashboard-grid"><Card className="device-card"><div className="card-head"><div><span className="eyebrow">DEVICE</span><h2>Sensor connection</h2></div><span className="connection"><i/> Connected</span></div><div className="device-line"><Radio/><div><strong>MPU6050 simulator</strong><span>50 Hz · signal stable</span></div><div className="signal"><b/><b/><b/><b/></div></div><div className="mini-grid"><span><Bluetooth/> Transport<strong>Simulation</strong></span><span><ShieldCheck/> Safety<strong>Limits active</strong></span></div></Card><Card><div className="card-head"><div><span className="eyebrow">RECENT</span><h2>Latest session</h2></div><Activity size={20}/></div>{latest ? <><h3>{latest.body_part} · {latest.exercise}</h3><p className="muted">{new Date(latest.start_time).toLocaleString()}</p><div className="session-bar"><span style={{width: `${latest.reliability || 0}%`}}/></div><small>{latest.reliability || 0}% movement reliability</small></> : <p className="empty">No therapy sessions yet.</p>}</Card></div>
  </div>
}

