import React, { useEffect, useState } from 'react'
import { Activity, BarChart3, Bluetooth, Bot, BrainCircuit, Database, Dumbbell, Menu, Settings, Sparkles, Users, X } from 'lucide-react'
import { ModeHome, MotionStudio } from './pages/MotionStudio'
import RecoveryStudio from './pages/RecoveryStudio'
import DemoPage from './pages/DemoPage'
import { BodyPartsPage, CalibrationPage, DatasetCollection, DatasetsPage, DevicePage, LiveTherapy, ModelsPage, PatientsPage, SettingsPage, TrainingPage } from './pages/WorkspacePages'
import { api } from './services/api'

const navigation=[['dashboard','Overview',Activity],['demo','MF-TCAN Demo',Sparkles],['training','Train mode',BrainCircuit],['live','Live mode',Activity],['recovery','Recovery',BarChart3],['patients','Patients',Users],['device','Device',Bluetooth],['datasets','Datasets',Database],['models','Models',Bot],['body','Body parts',Dumbbell],['collection','Collect data',Database],['classifier','Classifier training',BrainCircuit],['calibration','Calibration',Activity],['legacy-live','Classifier live',Activity],['settings','Settings',Settings]]

export default function App(){
  const [page,setPage]=useState('dashboard'),[mobile,setMobile]=useState(false),[patients,setPatients]=useState([]),[bodyParts,setBodyParts]=useState([]),[datasets,setDatasets]=useState([]),[models,setModels]=useState([]),[sessions,setSessions]=useState([]),[error,setError]=useState('')
  const [locked,setLocked]=useState(false)
  const [selection,setSelection]=useState({ patient_id:'', body_part:'', exercise:'', mode:'simulation' })
  const load=async(type='all')=>{try{const resources=[['patients','/api/patients',setPatients],['body','/api/body-parts',setBodyParts],['datasets','/api/datasets',setDatasets],['models','/api/models',setModels],['sessions','/api/sessions',setSessions]];await Promise.all(resources.filter(([key])=>type==='all'||type===key).map(async ([,url,set])=>set(await api(url))));setError('')}catch(e){setError(`Backend unavailable: ${e.message}`)}}
  useEffect(()=>{load()},[])
  const go=p=>{if(locked)return;setPage(p);setMobile(false);window.scrollTo(0,0)}
  const props={patients,bodyParts,datasets,models,sessions}
  const studio = ['dashboard','training','live','recovery'].includes(page)
  const studioProps = { patients, bodyParts, onNavigate:go, setLocked, selection, setSelection, refresh:()=>load() }
  const pages={dashboard:<ModeHome onNavigate={go}/>,demo:<DemoPage/>,patients:<PatientsPage patients={patients} refresh={()=>load('patients')}/>,body:<BodyPartsPage bodyParts={bodyParts}/>,collection:<DatasetCollection {...props} refreshDatasets={()=>load('datasets')}/>,datasets:<DatasetsPage datasets={datasets} refresh={()=>load('datasets')}/>,classifier:<TrainingPage {...props} onComplete={()=>load('models')}/>,training:<MotionStudio key="train" kind="train" {...studioProps}/>,live:<MotionStudio key="live" kind="live" {...studioProps}/>,models:<ModelsPage models={models} refresh={()=>load('models')}/>,calibration:<CalibrationPage {...props} models={models.filter(model=>model.feature_version!=='motion-template-v1')} onComplete={()=>load('models')}/>,"legacy-live":<LiveTherapy {...props} models={models.filter(model=>model.feature_version!=='motion-template-v1')} refreshSessions={()=>load('sessions')}/>,recovery:<RecoveryStudio patients={patients} selection={selection} bodyParts={bodyParts} onNavigate={go}/>,device:<DevicePage/>,settings:<SettingsPage/>}
  return <div className={`app-shell ${studio?'studio-shell':''}`}>{studio && <button className="studio-mobile-brand" onClick={()=>go('dashboard')} disabled={locked}><span className="brand-mark"><Activity size={19}/></span> Vitalis</button>}<button aria-label={mobile?'Close navigation':'Open navigation'} className="mobile-menu" onClick={()=>setMobile(!mobile)}>{mobile?<X/>:<Menu/>}</button><aside className={mobile?'open':''}><div className="brand"><span className="brand-mark"><Activity/></span><div><strong>VITALIS</strong><small>Motion studio</small></div></div><nav aria-label="Main navigation">{navigation.map(([id,label,Icon])=><button key={id} className={page===id?'active':''} aria-current={page===id?'page':undefined} disabled={locked} onClick={()=>go(id)}><Icon size={18}/><span>{label}</span></button>)}</nav><div className="prototype-note"><span>RESEARCH PROTOTYPE</span><p>Movement tracking</p></div></aside><main>{error&&<div className="global-error">{error} <button onClick={()=>load()}>Retry</button></div>}{pages[page]}</main></div>
}

