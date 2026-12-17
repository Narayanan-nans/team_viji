import React from 'react'

const JOINTS = { shoulder: [90, 78], elbow: [68, 127], wrist: [54, 169], hip: [91, 179], knee: [77, 244], ankle: [73, 302] }

export function Joint({ name, selected }) {
  const [cx, cy] = JOINTS[name]
  return <g className={selected ? 'joint selected' : 'joint'}><circle cx={cx} cy={cy} r={selected ? 10 : 5}/><circle className="joint-pulse" cx={cx} cy={cy} r="16"/></g>
}

export function JointAnimator({ part, angle }) {
  const origin = JOINTS[part] || JOINTS.elbow
  const rotation = Math.max(-85, Math.min(85, Number(angle || 0) - 35))
  return <g className="animated-limb" style={{ transformOrigin: `${origin[0]}px ${origin[1]}px`, transform: `rotate(${rotation}deg)` }}><line x1={origin[0]} y1={origin[1]} x2={origin[0] - 20} y2={origin[1] + 43}/><circle cx={origin[0] - 20} cy={origin[1] + 43} r="5"/></g>
}

export default function BodyModel({ selected = 'elbow', angle = 0, compact = false }) {
  return <div className={`body-model ${compact ? 'compact' : ''}`}>
    <svg viewBox="0 0 180 340" role="img" aria-label={`${selected} angle ${Math.round(angle)} degrees`}>
      <defs><linearGradient id="bodyGlow" x1="0" x2="1"><stop stopColor="#b7d7df"/><stop offset="1" stopColor="#6e9fab"/></linearGradient></defs>
      <circle className="head" cx="90" cy="39" r="24"/><path className="torso" d="M68 70 Q90 61 112 70 L118 170 Q90 188 62 170Z"/>
      <g className="skeleton"><line x1="68" y1="78" x2="68" y2="127"/><line x1="68" y1="127" x2="54" y2="169"/><line x1="112" y1="78" x2="124" y2="127"/><line x1="124" y1="127" x2="132" y2="169"/><line x1="78" y1="174" x2="77" y2="244"/><line x1="77" y1="244" x2="73" y2="302"/><line x1="102" y1="174" x2="106" y2="244"/><line x1="106" y1="244" x2="111" y2="302"/></g>
      {Object.keys(JOINTS).map(name => <Joint key={name} name={name} selected={name === selected}/>)}
      <JointAnimator part={selected} angle={angle}/>
    </svg>
    <div className="angle-badge"><strong>{Math.round(angle)}°</strong><span>{selected} · {angle >= 0 ? 'flexing' : 'extending'}</span></div>
  </div>
}

