import React, { useId } from 'react'

const joints = {
  shoulder: [108, 91], elbow: [119, 140], wrist: [127, 182],
  hip: [88, 174], knee: [90, 237], ankle: [94, 299],
}

const lateral = new Set(['abduction', 'adduction', 'inversion', 'eversion'])
const axial = new Set(['internal_rotation', 'external_rotation', 'pronation', 'supination'])
const reverse = new Set(['extension', 'adduction', 'external_rotation', 'supination', 'plantarflexion', 'eversion'])

export default function MotionFigure({ part, exercise, angle = 0, onSelect, target = false }) {
  const id = useId()
  const profile = exercise && !lateral.has(exercise) && !axial.has(exercise) && exercise !== 'select'
  const degrees = Math.max(-140, Math.min(140, angle || 0)) * (reverse.has(exercise) ? -1 : 1)
  const rotation = (joint, sign = 1) => {
    if (part !== joint || onSelect) return undefined
    const [x, y] = joints[joint]
    if (axial.has(exercise)) {
      const scale = Math.max(0.32, Math.abs(Math.cos(degrees * Math.PI / 180)))
      return { transform: `scaleX(${scale}) rotate(${degrees * sign * 0.12}deg)`, transformOrigin: `${x}px ${y}px` }
    }
    return { transform: `rotate(${degrees * sign}deg)`, transformOrigin: `${x}px ${y}px` }
  }
  const active = target ? '#0f9b82' : '#315ada'
  const skin = `url(#${id}-skin)`
  const limb = (name, d) => <path className={part === name ? 'figure-active-limb' : ''} d={d} fill={skin} />
  const arm = <g className="figure-moving" style={rotation('shoulder', -1)}>
    {limb('shoulder', 'M101 83 Q111 79 116 91 Q121 109 124 132 Q126 142 119 145 Q111 147 110 138 L102 113 Q97 95 101 83Z')}
    <g className="figure-moving" style={rotation('elbow', -1)}>
      {limb('elbow', 'M114 135 Q122 132 125 141 Q131 155 133 177 L130 184 Q124 185 122 179 L113 151 Q110 143 114 135Z')}
      <g className="figure-moving" style={rotation('wrist', -1)}>{limb('wrist', 'M123 177 L132 176 Q139 184 138 196 L135 204 Q132 206 130 200 L128 193 L126 198 Q122 199 123 193Z')}</g>
      <circle cx="119" cy="140" r="3" />
    </g>
    <circle cx="108" cy="91" r="3" />
  </g>
  const leg = <g className="figure-moving" style={rotation('hip', -1)}>
    {limb('hip', 'M79 162 Q96 156 98 172 Q103 195 98 220 L97 239 Q91 247 83 241 L78 213 Q73 190 79 162Z')}
    <g className="figure-moving" style={rotation('knee')}>
      {limb('knee', 'M84 233 Q92 229 98 236 Q102 252 101 263 L98 297 Q93 303 88 297 L85 276 Q81 258 84 233Z')}
      <g className="figure-moving" style={rotation('ankle', -1)}>{limb('ankle', 'M89 294 Q94 291 99 296 L104 305 Q112 309 112 313 Q109 318 89 315 Q84 314 86 307Z')}</g>
      <circle cx="90" cy="237" r="3" />
    </g>
    <circle cx="88" cy="174" r="3" />
  </g>
  const body = profile && !onSelect
    ? 'M68 63 Q78 66 81 58 L91 56 L94 75 Q107 79 109 92 Q109 109 99 123 Q94 142 99 158 Q104 175 92 183 Q82 186 69 176 Q62 166 67 149 L70 127 Q61 105 63 89 Q62 78 68 63Z'
    : 'M65 59 Q75 65 85 59 L91 75 Q110 76 114 88 Q117 101 105 119 L97 140 Q94 153 100 170 Q98 186 76 185 Q56 186 49 171 Q55 155 54 141 L47 119 Q36 102 40 90 Q45 77 60 75Z'
  return <svg className="motion-figure" viewBox="0 0 150 331" role={onSelect ? 'group' : 'img'} aria-label={onSelect ? 'Interactive sensor placement map' : `${target ? 'Reference' : 'Current'} sensor pose`} style={{ '--joint-color': active }}>
    <defs>
      <linearGradient id={`${id}-skin`}><stop stopColor="#aac0df"/><stop offset=".38" stopColor="#e7effb"/><stop offset=".66" stopColor="#ceddf2"/><stop offset="1" stopColor="#8da7ca"/></linearGradient>
      <linearGradient id={`${id}-torso`} x2="1" y2="1"><stop stopColor="#adc2df"/><stop offset=".45" stopColor="#e6eef9"/><stop offset="1" stopColor="#a5bddd"/></linearGradient>
    </defs>
    <ellipse cx="75" cy="317" rx="44" ry="6" fill="#c2d2e8" opacity=".52" />
    <g className="figure-anatomy">
      <g transform={profile && !onSelect ? 'translate(149 1) scale(-.85 1)' : 'translate(149 0) scale(-1 1)'} opacity=".67">
        <path fill={skin} d="M106 83 Q118 80 120 100 L125 135 Q132 155 133 178 Q142 190 136 204 Q132 207 128 194 L124 196 L123 181 L112 146 L104 113 Q97 94 106 83Z" />
        <path fill={skin} d="M78 164 Q97 160 98 180 L97 236 Q102 252 99 270 L98 295 L109 307 Q115 313 107 315 L89 315 Q85 313 87 303 L86 277 L83 249 L78 215 Q73 184 78 164Z" />
      </g>
      {leg}
      <path d={body} fill={`url(#${id}-torso)`} />
      <path d={profile && !onSelect ? 'M79 11 Q94 10 97 26 L104 40 L97 43 L96 56 Q93 66 81 65 Q68 62 65 50 L63 32 Q63 13 79 11Z' : 'M75 10 Q91 10 94 27 L92 46 Q86 64 75 66 Q64 63 58 47 L55 30 Q56 10 75 10Z'} fill={skin} />
      <path className="figure-detail" d={profile && !onSelect ? 'M76 80 Q89 76 98 86 M71 139 Q81 146 96 140' : 'M51 93 Q62 90 73 98 Q85 90 100 93 M75 99 L75 136 M60 153 Q76 161 91 153'} />
      {arm}
    </g>
    {(onSelect ? Object.keys(joints) : [part]).map(name => joints[name] && <g key={name} className="figure-joint" transform={`translate(${joints[name].join(' ')})`} data-active={part === name} role={onSelect ? 'button' : undefined} tabIndex={onSelect ? 0 : undefined} aria-label={onSelect ? `Select ${name}` : undefined} aria-pressed={onSelect ? part === name : undefined} onClick={onSelect ? () => onSelect(name) : undefined} onKeyDown={onSelect ? event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); onSelect(name) } } : undefined}>
      <circle r="14" fill="transparent"/><circle className="joint-ring" r="9"/><circle className="joint-center" r="4"/>
    </g>)}
  </svg>
}
