import React from 'react'
export const Card = ({ children, className = '' }) => <section className={`card ${className}`}>{children}</section>
export const Metric = ({ label, value, unit = '', tone = '' }) => <div className={`metric ${tone}`}><span>{label}</span><strong>{value}<small>{unit}</small></strong></div>
export const Field = ({ label, children }) => <label className="field"><span>{label}</span>{children}</label>
export const Empty = ({ children }) => <div className="empty">{children}</div>
export function Status({ value = 'uncertain' }) { return <span className={`status status-${value}`}>{value}</span> }

