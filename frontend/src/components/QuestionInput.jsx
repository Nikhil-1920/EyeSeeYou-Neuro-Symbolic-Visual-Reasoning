import { useState, useRef } from 'react'
import './QuestionInput.css'

const SUGGESTIONS = [
  'How many objects are there?',
  'Is there a red cube?',
  'What color is the sphere?',
  'How many blue objects are to the left of the red cube?',
  'What shape is the largest object?',
  'Is there a metal object behind the blue sphere?',
  'What is the color of the object to the right of the small cylinder?',
]

export default function QueryPanel({ onQuery, isLoading, disabled }) {
  const [text, setText] = useState('')
  const inputRef = useRef(null)

  const submit = () => {
    if (!text.trim() || isLoading || disabled) return
    onQuery(text.trim())
  }

  const selectSuggestion = (s) => {
    setText(s)
    inputRef.current?.focus()
  }

  return (
    <div className="query-card glass fade-in">
      <div className="query-header">
        <h2 className="query-title">
          <span className="gradient-text">Ask</span> a Question
        </h2>
        {disabled && (
          <span style={{fontSize:11,color:'var(--text-muted)'}}>
            Upload an image first
          </span>
        )}
      </div>

      <div className="query-input-row">
        <input
          ref={inputRef}
          className="input"
          type="text"
          placeholder="e.g. How many red cubes are there?"
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && submit()}
          disabled={disabled || isLoading}
          id="query-text-input"
          autoComplete="off"
        />
        <button
          className="btn btn-primary"
          onClick={submit}
          disabled={disabled || isLoading || !text.trim()}
          id="query-submit-btn"
          style={{flexShrink:0}}
        >
          {isLoading ? <div className="spinner" style={{width:15,height:15}}/> : '→'}
        </button>
      </div>

      <div className="suggestions">
        <p className="sug-label">Try these</p>
        <div className="sug-list">
          {SUGGESTIONS.map((s) => (
            <button
              key={s}
              className="sug-btn"
              onClick={() => selectSuggestion(s)}
              disabled={disabled}
            >
              {s}
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}
