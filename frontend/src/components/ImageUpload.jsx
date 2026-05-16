import { useCallback, useRef } from 'react'
import './ImageUpload.css'

const ACCEPTED = ['image/png', 'image/jpeg', 'image/webp', 'image/gif']
const MAX_MB   = 20

const EXAMPLES = [
  'CLEVR_val_000001.png',
  'CLEVR_val_000002.png',
  'Any photo with clear objects',
]

export default function ImageUpload({ onImageSelect, loading }) {
  const inputRef = useRef(null)

  const handleFile = useCallback((file) => {
    if (!file) return
    if (!ACCEPTED.includes(file.type)) {
      alert('Please upload a PNG, JPEG, or WebP image.')
      return
    }
    if (file.size > MAX_MB * 1024 * 1024) {
      alert(`File too large. Max ${MAX_MB} MB.`)
      return
    }
    onImageSelect(file)
  }, [onImageSelect])

  const onDrop = useCallback((e) => {
    e.preventDefault()
    const file = e.dataTransfer.files?.[0]
    handleFile(file)
  }, [handleFile])

  const onDragOver = (e) => { e.preventDefault() }

  return (
    <div className="upload-card glass fade-in">
      {/* Drop zone */}
      <div
        className={`drop-zone ${loading ? 'loading' : ''}`}
        onDrop={onDrop}
        onDragOver={onDragOver}
        onClick={() => !loading && inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => e.key === 'Enter' && inputRef.current?.click()}
        aria-label="Upload image"
      >
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPTED.join(',')}
          className="file-input"
          onChange={(e) => handleFile(e.target.files?.[0])}
          id="image-file-input"
        />

        {loading ? (
          <div className="upload-loading">
            <div className="spinner" />
            <p>Detecting objects…</p>
          </div>
        ) : (
          <>
            <div className="upload-icon">
              <svg viewBox="0 0 48 48" fill="none">
                <rect width="48" height="48" rx="14" fill="url(#ug)"/>
                <path d="M24 16v16M16 24h16" stroke="white" strokeWidth="2.5" strokeLinecap="round"/>
                <defs>
                  <linearGradient id="ug" x1="0" y1="0" x2="48" y2="48">
                    <stop stopColor="#7c3aed"/>
                    <stop offset="1" stopColor="#06b6d4"/>
                  </linearGradient>
                </defs>
              </svg>
            </div>
            <h2 className="upload-title">Drop your image here</h2>
            <p className="upload-hint">or click to browse — PNG, JPEG, WebP up to {MAX_MB}MB</p>
            <button className="btn btn-primary" type="button" style={{ marginTop: 8 }}>
              Choose Image
            </button>
          </>
        )}
      </div>

      {/* Info cards */}
      <div className="upload-info">
        <div className="info-card glass-2">
          <div className="info-icon purple">🧠</div>
          <div>
            <h3>Neural Detection</h3>
            <p>YOLOv8 detects objects and classifies their color, shape, material, and size</p>
          </div>
        </div>
        <div className="info-card glass-2">
          <div className="info-icon cyan">💬</div>
          <div>
            <h3>Symbolic Reasoning</h3>
            <p>Prolog engine answers natural language questions about spatial relationships</p>
          </div>
        </div>
      </div>

      {/* Suggested files */}
      <div className="example-section">
        <p className="example-label">Works best with</p>
        <div className="example-chips">
          {EXAMPLES.map(ex => (
            <span key={ex} className="chip chip-purple">{ex}</span>
          ))}
        </div>
      </div>
    </div>
  )
}
