import { useEffect, useRef } from 'react'
import './SceneViewer.css'

// Color map: CLEVR color name → CSS color for bbox
const BOX_COLORS = {
  red:    '#ef4444', yellow: '#eab308', green:  '#22c55e',
  blue:   '#3b82f6', purple: '#a855f7', brown:  '#92400e',
  gray:   '#94a3b8', cyan:   '#06b6d4', unknown: '#ffffff',
}

function drawDetections(canvas, img, objects) {
  const ctx = canvas.getContext('2d')
  canvas.width  = img.naturalWidth  || img.width
  canvas.height = img.naturalHeight || img.height

  ctx.clearRect(0, 0, canvas.width, canvas.height)
  if (!objects || objects.length === 0) return

  const scaleX = canvas.width  / img.width
  const scaleY = canvas.height / img.height

  objects.forEach((obj, idx) => {
    const b     = obj.boundingBox
    const color = BOX_COLORS[obj.attributes?.color] || '#fff'
    const x     = b.x * scaleX
    const y     = b.y * scaleY
    const w     = b.width  * scaleX
    const h     = b.height * scaleY

    // Box
    ctx.strokeStyle = color
    ctx.lineWidth   = 2.5
    ctx.shadowColor = color
    ctx.shadowBlur  = 10
    ctx.strokeRect(x, y, w, h)
    ctx.shadowBlur  = 0

    // Corner accents
    const cl = 10
    ctx.lineWidth = 3
    ;[[x,y,cl,0,0,cl],[x+w,y,-cl,0,0,cl],[x,y+h,cl,0,0,-cl],[x+w,y+h,-cl,0,0,-cl]]
      .forEach(([cx,cy,dx1,dy1,dx2,dy2]) => {
        ctx.beginPath()
        ctx.moveTo(cx+dx1, cy+dy1); ctx.lineTo(cx, cy); ctx.lineTo(cx+dx2, cy+dy2)
        ctx.stroke()
      })

    // Label background
    const label = `#${idx+1} ${obj.attributes?.color || ''} ${obj.attributes?.shape || obj.label}`
    ctx.font = 'bold 12px Inter, sans-serif'
    const tw = ctx.measureText(label).width
    const th = 20
    const lx = x; const ly = Math.max(0, y - th - 4)

    ctx.fillStyle = color + 'cc'
    ctx.beginPath()
    ctx.roundRect(lx, ly, tw + 12, th + 4, [4])
    ctx.fill()

    // Label text
    ctx.fillStyle = '#fff'
    ctx.shadowColor = 'rgba(0,0,0,0.6)'
    ctx.shadowBlur  = 3
    ctx.fillText(label, lx + 6, ly + th - 2)
    ctx.shadowBlur  = 0
  })
}

export default function DetectionCanvas({
  imageUrl, detections, isLoading, error, processingTime, onReset,
}) {
  const imgRef    = useRef(null)
  const canvasRef = useRef(null)

  useEffect(() => {
    const img    = imgRef.current
    const canvas = canvasRef.current
    if (!img || !canvas) return

    const draw = () => drawDetections(canvas, img, detections)

    if (img.complete) draw()
    else img.addEventListener('load', draw)
    return () => img.removeEventListener('load', draw)
  }, [imageUrl, detections])

  return (
    <div className="detection-card glass fade-in">
      {/* Toolbar */}
      <div className="det-toolbar">
        <div className="det-stats">
          {detections !== null && (
            <>
              <span className="chip chip-cyan">{detections.length} objects</span>
              {processingTime != null && (
                <span className="chip chip-purple">{(processingTime * 1000).toFixed(0)} ms</span>
              )}
            </>
          )}
          {isLoading && <><div className="spinner"/><span style={{fontSize:13,color:'var(--text-secondary)'}}>Detecting…</span></>}
          {error && <span className="chip chip-red">Error: {error}</span>}
        </div>
        <button className="btn btn-ghost" style={{fontSize:12,padding:'6px 12px'}} onClick={onReset}>
          ✕ New image
        </button>
      </div>

      {/* Image + canvas overlay */}
      <div className="det-image-wrap">
        <img ref={imgRef} src={imageUrl} alt="Uploaded scene" className="det-image" />
        <canvas ref={canvasRef} className="det-canvas" />
      </div>

      {/* Object attribute list */}
      {detections && detections.length > 0 && (
        <div className="obj-list">
          <p className="obj-list-title">Detected Objects</p>
          <div className="obj-grid">
            {detections.map((obj, i) => {
              const color = BOX_COLORS[obj.attributes?.color] || '#fff'
              return (
                <div key={obj.id} className="obj-chip glass-2" style={{'--obj-color': color}}>
                  <span className="obj-num" style={{background: color + '30', color}}>
                    #{i+1}
                  </span>
                  <span className="obj-attrs">
                    {[obj.attributes?.size, obj.attributes?.material,
                      obj.attributes?.color, obj.attributes?.shape]
                      .filter(Boolean).join(' ')}
                  </span>
                  <span className="obj-conf">{(obj.confidence * 100).toFixed(0)}%</span>
                </div>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
