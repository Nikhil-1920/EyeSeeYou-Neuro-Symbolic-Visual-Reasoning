import { useState, useCallback } from 'react'
import AppHeader from './components/AppHeader.jsx'
import ImageUpload from './components/ImageUpload.jsx'
import SceneViewer from './components/SceneViewer.jsx'
import QuestionInput from './components/QuestionInput.jsx'
import ReasoningAnswer from './components/ReasoningAnswer.jsx'
import QueryHistory from './components/QueryHistory.jsx'
import './App.css'

export default function App() {
  const [imageFile, setImageFile]         = useState(null)
  const [imageUrl, setImageUrl]           = useState(null)
  const [detections, setDetections]       = useState(null)
  const [processingTime, setProcessingTime] = useState(null)
  const [isDetecting, setIsDetecting]     = useState(false)
  const [detectError, setDetectError]     = useState(null)

  const [answer, setAnswer]               = useState(null)
  const [isQuerying, setIsQuerying]       = useState(false)
  const [queryError, setQueryError]       = useState(null)
  const [history, setHistory]             = useState([])

  // ── Upload & detect ──────────────────────────────────────────────────────
  const handleImageSelect = useCallback(async (file) => {
    setImageFile(file)
    setImageUrl(URL.createObjectURL(file))
    setDetections(null)
    setAnswer(null)
    setDetectError(null)
    setIsDetecting(true)

    try {
      const form = new FormData()
      form.append('image', file)
      form.append('confidence_threshold', '0.02')

      const res  = await fetch('/predict', { method: 'POST', body: form })
      const data = await res.json()

      if (!res.ok) throw new Error(data.error || 'Detection failed')

      setDetections(data.objects || [])
      setProcessingTime(data.processingTime)
    } catch (err) {
      setDetectError(err.message)
    } finally {
      setIsDetecting(false)
    }
  }, [])

  // ── Query ────────────────────────────────────────────────────────────────
  const handleQuery = useCallback(async (queryText) => {
    if (!queryText.trim()) return
    setIsQuerying(true)
    setQueryError(null)
    setAnswer(null)

    try {
      const res  = await fetch('/query', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: queryText, objects: detections || [] }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.error || 'Query failed')

      setAnswer(data)
      setHistory(prev => [data, ...prev].slice(0, 20))
    } catch (err) {
      setQueryError(err.message)
    } finally {
      setIsQuerying(false)
    }
  }, [detections])

  // ── Clear history ────────────────────────────────────────────────────────
  const clearHistory = useCallback(async () => {
    await fetch('/clear_history', { method: 'POST' })
    setHistory([])
  }, [])

  const hasImage = Boolean(imageUrl)

  return (
    <div className="app-root">
      <AppHeader />

      <main className="app-main">
        {/* ── Left column: image ────────────────────────────────────────── */}
        <div className="col-image">
          {!hasImage ? (
            <ImageUpload onImageSelect={handleImageSelect} loading={isDetecting} />
          ) : (
            <SceneViewer
              imageUrl={imageUrl}
              detections={detections}
              isLoading={isDetecting}
              error={detectError}
              processingTime={processingTime}
              onReset={() => {
                setImageFile(null); setImageUrl(null)
                setDetections(null); setAnswer(null)
              }}
            />
          )}
        </div>

        {/* ── Right column: query + answer + history ────────────────────── */}
        <div className="col-query">
          <QuestionInput
            onQuery={handleQuery}
            isLoading={isQuerying}
            disabled={!hasImage || isDetecting}
          />
          <ReasoningAnswer answer={answer} error={queryError} />
          <QueryHistory history={history} onClear={clearHistory} onReplay={handleQuery} />
        </div>
      </main>
    </div>
  )
}
