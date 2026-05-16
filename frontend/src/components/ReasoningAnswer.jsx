import './ReasoningAnswer.css'

const TYPE_LABELS = {
  count:           'Count',
  exist:           'Existence',
  query_attribute: 'Attribute Query',
  chain_reasoning: 'Chain Reasoning',
  between:         'Between Query',
  complex_spatial: 'Complex Spatial',
  unknown:         'Unknown',
}

export default function AnswerDisplay({ answer, error }) {
  if (error) {
    return (
      <div className="answer-card glass fade-in error">
        <div className="answer-icon">⚠️</div>
        <p className="answer-error">{error}</p>
      </div>
    )
  }

  if (!answer) return null

  const qtype = answer.reasoning?.type || 'unknown'

  return (
    <div className="answer-card glass fade-in">
      {/* Question */}
      <div className="answer-question">
        <span className="answer-q-label">Q</span>
        <p className="answer-q-text">{answer.query}</p>
      </div>

      {/* Answer */}
      <div className="answer-main">
        <div className="answer-glow" />
        <p className="answer-text">{answer.answer}</p>
      </div>

      {/* Meta */}
      <div className="answer-meta">
        <span className="chip chip-purple">{TYPE_LABELS[qtype]}</span>
        {answer.reasoning?.params && Object.keys(answer.reasoning.params).length > 0 && (
          <details className="answer-params">
            <summary className="answer-params-summary">Parsed parameters</summary>
            <pre className="answer-params-body">
              {JSON.stringify(answer.reasoning.params, null, 2)}
            </pre>
          </details>
        )}
        {answer.source === 'mock' && (
          <span className="chip chip-red" style={{fontSize:10}}>mock fallback</span>
        )}
      </div>
    </div>
  )
}
