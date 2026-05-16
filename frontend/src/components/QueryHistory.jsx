import './QueryHistory.css'

function relativeTime(iso) {
  const diff = Date.now() - new Date(iso).getTime()
  if (diff < 60000) return 'just now'
  if (diff < 3600000) return `${Math.floor(diff / 60000)}m ago`
  return `${Math.floor(diff / 3600000)}h ago`
}

export default function HistoryPanel({ history, onClear, onReplay }) {
  if (!history || history.length === 0) return null

  return (
    <div className="history-card glass fade-in">
      <div className="history-header">
        <h3 className="history-title">Query History</h3>
        <button className="btn btn-ghost" style={{fontSize:11,padding:'4px 10px'}} onClick={onClear}>
          Clear
        </button>
      </div>

      <div className="history-list">
        {history.map((item, i) => (
          <div key={i} className="history-item glass-2" onClick={() => onReplay(item.query)}>
            <div className="history-item-top">
              <p className="history-q">{item.query}</p>
              <span className="history-time">{relativeTime(item.timestamp)}</span>
            </div>
            <p className="history-a">{item.answer}</p>
          </div>
        ))}
      </div>
    </div>
  )
}
