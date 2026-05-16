import './AppHeader.css'

export default function Header() {
  return (
    <header className="header">
      <div className="header-inner">
        <div className="header-brand">
          <div className="header-logo">
            <svg viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
              <circle cx="20" cy="20" r="19" stroke="url(#grad)" strokeWidth="2"/>
              <ellipse cx="20" cy="20" rx="12" ry="8" stroke="url(#grad)" strokeWidth="1.5"/>
              <circle cx="20" cy="20" r="4" fill="url(#grad)"/>
              <circle cx="21.5" cy="18.5" r="1.2" fill="white" opacity="0.7"/>
              <defs>
                <linearGradient id="grad" x1="0" y1="0" x2="40" y2="40" gradientUnits="userSpaceOnUse">
                  <stop stopColor="#a855f7"/>
                  <stop offset="1" stopColor="#22d3ee"/>
                </linearGradient>
              </defs>
            </svg>
          </div>
          <div>
            <h1 className="header-title">
              Eye<span className="gradient-text">See</span>You
            </h1>
            <p className="header-sub">Neuro-Symbolic Visual Reasoning</p>
          </div>
        </div>

        <div className="header-pills">
          <span className="pill">
            <span className="pill-dot purple"/>
            YOLOv8 Detection
          </span>
          <span className="pill">
            <span className="pill-dot cyan"/>
            Prolog Reasoning
          </span>
          <span className="pill">
            <span className="pill-dot green"/>
            CLEVR Dataset
          </span>
        </div>
      </div>
    </header>
  )
}
