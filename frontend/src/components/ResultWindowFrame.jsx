import React from 'react'
import { ExternalLink, Maximize2, Minimize2 } from 'lucide-react'

const ACCENTS = {
  emerald: {
    border: 'border-emerald-500/30',
    headerBg: 'bg-gradient-to-r from-emerald-500/15 via-emerald-500/5 to-transparent',
    dot: 'bg-emerald-400',
    badge: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  },
  sky: {
    border: 'border-sky-500/30',
    headerBg: 'bg-gradient-to-r from-sky-500/15 via-sky-500/5 to-transparent',
    dot: 'bg-sky-400',
    badge: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
  },
  amber: {
    border: 'border-amber-500/30',
    headerBg: 'bg-gradient-to-r from-amber-500/15 via-amber-500/5 to-transparent',
    dot: 'bg-amber-400',
    badge: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  },
  rose: {
    border: 'border-rose-500/30',
    headerBg: 'bg-gradient-to-r from-rose-500/15 via-rose-500/5 to-transparent',
    dot: 'bg-rose-400',
    badge: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  },
  fuchsia: {
    border: 'border-fuchsia-500/30',
    headerBg: 'bg-gradient-to-r from-fuchsia-500/15 via-fuchsia-500/5 to-transparent',
    dot: 'bg-fuchsia-400',
    badge: 'bg-fuchsia-500/15 text-fuchsia-300 border-fuchsia-500/30',
  },
  violet: {
    border: 'border-violet-500/30',
    headerBg: 'bg-gradient-to-r from-violet-500/15 via-violet-500/5 to-transparent',
    dot: 'bg-violet-400',
    badge: 'bg-violet-500/15 text-violet-300 border-violet-500/30',
  },
}

/**
 * Distinct OS-style workspace window container for each separate result module.
 * Supports in-app maximize/focus AND popping out into an actual separate browser window.
 */
export default function ResultWindowFrame({
  windowId,
  title,
  subtitle,
  badgeText,
  accent = 'violet',
  icon: Icon,
  isFocused = false,
  isStandalone = false,
  onToggleFocus,
  children,
}) {
  const theme = ACCENTS[accent] || ACCENTS.violet

  const openSeparateWindow = () => {
    const url = `${window.location.origin}/?window=${encodeURIComponent(windowId)}`
    window.open(url, `spend_it_right_${windowId}`, 'width=1120,height=780,menubar=no,toolbar=no')
  }

  return (
    <section
      className={`rounded-2xl border ${theme.border} bg-[#0c0c13]/95 shadow-2xl shadow-black/40 overflow-hidden flex flex-col`}
    >
      {/* Window Titlebar */}
      <div
        className={`px-4 py-2.5 border-b border-zinc-800/80 ${theme.headerBg} flex flex-wrap items-center justify-between gap-2`}
      >
        <div className="flex items-center gap-3 min-w-0">
          {/* Window traffic lights */}
          <div className="flex items-center gap-1.5 shrink-0">
            <span className={`h-2.5 w-2.5 rounded-full ${theme.dot}`} />
            <span className="h-2.5 w-2.5 rounded-full bg-zinc-700" />
            <span className="h-2.5 w-2.5 rounded-full bg-zinc-800" />
          </div>
          <div className="flex items-center gap-2 min-w-0">
            {Icon && <Icon className="h-4 w-4 text-zinc-200 shrink-0" />}
            <h3 className="text-xs sm:text-sm font-semibold text-zinc-100 truncate">{title}</h3>
            {badgeText && (
              <span className={`text-[10px] font-medium px-2 py-0.5 rounded-full border shrink-0 ${theme.badge}`}>
                {badgeText}
              </span>
            )}
          </div>
          {subtitle && (
            <span className="hidden md:inline text-[11px] text-zinc-400 truncate">— {subtitle}</span>
          )}
        </div>

        {/* Window Controls */}
        <div className="flex items-center gap-1.5 shrink-0">
          {!isStandalone && onToggleFocus && (
            <button
              type="button"
              onClick={() => onToggleFocus(windowId)}
              title={isFocused ? 'Return to multi-window view' : 'Expand window'}
              className="inline-flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-900/90 hover:border-zinc-700 px-2 py-1 text-[11px] text-zinc-300 transition"
            >
              {isFocused ? <Minimize2 className="h-3 w-3" /> : <Maximize2 className="h-3 w-3" />}
              <span className="hidden sm:inline">{isFocused ? 'Tile' : 'Focus'}</span>
            </button>
          )}
          {!isStandalone && (
            <button
              type="button"
              onClick={openSeparateWindow}
              title="Pop out into separate browser window"
              className="inline-flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-900/90 hover:border-cyan-500/50 hover:text-cyan-200 px-2 py-1 text-[11px] text-zinc-300 transition"
            >
              <ExternalLink className="h-3 w-3" />
              <span className="hidden sm:inline">Pop Out</span>
            </button>
          )}
        </div>
      </div>

      {/* Window Body */}
      <div className="p-4 sm:p-5">{children}</div>
    </section>
  )
}
