import React, { useState, useRef, useEffect } from 'react'
import { MessageSquare, Send, Sparkles, Lock, ExternalLink, X } from 'lucide-react'

const QUICK_PROMPTS = [
  'Cut the budget to ₹6,00,000',
  'Max 2 posts per creator',
  'Why not FragArena Esports?',
  'Explain the risk this plan took',
]

export default function ManagerCopilotSidebar({
  messages,
  onSend,
  busy,
  isStandalone = false,
  onClose,
}) {
  const [draft, setDraft] = useState('')
  const endRef = useRef(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const submit = (text) => {
    const trimmed = text.trim()
    if (!trimmed || busy) return
    setDraft('')
    onSend(trimmed)
  }

  const popOutCopilot = () => {
    window.open(
      `${window.location.origin}/?window=copilot`,
      'spend_it_right_copilot',
      'width=460,height=760,menubar=no,toolbar=no'
    )
  }

  return (
    <aside
      className={`flex flex-col rounded-2xl border border-violet-500/30 bg-[#0c0c14]/95 shadow-2xl overflow-hidden ${
        isStandalone
          ? 'h-[calc(100vh-40px)]'
          : 'h-[520px] lg:h-[calc(100vh-120px)] lg:sticky lg:top-24'
      }`}
    >
      <div className="px-4 py-3 border-b border-zinc-800/80 flex items-center justify-between bg-gradient-to-r from-violet-500/15 via-cyan-500/5 to-transparent">
        <div className="flex items-center gap-2.5">
          <div className="h-8 w-8 rounded-xl bg-gradient-to-br from-violet-500/30 to-cyan-500/30 border border-violet-400/40 flex items-center justify-center">
            <MessageSquare className="h-4 w-4 text-cyan-300" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-zinc-100">AI Copilot Assistant</h2>
            <p className="text-[11px] text-zinc-400">Ask questions or update limits live</p>
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="inline-flex items-center gap-1 text-[10px] px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-300 border border-emerald-500/25">
            <Lock className="h-2.5 w-2.5" /> Grounded
          </span>
          {!isStandalone && (
            <button
              type="button"
              onClick={popOutCopilot}
              title="Open AI Copilot in a separate window"
              className="rounded-md border border-zinc-800 bg-zinc-900 hover:border-cyan-400/50 p-1 text-zinc-400 hover:text-cyan-200 transition"
            >
              <ExternalLink className="h-3.5 w-3.5" />
            </button>
          )}
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              title="Hide Copilot"
              className="rounded-md border border-zinc-800 bg-zinc-900 hover:border-zinc-700 p-1 text-zinc-400 hover:text-zinc-200 transition lg:hidden"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Quick Prompts */}
      <div className="px-3.5 py-2.5 border-b border-zinc-800/60 flex flex-wrap gap-1.5 bg-zinc-950/50">
        {QUICK_PROMPTS.map((q) => (
          <button
            key={q}
            type="button"
            disabled={busy}
            onClick={() => submit(q)}
            className="font-input-var text-[10px] px-2.5 py-1 rounded-md border border-cyan-500/25 bg-cyan-500/5 text-cyan-200 hover:border-cyan-400/60 hover:bg-cyan-500/15 transition disabled:opacity-50"
          >
            {q}
          </button>
        ))}
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-4 space-y-3">
        {messages.map((m, idx) => (
          <div
            key={idx}
            className={`flex flex-col ${m.role === 'user' ? 'items-end' : 'items-start'}`}
          >
            <div
              className={`rounded-xl px-3.5 py-2.5 text-xs leading-relaxed max-w-[92%] whitespace-pre-wrap ${
                m.role === 'user'
                  ? 'font-input-var bg-cyan-500/15 border border-cyan-400/40 text-cyan-200'
                  : 'bg-zinc-900/90 border border-zinc-800 text-zinc-200'
              }`}
            >
              {m.text}
            </div>
            {m.updated && (
              <span className="mt-1 inline-flex items-center gap-1 text-[10px] text-emerald-400">
                <Sparkles className="h-2.5 w-2.5" /> MILP Plan Updated Across Windows
              </span>
            )}
          </div>
        ))}
        {busy && (
          <div className="text-xs text-cyan-300 animate-pulse px-1">
            Re-solving constraints & grounding response…
          </div>
        )}
        <div ref={endRef} />
      </div>

      {/* Input */}
      <form
        onSubmit={(e) => {
          e.preventDefault()
          submit(draft)
        }}
        className="p-3 border-t border-zinc-800/80 bg-zinc-950/70 flex gap-2"
      >
        <input
          type="text"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          placeholder="Type variable edit or question..."
          className="font-input-var flex-1 rounded-lg border border-cyan-500/35 bg-zinc-900 px-3 py-2 text-xs text-cyan-200 placeholder-zinc-500 focus:outline-none focus:border-cyan-400"
        />
        <button
          type="submit"
          disabled={busy || !draft.trim()}
          className="rounded-lg bg-gradient-to-r from-violet-600 to-cyan-600 hover:from-violet-500 hover:to-cyan-500 px-3 py-2 text-xs font-medium text-white flex items-center gap-1.5 transition disabled:opacity-40"
        >
          <Send className="h-3.5 w-3.5" />
        </button>
      </form>
    </aside>
  )
}
