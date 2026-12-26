import React, { useEffect, useState } from 'react'
import {
  ArrowRight,
  Bot,
  BarChart3,
  ShieldCheck,
  TrendingUp,
  Sparkles,
  ExternalLink,
  Sliders,
} from 'lucide-react'

const SAMPLE_BRIEFS = [
  {
    label: 'Budget Gaming Headset',
    brand: 'Budget gaming headset',
    goal: 'Launch awareness',
    audience_and_topics: ['gaming', 'technology reviews', 'headset'],
    avoid: ['violent', 'adult'],
  },
  {
    label: 'Sunscreen (Daily Use)',
    brand: 'Sunscreen for daily use',
    goal: 'Reach first-time buyers',
    audience_and_topics: ['skincare', 'beauty', 'outdoor life'],
    avoid: ['medical claims'],
  },
  {
    label: 'High-Protein Snack',
    brand: 'High-protein snack',
    goal: 'Repeat purchase',
    audience_and_topics: ['fitness', 'cooking', 'daily routines'],
    avoid: ['extreme dieting'],
  },
]

function fmtINR(n) {
  return '₹' + Math.round(n).toLocaleString('en-IN')
}

function fmtCompact(n) {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`
  return String(Math.round(n))
}

/**
 * Astra-inspired spatial command homepage:
 * atmospheric horizon aura, centered command & brief studio, distinct-font customer variables,
 * and instant launch portals into every separate result window + AI Copilot.
 */
export default function HomeLanding({
  brief,
  plan,
  onApplyBrief,
  onSendCopilot,
  onOpenWindow,
  onOpenCopilotDrawer,
  busyChat,
}) {
  const [commandInput, setCommandInput] = useState('')
  const [localBrand, setLocalBrand] = useState(brief.brand)
  const [localGoal, setLocalGoal] = useState(brief.goal)
  const [localBudget, setLocalBudget] = useState(brief.budget_inr)
  const [localTopics, setLocalTopics] = useState(brief.audience_and_topics.join(', '))
  const [localAvoid, setLocalAvoid] = useState(brief.avoid.join(', '))

  useEffect(() => {
    setLocalBrand(brief.brand)
    setLocalGoal(brief.goal)
    setLocalBudget(brief.budget_inr)
    setLocalTopics(brief.audience_and_topics.join(', '))
    setLocalAvoid(brief.avoid.join(', '))
  }, [brief])

  const submitCommand = (e) => {
    e.preventDefault()
    if (!commandInput.trim() || busyChat) return
    const txt = commandInput.trim()
    setCommandInput('')
    onSendCopilot(txt)
    onOpenCopilotDrawer()
  }

  const applyCustomBrief = (e) => {
    e.preventDefault()
    onApplyBrief(
      {
        ...brief,
        brand: localBrand.trim() || brief.brand,
        goal: localGoal.trim() || brief.goal,
        budget_inr: Math.max(20_000, Number(localBudget) || brief.budget_inr),
        audience_and_topics: localTopics
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean),
        avoid: localAvoid
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean),
      },
      plan.risk_aversion_lambda
    )
  }

  const loadPreset = (preset) => {
    setLocalBrand(preset.brand)
    setLocalGoal(preset.goal)
    setLocalTopics(preset.audience_and_topics.join(', '))
    setLocalAvoid(preset.avoid.join(', '))
    onApplyBrief(
      {
        ...brief,
        brand: preset.brand,
        goal: preset.goal,
        audience_and_topics: preset.audience_and_topics,
        avoid: preset.avoid,
      },
      plan.risk_aversion_lambda
    )
  }

  return (
    <div className="relative overflow-hidden rounded-3xl border border-zinc-800/80 bg-[#07070e] px-5 py-10 sm:px-10 sm:py-14">
      {/* Astra-inspired atmospheric cosmic glow + orbital geometry */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -top-44 left-1/2 -translate-x-1/2 h-[440px] w-[780px] rounded-full bg-gradient-to-b from-violet-600/28 via-indigo-600/12 to-transparent blur-3xl"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute top-10 left-1/2 -translate-x-1/2 opacity-30"
      >
        <svg width="560" height="560" viewBox="0 0 560 560" className="animate-orbit-slow">
          <circle
            cx="280"
            cy="280"
            r="230"
            fill="none"
            stroke="url(#astraOrbitGrad)"
            strokeWidth="1"
            strokeDasharray="6 10"
          />
          <circle
            cx="280"
            cy="280"
            r="165"
            fill="none"
            stroke="rgba(56,189,248,0.22)"
            strokeWidth="1"
            strokeDasharray="3 12"
          />
          <defs>
            <linearGradient id="astraOrbitGrad" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="#a78bfa" />
              <stop offset="50%" stopColor="#38bdf8" />
              <stop offset="100%" stopColor="#f472b6" />
            </linearGradient>
          </defs>
        </svg>
      </div>

      {/* Hero Header */}
      <div className="relative z-10 max-w-4xl mx-auto text-center space-y-5">
        <div className="inline-flex items-center gap-2 rounded-full border border-violet-400/30 bg-violet-500/10 px-3.5 py-1 text-xs text-violet-200">
          <Sparkles className="h-3.5 w-3.5 text-cyan-300" />
          <span>Multi-Agent Causal Intelligence · MILP Optimization · Grounded AI Copilot</span>
        </div>

        <h2 className="text-3xl sm:text-5xl font-bold tracking-tight text-transparent bg-clip-text bg-gradient-to-b from-white via-zinc-100 to-zinc-400">
          Spend Every Creator Rupee With Verifiable Proof.
        </h2>

        <p className="text-sm sm:text-base text-zinc-400 max-w-2xl mx-auto leading-relaxed">
          Enter your campaign parameters below in{' '}
          <span className="font-input-var text-cyan-300 bg-cyan-500/10 border border-cyan-400/30 px-1.5 py-0.5 rounded text-xs">
            monospace variable slots
          </span>{' '}
          or ask the AI Copilot directly. Every agent result opens in its own dedicated window.
        </p>

        {/* Astra-style Central Command Prompt Bar */}
        <form
          onSubmit={submitCommand}
          className="relative max-w-2xl mx-auto mt-6 rounded-2xl border border-zinc-700/80 bg-[#0d0d16]/95 p-2 shadow-2xl shadow-violet-950/30 focus-within:border-cyan-400/60 transition"
        >
          <div className="flex items-center gap-2">
            <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-violet-500/25 to-cyan-500/25 border border-violet-400/30 flex items-center justify-center shrink-0">
              <Bot className="h-4 w-4 text-cyan-300" />
            </div>
            <input
              type="text"
              value={commandInput}
              onChange={(e) => setCommandInput(e.target.value)}
              placeholder='Ask AI Copilot: "Cut the budget to ₹6,00,000" or "Why not FragArena Esports?"'
              className="font-input-var flex-1 bg-transparent px-2 py-2 text-xs sm:text-sm text-cyan-200 placeholder-zinc-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={!commandInput.trim() || busyChat}
              className="inline-flex items-center gap-1.5 rounded-xl bg-gradient-to-r from-violet-600 to-cyan-600 hover:from-violet-500 hover:to-cyan-500 px-4 py-2 text-xs font-semibold text-white transition disabled:opacity-40"
            >
              <span>Run Copilot</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 px-2 pt-2 pb-1 text-[11px] text-zinc-500">
            <span>Try:</span>
            {['Cut budget to ₹6,00,000', 'Max 2 posts per creator', 'Why not FragArena Esports?'].map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => {
                  onSendCopilot(q)
                  onOpenCopilotDrawer()
                }}
                className="font-input-var rounded-md border border-zinc-800 bg-zinc-900/90 hover:border-cyan-400/50 hover:text-cyan-200 px-2 py-0.5 text-[10px] text-cyan-300/90 transition"
              >
                {q}
              </button>
            ))}
          </div>
        </form>
      </div>

      {/* Customer Input Variables Panel (Distinct Monospace Font & Luminous Tint) */}
      <form
        onSubmit={applyCustomBrief}
        className="relative z-10 max-w-5xl mx-auto mt-8 rounded-2xl border border-cyan-500/25 bg-[#0b0c14]/90 p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sliders className="h-4 w-4 text-cyan-300" />
            <span className="text-xs font-semibold uppercase tracking-wider text-zinc-200">
              Customer Input Variables
            </span>
            <span className="font-input-var text-[10px] text-cyan-300 bg-cyan-500/10 border border-cyan-500/30 px-2 py-0.5 rounded-full">
              Distinct Input Font Active
            </span>
          </div>
          <div className="flex flex-wrap gap-1.5">
            {SAMPLE_BRIEFS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => loadPreset(p)}
                className="text-[11px] px-2.5 py-1 rounded-lg border border-zinc-800 bg-zinc-900/90 hover:border-violet-400/50 text-zinc-300 transition"
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          <div>
            <label className="text-[11px] text-zinc-400 block mb-1">Brand / Product</label>
            <input
              type="text"
              value={localBrand}
              onChange={(e) => setLocalBrand(e.target.value)}
              className="font-input-var w-full rounded-lg border border-cyan-500/30 bg-zinc-950/90 px-3 py-2 text-xs text-cyan-300 focus:outline-none focus:border-cyan-400"
            />
          </div>
          <div>
            <label className="text-[11px] text-zinc-400 block mb-1">Campaign Goal</label>
            <input
              type="text"
              value={localGoal}
              onChange={(e) => setLocalGoal(e.target.value)}
              className="font-input-var w-full rounded-lg border border-cyan-500/30 bg-zinc-950/90 px-3 py-2 text-xs text-cyan-300 focus:outline-none focus:border-cyan-400"
            />
          </div>
          <div>
            <label className="text-[11px] text-zinc-400 block mb-1">Budget (₹ INR)</label>
            <input
              type="number"
              step={50_000}
              value={localBudget}
              onChange={(e) => setLocalBudget(e.target.value)}
              className="font-input-var w-full rounded-lg border border-amber-400/40 bg-zinc-950/90 px-3 py-2 text-xs font-semibold text-amber-300 focus:outline-none focus:border-amber-300"
            />
          </div>
          <div>
            <label className="text-[11px] text-zinc-400 block mb-1">Topics (comma-separated)</label>
            <input
              type="text"
              value={localTopics}
              onChange={(e) => setLocalTopics(e.target.value)}
              className="font-input-var w-full rounded-lg border border-cyan-500/30 bg-zinc-950/90 px-3 py-2 text-xs text-cyan-300 focus:outline-none focus:border-cyan-400"
            />
          </div>
          <div>
            <label className="text-[11px] text-zinc-400 block mb-1">Avoid Rules</label>
            <div className="flex gap-2">
              <input
                type="text"
                value={localAvoid}
                onChange={(e) => setLocalAvoid(e.target.value)}
                className="font-input-var w-full rounded-lg border border-rose-400/35 bg-zinc-950/90 px-3 py-2 text-xs text-rose-300 focus:outline-none focus:border-rose-400"
              />
              <button
                type="submit"
                className="rounded-lg bg-cyan-500 hover:bg-cyan-400 text-zinc-950 font-semibold px-3 py-2 text-xs shrink-0 transition"
              >
                Solve
              </button>
            </div>
          </div>
        </div>
      </form>

      {/* Quick Portal Cards into Separate Result Windows */}
      <div className="relative z-10 max-w-5xl mx-auto mt-6 grid grid-cols-1 md:grid-cols-3 gap-4">
        <button
          type="button"
          onClick={() => onOpenWindow('allocations')}
          className="text-left rounded-2xl border border-emerald-500/25 bg-emerald-500/5 hover:bg-emerald-500/10 p-4 transition group"
        >
          <div className="flex items-center justify-between text-emerald-300 text-xs font-semibold">
            <span className="inline-flex items-center gap-1.5">
              <BarChart3 className="h-4 w-4" /> Influencer Intel · Allocation Window
            </span>
            <ExternalLink className="h-3.5 w-3.5 opacity-60 group-hover:opacity-100" />
          </div>
          <div className="mt-2 text-xl font-bold tabular-nums text-zinc-100">
            {fmtINR(plan.total_spend_inr)} · {plan.allocations.length} Creators
          </div>
          <p className="text-xs text-zinc-400 mt-1">
            Expected {fmtCompact(plan.total_expected_views)} views [{fmtCompact(plan.total_low_views)}–{fmtCompact(plan.total_high_views)}]
          </p>
        </button>

        <button
          type="button"
          onClick={() => onOpenWindow('frontier')}
          className="text-left rounded-2xl border border-sky-500/25 bg-sky-500/5 hover:bg-sky-500/10 p-4 transition group"
        >
          <div className="flex items-center justify-between text-sky-300 text-xs font-semibold">
            <span className="inline-flex items-center gap-1.5">
              <TrendingUp className="h-4 w-4" /> Trend & Frontier Charts Window
            </span>
            <ExternalLink className="h-3.5 w-3.5 opacity-60 group-hover:opacity-100" />
          </div>
          <div className="mt-2 text-xl font-bold tabular-nums text-zinc-100">
            Risk λ = <span className="font-input-var text-cyan-300">{Number(plan.risk_aversion_lambda).toFixed(2)}</span>
          </div>
          <p className="text-xs text-zinc-400 mt-1">
            Interactive Risk-Return scatter map & 80% confidence corridor bars
          </p>
        </button>

        <button
          type="button"
          onClick={() => onOpenWindow('disagreements')}
          className="text-left rounded-2xl border border-amber-500/25 bg-amber-500/5 hover:bg-amber-500/10 p-4 transition group"
        >
          <div className="flex items-center justify-between text-amber-300 text-xs font-semibold">
            <span className="inline-flex items-center gap-1.5">
              <ShieldCheck className="h-4 w-4" /> Auditor & Conflict Window
            </span>
            <ExternalLink className="h-3.5 w-3.5 opacity-60 group-hover:opacity-100" />
          </div>
          <div className="mt-2 text-xl font-bold tabular-nums text-zinc-100">
            {plan.disagreements.length} Conflict(s) Settled
          </div>
          <p className="text-xs text-zinc-400 mt-1">
            {plan.rejected_candidates.length} rejected candidates audited with recorded reasons
          </p>
        </button>
      </div>
    </div>
  )
}
