import React, { useEffect, useRef, useState } from 'react'
import {
  CheckCircle2,
  SlidersHorizontal,
  Sparkles,
  AlertTriangle,
  HelpCircle,
  Ban,
  Cpu,
  Wallet,
  Eye,
  Users,
  ShieldCheck,
  Download,
  Home,
  LayoutGrid,
  TrendingUp,
  Scale,
  Crosshair,
  Bot,
  BarChart3,
} from 'lucide-react'
import CustomCursorOverlay from './components/CustomCursorOverlay'
import HomeLanding from './components/HomeLanding'
import ResultWindowFrame from './components/ResultWindowFrame'
import RiskFrontierChart from './components/RiskFrontierChart'
import AgentDebateLedger from './components/AgentDebateLedger'
import ManagerCopilotSidebar from './components/ManagerCopilotSidebar'

const TIER_COLORS = {
  mega: 'bg-violet-500',
  macro: 'bg-sky-500',
  mid: 'bg-emerald-500',
  micro: 'bg-amber-400',
  nano: 'bg-pink-400',
}

const TABS = [
  {
    id: 'home',
    label: 'Astra Home',
    icon: Home,
    activeCls:
      'bg-violet-500/20 text-violet-200 border-violet-400/60 shadow-[0_0_18px_rgba(139,92,246,0.28)]',
    idleCls: 'text-violet-300/75 border-violet-500/20 hover:bg-violet-500/10 hover:text-violet-200',
    dotCls: 'bg-violet-400',
  },
  {
    id: 'all',
    label: 'All Windows',
    icon: LayoutGrid,
    activeCls:
      'bg-indigo-500/20 text-indigo-200 border-indigo-400/60 shadow-[0_0_18px_rgba(99,102,241,0.28)]',
    idleCls: 'text-indigo-300/75 border-indigo-500/20 hover:bg-indigo-500/10 hover:text-indigo-200',
    dotCls: 'bg-indigo-400',
  },
  {
    id: 'allocations',
    label: 'Backed Creators',
    icon: BarChart3,
    activeCls:
      'bg-emerald-500/20 text-emerald-200 border-emerald-400/60 shadow-[0_0_18px_rgba(16,185,129,0.28)]',
    idleCls: 'text-emerald-300/75 border-emerald-500/20 hover:bg-emerald-500/10 hover:text-emerald-200',
    dotCls: 'bg-emerald-400',
  },
  {
    id: 'frontier',
    label: 'Risk & Frontier',
    icon: TrendingUp,
    activeCls:
      'bg-sky-500/20 text-sky-200 border-sky-400/60 shadow-[0_0_18px_rgba(56,189,248,0.28)]',
    idleCls: 'text-sky-300/75 border-sky-500/20 hover:bg-sky-500/10 hover:text-sky-200',
    dotCls: 'bg-sky-400',
  },
  {
    id: 'disagreements',
    label: 'Disagreements',
    icon: Scale,
    activeCls:
      'bg-amber-500/20 text-amber-200 border-amber-400/60 shadow-[0_0_18px_rgba(245,158,11,0.28)]',
    idleCls: 'text-amber-300/75 border-amber-500/20 hover:bg-amber-500/10 hover:text-amber-200',
    dotCls: 'bg-amber-400',
  },
  {
    id: 'rejected',
    label: 'Rejected & Why',
    icon: Ban,
    activeCls:
      'bg-rose-500/20 text-rose-200 border-rose-400/60 shadow-[0_0_18px_rgba(244,63,94,0.28)]',
    idleCls: 'text-rose-300/75 border-rose-500/20 hover:bg-rose-500/10 hover:text-rose-200',
    dotCls: 'bg-rose-400',
  },
  {
    id: 'sensitivity',
    label: 'What Would Change',
    icon: HelpCircle,
    activeCls:
      'bg-fuchsia-500/20 text-fuchsia-200 border-fuchsia-400/60 shadow-[0_0_18px_rgba(217,70,239,0.28)]',
    idleCls: 'text-fuchsia-300/75 border-fuchsia-500/20 hover:bg-fuchsia-500/10 hover:text-fuchsia-200',
    dotCls: 'bg-fuchsia-400',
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

export default function App() {
  // Detect standalone pop-out window route: /?window=allocations|frontier|disagreements|rejected|sensitivity|copilot
  const standaloneWindow =
    typeof window !== 'undefined'
      ? new URLSearchParams(window.location.search).get('window')
      : null

  const [brief, setBrief] = useState(null)
  const [plan, setPlan] = useState(null)
  const [candidates, setCandidates] = useState([])
  const [meta, setMeta] = useState({ mode: 'loading', live_llm_enabled: false })
  const [activeTab, setActiveTab] = useState(standaloneWindow || 'home')
  const [cursorGuideOn, setCursorGuideOn] = useState(true)
  const [showCopilot, setShowCopilot] = useState(true)
  const [showLimitsEditor, setShowLimitsEditor] = useState(false)
  const [errorMsg, setErrorMsg] = useState('')
  const [busyChat, setBusyChat] = useState(false)
  const [messages, setMessages] = useState([
    {
      role: 'bot',
      text: 'AI Copilot ready. Ask why any creator was chosen or rejected, or change budget/limits in plain language (e.g., "Cut the budget to ₹6,00,000").',
      updated: false,
    },
  ])

  const channelRef = useRef(null)

  const broadcastState = (nextBrief, nextPlan, nextCandidates, nextMessages) => {
    try {
      channelRef.current?.postMessage({
        type: 'STATE_SYNC',
        brief: nextBrief,
        plan: nextPlan,
        candidates: nextCandidates,
        messages: nextMessages,
      })
    } catch {
      // Ignore if BroadcastChannel is unavailable
    }
  }

  useEffect(() => {
    if (typeof BroadcastChannel !== 'undefined') {
      const ch = new BroadcastChannel('spend_it_right_sync')
      channelRef.current = ch
      ch.onmessage = (ev) => {
        if (ev.data?.type === 'STATE_SYNC') {
          if (ev.data.brief) setBrief(ev.data.brief)
          if (ev.data.plan) setPlan(ev.data.plan)
          if (ev.data.candidates) setCandidates(ev.data.candidates)
          if (ev.data.messages) setMessages(ev.data.messages)
        }
      }
      return () => ch.close()
    }
  }, [])

  useEffect(() => {
    fetch('/api/init')
      .then((r) => r.json())
      .then((data) => {
        setBrief(data.brief)
        setPlan(data.plan)
        setCandidates(data.candidates || [])
        setMeta({ mode: data.mode, live_llm_enabled: data.live_llm_enabled })
      })
      .catch((err) => setErrorMsg(`Failed to load workspace: ${err.message}`))
  }, [])

  const recomputePlan = async (nextBrief, nextLambda) => {
    setErrorMsg('')
    const res = await fetch('/api/plan', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        brief: nextBrief,
        risk_aversion_lambda: nextLambda,
      }),
    })
    const data = await res.json()
    if (!res.ok) {
      setErrorMsg(data.detail || 'Constraints cannot be satisfied')
      return
    }
    const nextCands = data.candidates || candidates
    setBrief(nextBrief)
    setPlan(data.plan)
    if (data.candidates) setCandidates(data.candidates)
    broadcastState(nextBrief, data.plan, nextCands, messages)
  }

  const handleSendChat = async (text) => {
    setBusyChat(true)
    setErrorMsg('')
    const withUser = [...messages, { role: 'user', text, updated: false }]
    setMessages(withUser)
    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: text,
          brief,
          risk_aversion_lambda: plan.risk_aversion_lambda,
        }),
      })
      const data = await res.json()
      const finalMsgs = [
        ...withUser,
        { role: 'bot', text: data.reply, updated: Boolean(data.plan_updated) },
      ]
      setMessages(finalMsgs)
      const nextBrief = data.plan ? data.brief : brief
      const nextPlan = data.plan || plan
      const nextCands = data.candidates || candidates
      if (data.plan) {
        setBrief(nextBrief)
        setPlan(nextPlan)
        if (data.candidates) setCandidates(nextCands)
      }
      broadcastState(nextBrief, nextPlan, nextCands, finalMsgs)
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: 'bot', text: `Request failed: ${err.message}`, updated: false },
      ])
    } finally {
      setBusyChat(false)
    }
  }

  const handleApprove = async () => {
    const res = await fetch('/api/approve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ plan }),
    })
    const data = await res.json()
    setPlan(data.plan)
    broadcastState(brief, data.plan, candidates, messages)
  }

  const exportPlanJson = () => {
    const blob = new Blob([JSON.stringify(plan, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `spending-plan-${brief.brand.toLowerCase().replace(/\s+/g, '-')}.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  const toggleFocus = (winId) => {
    setActiveTab((cur) => (cur === winId ? 'all' : winId))
  }

  if (!brief || !plan) {
    return (
      <div className="min-h-screen bg-[#05050a] flex items-center justify-center text-sm text-zinc-400">
        <CustomCursorOverlay enabled={cursorGuideOn} />
        Initializing Live2.ai Astra Decision Studio…
      </div>
    )
  }

  const megaChosen = plan.allocations.filter((a) => a.is_mega).length
  const maxPostsChosen = Math.max(0, ...plan.allocations.map((a) => a.posts))
  const maxShareChosen =
    brief.budget_inr > 0
      ? Math.max(0, ...plan.allocations.map((a) => a.total_spend_inr / brief.budget_inr))
      : 0
  const utilizationPct =
    brief.budget_inr > 0 ? Math.round((plan.total_spend_inr / brief.budget_inr) * 100) : 0
  const telemetry = plan.telemetry || {}

  // Reusable Result Windows so they render identically inside Tiled View, Focused Tab, OR Pop-Out OS Window!
  const renderAllocationsWindow = (isStandalone = false) => (
    <ResultWindowFrame
      windowId="allocations"
      title="Backed Creators Allocation Window"
      subtitle="Exact MILP budget split & delivery-adjusted forecast"
      badgeText={`${plan.allocations.length} Creators · ${fmtINR(plan.total_spend_inr)}`}
      accent="emerald"
      icon={BarChart3}
      isFocused={activeTab === 'allocations'}
      isStandalone={isStandalone}
      onToggleFocus={toggleFocus}
    >
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead className="border-b border-zinc-800 text-zinc-400 uppercase text-[11px] bg-zinc-900/40">
            <tr>
              <th className="px-3 py-2.5">Creator</th>
              <th className="px-3 py-2.5">Tier</th>
              <th className="px-3 py-2.5">Posts</th>
              <th className="px-3 py-2.5">Spend</th>
              <th className="px-3 py-2.5">Expected (80% Range)</th>
              <th className="px-3 py-2.5">28d Delivery</th>
              <th className="px-3 py-2.5">Model Evidence</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-800/70">
            {plan.allocations.map((a) => (
              <tr key={a.creator_id} className="hover:bg-zinc-900/40">
                <td className="px-3 py-3 font-semibold text-zinc-100">{a.creator_name}</td>
                <td className="px-3 py-3 capitalize">
                  <span className="px-2 py-0.5 rounded bg-zinc-800 text-zinc-300 text-[11px]">
                    {a.band_name}{a.is_mega ? ' ≥1M' : ''}
                  </span>
                </td>
                <td className="px-3 py-3 tabular-nums font-medium">{a.posts}</td>
                <td className="px-3 py-3 tabular-nums font-medium text-emerald-300">
                  {fmtINR(a.total_spend_inr)}
                </td>
                <td className="px-3 py-3 tabular-nums">
                  <span className="font-semibold text-zinc-100">{fmtCompact(a.expected_views)}</span>{' '}
                  <span className="text-zinc-500">
                    [{fmtCompact(a.low_views)} – {fmtCompact(a.high_views)}]
                  </span>
                </td>
                <td className="px-3 py-3 tabular-nums">
                  <span className="text-sky-300 font-medium">
                    {Math.round(a.delivery_probability * 100)}%
                  </span>
                </td>
                <td className="px-3 py-3 text-zinc-400 max-w-md">{a.reasons.join(' • ')}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </ResultWindowFrame>
  )

  const renderFrontierWindow = (isStandalone = false) => (
    <ResultWindowFrame
      windowId="frontier"
      title="Risk & Return Frontier Window"
      subtitle="Efficiency scatter map & 80% conformalized intervals"
      badgeText={`λ = ${Number(plan.risk_aversion_lambda).toFixed(2)}`}
      accent="sky"
      icon={TrendingUp}
      isFocused={activeTab === 'frontier'}
      isStandalone={isStandalone}
      onToggleFocus={toggleFocus}
    >
      <RiskFrontierChart plan={plan} candidates={candidates} />
    </ResultWindowFrame>
  )

  const renderDisagreementsWindow = (isStandalone = false) => (
    <ResultWindowFrame
      windowId="disagreements"
      title="3-Agent Disagreement Ledger Window"
      subtitle="Conflicts resolved between Trend Scout, Influencer Intel & Campaign Auditor"
      badgeText={`${plan.disagreements.length} Conflict(s)`}
      accent="amber"
      icon={Scale}
      isFocused={activeTab === 'disagreements'}
      isStandalone={isStandalone}
      onToggleFocus={toggleFocus}
    >
      <AgentDebateLedger disagreements={plan.disagreements} />
    </ResultWindowFrame>
  )

  const renderRejectedWindow = (isStandalone = false) => (
    <ResultWindowFrame
      windowId="rejected"
      title="Rejected Candidates & Audit Window"
      subtitle="Strongest non-selected creators with exact constraint/audit reason"
      badgeText={`${plan.rejected_candidates.length} Rejected`}
      accent="rose"
      icon={Ban}
      isFocused={activeTab === 'rejected'}
      isStandalone={isStandalone}
      onToggleFocus={toggleFocus}
    >
      <div className="divide-y divide-zinc-800/70">
        {plan.rejected_candidates.map((r) => (
          <div key={r.creator_id} className="py-3 first:pt-0 last:pb-0 flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-0.5">
              <div className="flex items-center gap-2">
                <Ban className="h-3.5 w-3.5 text-rose-400" />
                <span className="text-sm font-semibold text-zinc-100">{r.creator_name}</span>
                <span className="text-[11px] px-2 py-0.5 rounded bg-zinc-800 text-zinc-400 capitalize">
                  {r.band_name} · {fmtINR(r.price_per_post_inr)}/post
                </span>
              </div>
              <p className="text-xs text-zinc-400">{r.rejection_reason}</p>
            </div>
            <div className="text-xs text-right tabular-nums text-zinc-400">
              <div>Expected/post: <b className="text-zinc-200">{fmtCompact(r.expected_views_per_post)}</b></div>
              <div>Audit risk: <b className="text-rose-300">{r.auditor_risk_score.toFixed(2)}</b></div>
            </div>
          </div>
        ))}
      </div>
    </ResultWindowFrame>
  )

  const renderSensitivityWindow = (isStandalone = false) => (
    <ResultWindowFrame
      windowId="sensitivity"
      title="Sensitivity & What-If Signals Window"
      subtitle="New information that would alter this spending plan"
      badgeText={`${plan.what_would_change_plan.length} Signal(s)`}
      accent="fuchsia"
      icon={HelpCircle}
      isFocused={activeTab === 'sensitivity'}
      isStandalone={isStandalone}
      onToggleFocus={toggleFocus}
    >
      <div className="space-y-2.5">
        {plan.what_would_change_plan.map((s, idx) => (
          <div
            key={idx}
            className="rounded-xl border border-fuchsia-500/20 bg-fuchsia-500/5 p-3.5 flex items-start gap-3"
          >
            <HelpCircle className="h-4 w-4 text-fuchsia-300 shrink-0 mt-0.5" />
            <div>
              <div className="text-xs font-semibold text-zinc-100">{s.trigger}</div>
              <div className="text-xs text-zinc-400 mt-0.5">{s.detail}</div>
            </div>
          </div>
        ))}
      </div>
    </ResultWindowFrame>
  )

  // Standalone Pop-Out Browser Window View
  if (standaloneWindow) {
    return (
      <div className="min-h-screen bg-[#05050a] slotted-grid-bg text-zinc-100 p-5">
        <CustomCursorOverlay enabled={cursorGuideOn} />
        <div className="max-w-6xl mx-auto space-y-4">
          <div className="flex items-center justify-between text-xs text-zinc-400 border-b border-zinc-800 pb-2">
            <span>
              Live Synced Window · Brand:{' '}
              <span className="font-input-var text-cyan-300">{brief.brand}</span> · Budget:{' '}
              <span className="font-input-var text-amber-300">{fmtINR(brief.budget_inr)}</span>
            </span>
            <button
              type="button"
              onClick={() => setCursorGuideOn((v) => !v)}
              className="inline-flex items-center gap-1 rounded-md border border-zinc-800 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-300"
            >
              <Crosshair className="h-3 w-3 text-cyan-300" />
              {cursorGuideOn ? 'Slotted Cursor: ON' : 'Slotted Cursor: OFF'}
            </button>
          </div>
          {standaloneWindow === 'allocations' && renderAllocationsWindow(true)}
          {standaloneWindow === 'frontier' && renderFrontierWindow(true)}
          {standaloneWindow === 'disagreements' && renderDisagreementsWindow(true)}
          {standaloneWindow === 'rejected' && renderRejectedWindow(true)}
          {standaloneWindow === 'sensitivity' && renderSensitivityWindow(true)}
          {standaloneWindow === 'copilot' && (
            <ManagerCopilotSidebar
              messages={messages}
              onSend={handleSendChat}
              busy={busyChat}
              isStandalone
            />
          )}
        </div>
      </div>
    )
  }

  return (
    <div className="min-h-screen bg-[#05050a] slotted-grid-bg text-zinc-100">
      <CustomCursorOverlay enabled={cursorGuideOn} />

      {/* Top Header + Colourised Navigation Tabs */}
      <header className="border-b border-zinc-800/80 bg-[#07070d]/90 backdrop-blur-md sticky top-0 z-30">
        <div className="max-w-[1560px] mx-auto px-5 pt-3 pb-2.5 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3">
              <div className="h-8 w-8 rounded-xl bg-gradient-to-br from-violet-600 via-indigo-600 to-cyan-500 flex items-center justify-center font-bold text-sm shadow-lg shadow-violet-500/25">
                L2
              </div>
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h1 className="text-sm font-semibold tracking-tight text-zinc-100">
                    Spend It Right
                  </h1>
                  <span className="text-[11px] px-2 py-0.5 rounded-full bg-violet-500/15 text-violet-300 border border-violet-500/30">
                    Astra Studio × Live2.ai
                  </span>
                  <span className="text-[11px] px-2 py-0.5 rounded-full bg-zinc-800 text-zinc-300 border border-zinc-700">
                    {meta.mode === 'trained_dataset' ? 'Trained Model' : 'Demo Pool'}
                  </span>
                  <span
                    className={`text-[11px] px-2 py-0.5 rounded-full border ${
                      meta.live_llm_enabled
                        ? 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30'
                        : 'bg-amber-500/10 text-amber-300 border-amber-500/30'
                    }`}
                  >
                    {meta.live_llm_enabled ? 'Gemini 2.5 Flash' : 'Deterministic Fallback'}
                  </span>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setCursorGuideOn((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition ${
                  cursorGuideOn
                    ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200'
                    : 'border-zinc-800 bg-zinc-900 text-zinc-400'
                }`}
              >
                <Crosshair className="h-3.5 w-3.5" />
                {cursorGuideOn ? 'Slotted Cursor ON' : 'Slotted Cursor OFF'}
              </button>

              <button
                type="button"
                onClick={() => setShowCopilot((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition ${
                  showCopilot
                    ? 'border-violet-500/40 bg-violet-500/15 text-violet-200'
                    : 'border-zinc-800 bg-zinc-900 text-zinc-400'
                }`}
              >
                <Bot className="h-3.5 w-3.5" />
                AI Copilot
              </button>

              <div className="hidden xl:flex items-center gap-2 text-[11px] text-zinc-400 bg-zinc-900/90 border border-zinc-800 rounded-lg px-3 py-1.5 tabular-nums">
                <Cpu className="h-3.5 w-3.5 text-violet-400" />
                <span>MILP: {telemetry.solver_ms ?? 0}ms</span>
                <span className="text-zinc-700">|</span>
                <span>LLM: ₹{(telemetry.llm_cost_inr ?? 0).toFixed(3)}</span>
              </div>

              <button
                type="button"
                onClick={exportPlanJson}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 hover:bg-zinc-800 px-3 py-1.5 text-xs font-medium text-zinc-200 transition"
              >
                <Download className="h-3.5 w-3.5" /> Export
              </button>

              <button
                type="button"
                onClick={handleApprove}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 text-xs font-semibold transition ${
                  plan.approved
                    ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                    : 'bg-emerald-500 hover:bg-emerald-400 text-zinc-950 shadow-lg shadow-emerald-500/20'
                }`}
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                {plan.approved ? 'Plan Approved' : 'Approve & Lock Plan'}
              </button>
            </div>
          </div>

          {/* Colourised Navigation & Window Tabs */}
          <nav className="flex flex-wrap items-center gap-2" role="tablist">
            {TABS.map((tab) => {
              const Icon = tab.icon
              const active = activeTab === tab.id
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-medium transition ${
                    active ? tab.activeCls : `bg-zinc-900/50 ${tab.idleCls}`
                  }`}
                >
                  <span className={`h-1.5 w-1.5 rounded-full ${tab.dotCls}`} />
                  <Icon className="h-3.5 w-3.5" />
                  <span>{tab.label}</span>
                  {tab.id === 'allocations' && (
                    <span className="tabular-nums opacity-80">({plan.allocations.length})</span>
                  )}
                  {tab.id === 'disagreements' && (
                    <span className="tabular-nums opacity-80">({plan.disagreements.length})</span>
                  )}
                  {tab.id === 'rejected' && (
                    <span className="tabular-nums opacity-80">({plan.rejected_candidates.length})</span>
                  )}
                </button>
              )
            })}
          </nav>
        </div>
      </header>

      {/* Main Grid */}
      <div
        className={`max-w-[1560px] mx-auto px-5 py-5 grid grid-cols-1 gap-5 ${
          showCopilot ? 'lg:grid-cols-[1fr_385px]' : ''
        }`}
      >
        <main className="space-y-5 min-w-0">
          {errorMsg && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-xs text-rose-200 flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
              <span>{errorMsg}</span>
            </div>
          )}

          {/* Astra Home Page View */}
          {activeTab === 'home' && (
            <HomeLanding
              brief={brief}
              plan={plan}
              onApplyBrief={recomputePlan}
              onSendCopilot={handleSendChat}
              onOpenWindow={(winId) => setActiveTab(winId)}
              onOpenCopilotDrawer={() => setShowCopilot(true)}
              busyChat={busyChat}
            />
          )}

          {/* Result Workspace Views (Shared KPI Bar + Separate Result Windows) */}
          {activeTab !== 'home' && (
            <>
              {/* Customer Input Variables & Live Limits Bar */}
              <section className="rounded-2xl border border-cyan-500/25 bg-[#0c0d14]/95 p-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="text-zinc-400">Inputs:</span>
                    <span className="font-input-var px-2.5 py-0.5 rounded-md bg-cyan-500/10 border border-cyan-500/30 text-cyan-300">
                      {brief.brand}
                    </span>
                    <span className="font-input-var px-2.5 py-0.5 rounded-md bg-amber-500/10 border border-amber-400/35 text-amber-300 font-semibold">
                      Budget: {fmtINR(brief.budget_inr)}
                    </span>
                    <span className="font-input-var px-2.5 py-0.5 rounded-md bg-violet-500/10 border border-violet-400/35 text-violet-300">
                      λ: {Number(plan.risk_aversion_lambda).toFixed(2)}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowLimitsEditor((s) => !s)}
                    className="inline-flex items-center gap-1.5 text-xs px-3 py-1 rounded-lg border border-zinc-800 bg-zinc-900 hover:border-cyan-500/40 text-zinc-300"
                  >
                    <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-300" />
                    Edit Variables & Limits
                  </button>
                </div>

                {/* Risk Slider + Budget Quick Control */}
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                  <div className="flex items-center gap-2 rounded-xl border border-zinc-800 bg-zinc-950/80 px-3 py-2">
                    <span className="text-[11px] text-zinc-400 shrink-0">Budget ₹</span>
                    <input
                      type="number"
                      step={50_000}
                      value={brief.budget_inr}
                      onChange={(e) => {
                        const val = Number(e.target.value)
                        if (val > 0) setBrief({ ...brief, budget_inr: val })
                      }}
                      className="font-input-var w-full bg-transparent text-xs font-semibold text-amber-300 focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => recomputePlan(brief, plan.risk_aversion_lambda)}
                      className="rounded-md bg-cyan-500 hover:bg-cyan-400 text-zinc-950 px-2.5 py-1 text-[11px] font-semibold"
                    >
                      Apply
                    </button>
                  </div>

                  <div className="md:col-span-2 flex items-center gap-3 rounded-xl border border-zinc-800 bg-zinc-950/80 px-3 py-2">
                    <span className="text-[11px] text-zinc-400 shrink-0">
                      Risk Aversion (
                      <span className="font-input-var text-cyan-300">
                        {Number(plan.risk_aversion_lambda).toFixed(2)}
                      </span>
                      )
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={0.9}
                      step={0.05}
                      value={plan.risk_aversion_lambda}
                      onChange={(e) => recomputePlan(brief, parseFloat(e.target.value))}
                      className="w-full accent-cyan-400"
                    />
                  </div>
                </div>

                {showLimitsEditor && (
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3 pt-2 border-t border-zinc-800/80">
                    <div>
                      <label className="text-[11px] text-zinc-400">Min Creators</label>
                      <input
                        type="number"
                        min={1}
                        value={brief.min_creators}
                        onChange={(e) =>
                          recomputePlan(
                            { ...brief, min_creators: Math.max(1, Number(e.target.value)) },
                            plan.risk_aversion_lambda
                          )
                        }
                        className="font-input-var mt-1 w-full rounded bg-zinc-950 border border-cyan-500/30 px-2.5 py-1 text-xs text-cyan-300"
                      />
                    </div>
                    <div>
                      <label className="text-[11px] text-zinc-400">Max Mega (≥1M)</label>
                      <input
                        type="number"
                        min={0}
                        value={brief.max_mega_creators}
                        onChange={(e) =>
                          recomputePlan(
                            { ...brief, max_mega_creators: Math.max(0, Number(e.target.value)) },
                            plan.risk_aversion_lambda
                          )
                        }
                        className="font-input-var mt-1 w-full rounded bg-zinc-950 border border-cyan-500/30 px-2.5 py-1 text-xs text-cyan-300"
                      />
                    </div>
                    <div>
                      <label className="text-[11px] text-zinc-400">Max Posts / Creator</label>
                      <input
                        type="number"
                        min={1}
                        max={5}
                        value={brief.max_posts_per_creator}
                        onChange={(e) =>
                          recomputePlan(
                            { ...brief, max_posts_per_creator: Math.max(1, Number(e.target.value)) },
                            plan.risk_aversion_lambda
                          )
                        }
                        className="font-input-var mt-1 w-full rounded bg-zinc-950 border border-cyan-500/30 px-2.5 py-1 text-xs text-cyan-300"
                      />
                    </div>
                    <div>
                      <label className="text-[11px] text-zinc-400">Max Share (%)</label>
                      <input
                        type="number"
                        min={10}
                        max={100}
                        value={Math.round(brief.max_creator_budget_share * 100)}
                        onChange={(e) =>
                          recomputePlan(
                            {
                              ...brief,
                              max_creator_budget_share: Math.min(1, Math.max(0.1, Number(e.target.value) / 100)),
                            },
                            plan.risk_aversion_lambda
                          )
                        }
                        className="font-input-var mt-1 w-full rounded bg-zinc-950 border border-cyan-500/30 px-2.5 py-1 text-xs text-cyan-300"
                      />
                    </div>
                  </div>
                )}

                {/* Hard Policy Compliance Pills */}
                <div className="flex flex-wrap gap-2">
                  <span className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/25 text-emerald-300 tabular-nums">
                    <ShieldCheck className="h-3 w-3" /> Creators: {plan.allocations.length} / ≥{brief.min_creators}
                  </span>
                  <span className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/25 text-emerald-300 tabular-nums">
                    <ShieldCheck className="h-3 w-3" /> Mega: {megaChosen} / ≤{brief.max_mega_creators}
                  </span>
                  <span className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/25 text-emerald-300 tabular-nums">
                    <ShieldCheck className="h-3 w-3" /> Posts/Creator: {maxPostsChosen} / ≤{brief.max_posts_per_creator}
                  </span>
                  <span className="inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/25 text-emerald-300 tabular-nums">
                    <ShieldCheck className="h-3 w-3" /> Max Share: {Math.round(maxShareChosen * 100)}% / ≤{Math.round(brief.max_creator_budget_share * 100)}%
                  </span>
                </div>
              </section>

              {/* 4 KPI Summary Strip + Budget Bar */}
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                <div className="rounded-xl border border-zinc-800/80 bg-[#0c0c13] p-3.5">
                  <div className="flex items-center justify-between text-xs text-zinc-400">
                    <span>Allocated Spend</span>
                    <Wallet className="h-4 w-4 text-emerald-400" />
                  </div>
                  <div className="text-lg font-bold tabular-nums text-zinc-50 mt-1">
                    {fmtINR(plan.total_spend_inr)}
                  </div>
                  <div className="text-[11px] text-zinc-400 tabular-nums">
                    {utilizationPct}% used · {fmtINR(plan.remaining_budget_inr)} left
                  </div>
                </div>

                <div className="rounded-xl border border-zinc-800/80 bg-[#0c0c13] p-3.5">
                  <div className="flex items-center justify-between text-xs text-zinc-400">
                    <span>Expected Views</span>
                    <Eye className="h-4 w-4 text-sky-400" />
                  </div>
                  <div className="text-lg font-bold tabular-nums text-zinc-50 mt-1">
                    {fmtCompact(plan.total_expected_views)}
                  </div>
                  <div className="text-[11px] text-zinc-400">Delivery-weighted MILP</div>
                </div>

                <div className="rounded-xl border border-zinc-800/80 bg-[#0c0c13] p-3.5">
                  <div className="flex items-center justify-between text-xs text-zinc-400">
                    <span>80% Outcome Range</span>
                    <Sparkles className="h-4 w-4 text-violet-400" />
                  </div>
                  <div className="text-lg font-bold tabular-nums text-zinc-50 mt-1">
                    {fmtCompact(plan.total_low_views)} – {fmtCompact(plan.total_high_views)}
                  </div>
                  <div className="text-[11px] text-zinc-400">Conformalized CQR</div>
                </div>

                <div className="rounded-xl border border-zinc-800/80 bg-[#0c0c13] p-3.5">
                  <div className="flex items-center justify-between text-xs text-zinc-400">
                    <span>Creators Backed</span>
                    <Users className="h-4 w-4 text-amber-400" />
                  </div>
                  <div className="text-lg font-bold tabular-nums text-zinc-50 mt-1">
                    {plan.allocations.length} Creators
                  </div>
                  <div className="text-[11px] text-zinc-400 tabular-nums">
                    {plan.allocations.reduce((s, a) => s + a.posts, 0)} posts · {plan.disagreements.length} conflict(s)
                  </div>
                </div>
              </div>

              <div className="rounded-xl border border-zinc-800/80 bg-[#0c0c13] px-4 py-2.5">
                <div className="h-3 w-full rounded-full bg-zinc-900 overflow-hidden flex gap-0.5">
                  {plan.allocations.map((a) => {
                    const pct = (a.total_spend_inr / Math.max(1, brief.budget_inr)) * 100
                    return (
                      <div
                        key={a.creator_id}
                        title={`${a.creator_name} (${a.band_name}): ${fmtINR(a.total_spend_inr)}`}
                        className={`${TIER_COLORS[a.band_name] || 'bg-violet-500'} h-full`}
                        style={{ width: `${pct}%` }}
                      />
                    )
                  })}
                </div>
              </div>

              {/* Separate Result Windows */}
              <div className="space-y-5">
                {(activeTab === 'all' || activeTab === 'allocations') && renderAllocationsWindow(false)}
                {(activeTab === 'all' || activeTab === 'frontier') && renderFrontierWindow(false)}
                {(activeTab === 'all' || activeTab === 'disagreements') && renderDisagreementsWindow(false)}
                {(activeTab === 'all' || activeTab === 'rejected') && renderRejectedWindow(false)}
                {(activeTab === 'all' || activeTab === 'sensitivity') && renderSensitivityWindow(false)}
              </div>
            </>
          )}

          <footer className="text-[11px] text-zinc-500 flex flex-wrap items-center justify-between gap-2 pb-4">
            <span>
              Honesty notice: Past posts suggest what may work; they do not prove what will. Unobserved audience demographics are never claimed.
            </span>
            <span className="tabular-nums">
              Model: {telemetry.llm_model || 'deterministic'} · Latency: {telemetry.total_latency_ms || 0} ms
            </span>
          </footer>
        </main>

        {/* Always-Accessible AI Copilot Sidebar */}
        {showCopilot && (
          <ManagerCopilotSidebar
            messages={messages}
            onSend={handleSendChat}
            busy={busyChat}
            onClose={() => setShowCopilot(false)}
          />
        )}
      </div>
    </div>
  )
}
