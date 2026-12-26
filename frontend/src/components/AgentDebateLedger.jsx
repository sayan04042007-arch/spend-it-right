import React from 'react'
import { Scale, TrendingUp, BarChart3, ShieldAlert, CheckCircle2 } from 'lucide-react'

const POLICY_STYLE = {
  exclude: {
    label: 'Excluded from Plan',
    cls: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  },
  cap_1_post: {
    label: 'Capped at 1 Post',
    cls: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  },
  allow_with_penalty: {
    label: 'Allowed w/ Risk Penalty',
    cls: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
  },
}

export default function AgentDebateLedger({ disagreements }) {
  if (!disagreements || disagreements.length === 0) {
    return (
      <div className="rounded-xl border border-zinc-800/80 bg-[#111116] p-6 text-sm text-zinc-400 flex items-center gap-3">
        <CheckCircle2 className="h-5 w-5 text-emerald-400 shrink-0" />
        All eligible creators cleared Trend Scout, Influencer Intel, and Campaign Auditor checks without conflicting flags under the current brief.
      </div>
    )
  }

  return (
    <div className="space-y-4">
      {disagreements.map((d) => {
        const badge = POLICY_STYLE[d.chosen_policy] || POLICY_STYLE.cap_1_post
        return (
          <div
            key={d.creator_id}
            className="rounded-xl border border-zinc-800/90 bg-[#111116] p-5 space-y-4"
          >
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <Scale className="h-4 w-4 text-amber-400" />
                  <h4 className="text-sm font-semibold text-zinc-100">{d.creator_name}</h4>
                </div>
                <p className="text-xs text-zinc-400 mt-1">{d.conflict_summary}</p>
              </div>
              <span className={`text-xs font-medium px-2.5 py-1 rounded-full border ${badge.cls}`}>
                Arbiter Verdict: {badge.label}
              </span>
            </div>

            {/* 3-Agent Position Cards */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <div className="rounded-lg border border-sky-500/20 bg-sky-500/5 p-3">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-sky-300 mb-1">
                  <TrendingUp className="h-3.5 w-3.5" /> Trend Scout
                </div>
                <p className="text-xs text-zinc-300 leading-relaxed">
                  {d.agent_positions['Trend Scout']}
                </p>
              </div>
              <div className="rounded-lg border border-violet-500/20 bg-violet-500/5 p-3">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-violet-300 mb-1">
                  <BarChart3 className="h-3.5 w-3.5" /> Influencer Intel
                </div>
                <p className="text-xs text-zinc-300 leading-relaxed">
                  {d.agent_positions['Influencer Intel']}
                </p>
              </div>
              <div className="rounded-lg border border-rose-500/20 bg-rose-500/5 p-3">
                <div className="flex items-center gap-1.5 text-xs font-semibold text-rose-300 mb-1">
                  <ShieldAlert className="h-3.5 w-3.5" /> Campaign Auditor
                </div>
                <p className="text-xs text-zinc-300 leading-relaxed">
                  {d.agent_positions['Campaign Auditor']}
                </p>
              </div>
            </div>

            <div className="rounded-lg bg-zinc-900/80 border border-zinc-800 px-3.5 py-2.5 text-xs text-zinc-300">
              <span className="font-semibold text-zinc-100">Recorded Settlement Reason: </span>
              {d.resolution_reason}
            </div>
          </div>
        )
      })}
    </div>
  )
}
