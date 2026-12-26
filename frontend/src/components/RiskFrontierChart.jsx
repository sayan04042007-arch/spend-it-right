import React, { useState } from 'react'

function fmtCompact(n) {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`
  return String(Math.round(n))
}

function fmtINR(n) {
  return '₹' + Math.round(n).toLocaleString('en-IN')
}

export default function RiskFrontierChart({ plan, candidates }) {
  const [hoveredId, setHoveredId] = useState(null)

  const allocations = plan?.allocations || []
  const allocIds = new Set(allocations.map((a) => a.creator_id))
  const disputeMap = new Map((plan?.disagreements || []).map((d) => [d.creator_id, d]))

  // Left: Risk vs Return Scatter across all brief-fitting candidates
  const eligible = (candidates || []).filter((c) => c.fits_brief)
  const scatterPoints = eligible.map((c) => {
    const spreadRatio =
      (c.high_views_per_post - c.low_views_per_post) / Math.max(1, c.expected_views_per_post)
    const deliveryRisk = 1 - (c.delivery_probs?.[0] ?? 0.8)
    const riskComposite = Math.min(3.8, spreadRatio * 0.65 + deliveryRisk * 1.4 + c.auditor_risk_score * 0.45)
    const viewsPerLakh = (c.expected_views_per_post / Math.max(1, c.price_per_post_inr)) * 100_000
    const status = allocIds.has(c.creator_id)
      ? 'selected'
      : disputeMap.get(c.creator_id)?.chosen_policy === 'exclude'
        ? 'excluded'
        : c.auditor_flagged
          ? 'flagged'
          : 'rejected'
    return { ...c, riskComposite, viewsPerLakh, status }
  })

  const maxRisk = Math.max(2.2, ...scatterPoints.map((p) => p.riskComposite * 1.12))
  const maxYield = Math.max(100_000, ...scatterPoints.map((p) => p.viewsPerLakh * 1.15))

  // Right: 80% Confidence Interval Whiskers for selected creators
  const maxHigh = Math.max(1, ...allocations.map((a) => a.high_views))
  const hovered = scatterPoints.find((p) => p.creator_id === hoveredId)

  const statusColor = {
    selected: '#10b981',
    flagged: '#f59e0b',
    excluded: '#f43f5e',
    rejected: '#71717a',
  }

  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
      {/* Left: Risk-Return Efficiency Frontier */}
      <div className="rounded-xl border border-zinc-800/80 bg-[#111116] p-5">
        <div className="flex items-start justify-between gap-2 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-zinc-100">
              Risk vs. Return Efficiency Map
            </h3>
            <p className="text-xs text-zinc-400">
              Top-left is ideal: highest expected views per ₹1L with lowest delivery & audit risk
            </p>
          </div>
          <div className="flex flex-wrap gap-2 text-[11px] text-zinc-400">
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-emerald-500" /> Backed
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-rose-500" /> Excluded
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-amber-500" /> Flagged
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-2 w-2 rounded-full bg-zinc-500" /> Other
            </span>
          </div>
        </div>

        <div className="relative">
          <svg viewBox="0 0 460 220" className="w-full h-52 overflow-visible">
            {/* Subtle grid lines */}
            {[0.25, 0.5, 0.75].map((t) => (
              <g key={t}>
                <line
                  x1={46}
                  y1={20 + t * 165}
                  x2={444}
                  y2={20 + t * 165}
                  stroke="rgba(255,255,255,0.06)"
                  strokeDasharray="3 3"
                />
                <line
                  x1={46 + t * 398}
                  y1={20}
                  x2={46 + t * 398}
                  y2={185}
                  stroke="rgba(255,255,255,0.06)"
                  strokeDasharray="3 3"
                />
              </g>
            ))}

            {/* Axes */}
            <line x1={46} y1={185} x2={444} y2={185} stroke="#3f3f46" />
            <line x1={46} y1={20} x2={46} y2={185} stroke="#3f3f46" />
            <text x={245} y={210} textAnchor="middle" fill="#a1a1aa" fontSize="10">
              Combined Risk (Interval Spread + Delivery Risk + Auditor Flag) →
            </text>
            <text
              x={14}
              y={104}
              textAnchor="middle"
              fill="#a1a1aa"
              fontSize="10"
              transform="rotate(-90 14 104)"
            >
              Expected Views / ₹1L →
            </text>

            {/* Points with collision-free label placement */}
            {(() => {
              const placedBoxes = []
              const pts = scatterPoints.map((p) => {
                const cx = 54 + (p.riskComposite / maxRisk) * 355
                const cy = 182 - (p.viewsPerLakh / maxYield) * 148
                const r = p.is_mega ? 8.5 : p.price_per_post_inr >= 120_000 ? 7 : 5.5
                return { ...p, cx, cy, r }
              })

              const placeLabel = (p) => {
                const labelText = p.creator_name.length > 20 ? `${p.creator_name.slice(0, 19)}…` : p.creator_name
                const approxW = labelText.length * 5.6
                const approxH = 12
                const candidates = [
                  { x: p.cx, y: p.cy - p.r - 6, anchor: 'middle' },
                  { x: p.cx, y: p.cy + p.r + 12, anchor: 'middle' },
                  { x: p.cx + p.r + 6, y: p.cy + 3, anchor: 'start' },
                  { x: p.cx - p.r - 6, y: p.cy + 3, anchor: 'end' },
                ]
                for (const c of candidates) {
                  const left = c.anchor === 'middle' ? c.x - approxW / 2 : c.anchor === 'start' ? c.x : c.x - approxW
                  const right = left + approxW
                  const top = c.y - approxH
                  const bottom = c.y + 2
                  if (left < 48 || right > 454 || top < 6 || bottom > 184) continue
                  const collidesText = placedBoxes.some(
                    (b) => !(right < b.left - 3 || left > b.right + 3 || bottom < b.top - 2 || top > b.bottom + 2)
                  )
                  const collidesDot = pts.some((other) => {
                    const pad = other.r + 3
                    return !(right < other.cx - pad || left > other.cx + pad || bottom < other.cy - pad || top > other.cy + pad)
                  })
                  if (!collidesText && !collidesDot) {
                    placedBoxes.push({ left, right, top, bottom })
                    return { ...c, text: labelText }
                  }
                }
                return null
              }

              return pts.map((p) => {
                const col = statusColor[p.status]
                const isHov = hoveredId === p.creator_id
                const shouldLabel = p.status === 'selected' || p.status === 'excluded' || isHov
                const lbl = shouldLabel ? placeLabel(p) : null
                return (
                  <g
                    key={p.creator_id}
                    className="cursor-pointer"
                    onMouseEnter={() => setHoveredId(p.creator_id)}
                    onMouseLeave={() => setHoveredId(null)}
                  >
                    {p.status === 'selected' && (
                      <circle cx={p.cx} cy={p.cy} r={p.r + 4} fill="rgba(16,185,129,0.18)" />
                    )}
                    <circle
                      cx={p.cx}
                      cy={p.cy}
                      r={isHov ? p.r + 2 : p.r}
                      fill={col}
                      stroke="#09090b"
                      strokeWidth="1.5"
                      opacity={p.status === 'rejected' ? 0.68 : 0.96}
                    />
                    {lbl && (
                      <text
                        x={lbl.x}
                        y={lbl.y}
                        textAnchor={lbl.anchor}
                        fill="#e4e4e7"
                        fontSize="9.5"
                        fontWeight={isHov ? '700' : '500'}
                      >
                        {lbl.text}
                      </text>
                    )}
                  </g>
                )
              })
            })()}
          </svg>

          {hovered && (
            <div className="mt-2 rounded-lg border border-zinc-700/80 bg-zinc-900/95 px-3 py-2 text-xs flex flex-wrap items-center justify-between gap-2">
              <div>
                <span className="font-semibold text-zinc-100">{hovered.creator_name}</span>
                <span className="ml-2 text-zinc-400">({hovered.band_name} • {fmtINR(hovered.price_per_post_inr)}/post)</span>
              </div>
              <div className="tabular-nums text-zinc-300">
                Yield: <b className="text-violet-300">{fmtCompact(hovered.viewsPerLakh)}/₹1L</b> ·
                Delivery: <b>{Math.round(hovered.delivery_probs[0] * 100)}%</b> ·
                Audit Risk: <b>{hovered.auditor_risk_score.toFixed(2)}</b>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Right: 80% Outcome Intervals per Selected Creator */}
      <div className="rounded-xl border border-zinc-800/80 bg-[#111116] p-5">
        <div className="mb-3">
          <h3 className="text-sm font-semibold text-zinc-100">
            80% Forecast Confidence Corridors (Backed Creators)
          </h3>
          <p className="text-xs text-zinc-400">
            Calibrated [Low — ● Expected — High] views over the 28-day window adjusted for delivery probability
          </p>
        </div>

        <div className="space-y-3 mt-4">
          {allocations.map((a) => {
            const leftPct = Math.max(2, (a.low_views / maxHigh) * 100)
            const expPct = Math.max(leftPct, (a.expected_views / maxHigh) * 100)
            const rightPct = Math.min(100, (a.high_views / maxHigh) * 100)
            const widthPct = Math.max(2, rightPct - leftPct)

            return (
              <div key={a.creator_id} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="font-medium text-zinc-100 truncate">{a.creator_name}</span>
                    <span className="px-1.5 py-0.5 rounded bg-zinc-800 text-zinc-400 text-[10px] tabular-nums">
                      {a.posts}× · {fmtINR(a.total_spend_inr)}
                    </span>
                  </div>
                  <span className="text-zinc-300 tabular-nums font-medium shrink-0">
                    {fmtCompact(a.expected_views)}{' '}
                    <span className="text-zinc-500">
                      [{fmtCompact(a.low_views)} – {fmtCompact(a.high_views)}]
                    </span>
                  </span>
                </div>
                <div className="relative h-3 w-full rounded-full bg-zinc-900 border border-zinc-800/80 overflow-hidden">
                  <div
                    className="absolute top-0 bottom-0 rounded-full bg-gradient-to-r from-violet-600/40 via-violet-500/65 to-sky-400/50"
                    style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                  />
                  <div
                    className="absolute top-0.5 bottom-0.5 w-1.5 -ml-0.5 rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.9)]"
                    style={{ left: `${expPct}%` }}
                  />
                </div>
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}
