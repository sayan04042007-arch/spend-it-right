import React, { useEffect, useRef, useState } from 'react'

/**
 * Smooth circular pointer follower + ultra-thin slotted orthogonal crosshair lines
 * inspired by precision spatial drafting canvases. Zero click interference (pointer-events-none).
 */
export default function CustomCursorOverlay({ enabled = true }) {
  const [finePointer, setFinePointer] = useState(false)
  const [visible, setVisible] = useState(false)
  const [hoverInteractive, setHoverInteractive] = useState(false)
  const [pressed, setPressed] = useState(false)

  const ringRef = useRef(null)
  const dotRef = useRef(null)
  const hLineRef = useRef(null)
  const vLineRef = useRef(null)

  const target = useRef({ x: -200, y: -200 })
  const current = useRef({ x: -200, y: -200 })

  useEffect(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return
    const mq = window.matchMedia('(pointer: fine)')
    const sync = () => setFinePointer(mq.matches)
    sync()
    mq.addEventListener?.('change', sync)
    return () => mq.removeEventListener?.('change', sync)
  }, [])

  useEffect(() => {
    const active = enabled && finePointer
    document.body.classList.toggle('custom-cursor-active', active)
    return () => document.body.classList.remove('custom-cursor-active')
  }, [enabled, finePointer])

  useEffect(() => {
    if (!enabled || !finePointer) return

    let rafId = 0
    const onMove = (e) => {
      target.current.x = e.clientX
      target.current.y = e.clientY
      setVisible(true)

      const el = e.target
      const isInteractive = Boolean(
        el?.closest?.('button, a, input, textarea, select, [role="tab"], [data-interactive="true"]')
      )
      setHoverInteractive(isInteractive)
    }
    const onDown = () => setPressed(true)
    const onUp = () => setPressed(false)
    const onLeave = () => setVisible(false)

    window.addEventListener('mousemove', onMove, { passive: true })
    window.addEventListener('mousedown', onDown)
    window.addEventListener('mouseup', onUp)
    document.addEventListener('mouseleave', onLeave)

    const tick = () => {
      // Smooth spring-like lerp for the circle & slotted lines
      current.current.x += (target.current.x - current.current.x) * 0.24
      current.current.y += (target.current.y - current.current.y) * 0.24
      const cx = current.current.x
      const cy = current.current.y
      const tx = target.current.x
      const ty = target.current.y

      if (ringRef.current) {
        ringRef.current.style.transform = `translate3d(${cx}px, ${cy}px, 0) translate(-50%, -50%)`
      }
      if (dotRef.current) {
        dotRef.current.style.transform = `translate3d(${tx}px, ${ty}px, 0) translate(-50%, -50%)`
      }
      if (hLineRef.current) {
        hLineRef.current.style.transform = `translate3d(0, ${cy}px, 0)`
      }
      if (vLineRef.current) {
        vLineRef.current.style.transform = `translate3d(${cx}px, 0, 0)`
      }
      rafId = requestAnimationFrame(tick)
    }
    rafId = requestAnimationFrame(tick)

    return () => {
      cancelAnimationFrame(rafId)
      window.removeEventListener('mousemove', onMove)
      window.removeEventListener('mousedown', onDown)
      window.removeEventListener('mouseup', onUp)
      document.removeEventListener('mouseleave', onLeave)
    }
  }, [enabled, finePointer])

  if (!enabled || !finePointer) return null

  const sizePx = pressed ? 22 : hoverInteractive ? 42 : 30

  return (
    <div
      aria-hidden="true"
      className={`pointer-events-none fixed inset-0 z-[9999] transition-opacity duration-200 ${
        visible ? 'opacity-100' : 'opacity-0'
      }`}
    >
      {/* Ultra-thin horizontal slotted guide line */}
      <div
        ref={hLineRef}
        className="fixed left-0 right-0 top-0 h-[1px]"
        style={{
          backgroundImage:
            'repeating-linear-gradient(to right, rgba(167,139,250,0.34) 0 6px, transparent 6px 14px)',
          maskImage:
            'linear-gradient(to right, transparent 0%, rgba(0,0,0,0.85) 20%, rgba(0,0,0,0.85) 80%, transparent 100%)',
          WebkitMaskImage:
            'linear-gradient(to right, transparent 0%, rgba(0,0,0,0.85) 20%, rgba(0,0,0,0.85) 80%, transparent 100%)',
        }}
      />

      {/* Ultra-thin vertical slotted guide line */}
      <div
        ref={vLineRef}
        className="fixed top-0 bottom-0 left-0 w-[1px]"
        style={{
          backgroundImage:
            'repeating-linear-gradient(to bottom, rgba(56,189,248,0.34) 0 6px, transparent 6px 14px)',
          maskImage:
            'linear-gradient(to bottom, transparent 0%, rgba(0,0,0,0.85) 18%, rgba(0,0,0,0.85) 82%, transparent 100%)',
          WebkitMaskImage:
            'linear-gradient(to bottom, transparent 0%, rgba(0,0,0,0.85) 18%, rgba(0,0,0,0.85) 82%, transparent 100%)',
        }}
      />

      {/* Trailing Circle Ring */}
      <div
        ref={ringRef}
        style={{ width: `${sizePx}px`, height: `${sizePx}px` }}
        className={`fixed top-0 left-0 rounded-full transition-[width,height,border-color,background-color] duration-150 ${
          hoverInteractive
            ? 'border-[1.5px] border-cyan-300/90 bg-cyan-400/10 shadow-[0_0_20px_rgba(56,189,248,0.35)]'
            : 'border-[1.5px] border-violet-300/80 bg-violet-400/5 shadow-[0_0_14px_rgba(167,139,250,0.25)]'
        }`}
      />

      {/* Exact Pointer Center Dot */}
      <div
        ref={dotRef}
        className={`fixed top-0 left-0 rounded-full transition-transform duration-75 ${
          hoverInteractive ? 'h-2 w-2 bg-cyan-300' : 'h-1.5 w-1.5 bg-violet-200'
        }`}
      />
    </div>
  )
}
