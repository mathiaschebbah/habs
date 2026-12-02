import React, {createContext, useContext} from 'react';
import {AbsoluteFill, Easing, Img, interpolate, random, spring, staticFile, useCurrentFrame, useVideoConfig} from 'remotion';
import {C, mono, sans, serif} from '../theme';

export type Word = {w: string; t: number; e: number};
export const SceneCtx = createContext<{words: Word[]; dur: number}>({words: [], dur: 0});

const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9.%-]/g, '').replace(/\.+$/, '');
/** Frame (relative to scene) where the n-th occurrence of `word` starts in the narration. */
export const useCue = () => {
  const {words} = useContext(SceneCtx);
  return (word: string, n = 1, fallback = 0): number => {
    const target = norm(word);
    let seen = 0;
    for (const w of words) {
      if (norm(w.w) === target) {
        seen++;
        if (seen === n) return w.t;
      }
    }
    return fallback;
  };
};
export const useSceneDur = () => useContext(SceneCtx).dur;

export const ease = Easing.bezier(0.16, 1, 0.3, 1);
export const clamp = {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'} as const;
export const prog = (f: number, start: number, len = 20, e = ease) =>
  interpolate(f, [start, start + len], [0, 1], {...clamp, easing: e});

export const Bg: React.FC<{glow?: string; glowX?: number; glowY?: number; grid?: boolean}> = ({
  glow = C.brain, glowX = 50, glowY = 45, grid = true,
}) => {
  const f = useCurrentFrame();
  const drift = Math.sin(f / 90) * 3;
  return (
    <AbsoluteFill style={{background: C.bg}}>
      <AbsoluteFill style={{background: `radial-gradient(ellipse 70% 60% at ${glowX + drift}% ${glowY}%, ${glow}22 0%, ${C.bg2}aa 45%, ${C.bg} 80%)`}} />
      {grid && (
        <AbsoluteFill style={{
          backgroundImage: `linear-gradient(${C.faint}22 1px, transparent 1px), linear-gradient(90deg, ${C.faint}22 1px, transparent 1px)`,
          backgroundSize: '80px 80px', backgroundPosition: `${f * 0.15}px ${f * 0.08}px`,
          maskImage: 'radial-gradient(ellipse 75% 70% at 50% 50%, black 20%, transparent 75%)',
        }} />
      )}
    </AbsoluteFill>
  );
};

/** Film grain from a pre-computed noise tile, shifted every frame (cheap to render). */
export const Grain: React.FC<{opacity?: number}> = ({opacity = 0.06}) => {
  const f = useCurrentFrame();
  const x = Math.floor(random(`gx${f % 24}`) * 384), y = Math.floor(random(`gy${f % 24}`) * 384);
  return <AbsoluteFill style={{pointerEvents: 'none', mixBlendMode: 'overlay', opacity, backgroundImage: `url(${staticFile('img/noise.png')})`, backgroundPosition: `${x}px ${y}px`}} />;
};

export const Vignette: React.FC<{strength?: number}> = ({strength = 0.75}) => (
  <AbsoluteFill style={{pointerEvents: 'none', background: `radial-gradient(ellipse 85% 80% at 50% 50%, transparent 55%, rgba(0,0,0,${strength}) 100%)`}} />
);

/** Text that rises out of a blur. */
export const Rise: React.FC<{at?: number; children: React.ReactNode; style?: React.CSSProperties; dy?: number; len?: number}> = ({
  at = 0, children, style, dy = 30, len = 22,
}) => {
  const f = useCurrentFrame();
  const p = prog(f, at, len);
  return (
    <div style={{opacity: p, transform: `translateY(${(1 - p) * dy}px)`, filter: `blur(${(1 - p) * 10}px)`, ...style}}>{children}</div>
  );
};

/** Word-by-word reveal. */
export const Words: React.FC<{text: string; at?: number; stagger?: number; style?: React.CSSProperties; hl?: Record<string, string>}> = ({
  text, at = 0, stagger = 3, style, hl = {},
}) => {
  const f = useCurrentFrame();
  return (
    <div style={{display: 'flex', flexWrap: 'wrap', columnGap: '0.28em', ...style}}>
      {text.split(' ').map((w, i) => {
        const p = prog(f, at + i * stagger, 18);
        const key = w.replace(/[^\w%.-]/g, '');
        return (
          <span key={i} style={{opacity: p, transform: `translateY(${(1 - p) * 24}px)`, filter: `blur(${(1 - p) * 8}px)`, color: hl[key] ?? undefined, display: 'inline-block'}}>
            {w}
          </span>
        );
      })}
    </div>
  );
};

export const Counter: React.FC<{to: number; at?: number; len?: number; decimals?: number; style?: React.CSSProperties; suffix?: string; from?: number}> = ({
  to, at = 0, len = 40, decimals = 0, style, suffix = '', from = 0,
}) => {
  const f = useCurrentFrame();
  const p = prog(f, at, len, Easing.out(Easing.cubic));
  const v = from + (to - from) * p;
  const s = v.toLocaleString('en-US', {minimumFractionDigits: decimals, maximumFractionDigits: decimals});
  return <span style={{fontFamily: mono, fontVariantNumeric: 'tabular-nums', ...style}}>{s}{suffix}</span>;
};

export const Kicker: React.FC<{children: React.ReactNode; color?: string; at?: number}> = ({children, color = C.dim, at = 0}) => (
  <Rise at={at} dy={12}>
    <div style={{fontFamily: mono, fontSize: 22, letterSpacing: 6, textTransform: 'uppercase', color}}>{children}</div>
  </Rise>
);

export const Title: React.FC<{children: React.ReactNode; size?: number; at?: number; style?: React.CSSProperties}> = ({children, size = 96, at = 0, style}) => (
  <Rise at={at}>
    <div style={{fontFamily: serif, fontSize: size, lineHeight: 1.04, color: C.ink, letterSpacing: -1, ...style}}>{children}</div>
  </Rise>
);

export const Em: React.FC<{children: React.ReactNode; color?: string}> = ({children, color = C.gold}) => (
  <span style={{fontStyle: 'italic', color}}>{children}</span>
);

/** Slow push-in photo with dark grade. */
export const Photo: React.FC<{src: string; from?: number; to?: number; x?: number; y?: number; opacity?: number; grade?: number}> = ({
  src, from = 1.05, to = 1.18, x = 0, y = 0, opacity = 1, grade = 0.55,
}) => {
  const f = useCurrentFrame();
  const dur = useSceneDur() || 300;
  const s = interpolate(f, [0, dur], [from, to], clamp);
  return (
    <AbsoluteFill style={{opacity}}>
      <Img src={staticFile(src)} style={{width: '100%', height: '100%', objectFit: 'cover', transform: `scale(${s}) translate(${x * f * 0.02}px, ${y * f * 0.02}px)`}} />
      <AbsoluteFill style={{background: `linear-gradient(180deg, rgba(5,7,13,${grade * 0.6}) 0%, rgba(5,7,13,${grade}) 60%, rgba(5,7,13,0.95) 100%)`}} />
    </AbsoluteFill>
  );
};

/** Animated signal trace drawn from left to right with a glowing head. */
export const Trace: React.FC<{
  ys: number[]; width: number; height: number; color: string; progress: number; stroke?: number; glow?: boolean; dashed?: boolean;
}> = ({ys, width, height, color, progress, stroke = 3, glow = true, dashed}) => {
  const n = ys.length;
  const pts = ys.map((y, i) => [(i / (n - 1)) * width, y] as const);
  const shown = Math.max(2, Math.floor(progress * (n - 1)) + 1);
  const d = pts.slice(0, shown).map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
  const head = pts[shown - 1];
  return (
    <svg width={width} height={height} style={{overflow: 'visible', position: 'absolute', left: 0, top: 0}}>
      {glow && <path d={d} fill="none" stroke={color} strokeWidth={stroke * 4} opacity={0.18} strokeLinejoin="round" strokeLinecap="round" />}
      <path d={d} fill="none" stroke={color} strokeWidth={stroke} strokeLinejoin="round" strokeLinecap="round" strokeDasharray={dashed ? '8 8' : undefined} />
      {progress > 0 && progress < 1 && <circle cx={head[0]} cy={head[1]} r={stroke * 2.2} fill={color} style={{filter: `drop-shadow(0 0 12px ${color})`}} />}
    </svg>
  );
};

/** Synthetic physiological waveforms for illustration (not data). */
export const synth = {
  ecg: (n: number, period = 60, amp = 1) =>
    Array.from({length: n}, (_, i) => {
      const t = (i % period) / period;
      const p = 0.12 * Math.exp(-((t - 0.18) ** 2) / 0.0012);
      const q = -0.15 * Math.exp(-((t - 0.3) ** 2) / 0.00008);
      const r = 1.0 * Math.exp(-((t - 0.32) ** 2) / 0.00012);
      const s = -0.25 * Math.exp(-((t - 0.345) ** 2) / 0.0001);
      const tw = 0.25 * Math.exp(-((t - 0.58) ** 2) / 0.004);
      return amp * (p + q + r + s + tw);
    }),
  eeg: (n: number, seed: string, amp = 1) =>
    Array.from({length: n}, (_, i) => amp * (Math.sin(i / 3.1) * 0.3 + Math.sin(i / 1.7 + 1) * 0.2 + (random(`${seed}${i}`) - 0.5) * 0.6 + Math.sin(i / 11) * 0.4)),
  breath: (n: number, period = 120, amp = 1) => Array.from({length: n}, (_, i) => amp * Math.sin((i / period) * Math.PI * 2)),
  eda: (n: number, rise = 0.6) => Array.from({length: n}, (_, i) => {
    const t = i / n;
    return -(t > rise ? (1 - Math.exp(-(t - rise) * 9)) : 0) + Math.sin(i / 25) * 0.02;
  }),
};

export const Pill: React.FC<{children: React.ReactNode; color: string; style?: React.CSSProperties}> = ({children, color, style}) => (
  <div style={{display: 'inline-flex', alignItems: 'center', gap: 10, padding: '8px 18px', borderRadius: 999, border: `1.5px solid ${color}66`, background: `${color}14`, color, fontFamily: sans, fontWeight: 600, fontSize: 24, ...style}}>{children}</div>
);

export const Spring = (f: number, fps: number, at: number, damping = 14) => spring({frame: f - at, fps, config: {damping, mass: 0.7}});
export {useVideoConfig};
export {sans, mono, serif};
