import React from 'react';
import {AbsoluteFill, interpolate, useCurrentFrame} from 'remotion';
import {C, sans} from '../theme';

export type AbsWord = {w: string; t: number; e: number};
/** Group words into short phrases, cutting at punctuation or after ~8 words. */
export const phrases = (words: AbsWord[]) => {
  const out: AbsWord[][] = [];
  let cur: AbsWord[] = [];
  words.forEach((w, i) => {
    cur.push(w);
    const next = words[i + 1];
    const gap = next ? next.t - w.e : 99;
    if (/[.?!]$/.test(w.w) || (/[,;]$/.test(w.w) && cur.length >= 4) || cur.length >= 8 || gap > 12) {
      out.push(cur);
      cur = [];
    }
  });
  if (cur.length) out.push(cur);
  return out;
};

export const Captions: React.FC<{groups: AbsWord[][]}> = ({groups}) => {
  const f = useCurrentFrame();
  const g = groups.find((p) => f >= p[0].t - 3 && f <= p[p.length - 1].e + 8);
  if (!g) return null;
  const a = interpolate(f, [g[0].t - 3, g[0].t + 3, g[g.length - 1].e + 2, g[g.length - 1].e + 8], [0, 1, 1, 0], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  return (
    <AbsoluteFill style={{justifyContent: 'flex-end', alignItems: 'center', paddingBottom: 54, pointerEvents: 'none'}}>
      <div style={{opacity: a, fontFamily: sans, fontSize: 31, fontWeight: 500, letterSpacing: 0.2, padding: '10px 22px', borderRadius: 12,
        background: 'rgba(3,5,10,0.66)', maxWidth: 1400, textAlign: 'center', lineHeight: 1.35}}>
        {g.map((w, i) => (
          <span key={i} style={{color: f >= w.t ? C.ink : '#ffffff70', transition: 'none'}}>{w.w}{i < g.length - 1 ? ' ' : ''}</span>
        ))}
      </div>
    </AbsoluteFill>
  );
};
