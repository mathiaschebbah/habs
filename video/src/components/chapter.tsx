import React from 'react';
import {interpolate, useCurrentFrame} from 'remotion';
import {C, mono, serif} from '../theme';
import {clamp, ease, prog} from './core';

/** Big centered chapter card that shrinks into a top-left tag once the narration starts. */
export const Chapter: React.FC<{n: string; title: string; color?: string; shrinkAt?: number}> = ({n, title, color = C.gold, shrinkAt = 80}) => {
  const f = useCurrentFrame();
  const a = prog(f, 0, 24);
  const s = interpolate(f, [shrinkAt, shrinkAt + 26], [0, 1], {...clamp, easing: ease});
  const x = interpolate(s, [0, 1], [960, 140]);
  const y = interpolate(s, [0, 1], [500, 86]);
  const scale = interpolate(s, [0, 1], [1, 0.4]);
  const lineW = interpolate(f, [6, 40], [0, 420], {...clamp, easing: ease});
  return (
    <div style={{position: 'absolute', left: x, top: y, transform: `translate(${-50 * (1 - s)}%, -50%) scale(${scale})`, transformOrigin: 'left center', opacity: a, textAlign: s < 0.5 ? 'center' : 'left', width: s < 0.5 ? 1600 : 1600}}>
      <div style={{fontFamily: mono, fontSize: 38, letterSpacing: 10, color, textTransform: 'uppercase', marginBottom: 18}}>{n}</div>
      <div style={{fontFamily: serif, fontSize: 104, color: C.ink, lineHeight: 1.02}}>{title}</div>
      <div style={{height: 2, width: lineW, background: color, margin: s < 0.5 ? '28px auto 0' : '28px 0 0', opacity: 1 - s}} />
    </div>
  );
};

/** Small persistent label in the top-left corner. */
export const Tag: React.FC<{children: React.ReactNode; color?: string; at?: number}> = ({children, color = C.dim, at = 0}) => {
  const f = useCurrentFrame();
  return (
    <div style={{position: 'absolute', left: 140, top: 56, fontFamily: mono, fontSize: 20, letterSpacing: 5, textTransform: 'uppercase', color, opacity: prog(f, at, 20)}}>{children}</div>
  );
};
