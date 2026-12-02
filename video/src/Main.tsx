import React from 'react';
import {AbsoluteFill, Audio, interpolate, Sequence, staticFile, useCurrentFrame} from 'remotion';
import timeline from './timeline.json';
import {SceneCtx, Grain, Vignette, clamp} from './components/core';
import {Captions, phrases} from './components/Captions';
import {SCENES} from './scenes';
import {mono} from './theme';

type Scene = {id: string; from: number; dur: number; vo?: {file: string; from: number}; words: {w: string; t: number; e: number}[]};
const scenes = timeline.scenes as Scene[];
const absWords = scenes.flatMap((s) => s.words.map((w) => ({w: w.w, t: w.t + s.from, e: w.e + s.from})));
const groups = phrases(absWords);
// Narration activity per frame, used to duck the music under the voice.
const active = new Uint8Array(timeline.total + 1);
absWords.forEach((w) => { for (let i = Math.max(0, w.t - 8); i <= Math.min(timeline.total, w.e + 14); i++) active[i] = 1; });
const duck = new Float32Array(timeline.total + 1);
let lvl = 1;
for (let i = 0; i <= timeline.total; i++) { lvl += ((active[i] ? 0.25 : 1) - lvl) * 0.06; duck[i] = lvl; }

const Shell: React.FC<{dur: number; children: React.ReactNode}> = ({dur, children}) => {
  const f = useCurrentFrame();
  const a = interpolate(f, [0, 12, dur - 12, dur], [0, 1, 1, 0], clamp);
  const push = interpolate(f, [0, dur], [1.0, 1.035], clamp);
  return <AbsoluteFill style={{opacity: a, transform: `scale(${push})`}}>{children}</AbsoluteFill>;
};

// Thin progress bar split into chapters, shown from the question to the journey.
const CHAPTERS = [['S03', 'Question'], ['S04', 'Data & method'], ['S07', 'Q1 · Organs'], ['S09', 'Q2 · Types'], ['S10', 'Q3 · Models'], ['S13', 'Limits'], ['S14', 'Perspective'], ['S15', 'Journey'], ['S16', '']];
const at = Object.fromEntries(scenes.map((s) => [s.id, s.from]));
const Progress: React.FC = () => {
  const f = useCurrentFrame();
  const a0 = at.S03, a1 = at.S16;
  const vis = interpolate(f, [a0, a0 + 20, a1 - 10, a1], [0, 1, 1, 0], clamp);
  if (vis <= 0) return null;
  const segs = CHAPTERS.slice(0, -1).map(([id, l], i) => ({l, a: at[id], b: at[CHAPTERS[i + 1][0]]}));
  const cur = segs.find((g) => f >= g.a && f < g.b);
  return (
    <AbsoluteFill style={{pointerEvents: 'none', opacity: vis}}>
      <div style={{position: 'absolute', left: 140, right: 140, top: 26, display: 'flex', gap: 6}}>
        {segs.map((g) => {
          const p = Math.max(0, Math.min(1, (f - g.a) / (g.b - g.a)));
          return <div key={g.l} style={{flex: g.b - g.a, height: 3, background: '#ffffff22', borderRadius: 2}}><div style={{width: `${p * 100}%`, height: 3, background: g === cur ? '#ffd27a' : '#ffffff66', borderRadius: 2}} /></div>;
        })}
      </div>
      {cur && <div style={{position: 'absolute', right: 140, top: 38, fontFamily: mono, fontSize: 15, letterSpacing: 3, color: '#ffffff88', textTransform: 'uppercase'}}>{cur.l}</div>}
    </AbsoluteFill>
  );
};

export const Main: React.FC<{captions?: boolean}> = ({captions = true}) => (
  <AbsoluteFill style={{background: '#05070d'}}>
    {scenes.map((s) => {
      const Comp = SCENES[s.id];
      return (
        <Sequence key={s.id} from={s.from} durationInFrames={s.dur} name={s.id}>
          <SceneCtx.Provider value={{words: s.words, dur: s.dur}}>
            <Shell dur={s.dur}>{Comp ? <Comp /> : null}</Shell>
          </SceneCtx.Provider>
        </Sequence>
      );
    })}
    {scenes.filter((s) => s.vo).map((s) => (
      <Sequence key={`vo-${s.id}`} from={s.from + s.vo!.from} name={`vo-${s.id}`}>
        <Audio src={staticFile(s.vo!.file)} volume={1} />
      </Sequence>
    ))}
    {timeline.music.map((m: {file: string; from: number; vol: number}, i: number) => (
      <Sequence key={`mu${i}`} from={m.from} name={`music-${i}`}>
        <Audio src={staticFile(m.file)} volume={(f) => m.vol * duck[Math.min(timeline.total, f + m.from)]} />
      </Sequence>
    ))}
    {timeline.sfx.map((x: {file: string; at: number; vol: number}, i: number) => (
      <Sequence key={`sfx${i}`} from={x.at} name={`sfx-${x.file}`}>
        <Audio src={staticFile(x.file)} volume={x.vol} />
      </Sequence>
    ))}
    <Progress />
    {captions && <Captions groups={groups} />}
    <Vignette />
    <Grain />
  </AbsoluteFill>
);
