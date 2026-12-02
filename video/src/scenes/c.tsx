import React from 'react';
import {AbsoluteFill, Img, interpolate, random, staticFile, useCurrentFrame} from 'remotion';
import {C, mono, sans, serif} from '../theme';
import {Bg, clamp, Counter, Em, ease, Kicker, Pill, prog, Rise, Title, Trace, useCue} from '../components/core';
import {Chapter} from '../components/chapter';
import data from '../data.json';

const EMO = [
  {n: 'Fear', c: C.violet, on: {brain: 1, heart: 1, breath: 1, sweat: 1}, note: 'every sensor'},
  {n: 'Disgust', c: C.sweat, on: {brain: 1, heart: 1, breath: 0, sweat: -1}, note: 'heart slows, no sweat'},
  {n: 'Anger', c: C.heart, on: {brain: 1, heart: 0, breath: 0, sweat: 1}, note: 'early delta, late sweat'},
  {n: 'Sadness', c: C.brain, on: {brain: 0, heart: 0, breath: 0, sweat: 0}, note: 'almost silent'},
];
const SENS = [['brain', 'Brain', C.brain], ['heart', 'Heart', C.heart], ['breath', 'Breath', C.breath], ['sweat', 'Sweat', C.sweat]] as const;
const EMO7 = [C.violet, C.sweat, C.heart, C.brain, C.gold, '#7be07b', C.chance];
const EMO7N = ['fear', 'disgust', 'anger', 'sadness', 'joy', 'relaxation', 'neutral'];

export const S09: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const avg = cue('average') - 8, hide = cue('But') - 6, map = cue('t-SNE') - 10, pur = cue('15') - 10, real = cue('differences') - 10;
  const cardsA = interpolate(f, [avg, avg + 14, hide, hide + 14], [0, 1, 1, 0], clamp);
  const cloudA = interpolate(f, [hide, hide + 14, real - 16, real], [0, 1, 1, 0], clamp);
  const mix = interpolate(f, [map, map + 70], [0, 1], {...clamp, easing: ease});
  return (
    <AbsoluteFill>
      <Bg glow={C.violet} />
      <Chapter n="Question 2" title="Are there different types of stress?" color={C.violet} shrinkAt={cue('On') - 30} />
      <AbsoluteFill style={{opacity: cardsA, padding: '250px 120px 0'}}>
        <Kicker at={avg}>On average, across thousands of trials</Kicker>
        <div style={{display: 'flex', gap: 26, marginTop: 40}}>
          {EMO.map((e, i) => {
            const at = e.n === 'Anger' ? cue('Disgust') + 24 : cue(e.n) - 6;
            const p = prog(f, at, 14);
            return (
              <div key={e.n} style={{width: 385, padding: 32, borderRadius: 20, background: `${e.c}12`, border: `1.5px solid ${e.c}66`, opacity: p, transform: `translateY(${(1 - p) * 30}px)`}}>
                <div style={{fontFamily: serif, fontSize: 80, color: e.c}}>{e.n}</div>
                <div style={{fontFamily: sans, fontSize: 26, color: C.dim, marginBottom: 34}}>{e.note}</div>
                {SENS.map(([k, l, c]) => {
                  const v = (e.on as Record<string, number>)[k];
                  return (
                    <div key={k} style={{display: 'flex', alignItems: 'center', gap: 16, marginBottom: 20}}>
                      <div style={{width: 28, height: 28, borderRadius: 14, background: v === 1 ? c : 'transparent', border: `2px solid ${v === 1 ? c : C.faint}`, boxShadow: v === 1 ? `0 0 16px ${c}` : 'none'}} />
                      <div style={{fontFamily: sans, fontSize: 30, color: v === 1 ? C.ink : C.faint, textDecoration: v === -1 ? 'line-through' : 'none'}}>{l}</div>
                    </div>
                  );
                })}
              </div>
            );
          })}
        </div>
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: cloudA}}>
        <div style={{position: 'absolute', left: 140, top: 200, width: 640}}>
          <Kicker at={hide}>One trial at a time</Kicker>
          <Title at={hide + 4} size={66} style={{marginTop: 18}}>Averages hide the <Em>single trial</Em></Title>
          <Rise at={map + 4}><div style={{fontFamily: sans, fontSize: 26, color: C.dim, marginTop: 30, lineHeight: 1.5}}>t-SNE map of 4,900 trials, 700 per emotion, after removing each person's baseline.</div></Rise>
          <div style={{marginTop: 50, opacity: prog(f, pur, 14)}}>
            {[['same emotion among 15 nearest neighbours', 15.0, C.gold], ['expected by chance', 14.3, C.chance]].map(([l, v, c], i) => (
              <div key={i} style={{marginBottom: 22}}>
                <div style={{display: 'flex', justifyContent: 'space-between', fontFamily: sans, fontSize: 22, color: C.ink}}><span>{l}</span><span style={{fontFamily: mono, color: c as string}}>{(v as number).toFixed(1)}%</span></div>
                <div style={{height: 14, background: `${C.faint}55`, borderRadius: 7, marginTop: 8}}>
                  <div style={{height: 14, width: `${(v as number) * 4 * prog(f, pur + 6 + i * 20, 30)}%`, background: c as string, borderRadius: 7}} />
                </div>
              </div>
            ))}
          </div>
        </div>
        <svg style={{position: 'absolute', left: 860, top: 120}} width={900} height={840}>
          {Array.from({length: 560}, (_, i) => {
            const e = i % 7;
            const ang = (e / 7) * Math.PI * 2;
            const r1 = random(`r${i}`), a1 = random(`a${i}`) * Math.PI * 2;
            const sx = 450 + Math.cos(ang) * 270 + Math.cos(a1) * r1 * 80;
            const sy = 420 + Math.sin(ang) * 270 + Math.sin(a1) * r1 * 80;
            const g = Math.sqrt(-2 * Math.log(random(`g${i}`) + 1e-6)) * Math.cos(2 * Math.PI * random(`h${i}`));
            const g2 = Math.sqrt(-2 * Math.log(random(`k${i}`) + 1e-6)) * Math.cos(2 * Math.PI * random(`m${i}`));
            const mx = 450 + g * 140 + Math.sin(f / 40 + i) * 3, my = 420 + g2 * 140 + Math.cos(f / 47 + i) * 3;
            const x = sx + (mx - sx) * mix, y = sy + (my - sy) * mix;
            return <circle key={i} cx={x} cy={y} r={4.2} fill={EMO7[e]} opacity={0.8 * prog(f, hide + (i % 40), 20)} />;
          })}
        </svg>
        <div style={{position: 'absolute', left: 140, top: 860, width: 640, display: 'flex', flexWrap: 'wrap', columnGap: 22, rowGap: 6, fontFamily: sans, fontSize: 22}}>
          {EMO7N.map((n, i) => <span key={n} style={{color: EMO7[i]}}>● {n}</span>)}
        </div>
        <div style={{position: 'absolute', right: 120, top: 120, fontFamily: mono, fontSize: 20, color: C.dim, letterSpacing: 2}}>SCHEMATIC ANIMATION</div>
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: prog(f, real, 18), flexDirection: 'row', alignItems: 'center', gap: 70, paddingLeft: 140}}>
        <div style={{width: 900, height: 725, overflow: 'hidden', borderRadius: 18, boxShadow: '0 30px 80px #000a', transform: `scale(${0.97 + 0.03 * prog(f, real, 30)})`}}>
          <Img src={staticFile('img/tsne_en.png')} style={{width: 1800, filter: 'invert(0.92) hue-rotate(180deg)'}} />
        </div>
        <div style={{width: 640}}>
          <Kicker at={real}>The real map · our paper, figure 2</Kicker>
          <Title at={real + 14} size={64} style={{marginTop: 24}}>Real across thousands of trials. <Em>Lost in the noise</Em> of a single clip.</Title>
          <Rise at={real + 30}><div style={{fontFamily: mono, fontSize: 22, color: C.dim, marginTop: 30, lineHeight: 1.6}}>k-means on 7 clusters vs emotions<br />ARI = 0.001</div></Rise>
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

const DEEP = [{name: 'EEGNet (EEG only)', auc: 0.572}, {name: 'REVE (EEG foundation)', auc: 0.561}, {name: 'EEGPT (EEG foundation)', auc: 0.56}];

export const S10: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const stats = cue('228') - 8, race = cue('compared') - 6, deep = cue('deep', 1) - 6, best = cue('best') - 6;
  const x = (v: number) => ((v - 0.45) / 0.15) * 1000;
  const rows = [...data.models.map((m) => ({...m, deep: false})), ...DEEP.map((d) => ({...d, auc_ci: null as null | number[], f1: null as null | number, deep: true}))];
  const ridgeGlow = interpolate(f, [best, best + 20], [0, 1], clamp);
  const ci = interpolate(f, [cue('confidence') - 6, cue('confidence') + 14], [0, 1], clamp);
  return (
    <AbsoluteFill>
      <Bg glow={C.brain} glowX={65} />
      <Chapter n="Question 3" title="Can a model detect stress in someone new?" color={C.brain} shrinkAt={cue('On') - 30} />
      <AbsoluteFill style={{opacity: prog(f, stats, 14)}}>
        <div style={{position: 'absolute', left: 140, top: 150, display: 'flex', gap: 16}}>
          {['228 unseen people', '66 unseen themes', '12,693 trials', 'AUC within each person'].map((s, i) => <Pill key={s} color={C.dim} style={{opacity: prog(f, stats + i * 6, 10), fontSize: 22}}>{s}</Pill>)}
        </div>
        <div style={{position: 'absolute', left: 560, top: 270, width: 1000, height: 640}}>
          <div style={{position: 'absolute', left: x(0.5), top: -20, height: 640, borderLeft: `2px dashed ${C.chance}`, opacity: prog(f, race, 10)}}>
            <div style={{position: 'absolute', top: -34, left: -60, width: 120, textAlign: 'center', fontFamily: mono, fontSize: 18, color: C.chance, textShadow: `0 0 ${16 * interpolate(f, [cue('chance', 1) - 4, cue('chance', 1) + 6, cue('chance', 1) + 30], [0, 1, 0], clamp)}px ${C.ink}`}}>chance 0.50</div>
          </div>
          {[0.45, 0.5, 0.55, 0.6].map((v) => <div key={v} style={{position: 'absolute', left: x(v) - 30, top: 650, width: 60, textAlign: 'center', fontFamily: mono, fontSize: 18, color: C.dim}}>{v.toFixed(2)}</div>)}
          <div style={{position: 'absolute', left: x(0.53), top: -20, width: x(0.575) - x(0.53), height: 640, background: `${C.gold}10`, opacity: interpolate(f, [cue('modest') - 6, cue('modest') + 10], [0, 1], clamp)}}>
            <div style={{position: 'absolute', top: -46, width: '100%', textAlign: 'center', fontFamily: mono, fontSize: 18, color: C.gold}}>modest</div>
          </div>
          {rows.map((r, i) => {
            const at = r.deep ? deep + (i - 6) * 6 : race + i * 6;
            const p = interpolate(f, [at, at + 30], [0, 1], {...clamp, easing: ease});
            const y = i * 66 + (r.deep ? 24 : 0);
            const isRidge = i === 0;
            const col = r.deep ? C.violet : isRidge ? C.gold : C.brain;
            return (
              <div key={r.name} style={{position: 'absolute', left: 0, top: y, width: 1000, height: 50, opacity: prog(f, at - 4, 8)}}>
                <div style={{position: 'absolute', right: 1000 + 24, top: 8, whiteSpace: 'nowrap', fontFamily: sans, fontSize: 24, fontWeight: isRidge ? 700 : 500, color: isRidge && ridgeGlow > 0.5 ? C.gold : C.ink}}>{r.name}</div>
                <div style={{position: 'absolute', left: x(0.5), top: 10, height: 30, width: (x(r.auc) - x(0.5)) * p, borderRadius: 6, background: `linear-gradient(90deg, ${col}44, ${col})`, boxShadow: isRidge ? `0 0 ${30 * ridgeGlow}px ${C.gold}` : 'none'}} />
                {r.auc_ci && <div style={{position: 'absolute', left: x(r.auc_ci[0]), width: x(r.auc_ci[1]) - x(r.auc_ci[0]), top: 24, height: 2, background: C.ink, opacity: 0.25 + 0.75 * ci}} />}
                <div style={{position: 'absolute', left: x(r.auc) * Math.max(p, 0.001) + 14 * p + x(0.5) * (1 - p), top: 8, fontFamily: mono, fontSize: 22, color: col, opacity: p}}>{r.auc.toFixed(2)}</div>
              </div>
            );
          })}
          <div style={{position: 'absolute', left: 0, top: 6 * 66 + 4, width: 1000, borderTop: `1px solid ${C.faint}`, opacity: prog(f, deep, 10)}} />
        </div>
        <div style={{position: 'absolute', right: 110, top: 300, width: 300, opacity: prog(f, cue('0.57') - 6, 14)}}>
          <div style={{fontFamily: mono, fontSize: 18, color: C.dim, letterSpacing: 2}}>RIDGE · ROC-AUC</div>
          <Counter from={0.5} to={0.567} decimals={2} at={cue('0.57') - 6} len={30} style={{fontSize: 110, color: C.gold}} />
          <div style={{fontFamily: mono, fontSize: 20, color: C.dim}}>95% CI 0.55 – 0.58</div>
          <div style={{opacity: prog(f, cue('macro-F1') - 6, 14), marginTop: 30}}>
            <div style={{fontFamily: mono, fontSize: 18, color: C.dim, letterSpacing: 2}}>MACRO-F1</div>
            <Counter from={0.5} to={0.537} decimals={2} at={cue('macro-F1') - 6} len={30} style={{fontSize: 70, color: C.ink}} />
          </div>
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

const SWEEP_C = [C.gold, C.sweat, C.heart, C.breath, C.violet];

export const S11: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const sweep = cue('Making') - 6, rf = cue('random') - 6, ctl = cue('Three') - 8, scr = cue('Scrambling') - 10, alone = cue('Nine') - 8, ecg = cue('Removing') - 8;
  const A = interpolate(f, [scr - 8, scr + 8], [1, 0], clamp);
  const W = 780, H = 420;
  const sx = (i: number, n: number) => (i / (n - 1)) * W;
  const sy = (v: number) => H - ((v - 0.495) / 0.08) * H;
  const crack = interpolate(f, [cue('break') - 2, cue('break') + 4, cue('break') + 30], [0, 1, 0], clamp);
  return (
    <AbsoluteFill>
      <Bg glow={C.gold} />
      <AbsoluteFill style={{opacity: A}}>
        <div style={{position: 'absolute', left: 140, top: 90}}>
          <Title at={0} size={92}>Is <span style={{fontFamily: mono, color: C.gold}}>0.57</span> real?</Title>
          <Rise at={cue('tried') - 6}><div style={{fontFamily: sans, fontSize: 32, color: C.dim, marginTop: 8, transform: `translateX(${crack * 8 * Math.sin(f)}px)`}}>We tried to break it.</div></Rise>
        </div>
        {/* complexity sweep */}
        <div style={{position: 'absolute', left: 160, top: 420, width: W, height: H, opacity: prog(f, sweep, 14)}}>
          <div style={{position: 'absolute', top: -60, fontFamily: mono, fontSize: 20, color: C.dim, letterSpacing: 2}}>MORE COMPLEX → LOWER SCORE</div>
          <div style={{position: 'absolute', left: 0, top: sy(0.5), width: W, borderTop: `1px dashed ${C.chance}`}} />
          {[0.5, 0.55].map((v) => <div key={v} style={{position: 'absolute', left: -62, top: sy(v) - 12, fontFamily: mono, fontSize: 18, color: C.dim}}>{v.toFixed(2)}</div>)}
          {data.sweep.map((s, k) => {
            const ys = s.auc.map((v) => sy(v));
            const isRF = s.name === 'Random forest';
            const hl = f > rf ? (isRF ? 1 : 0.25) : 1;
            return (
              <div key={s.name} style={{position: 'absolute', inset: 0, opacity: hl}}>
                <Trace ys={ys} width={W} height={H} color={SWEEP_C[k]} progress={interpolate(f, [sweep + k * 6, sweep + 50 + k * 6], [0, 1], clamp)} stroke={isRF && f > rf ? 5 : 3} />
                {s.auc.map((v, i) => <div key={i} style={{position: 'absolute', left: sx(i, s.auc.length) - 6, top: sy(v) - 6, width: 12, height: 12, borderRadius: 6, background: SWEEP_C[k], opacity: prog(f, sweep + 10 + i * 8 + k * 6, 8)}} />)}
                {['Ridge', 'Random forest', 'MLP'].includes(s.name) && <div style={{position: 'absolute', left: W + 16, top: sy(s.auc[s.auc.length - 1]) - 12, fontFamily: sans, fontSize: 22, color: SWEEP_C[k], whiteSpace: 'nowrap', opacity: prog(f, sweep + 50, 10)}}>{s.name}</div>}
              </div>
            );
          })}
          <div style={{position: 'absolute', left: 0, top: H + 14, fontFamily: mono, fontSize: 18, color: C.dim}}>simple</div>
          <div style={{position: 'absolute', right: 0, top: H + 14, fontFamily: mono, fontSize: 18, color: C.dim}}>complex</div>
          <Rise at={rf + 10}><div style={{position: 'absolute', left: 0, top: H + 60, fontFamily: sans, fontSize: 26, color: C.sweat}}>Random forest: 0.56 at depth 3 → 0.53 with unlimited depth</div></Rise>
        </div>
        {/* controls */}
        <div style={{position: 'absolute', left: 1180, top: 400, width: 600, opacity: prog(f, ctl, 14)}}>
          <div style={{fontFamily: mono, fontSize: 20, color: C.dim, letterSpacing: 2, marginBottom: 30}}>CONTROLS THAT SHOULD KNOW NOTHING</div>
          {data.controls.map((c, i) => {
            const at = [cue('signal', 1), cue("trial's"), cue('shuffled')][i] - 4;
            const stamp = interpolate(f, [at + 8, at + 14], [2.2, 1], {...clamp, easing: ease});
            return (
              <div key={c.name} style={{position: 'relative', padding: '22px 0', borderTop: `1px solid ${C.faint}77`, opacity: prog(f, at, 10)}}>
                <div style={{fontFamily: sans, fontSize: 30, color: C.ink}}>{c.name}</div>
                <div style={{fontFamily: mono, fontSize: 24, color: C.dim, marginTop: 4}}>AUC {c.auc.toFixed(2)}</div>
                <div style={{position: 'absolute', right: 0, top: 22, fontFamily: mono, fontWeight: 700, fontSize: 26, color: C.heart, border: `3px solid ${C.heart}`, padding: '6px 14px', borderRadius: 8, transform: `rotate(-8deg) scale(${stamp})`, opacity: prog(f, at + 8, 4)}}>≈ CHANCE</div>
              </div>
            );
          })}
        </div>
      </AbsoluteFill>
      {/* importance */}
      <AbsoluteFill style={{opacity: prog(f, scr, 16)}}>
        <div style={{position: 'absolute', left: 140, top: 110}}>
          <Kicker at={scr}>Scramble one sensor at a time · AUC points lost</Kicker>
        </div>
        <div style={{position: 'absolute', left: 140, top: 210}}>
          {data.importance.map((r, i) => {
            const p = interpolate(f, [scr + 10 + i * 5, scr + 40 + i * 5], [0, 1], {...clamp, easing: ease});
            const top = r.name.startsWith('EEG brain') || r.name.startsWith('Sweat');
            return (
              <div key={r.name} style={{display: 'flex', alignItems: 'center', height: 74}}>
                <div style={{width: 330, fontFamily: sans, fontSize: 26, color: top ? C.ink : C.dim, fontWeight: top ? 700 : 400}}>{r.name}</div>
                <div>
                  <div style={{height: 20, width: r.xgb * 260 * p, background: C.ink, borderRadius: 4, marginBottom: 6}} />
                  <div style={{height: 20, width: r.rf * 260 * p, background: C.dim, borderRadius: 4}} />
                </div>
              </div>
            );
          })}
          <div style={{fontFamily: mono, fontSize: 18, color: C.dim, marginTop: 14}}><span style={{color: C.ink}}>■ XGBoost</span>   <span style={{color: C.dim, marginLeft: 16}}>■ Random forest</span></div>
        </div>
        <div style={{position: 'absolute', left: 1180, top: 210, width: 600}}>
          <Rise at={alone}><div style={{fontFamily: mono, fontSize: 20, color: C.dim, letterSpacing: 2, marginBottom: 24}}>ONE SENSOR ALONE · RIDGE AUC</div></Rise>
          {[['Sweat · 9 features', data.only.eda, C.sweat, cue('Nine') - 6], ['EEG · 225 features', data.only.eeg, C.brain, cue('Nine') + 20],
            ['Breathing · 9', data.only.resp, C.breath, cue('heart') - 10], ['Heart · ECG, 41', data.only.ecg, C.heart, cue('heart') - 4]].map(([l, v, c, at]) => (
            <div key={l as string} style={{display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', padding: '16px 0', borderTop: `1px solid ${C.faint}66`, opacity: prog(f, at as number, 12)}}>
              <span style={{fontFamily: sans, fontSize: 28, color: c as string}}>{l}</span>
              <span style={{fontFamily: mono, fontSize: 40, color: C.ink}}>{(v as number).toFixed(2)}</span>
            </div>
          ))}
          <Rise at={cue('slowing') - 6}><div style={{fontFamily: sans, fontSize: 24, color: C.dim, marginTop: 20, lineHeight: 1.4}}>The heart's slowing is real, but too small to flag one clip.</div></Rise>
          <div style={{marginTop: 40, padding: 24, borderRadius: 14, border: `1px solid ${C.heart}66`, background: `${C.heart}10`, opacity: prog(f, ecg, 14)}}>
            <div style={{fontFamily: sans, fontSize: 24, color: C.ink}}>Ridge without all 35 ECG waveform features</div>
            <div style={{fontFamily: mono, fontSize: 34, color: C.ink, marginTop: 8}}>0.567 → {data.drop_pqrst.toFixed(3)} <span style={{color: C.sweat, fontSize: 24}}>costs nothing</span></div>
          </div>
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

export const S12: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const add = cue('additive') - 10, noise = cue('noise') - 8, five = cue('one', 2) - 10, memo = cue('memorizes') - 20, drift = cue('Sensors') - 8, k40 = cue('retraining') - 6;
  const A1 = interpolate(f, [drift - 8, drift + 8], [1, 0], clamp);
  const vecs = [{l: 'more sweat', c: C.sweat, dx: 320, dy: -84, at: cue('sweat') - 4}, {l: 'more delta', c: C.brain, dx: 280, dy: -154, at: cue('delta') - 4}, {l: 'slower heart', c: C.heart, dx: 300, dy: -42, at: cue('heart') - 4}];
  let ox = 0, oy = 0;
  return (
    <AbsoluteFill>
      <Bg glow={C.sweat} />
      <AbsoluteFill style={{opacity: A1}}>
        <div style={{position: 'absolute', left: 140, top: 90}}>
          <Title at={0} size={84}>Why do <Em>simple</Em> models hold up best?</Title>
        </div>
        <svg style={{position: 'absolute', left: 100, top: 300}} width={1000} height={600}>
          <defs>{[C.sweat, C.brain, C.heart, C.gold].map((c) => <marker key={c} id={`ar${c.slice(1)}`} markerWidth="10" markerHeight="10" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6" fill={c} /></marker>)}</defs>
          {Array.from({length: 60}, (_, i) => {
            const n = prog(f, noise + i % 20, 20);
            const jx = (random(`nx${i}`) - 0.5) * 520, jy = (random(`ny${i}`) - 0.5) * 380;
            return <line key={i} x1={60} y1={520} x2={60 + 900 * 0.5 + jx} y2={520 - 280 * 0.5 + jy} stroke={C.ink} strokeOpacity={0.12 * n} strokeWidth={2} />;
          })}
          {vecs.map((v) => {
            const p = interpolate(f, [v.at, v.at + 20], [0, 1], {...clamp, easing: ease});
            const x1 = 60 + ox, y1 = 520 + oy;
            ox += v.dx; oy += v.dy;
            return (
              <g key={v.l} opacity={prog(f, v.at, 8)}>
                <line x1={x1} y1={y1} x2={x1 + v.dx * p} y2={y1 + v.dy * p} stroke={v.c} strokeWidth={6} markerEnd={`url(#ar${v.c.slice(1)})`} />
                <text x={x1 + v.dx / 2 - 60} y={y1 + v.dy / 2 + 52} fill={v.c} fontFamily={sans} fontSize={28}>{v.l}</text>
              </g>
            );
          })}
          <line x1={60} y1={520} x2={60 + ox * prog(f, add + 4, 30)} y2={520 + oy * prog(f, add + 4, 30)} stroke={C.gold} strokeWidth={3} strokeDasharray="10 8" opacity={prog(f, cue('heart') + 20, 10)} />
        </svg>
        <div style={{position: 'absolute', left: 140, top: 280, fontFamily: mono, fontSize: 20, color: C.dim, letterSpacing: 2, opacity: prog(f, add, 12)}}>MOSTLY ADDITIVE SIGNAL, ONE DIRECTION · SCHEMATIC</div>
        <div style={{position: 'absolute', left: 1120, top: 340, width: 660}}>
          <Rise at={noise}><div style={{fontFamily: serif, fontSize: 56, color: C.ink}}>Large trial-to-trial noise</div></Rise>
          <div style={{display: 'flex', gap: 26, marginTop: 40, opacity: prog(f, five, 12)}}>
            {Array.from({length: 5}, (_, i) => (
              <svg key={i} width={90} height={130} viewBox="0 0 90 130" style={{opacity: i === 4 ? 1 : 0.85}}>
                <circle cx={45} cy={30} r={22} fill={i === 4 ? C.heart : C.dim} />
                <path d="M10,125 Q10,62 45,62 Q80,62 80,125 Z" fill={i === 4 ? C.heart : C.dim} />
              </svg>
            ))}
          </div>
          <Rise at={five + 20}><div style={{fontFamily: sans, fontSize: 26, color: C.ink, marginTop: 20, lineHeight: 1.45}}>About 1 in 5: ratings and the brain-and-body response do not move together.</div></Rise>
          <Rise at={memo}><div style={{fontFamily: sans, fontSize: 26, color: C.gold, marginTop: 40, lineHeight: 1.45}}>Complex models memorize the training people instead of generalizing.</div></Rise>
        </div>
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: prog(f, drift, 16), padding: '200px 140px'}}>
        <Kicker at={drift}>Sensors drift · 169 people came back one week later</Kicker>
        <div style={{display: 'flex', gap: 120, marginTop: 70}}>
          {[{l: 'Sweat alone', a: 0.56, b: 0.523, c: C.sweat, note: '−0.04 AUC'}, {l: 'EEG alone', a: null, b: null, c: C.brain, note: 'no drop detected'}].map((r, i) => (
            <div key={r.l} style={{opacity: prog(f, (i ? cue('EEG') : cue('sweat', 2)) - 6, 14)}}>
              <div style={{fontFamily: serif, fontSize: 84, color: r.c}}>{r.l}</div>
              {r.a ? (
                <div style={{fontFamily: mono, fontSize: 80, color: C.ink, marginTop: 14}}>{r.a.toFixed(2)} <span style={{color: C.dim}}>→</span> <Counter from={r.a} to={r.b!} decimals={2} at={cue('loses') - 4} len={30} style={{color: C.heart}} /></div>
              ) : (
                <div style={{fontFamily: mono, fontSize: 80, color: C.ink, marginTop: 14}}>stable</div>
              )}
              <div style={{fontFamily: sans, fontSize: 24, color: C.dim, marginTop: 6}}>day 1 → day 8 · {r.note}</div>
            </div>
          ))}
        </div>
        <div style={{marginTop: 90, padding: 30, borderRadius: 16, background: `${C.violet}12`, border: `1px solid ${C.violet}55`, width: 1200, opacity: prog(f, k40, 14)}}>
          <div style={{fontFamily: sans, fontSize: 32, color: C.ink}}>Personal retraining on a newcomer's first trials</div>
          <div style={{fontFamily: sans, fontSize: 26, color: C.dim, marginTop: 8}}>still worse than the generic model after <span style={{fontFamily: mono, color: C.violet}}>40</span> labelled trials</div>
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
