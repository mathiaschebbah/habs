import React from 'react';
import {AbsoluteFill, Img, interpolate, staticFile, useCurrentFrame} from 'remotion';
import {C, mono, sans, serif} from '../theme';
import {Bg, clamp, Counter, Em, ease, Kicker, Photo, Pill, prog, Rise, synth, Title, Trace, useCue} from '../components/core';
import {Chapter} from '../components/chapter';
import data from '../data.json';

const Bubble: React.FC<{who: string; date: string; at: number; color: string; children: React.ReactNode; right?: boolean}> = ({who, date, at, color, children, right}) => {
  const f = useCurrentFrame();
  const p = prog(f, at, 16);
  return (
    <div style={{alignSelf: right ? 'flex-end' : 'flex-start', opacity: p, transform: `translateY(${(1 - p) * 30}px) scale(${0.96 + 0.04 * p})`, maxWidth: 900, marginBottom: 26}}>
      <div style={{fontFamily: mono, fontSize: 18, color, letterSpacing: 2, marginBottom: 8}}>{who} · {date}</div>
      <div style={{background: right ? '#13324a' : '#151c2b', border: `1px solid ${color}44`, borderRadius: 22, padding: '20px 28px', fontFamily: sans, fontSize: 27, color: C.ink, lineHeight: 1.4}}>{children}</div>
    </div>
  );
};

const OBJ = [
  'Drop the operating-room story: the question is general',
  'Sanity-check the stress label against reported emotions',
  'Model the dominant emotions directly',
  'More features, and phases instead of 1-second bins',
  'Brain-heart: preprocessing may remove the signal',
  '"Person vs situation" is over-interpreted',
];

export const S05: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const obj = cue('Aurélien') - 6;
  const quote = cue('Without') - 8;
  const check = cue('checked') - 10;
  const chatA = interpolate(f, [quote - 10, quote + 6], [1, 0], clamp);
  const quoteA = interpolate(f, [quote, quote + 14, check - 8, check + 6], [0, 1, 1, 0], clamp);
  const p89 = interpolate(f, [cue('89') - 6, cue('89') + 40], [0, 0.89], {...clamp, easing: ease});
  const R = 180, circ = 2 * Math.PI * R;
  const emos = [['anger', C.heart], ['fear', C.violet], ['disgust', C.sweat], ['sadness', C.brain]] as const;
  return (
    <AbsoluteFill>
      <AbsoluteFill style={{opacity: 0.35 * chatA}}><Photo src="img/night_desk.png" from={1.1} to={1.2} grade={0.6} /></AbsoluteFill>
      <AbsoluteFill style={{opacity: 1 - chatA}}><Bg glow={C.violet} /></AbsoluteFill>
      <AbsoluteFill style={{opacity: chatA, padding: '90px 180px', display: 'flex', flexDirection: 'column'}}>
        <Kicker at={0}>How the method changed · team chat, translated</Kicker>
        <div style={{height: 30}} />
        <Bubble who="Mathias" date="20 Nov" at={6} color={C.brain} right>I ran first experiments on our question. Here are the results.</Bubble>
        <Bubble who="Aurélien" date="23 Nov" at={obj} color={C.gold}>
          {OBJ.map((o, i) => (
            <div key={i} style={{opacity: prog(f, obj + 14 + i * 7, 10), display: 'flex', gap: 16}}>
              <span style={{fontFamily: mono, color: C.gold}}>{i + 1}.</span><span>{o}</span>
            </div>
          ))}
        </Bubble>
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: quoteA, justifyContent: 'center', padding: '0 220px'}}>
        <div style={{fontFamily: serif, fontSize: 260, color: C.gold, lineHeight: 0.5, height: 110}}>“</div>
        <Title size={88} at={quote}>…you have <Em color={C.gold}>no stressed people</Em> until proven otherwise.</Title>
        <Rise at={quote + 20}><div style={{fontFamily: mono, fontSize: 22, color: C.dim, marginTop: 34, letterSpacing: 2}}>AURÉLIEN · 23 NOV · OBJECTION 1 (TRANSLATED)</div></Rise>
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: prog(f, check, 16)}}>
        <div style={{position: 'absolute', left: 180, top: 230}}>
          <Kicker at={check}>So we checked the label</Kicker>
          <Title at={check + 6} size={64} style={{width: 860, marginTop: 20}}>What do people feel in a <Em color={C.heart}>stress</Em> trial?</Title>
          <div style={{display: 'flex', gap: 14, marginTop: 50, flexWrap: 'wrap', width: 820}}>
            {emos.map(([e, c]) => <Pill key={e} color={c} style={{opacity: prog(f, cue(e) - 4, 10)}}>{e}</Pill>)}
          </div>
          <Rise at={cue('label') - 6}><div style={{fontFamily: sans, fontSize: 30, color: C.ink, marginTop: 60, width: 820, lineHeight: 1.4}}>
            The label captures <b>unpleasant, activated moments</b>.<br /><span style={{color: C.dim}}>Label = self-reported unpleasant, high-arousal trial. Clinical stress? We come back to it.</span></div></Rise>
        </div>
        <div style={{position: 'absolute', left: 1180, top: 210, width: 500, height: 500}}>
          <svg width={500} height={500} style={{transform: 'rotate(-90deg)'}}>
            <circle cx={250} cy={250} r={R} stroke={`${C.faint}66`} strokeWidth={34} fill="none" />
            <circle cx={250} cy={250} r={R} stroke={C.heart} strokeWidth={34} fill="none" strokeDasharray={`${circ * p89} ${circ}`} strokeLinecap="round" style={{filter: `drop-shadow(0 0 14px ${C.heart})`}} />
          </svg>
          <div style={{position: 'absolute', inset: 0, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center'}}>
            <Counter to={89} at={cue('89') - 6} len={40} suffix="%" style={{fontSize: 120, color: C.ink}} />
            <div style={{fontFamily: sans, fontSize: 22, color: C.dim, textAlign: 'center', width: 280}}>name a negative emotion first</div>
          </div>
          <Rise at={cue('89') + 50}><div style={{fontFamily: mono, fontSize: 22, color: C.dim, textAlign: 'center', marginTop: 20}}>97% within their top three</div></Rise>
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

export const S06: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const X = (t: number) => 230 + ((t + 3) / 15) * 1460;
  const slice = cue('one-second') - 6, base = cue('three-second') - 6, drop = cue('drop') - 6;
  const beat = cue('delineate') - 6, lit = cue('Ashley') - 6, feat = cue('284') - 8, split = cue('every', 2) - 6;
  const tlA = interpolate(f, [beat - 10, beat + 6], [1, 0], clamp);
  const beatA = interpolate(f, [beat, beat + 14, lit - 6, lit + 8], [0, 1, 1, 0], clamp);
  const litA = interpolate(f, [lit, lit + 14, feat - 6, feat + 8], [0, 1, 1, 0], clamp);
  const featA = interpolate(f, [feat, feat + 14, split - 6, split + 8], [0, 1, 1, 0], clamp);
  const segs = [
    {a: -3, b: 0, l: 'Baseline', c: C.chance, at: base},
    {a: 0, b: 5, l: 'Early half', c: C.brain, at: base + 12},
    {a: 5, b: 10, l: 'Late half', c: C.sweat, at: base + 22},
  ];
  const ecg = synth.ecg(400, 400, 1);
  return (
    <AbsoluteFill>
      <Bg glow={C.sweat} />
      <AbsoluteFill style={{opacity: tlA}}>
        <div style={{position: 'absolute', left: 140, top: 110}}>
          <Kicker at={0}>Rebuilding the method</Kicker>
          <Title at={4} size={70} style={{marginTop: 18}}>Phases, not <Em color={C.dim}>one-second slices</Em></Title>
        </div>
        {/* one-second slice holding one beat */}
        <div style={{position: 'absolute', left: X(0), top: 380, width: X(12) - X(0), height: 140, opacity: interpolate(f, [slice, slice + 12, base, base + 10], [0, 1, 1, 0.25], clamp)}}>
          <Trace ys={synth.ecg(480, 40, 1).map((v) => 90 - v * 70)} width={X(12) - X(0)} height={140} color={C.heart} progress={1} stroke={2} glow={false} />
          <div style={{position: 'absolute', left: X(3) - X(0), top: -10, width: X(4) - X(3), height: 160, border: `2px solid ${C.gold}`, borderRadius: 8, background: `${C.gold}14`}} />
          <div style={{position: 'absolute', left: X(3) - X(0) - 40, top: -50, fontFamily: mono, fontSize: 20, color: C.gold}}>1 s ≈ one beat</div>
        </div>
        {/* axis */}
        <div style={{position: 'absolute', left: X(-3), top: 640, width: X(12) - X(-3), height: 2, background: `${C.ink}44`}} />
        {Array.from({length: 16}, (_, i) => i - 3).map((t) => (
          <div key={t} style={{position: 'absolute', left: X(t) - 20, top: 660, width: 40, textAlign: 'center', fontFamily: mono, fontSize: 18, color: t === 0 || t === 10 ? C.ink : C.dim}}>{t}s</div>
        ))}
        {segs.map((s) => (
          <div key={s.l} style={{position: 'absolute', left: X(s.a) + 3, top: 560, width: (X(s.b) - X(s.a) - 6) * prog(f, s.at, 18), height: 70, borderRadius: 10, background: `${s.c}30`, border: `2px solid ${s.c}`, overflow: 'hidden'}}>
            <div style={{fontFamily: sans, fontWeight: 600, fontSize: 24, color: s.c, padding: '18px 16px', whiteSpace: 'nowrap'}}>{s.l}</div>
          </div>
        ))}
        <div style={{position: 'absolute', left: X(10) + 3, top: 560, width: (X(12) - X(10) - 6) * prog(f, drop, 14), height: 70, borderRadius: 10, overflow: 'hidden',
          background: `repeating-linear-gradient(45deg, ${C.heart}40 0 10px, transparent 10px 20px)`, border: `2px dashed ${C.heart}`}} />
        <Rise at={drop + 10}><div style={{position: 'absolute', left: X(10) - 40, top: 730, width: 320, fontFamily: sans, fontSize: 22, color: C.heart}}>✕ dropped: the rating<br />screen can appear</div></Rise>
        <Rise at={base + 30}><div style={{position: 'absolute', left: X(-3), top: 730, fontFamily: sans, fontSize: 22, color: C.dim, width: 900}}>Each half is compared with the person's own baseline, plus the shift between halves.</div></Rise>
      </AbsoluteFill>
      {/* P-QRS-T delineation */}
      <AbsoluteFill style={{opacity: beatA}}>
        <div style={{position: 'absolute', left: 140, top: 110}}>
          <Kicker at={beat}>Every heartbeat, wave by wave</Kicker>
        </div>
        <div style={{position: 'absolute', left: 260, top: 230, width: 1400, height: 520}}>
          <Trace ys={ecg.map((v) => 360 - v * 280)} width={1400} height={520} color={C.heart} progress={interpolate(f, [beat, beat + 40], [0, 1], clamp)} stroke={4} />
          {[{l: 'P', t: 0.18, y: 300}, {l: 'Q', t: 0.3, y: 420}, {l: 'R', t: 0.32, y: 40}, {l: 'S', t: 0.345, y: 450}, {l: 'T', t: 0.58, y: 260}].map((w, i) => (
            <div key={w.l} style={{position: 'absolute', left: w.t * 1400 - 14, top: w.y, fontFamily: serif, fontSize: 54, color: C.ink, opacity: prog(f, beat + 30 + i * 6, 12)}}>{w.l}</div>
          ))}
          {[{l: 'PR segment · AV node', a: 0.2, b: 0.295, y: 470, c: C.gold}, {l: 'QRS', a: 0.295, b: 0.36, y: 520, c: C.brain}, {l: 'QT', a: 0.295, b: 0.66, y: 570, c: C.violet}].map((b, i) => (
            <div key={b.l} style={{position: 'absolute', left: b.a * 1400, top: b.y, width: (b.b - b.a) * 1400, opacity: prog(f, beat + 60 + i * 10, 14)}}>
              <div style={{height: 3, background: b.c}} />
              <div style={{fontFamily: mono, fontSize: 20, color: b.c, marginTop: 6, whiteSpace: 'nowrap'}}>{b.l}</div>
            </div>
          ))}
          <div style={{position: 'absolute', left: 1000, top: 40, width: 420, fontFamily: sans, fontSize: 24, color: C.dim, opacity: prog(f, beat + 70, 16), lineHeight: 1.45}}>
            12 cardiac descriptors per heartbeat: rate, RR, HRV, three PR measures, QRS, QT, two QTc, R–T, T-wave.
          </div>
        </div>
      </AbsoluteFill>
      {/* literature */}
      <AbsoluteFill style={{opacity: litA, padding: '110px 140px'}}>
        <Kicker at={lit}>Ashley · literature on fast (5–10 s) responses</Kicker>
        <div style={{marginTop: 50}}>
          {[['Heart', 'vagal slowing, HRV, AV conduction (PR)', C.heart], ['Sweat', 'slower sympathetic rise, day-to-day drift', C.sweat],
            ['Breathing', 'depth and rate change', C.breath], ['Brain', 'delta appraisal shift, alpha attention drop', C.brain]].map(([s, d, c], i) => (
            <div key={s} style={{display: 'flex', alignItems: 'center', gap: 40, padding: '26px 0', borderBottom: `1px solid ${C.faint}66`, opacity: prog(f, lit + 8 + i * 8, 14), transform: `translateX(${(1 - prog(f, lit + 8 + i * 8, 14)) * -40}px)`}}>
              <div style={{width: 260, fontFamily: serif, fontSize: 56, color: c}}>{s}</div>
              <div style={{fontFamily: sans, fontSize: 32, color: C.ink}}>{d}</div>
            </div>
          ))}
        </div>
      </AbsoluteFill>
      {/* 284 features */}
      <AbsoluteFill style={{opacity: featA, alignItems: 'center', justifyContent: 'center'}}>
        <Counter to={284} at={feat} len={40} style={{fontSize: 260, color: C.ink}} />
        <div style={{fontFamily: sans, fontSize: 34, color: C.dim, marginTop: -10}}>features, all measured inside the ten-second clip</div>
        <div style={{display: 'flex', width: 1300, height: 46, marginTop: 50, borderRadius: 23, overflow: 'hidden'}}>
          {[[225, 'EEG', C.brain], [41, 'ECG', C.heart], [9, 'Sweat', C.sweat], [9, 'Breath', C.breath]].map(([n, l, c], i) => (
            <div key={l as string} style={{flex: `${n} 0 0`, background: c as string, opacity: prog(f, feat + 20 + i * 6, 12), display: 'flex', alignItems: 'center', justifyContent: 'center', fontFamily: mono, fontSize: 18, color: '#05070d', fontWeight: 700}}>{(n as number) > 20 ? `${l} ${n}` : ''}</div>
          ))}
        </div>
        <div style={{display: 'flex', width: 1300, justifyContent: 'flex-end', gap: 30, marginTop: 12, fontFamily: mono, fontSize: 18, color: C.dim}}><span style={{color: C.sweat}}>sweat 9</span><span style={{color: C.breath}}>breathing 9</span></div>
      </AbsoluteFill>
      {/* split grid */}
      <SplitGrid at={split} />
    </AbsoluteFill>
  );
};

const SplitGrid: React.FC<{at: number}> = ({at}) => {
  const f = useCurrentFrame();
  const rows = 12, cols = 20;
  const testR = (r: number) => r >= 9, testC = (c: number) => c >= 15;
  return (
    <AbsoluteFill style={{opacity: prog(f, at, 16)}}>
      <div style={{position: 'absolute', left: 140, top: 130}}>
        <Kicker at={at}>Evaluation</Kicker>
        <Title at={at + 4} size={66} style={{marginTop: 18, width: 700}}>Tested on <Em>unseen people</Em> watching <Em>unseen themes</Em></Title>
        <Rise at={at + 30}><div style={{fontFamily: mono, fontSize: 24, color: C.dim, marginTop: 40, lineHeight: 1.7}}>228 people · 66 themes · 12,693 trials<br />imputation, scaling, tuning and thresholds<br />fitted inside the training folds</div></Rise>
      </div>
      <div style={{position: 'absolute', left: 960, top: 200}}>
        {Array.from({length: rows * cols}, (_, k) => {
          const r = Math.floor(k / cols), c = k % cols;
          const isTest = testR(r) && testC(c), isTrain = !testR(r) && !testC(c);
          const ph = prog(f, at + 10 + (r + c) * 0.8, 10);
          const col = isTest ? C.gold : isTrain ? C.brain : C.faint;
          return <div key={k} style={{position: 'absolute', left: c * 40, top: r * 40, width: 32, height: 32, borderRadius: 6, background: isTest || isTrain ? `${col}${isTest ? 'ee' : '66'}` : `${col}33`, opacity: ph}} />;
        })}
        <div style={{position: 'absolute', top: rows * 40 + 16, left: 0, fontFamily: mono, fontSize: 18, color: C.dim, width: 800}}>
          <span style={{color: C.brain}}>■ train</span>   <span style={{color: C.gold, marginLeft: 20}}>■ test</span>   <span style={{marginLeft: 20}}>■ never used together</span>
        </div>
        <div style={{position: 'absolute', top: -36, left: 0, fontFamily: mono, fontSize: 18, color: C.dim}}>video themes →</div>
        <div style={{position: 'absolute', top: 0, left: -40, fontFamily: mono, fontSize: 18, color: C.dim, writingMode: 'vertical-rl', transform: 'rotate(180deg)'}}>people →</div>
      </div>
    </AbsoluteFill>
  );
};

const SERIES = [
  {k: 'eeg_central_delta', l: 'Brain · EEG delta', c: C.brain, cue: 'brain'},
  {k: 'hr', l: 'Heart rate', c: C.heart, cue: 'heart'},
  {k: 'resp_amp', l: 'Breathing depth', c: C.breath, cue: 'breathing'},
  {k: 'sc', l: 'Sweat (EDA)', c: C.sweat, cue: 'Sweat'},
] as const;

export const S07: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const W = 1100, H = 560, x0 = 700, y0 = 240;
  const tx = (t: number) => ((t + 3) / 15) * W;
  const ty = (d: number) => H - ((d + 0.16) / 0.38) * H;
  const T = data.cascade_t as number[];
  const ctrl = cue('control') - 10;
  const chartA = interpolate(f, [ctrl - 6, ctrl + 14], [1, 0.0], clamp);
  // cursor time follows the narration
  const cursor = interpolate(f, [cue('Within') - 4, cue('brain') + 10, cue('heart'), cue('Sweat'), cue('ten', 1) + 20], [-0.5, 1, 3, 4, 10], clamp);
  const windows = [
    {a: 0, b: 1, l: 'cortical alert', c: C.brain, at: cue('brain')},
    {a: 1, b: 3, l: 'heart & breath slow', c: C.heart, at: cue('heart')},
    {a: 4, b: 10, l: 'sweat rises', c: C.sweat, at: cue('Sweat')},
  ];
  const glowAt = (at: number) => interpolate(f, [at - 4, at + 10, at + 50], [0, 1, 0.6], clamp);
  return (
    <AbsoluteFill>
      <Bg glow={C.brain} glowX={60} />
      <Chapter n="Question 1" title="Which organs respond, and when?" color={C.heart} shrinkAt={cue('The') - 30} />
      <AbsoluteFill style={{opacity: chartA * prog(f, cue('The') - 20, 20)}}>
        {/* body with organ glows */}
        <div style={{position: 'absolute', left: 60, top: 150, width: 560, height: 860}}>
          <Img src={staticFile('img/body_holo.png')} style={{position: 'absolute', left: -480, top: -90, height: 1040, mixBlendMode: 'screen', opacity: 0.9}} />
          {[{x: 444, y: -20, c: C.brain, at: cue('brain')}, {x: 470, y: 185, c: C.heart, at: cue('heart')}, {x: 400, y: 160, c: C.breath, at: cue('breathing')}, {x: 236, y: 450, c: C.sweat, at: cue('Sweat')}, {x: 655, y: 450, c: C.sweat, at: cue('Sweat')}].map((o, i) => (
            <div key={i} style={{position: 'absolute', left: o.x - 70, top: o.y - 70, width: 140, height: 140, borderRadius: 70, background: `radial-gradient(circle, ${o.c}cc 0%, ${o.c}00 70%)`, opacity: glowAt(o.at) * (0.75 + 0.25 * Math.sin(f / 5 + i)), mixBlendMode: 'screen'}} />
          ))}
        </div>
        <div style={{position: 'absolute', left: x0, top: y0, width: W, height: H}}>
          {windows.map((w) => (
            <div key={w.l} style={{position: 'absolute', left: tx(w.a), top: 0, width: tx(w.b) - tx(w.a), height: H, background: `${w.c}14`, borderLeft: `1px solid ${w.c}55`, opacity: prog(f, w.at - 4, 14)}}>
              <div style={{position: 'absolute', top: w.c === C.heart ? H - 70 : 14, left: 10, fontFamily: sans, fontWeight: 600, fontSize: 21, color: w.c, whiteSpace: 'nowrap'}}>{w.l}</div>
            </div>
          ))}
          <div style={{position: 'absolute', left: 0, top: ty(0), width: W, borderTop: `1px dashed ${C.ink}44`}} />
          {[0, 10].map((t) => <div key={t} style={{position: 'absolute', left: tx(t), top: 0, height: H, borderLeft: `1px dashed ${C.ink}55`}} />)}
          {[-2, 0, 2, 4, 6, 8, 10, 12].map((t) => <div key={t} style={{position: 'absolute', left: tx(t) - 20, top: H + 12, width: 40, textAlign: 'center', fontFamily: mono, fontSize: 18, color: C.dim}}>{t}s</div>)}
          <div style={{position: 'absolute', left: 0, top: H + 46, width: W, textAlign: 'center', fontFamily: mono, fontSize: 18, color: C.dim}}>time from video onset · effect size d, stress vs calm (real data)</div>
          {SERIES.map((s) => {
            const at = cue(s.cue);
            const vis = prog(f, at - 6, 12);
            const d = (data.cascade as Record<string, {d: number[]}>)[s.k].d;
            const upto = Math.max(0, Math.min(1, (cursor + 3) / 15));
            const ys = d.map((v) => ty(v));
            return (
              <div key={s.k} style={{position: 'absolute', inset: 0, opacity: vis}}>
                <Trace ys={ys} width={tx(T[T.length - 1])} height={H} color={s.c} progress={f > cue('ten', 1) + 30 ? 1 : upto * 1.02} stroke={4} />
              </div>
            );
          })}
          <div style={{position: 'absolute', left: tx(cursor), top: -10, height: H + 20, borderLeft: `2px solid ${C.ink}`, opacity: interpolate(f, [cue('Within'), cue('Within') + 10, cue('ten', 1) + 30, cue('ten', 1) + 45], [0, 0.7, 0.7, 0], clamp)}}>
            <div style={{position: 'absolute', top: -36, left: -40, width: 80, textAlign: 'center', fontFamily: mono, fontSize: 22, color: C.ink}}>{Math.max(0, cursor).toFixed(1)}s</div>
          </div>
        </div>
        <div style={{position: 'absolute', left: x0, top: 150, display: 'flex', gap: 28}}>
          {SERIES.map((s) => <div key={s.k} style={{fontFamily: sans, fontSize: 22, fontWeight: 600, color: s.c, opacity: prog(f, cue(s.cue) - 6, 12)}}>● {s.l}</div>)}
        </div>
      </AbsoluteFill>
      <Control at={ctrl} cue={cue} />
    </AbsoluteFill>
  );
};

const Control: React.FC<{at: number; cue: (w: string, n?: number) => number}> = ({at, cue}) => {
  const f = useCurrentFrame();
  const rows = [
    {l: 'Heart slows', s: true, c: false, at: cue('cardiac'), col: C.heart},
    {l: 'Sweat rises', s: true, c: false, at: cue('sweating'), col: C.sweat},
    {l: 'Alpha drops (back of head)', s: true, c: true, at: cue('Alpha', 1), col: C.brain},
  ];
  return (
    <AbsoluteFill style={{opacity: prog(f, at, 16), padding: '150px 160px'}}>
      <Kicker at={at}>A control · same distressing clips</Kicker>
      <div style={{display: 'grid', gridTemplateColumns: '620px 380px 380px', marginTop: 50, rowGap: 6}}>
        <div />
        <Rise at={at + 6}><div style={{fontFamily: serif, fontSize: 48, color: C.heart}}>Distressed viewers</div></Rise>
        <Rise at={cue('Viewers') - 4}><div style={{fontFamily: serif, fontSize: 48, color: C.sweat}}>Calm viewers</div></Rise>
        {rows.map((r) => (
          <React.Fragment key={r.l}>
            <div style={{fontFamily: sans, fontSize: 36, color: C.ink, padding: '30px 0', borderTop: `1px solid ${C.faint}77`, opacity: prog(f, r.at - 8, 12)}}>{r.l}</div>
            <div style={{fontSize: 52, padding: '22px 0', borderTop: `1px solid ${C.faint}77`, color: C.ink, opacity: prog(f, r.at - 4, 12)}}>✓</div>
            <div style={{fontSize: 52, padding: '22px 0', borderTop: `1px solid ${C.faint}77`, color: r.c ? C.ink : C.heart, opacity: prog(f, r.at + 2, 12), transform: `scale(${1 + 0.3 * interpolate(f, [r.at + 2, r.at + 8, r.at + 16], [0, 1, 0], clamp)})`}}>{r.c ? '✓' : '✕'}</div>
          </React.Fragment>
        ))}
      </div>
      <div style={{display: 'flex', gap: 60, marginTop: 60}}>
        <Rise at={cue('follows') - 6}><Pill color={C.brain}>Alpha follows attention</Pill></Rise>
        <Rise at={cue('heart', 2) - 6}><Pill color={C.gold}>Heart and skin follow what people report</Pill></Rise>
      </div>
    </AbsoluteFill>
  );
};

/** Zoom on the second R peak: a 40-ms window, stress beat about 5 ms later than calm. */
const Magnifier: React.FC<{at: number; a: number}> = ({at, a}) => {
  const f = useCurrentFrame();
  const W = 1100, H = 300, n = 160;
  const peak = (c: number) => Array.from({length: n}, (_, i) => { const t = (i / (n - 1)) * 40; return H - 30 - 230 * Math.exp(-((t - c) ** 2) / (2 * 4.5 ** 2)); });
  const ms = (t: number) => (t / 40) * W;
  return (
    <AbsoluteFill style={{opacity: a, alignItems: 'center', justifyContent: 'center'}}>
      <div style={{padding: '36px 50px', borderRadius: 24, background: '#070b16f2', border: `1px solid ${C.brain}66`, boxShadow: '0 40px 120px #000c'}}>
        <div style={{fontFamily: mono, fontSize: 20, color: C.dim, letterSpacing: 3}}>ZOOM · SECOND R PEAK · 40-MS WINDOW</div>
        <div style={{position: 'relative', width: W, height: H, marginTop: 20}}>
          {[0, 10, 20, 30, 40].map((t) => <div key={t} style={{position: 'absolute', left: ms(t), top: 0, height: H, borderLeft: `1px solid ${C.faint}66`}}><span style={{position: 'absolute', top: H + 6, left: -16, fontFamily: mono, fontSize: 18, color: C.dim}}>{t} ms</span></div>)}
          <Trace ys={peak(17)} width={W} height={H} color={C.chance} progress={interpolate(f, [at + 6, at + 30], [0, 1], clamp)} stroke={4} glow={false} />
          <Trace ys={peak(22)} width={W} height={H} color={C.brain} progress={interpolate(f, [at + 26, at + 50], [0, 1], clamp)} stroke={5} />
          <div style={{position: 'absolute', left: ms(17), top: 22, width: ms(5), borderTop: `3px solid ${C.gold}`, opacity: prog(f, at + 50, 10)}} />
          <div style={{position: 'absolute', left: ms(17) + ms(5) + 16, top: 0, fontFamily: mono, fontSize: 48, color: C.gold, opacity: prog(f, at + 50, 10)}}>+5 ms</div>
        </div>
        <div style={{display: 'flex', gap: 40, marginTop: 50, fontFamily: sans, fontSize: 26}}>
          <span style={{color: C.chance}}>● calm beat</span><span style={{color: C.brain}}>● stress beat</span><span style={{color: C.ink}}>the vagus nerve brakes the heart</span>
        </div>
      </div>
    </AbsoluteFill>
  );
};

export const S08: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const inv = cue('97') - 8, fix = cue('corrected') - 4, cards = cue('twelve') - 10;
  const real = cue('One', 1) - 4, ms = cue('milliseconds') - 30, flat = cue('PR') - 6, qt = cue('QT', 1) - 6, adj = cue('adjusted') - 4, sum = cue('Over') - 6;
  const introA = interpolate(f, [cards - 10, cards + 8], [1, 0], clamp);
  const flipDeg = interpolate(f, [fix, fix + 16], [180, 0], {...clamp, easing: ease});
  const glitch = f > inv && f < inv + 8 ? (f % 2 ? 6 : -6) : 0;
  const cardsA = interpolate(f, [cards, cards + 16, sum - 6, sum + 10], [0, 1, 1, 0], clamp);
  const mag = interpolate(f, [ms, ms + 12, flat - 14, flat], [0, 1, 1, 0], clamp);
  return (
    <AbsoluteFill>
      <AbsoluteFill style={{opacity: 0.5 * introA}}><Photo src="img/heart_vagus.png" from={1.05} to={1.15} grade={0.55} /></AbsoluteFill>
      <AbsoluteFill style={{opacity: 1 - introA}}><Bg glow={C.heart} /></AbsoluteFill>
      <AbsoluteFill style={{opacity: introA}}>
        <div style={{position: 'absolute', left: 140, top: 120}}>
          <Kicker at={0} color={C.heart}>The heart's verdict</Kicker>
          <Title at={6} size={80} style={{marginTop: 20}}>Where the data <Em color={C.heart}>fought back</Em></Title>
        </div>
        <div style={{position: 'absolute', left: 260, top: 460, width: 1400, height: 300, opacity: prog(f, inv, 12), transform: `rotateX(${flipDeg}deg) translateX(${glitch}px)`}}>
          <Trace ys={synth.ecg(420, 105, 1).map((v) => 170 - v * 120)} width={1400} height={300} color={f < fix + 8 ? C.heart : C.sweat} progress={1} stroke={3.5} />
        </div>
        <div style={{position: 'absolute', left: 260, top: 800, display: 'flex', gap: 40, alignItems: 'baseline'}}>
          <Rise at={inv + 4}><span style={{fontFamily: mono, fontSize: 64, color: C.heart}}>97%</span></Rise>
          <Rise at={inv + 10}><span style={{fontFamily: sans, fontSize: 30, color: C.ink}}>of trials: ECG lead inverted</span></Rise>
          <Rise at={fix + 10}><span style={{fontFamily: sans, fontSize: 30, color: C.sweat}}>→ polarity corrected per recording</span></Rise>
        </div>
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: cardsA, padding: '150px 110px'}}>
        <Kicker at={cards}>Twelve cardiac markers · stress effect over 10 s</Kicker>
        <div style={{display: 'grid', gridTemplateColumns: 'repeat(4, 410px)', gap: 26, marginTop: 50}}>
          {data.ecg.map((m, i) => {
            const state = m.kind === 'pos' ? (f > real ? 'real' : '') : m.kind === 'neg' ? (f > flat ? 'flat' : '') : (f > adj + 6 ? 'artifact' : f > qt ? 'moving' : '');
            const col = state === 'real' ? C.brain : state === 'flat' ? C.chance : state === 'artifact' || state === 'moving' ? C.breath : C.faint;
            const v = m.kind === 'art' ? interpolate(f, [adj, adj + 24], [m.d, m.adj ?? 0], clamp) : m.d;
            const p = prog(f, cards + 6 + i * 3, 12) * (1 - 0.85 * mag) * (f > real && f < sum && state === '' ? 0.4 : 1);
            return (
              <div key={m.key} style={{opacity: p, transform: `translateY(${(1 - p) * 20}px)`, padding: '18px 22px', borderRadius: 14, background: `${col}14`, border: `1.5px solid ${col}${state ? 'cc' : '44'}`, height: 172}}>
                <div style={{display: 'flex', justifyContent: 'space-between'}}>
                  <div style={{fontFamily: sans, fontWeight: 600, fontSize: 29, color: C.ink}}>{m.label}</div>
                  <div style={{fontFamily: mono, fontSize: 16, color: col, textTransform: 'uppercase', letterSpacing: 2}}>{state === 'moving' ? 'moves?' : state === 'artifact' ? 'rate artifact' : state}</div>
                </div>
                <div style={{position: 'relative', height: 34, marginTop: 26}}>
                  <div style={{position: 'absolute', left: 178, top: 0, height: 44, borderLeft: `1px dashed ${C.ink}66`}} />
                  <div style={{position: 'absolute', top: 10, height: 26, borderRadius: 5, background: col, left: v >= 0 ? 178 : 178 + v * 1300, width: Math.abs(v) * 1300, boxShadow: state === 'real' ? `0 0 18px ${col}` : 'none'}} />
                </div>
                <div style={{fontFamily: mono, fontSize: 20, color: C.dim, marginTop: 10}}>d = {v >= 0 ? '+' : ''}{v.toFixed(2)}</div>
              </div>
            );
          })}
        </div>
        <Magnifier at={ms} a={mag} />
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: prog(f, sum, 18), alignItems: 'center', justifyContent: 'center'}}>
        <div style={{display: 'flex', gap: 80}}>
          <Rise at={sum + 4}><div style={{textAlign: 'center'}}><div style={{fontFamily: serif, fontSize: 100, color: C.brain}}>Vagal brake</div><div style={{fontSize: 80, color: C.ink}}>✓</div></div></Rise>
          <Rise at={cue('sympathetic') - 6}><div style={{textAlign: 'center'}}><div style={{fontFamily: serif, fontSize: 100, color: C.chance}}>Sympathetic cardiac signature</div><div style={{fontSize: 80, color: C.heart}}>✕</div></div></Rise>
        </div>
        <Rise at={cue('sympathetic') + 20}><div style={{fontFamily: mono, fontSize: 20, color: C.dim, marginTop: 50, textAlign: 'center', lineHeight: 1.7}}>
          10-s HRV correlates only r = 0.43 with a 60-s window (within recording)<br />Heartbeat-evoked EEG potentials: no stress effect, raw or cleaned EEG</div></Rise>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
