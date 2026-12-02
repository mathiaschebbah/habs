import React from 'react';
import {AbsoluteFill, Img, interpolate, staticFile, useCurrentFrame} from 'remotion';
import {C, mono, sans, serif} from '../theme';
import {Bg, clamp, Em, ease, Kicker, Photo, Pill, prog, Rise, synth, Title, Trace, useCue} from '../components/core';
import data from '../data.json';

const Dial: React.FC<{x: number; label: string; sub: string; speed: number; color: string; at: number}> = ({x, label, sub, speed, color, at}) => {
  const f = useCurrentFrame();
  const a = ((f - at) * speed) % 360;
  return (
    <div style={{position: 'absolute', left: x, top: 260, width: 420, textAlign: 'center', opacity: prog(f, at, 16)}}>
      <svg width={360} height={360} viewBox="0 0 360 360">
        <circle cx={180} cy={180} r={160} fill="none" stroke={`${color}55`} strokeWidth={3} />
        {Array.from({length: 60}, (_, i) => {
          const t = (i / 60) * Math.PI * 2;
          const r2 = i % 5 === 0 ? 136 : 148;
          return <line key={i} x1={180 + Math.cos(t) * 160} y1={180 + Math.sin(t) * 160} x2={180 + Math.cos(t) * r2} y2={180 + Math.sin(t) * r2} stroke={`${color}99`} strokeWidth={i % 5 === 0 ? 3 : 1} />;
        })}
        <line x1={180} y1={180} x2={180 + Math.cos(((a - 90) * Math.PI) / 180) * 130} y2={180 + Math.sin(((a - 90) * Math.PI) / 180) * 130} stroke={color} strokeWidth={5} strokeLinecap="round" style={{filter: `drop-shadow(0 0 10px ${color})`}} />
        <circle cx={180} cy={180} r={9} fill={color} />
      </svg>
      <div style={{fontFamily: serif, fontSize: 52, color}}>{label}</div>
      <div style={{fontFamily: sans, fontSize: 24, color: C.dim, marginTop: 6}}>{sub}</div>
    </div>
  );
};

export const S13: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const brainA = cue('long') - 10, bodyA = cue('short', 1) - 10, orient = cue('orienting') - 30, probe = cue('probe') - 10, time = cue('Time') - 8;
  const A = interpolate(f, [orient - 6, orient + 10], [1, 0], clamp);
  const B = interpolate(f, [orient, orient + 14, time - 8, time + 8], [0, 1, 1, 0], clamp);
  const W = 1100, H = 520;
  const mx = (t: number) => ((t - 10) / 90) * W;
  const my = (v: number) => H - ((v - 0.55) / 0.17) * H;
  return (
    <AbsoluteFill>
      <Bg glow={C.breath} />
      <AbsoluteFill style={{opacity: A}}>
        <div style={{position: 'absolute', left: 0, right: 0, top: 90, textAlign: 'center'}}>
          <Title at={0} size={80}>Ten seconds sits between <Em>two clocks</Em></Title>
        </div>
        <Dial x={200} label="Brain clock" sub="appraisal in under a second" speed={36} color={C.brain} at={brainA} />
        <Dial x={1300} label="Body clock" sub="HRV and sweat need minutes" speed={0.6} color={C.sweat} at={bodyA} />
        <div style={{position: 'absolute', left: 700, top: 380, width: 520, textAlign: 'center', opacity: prog(f, 20, 20)}}>
          <div style={{fontFamily: mono, fontSize: 120, color: C.gold}}>10 s</div>
          <div style={{display: 'flex', justifyContent: 'space-between', fontFamily: sans, fontSize: 24, color: C.dim, marginTop: 10}}>
            <span style={{opacity: prog(f, brainA + 20, 12)}}>← too long</span><span style={{opacity: prog(f, bodyA + 20, 12)}}>too short →</span>
          </div>
        </div>
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: B, padding: '130px 140px'}}>
        <Kicker at={orient}>Why the heart slows here</Kicker>
        <div style={{display: 'flex', gap: 60, marginTop: 50}}>
          {[{t: 'Short aversive clip', s: 'orienting reflex · vagal', arrow: '↓', c: C.brain, ys: synth.ecg(300, 50, 1), at: cue('short', 2) - 6},
            {t: 'Sustained stress or pain', s: 'sympathetic drive · usually', arrow: '↑', c: C.heart, ys: synth.ecg(300, 28, 1), at: cue('sustained') - 6}].map((r) => (
            <div key={r.t} style={{width: 800, padding: 34, borderRadius: 20, background: `${r.c}10`, border: `1.5px solid ${r.c}66`, opacity: prog(f, r.at, 14)}}>
              <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'baseline'}}>
                <div style={{fontFamily: serif, fontSize: 54, color: C.ink}}>{r.t}</div>
                <div style={{fontFamily: mono, fontSize: 64, color: r.c}}>{r.arrow} HR</div>
              </div>
              <div style={{fontFamily: sans, fontSize: 26, color: C.dim}}>{r.s}</div>
              <div style={{position: 'relative', height: 140, marginTop: 20}}>
                <Trace ys={r.ys.map((v) => 90 - v * 70)} width={730} height={140} color={r.c} progress={interpolate(f, [r.at, r.at + 60], [0, 1], clamp)} stroke={3} />
              </div>
            </div>
          ))}
        </div>
        <Rise at={probe}><div style={{fontFamily: serif, fontSize: 60, color: C.ink, marginTop: 60}}>Our clips probe <Em>brief threat appraisal</Em>, more than clinical stress.</div></Rise>
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: prog(f, time, 16)}}>
        <div style={{position: 'absolute', left: 140, top: 110}}>
          <Kicker at={time}>Time helps · offline simulation</Kicker>
          <Title at={time + 4} size={70} style={{marginTop: 16}}>Combine clips of the same state</Title>
        </div>
        <div style={{position: 'absolute', left: 300, top: 330, width: W, height: H}}>
          {[0.6, 0.65, 0.7].map((v) => <div key={v} style={{position: 'absolute', left: 0, top: my(v), width: W, borderTop: `1px solid ${C.faint}66`}}><span style={{position: 'absolute', left: -70, top: -14, fontFamily: mono, fontSize: 18, color: C.dim}}>{v.toFixed(2)}</span></div>)}
          {[10, 20, 30, 50, 80, 100].map((t) => <div key={t} style={{position: 'absolute', left: mx(t) - 30, top: H + 14, width: 60, textAlign: 'center', fontFamily: mono, fontSize: 18, color: C.dim}}>{t}s</div>)}
          <div style={{position: 'absolute', left: 0, top: H + 50, width: W, textAlign: 'center', fontFamily: mono, fontSize: 18, color: C.dim}}>observation time · 1 to 10 clips</div>
          {data.monitoring.map((m, k) => {
            const main = k === 2;
            const pts = Array.from({length: 91}, (_, i) => {
              const t = 10 + i;
              let j = m.t.findIndex((x) => x >= t);
              if (j <= 0) j = 1;
              const a = m.t[j - 1], b = m.t[j];
              const u = Math.min(1, Math.max(0, (t - a) / (b - a)));
              return my(m.auc[j - 1] + (m.auc[j] - m.auc[j - 1]) * u);
            });
            return (
              <div key={m.name} style={{position: 'absolute', inset: 0, opacity: main ? 1 : 0.35}}>
                <Trace ys={pts} width={W} height={H} color={main ? C.gold : C.dim} progress={interpolate(f, [time + 20, cue('0.68') + 6], [0, 1], {...clamp, easing: ease})} stroke={main ? 5 : 2} />
                <div style={{position: 'absolute', left: W + 16, top: my(m.auc[m.auc.length - 1]) - 14, fontFamily: sans, fontSize: 20, color: main ? C.gold : C.dim, whiteSpace: 'nowrap', opacity: prog(f, cue('0.68'), 12)}}>{m.name} · {m.auc[m.auc.length - 1].toFixed(2)}</div>
              </div>
            );
          })}
          <div style={{position: 'absolute', left: -10, top: my(0.569) - 70, fontFamily: mono, fontSize: 40, color: C.ink, opacity: prog(f, cue('0.57') - 4, 10)}}>0.57</div>
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

export const S14: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const layers = cue('two') - 10, mon = cue('Current') - 8, adult = cue('Our') - 8, ctrl = cue('control') - 10, test = cue('Whether') - 8;
  const photoA = interpolate(f, [0, 20, layers - 10, layers + 10], [0, 1, 1, 0.18], clamp);
  const L = interpolate(f, [layers, layers + 14, adult - 8, adult + 8], [0, 1, 1, 0], clamp);
  const merge = interpolate(f, [mon, mon + 30], [0, 1], {...clamp, easing: ease});
  const txt = interpolate(merge, [0, 0.3], [1, 0], clamp), mergedTxt = interpolate(merge, [0.65, 1], [0, 1], clamp);
  return (
    <AbsoluteFill>
      <AbsoluteFill style={{opacity: photoA}}><Photo src="img/infant_hand.png" from={1.04} to={1.14} grade={0.35} /></AbsoluteFill>
      <AbsoluteFill style={{opacity: interpolate(f, [0, 20, layers - 10, layers + 10], [1, 1, 1, 0], clamp), justifyContent: 'flex-end', padding: '0 140px 200px'}}>
        <Title at={cue('newborn') - 6} size={96}>Back to the <Em>newborn</Em></Title>
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: L}}>
        <div style={{position: 'absolute', left: 140, top: 110}}>
          <Kicker at={layers}>Acute pain in a young child · two layers</Kicker>
        </div>
        {[{t: 'Nociception', s: 'the injury signal from the tissues', c: C.heart, y: 0, at: cue('Nociception') - 6},
          {t: 'Emotion', s: 'fear and distress', c: C.violet, y: 1, at: cue('emotional') - 6}].map((l) => {
          const p = prog(f, l.at, 18);
          const y = 300 + l.y * 240 * (1 - merge) + 120 * merge;
          return (
            <div key={l.t} style={{position: 'absolute', left: 220 + l.y * 60 * (1 - merge), top: y, width: 900, height: 200, borderRadius: 24, background: `${l.c}${merge > 0.5 ? '30' : '22'}`, border: `2px solid ${l.c}88`, opacity: p, transform: `perspective(1200px) rotateX(${18 * (1 - merge)}deg)`, padding: '34px 44px'}}>
              <div style={{fontFamily: serif, fontSize: 64, color: l.c, opacity: txt}}>{l.t}</div>
              <div style={{fontFamily: sans, fontSize: 28, color: C.ink, opacity: txt}}>{l.s}</div>
            </div>
          );
        })}
        <div style={{position: 'absolute', left: 220, top: 480, width: 900, textAlign: 'center', fontFamily: serif, fontSize: 64, color: C.ink, opacity: mergedTxt}}>
          Nociception <span style={{color: C.dim}}>+</span> <Em color={C.violet}>emotion</Em>
        </div>
        <div style={{position: 'absolute', left: 1220, top: 330, width: 560, opacity: prog(f, mon, 16)}}>
          <div style={{fontFamily: mono, fontSize: 20, color: C.dim, letterSpacing: 2}}>BEDSIDE MONITOR TODAY</div>
          <div style={{position: 'relative', height: 160, marginTop: 20}}>
            <Trace ys={synth.ecg(240, 34, 1).map((v, i) => 90 - v * 60 + Math.sin(i / 9) * 10)} width={560} height={160} color={C.gold} progress={interpolate(f, [mon, mon + 50], [0, 1], clamp)} stroke={3} />
          </div>
          <div style={{fontFamily: sans, fontSize: 30, color: C.ink, marginTop: 20}}>One mixed response. <span style={{color: C.dim}}>The two layers cannot be separated.</span></div>
        </div>
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: prog(f, adult, 16), padding: '110px 140px'}}>
        <Kicker at={adult}>Our adult data · 314 people, no pain at all</Kicker>
        <Title at={adult + 6} size={72} style={{marginTop: 18}}>What <Em color={C.violet}>emotional stress alone</Em> does in adults</Title>
        <div style={{display: 'flex', gap: 24, marginTop: 50}}>
          {[['Early delta ↑', C.brain, 'Early'], ['Late sweat ↑', C.sweat, 'late'], ['Vagal brake ↓ HR', C.heart, 'vagal'], ['Flat PR segment', C.chance, 'flat']].map(([t, c, w]) => (
            <Pill key={t} color={c} style={{fontSize: 30, padding: '16px 28px', opacity: prog(f, cue(w) - 6, 12)}}>{t}</Pill>
          ))}
        </div>
        <div style={{display: 'flex', gap: 60, marginTop: 70, alignItems: 'center', opacity: prog(f, ctrl, 16)}}>
          <div style={{width: 620, padding: 34, borderRadius: 20, border: `2px dashed ${C.gold}`, background: `${C.gold}0d`}}>
            <div style={{fontFamily: mono, fontSize: 20, color: C.gold, letterSpacing: 2}}>HYPOTHESIS</div>
            <div style={{fontFamily: serif, fontSize: 54, color: C.ink, marginTop: 10}}>A candidate control for pediatric pain research</div>
          </div>
          <div style={{width: 900, opacity: prog(f, test, 16)}}>
            <div style={{fontFamily: mono, fontSize: 20, color: C.dim, letterSpacing: 2}}>NEXT TEST, IN CHILDREN</div>
            <div style={{fontFamily: sans, fontSize: 34, color: C.ink, marginTop: 14, lineHeight: 1.4}}>Distress without pain <span style={{color: C.dim}}>vs</span> standard painful procedures</div>
            <div style={{fontFamily: sans, fontSize: 24, color: C.dim, marginTop: 12}}>Does subtracting the emotional profile leave a pain-specific signal?</div>
          </div>
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

const Card: React.FC<{k: string; title: string; body: React.ReactNode; color: string; at: number; out: number}> = ({k, title, body, color, at, out}) => {
  const f = useCurrentFrame();
  const a = interpolate(f, [at, at + 14, out - 8, out + 6], [0, 1, 1, 0], clamp);
  return (
    <AbsoluteFill style={{opacity: a, padding: '250px 140px 0'}}>
      <div style={{fontFamily: mono, fontSize: 24, color, letterSpacing: 6, textTransform: 'uppercase'}}>{k}</div>
      <div style={{fontFamily: serif, fontSize: 84, color: C.ink, marginTop: 16, lineHeight: 1.05, transform: `translateY(${(1 - prog(f, at, 20)) * 20}px)`}}>{title}</div>
      <div style={{marginTop: 40}}>{body}</div>
    </AbsoluteFill>
  );
};

const TIMELINE = [['2 Nov', 'Kick-off'], ['9 Nov', 'Mentor meeting'], ['20 Nov', 'First results'], ['23 Nov', "Aurélien's objections"], ['25 Nov', "Ashley's literature review"], ['1 Dec', 'Paper and audit']];

export const S15: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const conf = cue('What') - 8, longer = cue('took') - 10, ai = cue('AI') - 8, lesson = cue('biggest') - 10, weeks = cue('four') - 10;
  const code = interpolate(f, [cue('centering') - 30, cue('centering') + 40], [0, 1], clamp);
  return (
    <AbsoluteFill>
      <Bg glow={C.gold} grid />
      {/* project timeline along the top */}
      <div style={{position: 'absolute', left: 140, right: 140, top: 90, opacity: interpolate(f, [0, 16, lesson - 10, lesson + 6], [0, 1, 1, 0], clamp)}}>
        <div style={{height: 2, background: `${C.ink}33`, width: `${100 * prog(f, 4, 50)}%`}} />
        <div style={{display: 'flex', justifyContent: 'space-between', marginTop: 14}}>
          {TIMELINE.map(([d, l], i) => (
            <div key={d} style={{opacity: prog(f, 8 + i * 6, 12), width: 230}}>
              <div style={{fontFamily: mono, fontSize: 18, color: C.gold}}>{d}</div>
              <div style={{fontFamily: sans, fontSize: 19, color: C.dim}}>{l}</div>
            </div>
          ))}
        </div>
      </div>
      <Card k="What confused us" title="Results that looked too good" color={C.heart} at={conf} out={longer}
        body={<div style={{fontFamily: sans, fontSize: 32, color: C.ink, lineHeight: 1.6, width: 1500}}>
          <Rise at={cue('predict') - 6}><div>Predicting the heart from earlier brain activity looked strong…</div></Rise>
          <Rise at={cue('encoder') - 6}><div style={{color: C.heart}}>✕ the encoder could see the future</div></Rise>
          <Rise at={cue('already') - 6}><div style={{color: C.heart}}>✕ the model had already seen the video themes</div></Rise>
          <Rise at={cue('closed') - 6}><div style={{marginTop: 20}}>Leaks closed: the brain cuts forecast error by <span style={{fontFamily: mono, color: C.gold}}>0.1 bpm</span> over a simple body model, <span style={{fontFamily: mono, color: C.gold}}>≈ 0</span> over a stronger one.</div></Rise>
        </div>} />
      <Card k="What took longer than expected" title="Keeping training and testing apart" color={C.breath} at={longer} out={ai}
        body={<div style={{display: 'flex', gap: 24}}>
          {['People and themes held out together', 'Preprocessing fitted inside each fold', 'Hard cut at the end of the clip'].map((t, i) => (
            <Pill key={t} color={C.breath} style={{fontSize: 28, padding: '16px 26px', opacity: prog(f, longer + 24 + i * 10, 12)}}>{t}</Pill>
          ))}
        </div>} />
      <Card k="Where AI helped, and where it failed" title="AI wrote most of the analysis code" color={C.brain} at={ai} out={lesson}
        body={<div style={{display: 'flex', gap: 50, alignItems: 'flex-start'}}>
          <div style={{width: 820, fontFamily: mono, fontSize: 24, lineHeight: 1.7, padding: '24px 30px', borderRadius: 16, background: '#0b1222', border: `1px solid ${C.faint}`, opacity: prog(f, cue('introduced') - 8, 12)}}>
            <div style={{color: C.dim}}># per-person centering</div>
            <div style={{color: C.ink}}>{"X -= X.groupby(person).transform('mean')".slice(0, Math.round(40 * code))}<span style={{opacity: f % 20 < 10 ? 1 : 0}}>▌</span></div>
            <div style={{color: C.heart, opacity: prog(f, cue('test') - 4, 10)}}>#   ↑ mean includes the test trials: leak</div>
          </div>
          <div style={{fontFamily: sans, fontSize: 32, color: C.ink, lineHeight: 1.5, width: 600}}>
            <Rise at={cue('possible.') - 10}><div>✓ made this pace possible</div></Rise>
            <Rise at={cue('introduced') - 6}><div style={{color: C.heart}}>✕ introduced leaks</div></Rise>
            <Rise at={cue('Checking') - 6}><div style={{color: C.gold, marginTop: 20}}>Checking every number stayed our job.</div></Rise>
          </div>
        </div>} />
      <AbsoluteFill style={{opacity: interpolate(f, [lesson, lesson + 14, weeks - 8, weeks + 6], [0, 1, 1, 0], clamp), alignItems: 'center', justifyContent: 'center'}}>
        <Kicker at={lesson} color={C.gold}>Our biggest lesson</Kicker>
        <div style={{fontFamily: serif, fontSize: 120, color: C.ink, marginTop: 30, textAlign: 'center', lineHeight: 1.05}}>
          <Rise at={cue('evaluation') - 6}>Evaluation rigor</Rise>
          <Rise at={cue('than', 2) - 6}><span style={{color: C.dim, fontSize: 80}}>matters more than</span></Rise>
          <Rise at={cue('size.') - 8}><Em color={C.gold}>model size</Em></Rise>
        </div>
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: prog(f, weeks, 14), padding: '170px 140px'}}>
        <Kicker at={weeks}>With four more weeks</Kicker>
        <div style={{display: 'flex', gap: 30, marginTop: 60, alignItems: 'stretch'}}>
          {[['01', 'Continuous recordings', 'move beyond ten-second snapshots', cue('continuous')],
            ['02', 'A change detector', 'with a measured delay and false-alarm rate', cue('change')],
            ['03', 'A pediatric protocol', 'drafted with clinicians', cue('draft')]].map(([n, t, s, at], i) => (
            <React.Fragment key={n as string}>
              <div style={{flex: 1, padding: 36, borderRadius: 20, background: `${C.gold}0d`, border: `1.5px solid ${C.gold}55`, opacity: 0.3 * prog(f, weeks + 8 + i * 4, 14) + 0.7 * prog(f, (at as number) - 8, 14), transform: `translateY(${(1 - prog(f, weeks + 8 + i * 4, 14)) * 30}px)`}}>
                <div style={{fontFamily: mono, fontSize: 30, color: C.gold}}>{n}</div>
                <div style={{fontFamily: serif, fontSize: 56, color: C.ink, marginTop: 14}}>{t}</div>
                <div style={{fontFamily: sans, fontSize: 26, color: C.dim, marginTop: 10}}>{s}</div>
              </div>
              {i < 2 && <div style={{alignSelf: 'center', fontSize: 50, color: C.gold, opacity: prog(f, (at as number) + 6, 10)}}>→</div>}
            </React.Fragment>
          ))}
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

export const S16: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const team = cue('We') - 8, repo = cue('Our') - 8, thanks = cue('Thank') - 6;
  const A = interpolate(f, [team - 8, team + 8], [1, 0.0], clamp);
  const end = interpolate(f, [thanks + 40, thanks + 200], [1, 0], clamp);
  return (
    <AbsoluteFill style={{opacity: end}}>
      <Bg glow={C.gold} grid={false} />
      <AbsoluteFill style={{opacity: 0.22 * prog(f, team, 30)}}><Photo src="img/nicu.png" from={1.2} to={1.1} grade={0.5} /></AbsoluteFill>
      <AbsoluteFill style={{opacity: A, alignItems: 'center', justifyContent: 'center', textAlign: 'center'}}>
        <Title at={0} size={110}>Ten seconds can <Em color={C.sweat}>reveal a response.</Em></Title>
        <div style={{height: 20}} />
        <Title at={cue('cannot') - 8} size={110}>It cannot yet <Em color={C.heart}>justify an alarm.</Em></Title>
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: prog(f, team, 14), alignItems: 'center', justifyContent: 'center', textAlign: 'center'}}>
        <div style={{fontFamily: mono, fontSize: 26, letterSpacing: 10, color: C.gold}}>TEAM 12</div>
        <div style={{display: 'flex', gap: 80, marginTop: 40}}>
          {[['Mathias Chebbah', 'Mathias,'], ['Aurélien Saint-Grégoire', 'Aurélien'], ['Ashley Russo', 'Ashley,']].map(([n, w]) => (
            <Rise key={n} at={cue(w) - 6}><div style={{fontFamily: serif, fontSize: 64, color: C.ink}}>{n}</div></Rise>
          ))}
        </div>
        <Rise at={cue('mentor,') - 6}><div style={{fontFamily: sans, fontSize: 30, color: C.dim, marginTop: 30}}>Mentor · Andrew Jeyathasan</div></Rise>
        <Rise at={repo}><div style={{display: 'flex', alignItems: 'center', gap: 40, marginTop: 60}}>
          <Img src={staticFile('img/qr.png')} style={{width: 150, height: 150}} />
          <div style={{fontFamily: mono, fontSize: 34, color: C.brain}}>github.com/mathiaschebbah/habs</div>
        </div></Rise>
        <Rise at={repo + 10}><div style={{fontFamily: sans, fontSize: 24, color: C.dim, marginTop: 14}}>code · verified aggregates · paper and supplement</div></Rise>
        <Rise at={repo + 30}><div style={{fontFamily: mono, fontSize: 20, color: C.dim, marginTop: 70, lineHeight: 1.8, letterSpacing: 1}}>
          Université Paris-Saclay × HABS Neuro-AI Hackathon 2026 · data: HABS multimodal EEG emotion dataset<br />
          narration, music and sound effects generated with ElevenLabs · illustrative images generated with AI · charts from our results</div></Rise>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
