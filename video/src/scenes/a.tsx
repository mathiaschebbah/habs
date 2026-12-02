import React from 'react';
import {AbsoluteFill, Img, interpolate, staticFile, useCurrentFrame} from 'remotion';
import {C, mono, sans, serif} from '../theme';
import {Bg, clamp, Counter, Em, ease, Kicker, Photo, prog, Rise, synth, Title, Trace, useCue, useSceneDur, Words} from '../components/core';
import data from '../data.json';

const LANES = [
  {label: 'Brain · EEG', color: C.brain, ys: synth.eeg(240, 'cold', 1)},
  {label: 'Heart · ECG', color: C.heart, ys: synth.ecg(240, 30, 1)},
  {label: 'Breathing', color: C.breath, ys: synth.breath(240, 110, 0.7)},
  {label: 'Skin · sweat', color: C.sweat, ys: synth.eda(240, 0.45).map((v) => v * 1.4 + 0.5)},
];

/** Four live traces recorded over ten seconds. */
const Recording: React.FC<{p: number; opacity?: number; top?: number; h?: number}> = ({p, opacity = 1, top = 200, h = 150}) => (
  <div style={{position: 'absolute', left: 140, top, opacity}}>
    {LANES.map((l, i) => (
      <div key={l.label} style={{position: 'relative', height: h, width: 1640}}>
        <div style={{position: 'absolute', left: 0, top: h / 2 - 14, fontFamily: mono, fontSize: 18, letterSpacing: 3, color: l.color, textTransform: 'uppercase', width: 200}}>{l.label}</div>
        <div style={{position: 'absolute', left: 230, top: 0, width: 1400, height: h}}>
          <Trace ys={l.ys.map((v) => h / 2 - v * h * 0.32)} width={1400} height={h} color={l.color} progress={p} stroke={2.4} />
        </div>
      </div>
    ))}
  </div>
);

export const S01: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const vo = cue('newborn') - 5;
  const sedated = cue('sedated') - 12;
  const bodies = cue('bodies') - 15;
  const asked = cue('So') - 6;
  const brain = cue('brain'), heart = cue('heart'), skin = cue('skin');
  const recP = interpolate(f, [24, 24 + 300], [0, 1], clamp);
  const secs = Math.min(10, Math.max(0, (f - 24) / 30));
  const recOut = interpolate(f, [vo - 20, vo + 10], [1, 0], clamp);
  const photo1 = interpolate(f, [vo - 10, vo + 20, sedated, sedated + 20], [0, 1, 1, 0], clamp);
  const photo2 = interpolate(f, [sedated, sedated + 20, bodies - 10, bodies + 10], [0, 1, 1, 0], clamp);
  const bodyA = interpolate(f, [bodies, bodies + 25, asked - 10, asked + 10], [0, 1, 1, 0], clamp);
  const qA = prog(f, asked, 20);
  const glow = (at: number) => interpolate(f, [at - 4, at + 8, at + 60], [0, 1, 0.55], clamp);
  return (
    <AbsoluteFill>
      <Bg glow={C.heart} grid={false} />
      {/* 10-second recording */}
      <AbsoluteFill style={{opacity: recOut * prog(f, 8, 30)}}>
        <div style={{position: 'absolute', right: 140, top: 90, fontFamily: mono, fontSize: 64, color: C.ink, fontVariantNumeric: 'tabular-nums'}}>
          00:{secs.toFixed(1).padStart(4, '0')}<span style={{fontSize: 24, color: C.dim, marginLeft: 12}}>s</span>
        </div>
        <div style={{position: 'absolute', left: 140, top: 104, fontFamily: mono, fontSize: 20, letterSpacing: 6, color: C.dim}}>RECORDING · ONE VIDEO CLIP</div>
        <Recording p={recP} />
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: photo1}}><Photo src="img/nicu.png" from={1.08} to={1.2} grade={0.35} /></AbsoluteFill>
      <AbsoluteFill style={{opacity: photo2}}><Photo src="img/anesthesia.png" from={1.12} to={1.04} grade={0.4} /></AbsoluteFill>
      {/* Body: brain, heart, skin */}
      <AbsoluteFill style={{opacity: bodyA}}>
        <Img src={staticFile('img/body_holo.png')} style={{position: 'absolute', left: 340, top: -60, height: 1200, mixBlendMode: 'screen', transform: `scale(${1.6 + f * 0.0004})`, transformOrigin: '50% 30%'}} />
        {[{at: brain, label: 'The brain changes its rhythm', c: C.brain, ys: synth.eeg(120, 'b', 1)},
          {at: heart, label: 'The heart changes its pace', c: C.heart, ys: synth.ecg(120, 36, 1)},
          {at: skin, label: 'The skin starts to sweat', c: C.sweat, ys: synth.eda(120, 0.3).map((v) => v * 1.5 + 0.6)}].map((r, i) => (
          <div key={i} style={{position: 'absolute', left: 140, top: 300 + i * 190, opacity: prog(f, r.at - 6, 16)}}>
            <div style={{fontFamily: sans, fontSize: 30, color: r.c, fontWeight: 600, marginBottom: 10, textShadow: `0 0 ${20 * glow(r.at)}px ${r.c}`}}>{r.label}</div>
            <div style={{position: 'relative', width: 620, height: 90}}>
              <Trace ys={r.ys.map((v) => 45 - v * 30)} width={620} height={90} color={r.c} progress={interpolate(f, [r.at, r.at + 70], [0, 1], clamp)} stroke={2.2} />
            </div>
          </div>
        ))}
      </AbsoluteFill>
      {/* The question */}
      <AbsoluteFill style={{opacity: qA, justifyContent: 'center', paddingLeft: 140, paddingRight: 200}}>
        <Kicker at={asked} color={C.dim}>Healthy adults · one narrower question</Kicker>
        <div style={{height: 30}} />
        <Words at={cue('With') - 4} stagger={4} text="With only ten seconds of these signals," style={{fontFamily: serif, fontSize: 84, color: C.ink, lineHeight: 1.1}} hl={{ten: C.gold, seconds: C.gold}} />
        <Words at={cue('can') - 4} stagger={4} text="can you tell that someone is in acute stress?" style={{fontFamily: serif, fontSize: 84, color: C.ink, lineHeight: 1.1, fontStyle: 'italic'}} />
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

export const S02: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const title = cue('Ten') - 4;
  const line = interpolate(f, [0, 60], [0, 1], {...clamp, easing: ease});
  const tScale = interpolate(f, [title, title + 40], [1.25, 1], {...clamp, easing: ease});
  const flash = interpolate(f, [title, title + 3, title + 30], [0, 0.35, 0], clamp);
  return (
    <AbsoluteFill>
      <Bg glow={C.gold} glowY={50} />
      {/* the real average responses over the ten seconds, drawn faintly above the ruler */}
      <div style={{position: 'absolute', left: 260 - 140 * 2.5, top: 650, width: 1400 * 1.4, height: 100, opacity: 0.45}}>
        {([['eeg_central_delta', C.brain], ['hr', C.heart], ['resp_amp', C.breath], ['sc', C.sweat]] as const).map(([k, c]) => (
          <Trace key={k} ys={(data.cascade as Record<string, {d: number[]}>)[k].d.map((v) => 50 - v * 300)} width={140 * 14} height={100} color={c} progress={interpolate(f, [20, 200], [0, 1], clamp)} stroke={2.5} />
        ))}
      </div>
      {/* ten-second ruler */}
      <div style={{position: 'absolute', left: 260, right: 260, top: 760, height: 2, background: `${C.ink}55`, transform: `scaleX(${line})`, transformOrigin: 'left'}} />
      {Array.from({length: 11}, (_, i) => (
        <div key={i} style={{position: 'absolute', left: 260 + i * 140, top: 744, opacity: prog(f, 10 + i * 4, 10)}}>
          <div style={{width: 2, height: i % 5 === 0 ? 34 : 18, background: `${C.ink}88`}} />
          <div style={{fontFamily: mono, fontSize: 18, color: C.dim, marginTop: 10, transform: 'translateX(-40%)'}}>{i}s</div>
        </div>
      ))}
      <AbsoluteFill style={{alignItems: 'center', justifyContent: 'center', top: -80}}>
        <Rise at={cue('We') - 4}><div style={{fontFamily: mono, fontSize: 24, letterSpacing: 8, color: C.dim, textAlign: 'center'}}>TEAM 12 · UNIVERSITÉ PARIS-SACLAY × HABS · NEURO-AI HACKATHON 2026</div></Rise>
        <div style={{height: 40}} />
        <div style={{opacity: prog(f, title, 10), transform: `scale(${tScale})`, fontFamily: serif, fontSize: 230, color: C.ink, letterSpacing: -4, lineHeight: 1}}>
          Ten <Em color={C.gold}>seconds</Em>
        </div>
        <Rise at={title + 30}><div style={{fontFamily: sans, fontSize: 36, color: C.dim, marginTop: 30, fontWeight: 300}}>Can physiological sensors detect acute stress?</div></Rise>
      </AbsoluteFill>
      <AbsoluteFill style={{background: C.gold, opacity: flash, mixBlendMode: 'screen'}} />
    </AbsoluteFill>
  );
};

export const S03: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const q = cue('Do') - 6;
  const split = cue('split') - 6;
  const labW = interpolate(f, [cue('accurate') - 20, cue('accurate') + 10], [0, 1], {...clamp, easing: ease});
  const fall = interpolate(f, [cue('collapses') - 8, cue('collapses') + 16], [1, 0.32], {...clamp, easing: ease});
  const introA = interpolate(f, [q - 15, q], [1, 0], clamp);
  const qA = interpolate(f, [q, q + 15, split - 10, split + 5], [0, 1, 1, 0.0], clamp);
  const ans = cue('short') - 8;
  const items = [
    {n: '01', t: 'Which organs respond, and when?', c: C.heart, at: cue('Which') - 6},
    {n: '02', t: 'Are there different types of stress?', c: C.violet, at: cue('Are') - 6},
    {n: '03', t: 'How well can a model detect it?', c: C.brain, at: cue('how') - 6},
  ];
  return (
    <AbsoluteFill>
      <Bg glow={C.brain} />
      <AbsoluteFill style={{opacity: introA, padding: '0 140px', justifyContent: 'center'}}>
        {[{l: 'In the lab', sub: 'people the model has already seen', w: labW, c: C.sweat, at: cue('lab') - 6},
          {l: 'New people, new situations', sub: 'the test that matters at the bedside', w: labW * fall, c: C.heart, at: cue('With') - 6}].map((r, i) => (
          <div key={i} style={{marginBottom: 70, opacity: prog(f, r.at, 16)}}>
            <div style={{fontFamily: serif, fontSize: 60, color: C.ink}}>{r.l}</div>
            <div style={{fontFamily: sans, fontSize: 24, color: C.dim, margin: '6px 0 18px'}}>{r.sub}</div>
            <div style={{height: 26, width: 1400, background: `${C.faint}55`, borderRadius: 13}}>
              <div style={{height: 26, width: 1400 * (i === 0 ? r.w : r.w), background: `linear-gradient(90deg, ${r.c}55, ${r.c})`, borderRadius: 13, boxShadow: `0 0 30px ${r.c}66`}} />
            </div>
          </div>
        ))}
        <div style={{fontFamily: mono, fontSize: 20, color: C.dim, letterSpacing: 3}}>SCHEMATIC · DECODING ACCURACY</div>
      </AbsoluteFill>
      <AbsoluteFill style={{opacity: qA, justifyContent: 'center', padding: '0 160px'}}>
        <Kicker at={q} color={C.gold}>Our question</Kicker>
        <div style={{height: 24}} />
        <Words at={q + 4} stagger={3} text="Do these signals carry information about acute stress in people a model has never seen?" style={{fontFamily: serif, fontSize: 86, lineHeight: 1.08, color: C.ink}} hl={{never: C.gold, seen: C.gold}} />
      </AbsoluteFill>
      <AbsoluteFill style={{justifyContent: 'center', padding: '0 160px', opacity: prog(f, split, 15) * interpolate(f, [ans - 12, ans], [1, 0], clamp)}}>
        <Kicker at={split} color={C.dim}>Three questions</Kicker>
        <div style={{height: 40}} />
        {items.map((it) => (
          <Rise key={it.n} at={it.at} dy={20}>
            <div style={{display: 'flex', alignItems: 'baseline', gap: 40, marginBottom: 44, borderLeft: `3px solid ${it.c}`, paddingLeft: 36}}>
              <div style={{fontFamily: mono, fontSize: 36, color: it.c}}>{it.n}</div>
              <div style={{fontFamily: serif, fontSize: 72, color: C.ink}}>{it.t}</div>
            </div>
          </Rise>
        ))}
      </AbsoluteFill>
      <AbsoluteFill style={{justifyContent: 'center', padding: '0 160px', opacity: prog(f, ans, 15)}}>
        <Kicker at={ans} color={C.gold}>Our short answer</Kicker>
        <div style={{height: 50}} />
        {[{m: '✓', t: 'On average, the body responds clearly and in order', c: C.sweat, at: cue('average') - 6},
          {m: '≈', t: 'One person, one clip: barely above chance', c: C.heart, at: cue('For') - 6}].map((r) => (
          <Rise key={r.t} at={r.at} dy={20}>
            <div style={{display: 'flex', alignItems: 'baseline', gap: 40, marginBottom: 40}}>
              <div style={{fontFamily: mono, fontSize: 64, color: r.c, width: 60}}>{r.m}</div>
              <div style={{fontFamily: serif, fontSize: 76, color: C.ink}}>{r.t}</div>
            </div>
          </Rise>
        ))}
      </AbsoluteFill>
    </AbsoluteFill>
  );
};

const Sensor: React.FC<{label: string; sub: string; color: string; ys: number[]; at: number}> = ({label, sub, color, ys, at}) => {
  const f = useCurrentFrame();
  return (
    <div style={{opacity: prog(f, at, 16), transform: `translateY(${(1 - prog(f, at, 16)) * 20}px)`, width: 380, padding: '18px 22px', borderRadius: 16, background: `${color}10`, border: `1px solid ${color}44`}}>
      <div style={{fontFamily: sans, fontWeight: 700, fontSize: 26, color}}>{label}</div>
      <div style={{fontFamily: sans, fontSize: 18, color: C.dim, marginTop: 4}}>{sub}</div>
      <div style={{position: 'relative', height: 56, marginTop: 8}}>
        <Trace ys={ys.map((v) => 28 - v * 18)} width={336} height={56} color={color} progress={interpolate(f, [at, at + 50], [0, 1], clamp)} stroke={2} glow={false} />
      </div>
    </div>
  );
};

export const S04: React.FC = () => {
  const f = useCurrentFrame();
  const cue = useCue();
  const grid = cue('After') - 10;
  const vAt = cue('Valence'), aAt = cue('arousal'), quarter = cue('one', 1);
  const stats = interpolate(f, [grid - 15, grid + 5], [1, 0], clamp);
  return (
    <AbsoluteFill>
      <AbsoluteFill style={{opacity: 0.55 - 0.3 * prog(f, grid, 20)}}><Photo src="img/eeg_lab.png" from={1.05} to={1.15} grade={0.7} /></AbsoluteFill>
      <AbsoluteFill style={{background: 'linear-gradient(90deg, #05070df2 0%, #05070dcc 55%, #05070d55 100%)'}} />
      <AbsoluteFill style={{opacity: stats, padding: '120px 140px'}}>
        <Kicker at={0} color={C.dim}>The HABS dataset</Kicker>
        <div style={{display: 'flex', gap: 90, marginTop: 40}}>
          {[{v: 314, l: 'healthy adults', at: cue('314') - 6},
            {v: 22974, l: 'clean 10-second trials', at: cue('22,974') - 6},
            {v: 84, l: 'video themes', at: cue('84') - 6}].map((s) => (
            <div key={s.l} style={{opacity: prog(f, s.at, 12)}}>
              <Counter to={s.v} at={s.at} len={36} style={{fontSize: 120, color: C.ink, fontWeight: 500}} />
              <div style={{fontFamily: sans, fontSize: 26, color: C.dim, marginTop: 6}}>{s.l}</div>
            </div>
          ))}
        </div>
        <div style={{display: 'flex', gap: 28, marginTop: 80}}>
          <Sensor label="EEG · 62 channels" sub="brain activity" color={C.brain} ys={synth.eeg(80, 's1', 1)} at={cue('62') - 4} />
          <Sensor label="ECG" sub="every heartbeat" color={C.heart} ys={synth.ecg(80, 26, 1)} at={cue('electrocardiogram') - 4} />
          <Sensor label="Skin conductance" sub="sweating (EDA)" color={C.sweat} ys={synth.eda(80, 0.3).map((v) => v + 0.5)} at={cue('skin') - 4} />
          <Sensor label="Breathing" sub="chest belt" color={C.breath} ys={synth.breath(80, 40, 0.8)} at={cue('breathing') - 4} />
        </div>
        <div style={{position: 'absolute', left: 140, bottom: 140, fontFamily: mono, fontSize: 18, color: C.dim, letterSpacing: 2, opacity: prog(f, cue('84') + 30, 20)}}>
          Eye tracking excluded · a timing offset prevented alignment with the videos
        </div>
      </AbsoluteFill>
      {/* valence x arousal grid */}
      <AbsoluteFill style={{opacity: prog(f, grid, 20)}}>
        <div style={{position: 'absolute', left: 140, top: 120}}>
          <Kicker at={grid} color={C.dim}>After each clip · self-report from 1 to 9</Kicker>
          <Title at={cue('stressful') - 6} size={70} style={{marginTop: 24, width: 760}}>
            Stress = clearly <Em color={C.heart}>unpleasant</Em> and clearly <Em color={C.breath}>activating</Em>
          </Title>
          <Rise at={vAt - 4}><div style={{fontFamily: mono, fontSize: 34, color: C.ink, marginTop: 40}}>valence ≤ 4 <span style={{color: C.dim}}>and</span> arousal ≥ 6</div></Rise>
          <Rise at={quarter - 6}>
            <div style={{display: 'flex', alignItems: 'baseline', gap: 20, marginTop: 50}}>
              <Counter to={24} at={quarter - 6} len={30} suffix="%" style={{fontSize: 140, color: C.heart}} />
              <div style={{fontFamily: sans, fontSize: 30, color: C.dim}}>of trials · about one in four</div>
            </div>
          </Rise>
        </div>
        <div style={{position: 'absolute', left: 1080, top: 150}}>
          {Array.from({length: 81}, (_, k) => {
            const vi = k % 9, ai = 8 - Math.floor(k / 9); // valence 1..9 left->right, arousal 9..1 top->bottom
            const v = vi + 1, a = ai + 1;
            const inV = v <= 4 && f > vAt, inA = a >= 6 && f > aAt;
            const hit = v <= 4 && a >= 6 && f > aAt + 6;
            const appear = prog(f, grid + (vi + (8 - ai)) * 1.5, 12);
            const bg = hit ? C.heart : inV || inA ? `${inV ? C.heart : C.breath}33` : `${C.faint}44`;
            return <div key={k} style={{position: 'absolute', left: vi * 70, top: (8 - ai) * 70, width: 62, height: 62, borderRadius: 10, background: bg, opacity: appear, boxShadow: hit ? `0 0 24px ${C.heart}99` : 'none', transform: `scale(${hit ? 1 + 0.04 * Math.sin(f / 6) : 1})`}} />;
          })}
          {Array.from({length: 9}, (_, i) => (
            <React.Fragment key={i}>
              <div style={{position: 'absolute', top: 636, left: i * 70 + 22, fontFamily: mono, fontSize: 20, color: C.dim}}>{i + 1}</div>
              <div style={{position: 'absolute', left: -34, top: (8 - i) * 70 + 18, fontFamily: mono, fontSize: 20, color: C.dim}}>{i + 1}</div>
            </React.Fragment>
          ))}
          <div style={{position: 'absolute', top: 676, left: 0, width: 630, textAlign: 'center', fontFamily: mono, fontSize: 20, color: C.dim}}>valence · unpleasant → pleasant</div>
          <div style={{position: 'absolute', top: 300, left: -90, transform: 'rotate(-90deg)', transformOrigin: 'center', fontFamily: mono, fontSize: 20, color: C.dim, whiteSpace: 'nowrap', width: 0}}>arousal · calm → activated</div>
        </div>
      </AbsoluteFill>
    </AbsoluteFill>
  );
};
