// Minimal deck engine: 16:9 stage, keyboard/click navigation, click-revealed fragments,
// presenter window (P) synced over BroadcastChannel, and ?static&slide=N for rendering.
const Q = new URLSearchParams(location.search);
const PRINT = Q.has('print');
const STATIC = Q.has('static') || PRINT;
const PRESENTER = Q.has('presenter');
const slides = [...document.querySelectorAll('section.slide')];
const ch = new BroadcastChannel('habs-deck');
let i = 0, step = 0;

const groups = (s) => [...new Set([...s.querySelectorAll('.f')].map((e) => +(e.dataset.f || 0)))].sort((a, b) => a - b);

function render() {
  if (PRINT) { slides.forEach((s) => { s.classList.add('on'); s.querySelectorAll('.f').forEach((e) => e.classList.add('in')); }); return; }
  slides.forEach((s, k) => s.classList.toggle('on', k === i));
  const g = groups(slides[i]);
  slides[i].querySelectorAll('.f').forEach((e) => e.classList.toggle('in', STATIC || g.indexOf(+(e.dataset.f || 0)) < step));
  if (!STATIC) history.replaceState(null, '', `#${i + 1}`);
  ch.postMessage({i, step});
}
function go(d) {
  const n = groups(slides[i]).length;
  if (d > 0 && step < n) step++;
  else if (d < 0 && step > 0) step--;
  else { i = Math.max(0, Math.min(slides.length - 1, i + d)); step = d < 0 ? groups(slides[i]).length : 0; }
  render();
}
function fit() {
  const st = document.getElementById('stage');
  const k = Math.min(innerWidth / 1920, innerHeight / 1080);
  st.style.transform = `translate(${(innerWidth - 1920 * k) / 2}px, ${(innerHeight - 1080 * k) / 2}px) scale(${k})`;
}

if (PRESENTER) {
  document.documentElement.classList.add('presenter');
  const t0 = Date.now();
  const box = document.getElementById('presenter');
  const draw = ({i: k}) => {
    const s = slides[k], nx = slides[k + 1];
    box.innerHTML = `<div class="pt"><b>${k + 1} / ${slides.length}</b>, ${s.dataset.speaker || ''}, target ${s.dataset.time || '?'} s
      <span id="clock"></span></div><div class="pn">${s.querySelector('aside')?.innerHTML || ''}</div>
      <div class="px">Next: ${nx ? nx.dataset.title || '' : 'end'}</div>`;
  };
  ch.onmessage = (e) => draw(e.data);
  setInterval(() => { const c = document.getElementById('clock'); if (c) { const s = Math.floor((Date.now() - t0) / 1000); c.textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; } }, 500);
  draw({i: 0});
} else {
  if (STATIC) document.documentElement.classList.add('static');
  if (PRINT) document.documentElement.classList.add('print');
  if (Q.has('grid')) document.documentElement.classList.add('grid');
  i = Math.max(0, (+(Q.get('slide') || location.hash.slice(1)) || 1) - 1);
  addEventListener('resize', fit);
  addEventListener('keydown', (e) => {
    if (['ArrowRight', 'ArrowDown', ' ', 'PageDown', 'Enter'].includes(e.key)) go(1);
    else if (['ArrowLeft', 'ArrowUp', 'PageUp', 'Backspace'].includes(e.key)) go(-1);
    else if (e.key === 'f') document.documentElement.requestFullscreen?.();
    else if (e.key === 'p') open(`${location.pathname}?presenter`, 'presenter', 'width=900,height=700');
    else if (e.key === 'Home') { i = 0; step = 0; render(); }
  });
  addEventListener('click', (e) => go(e.clientX < innerWidth / 4 ? -1 : 1));
  if (!PRINT) fit();
  render();
}
