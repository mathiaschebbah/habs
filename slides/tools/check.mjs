// Flags anything that leaves the 160/128 safe area, plus text lines ending on a single word (orphans) in headings.
import { chromium } from 'playwright-core';
const exe = `${process.env.HOME}/Library/Caches/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-mac-arm64/chrome-headless-shell`;
const b = await chromium.launch({ executablePath: exe });
const p = await b.newPage({ viewport: { width: 1920, height: 1080 } });
await p.goto(`file://${process.cwd()}/index.html?print`);
await p.evaluate(() => document.fonts.ready);
const out = await p.evaluate(() => {
  const bad = [];
  document.querySelectorAll('section.slide').forEach((s, i) => {
    const r0 = s.getBoundingClientRect();
    s.querySelectorAll('*').forEach(e => {
      if (e.closest('.top, .foot, aside, svg > *') || getComputedStyle(e).position === 'absolute' || getComputedStyle(e).display === 'inline') return;
      const r = e.getBoundingClientRect();
      if (!r.width || !r.height) return;
      const x0 = r.left - r0.left, x1 = r.right - r0.left, y1 = r.bottom - r0.top, y0 = r.top - r0.top;
      const nx = e.classList?.contains('n') ? 12 : 1;
      if (x0 < 160 - nx || x1 > 1761 || y0 < 127 || y1 > 953) bad.push(`${i + 1} ${s.id}: <${e.tagName.toLowerCase()} ${e.className?.baseVal ?? e.className}> ${Math.round(x0)},${Math.round(y0)} → ${Math.round(x1)},${Math.round(y1)}`);
    });
    s.querySelectorAll('h1, h2').forEach(h => {
      const range = document.createRange(); range.selectNodeContents(h);
      const lines = [...range.getClientRects()].map(r => Math.round(r.top));
      if (new Set(lines).size > 1) bad.push(`${i + 1} ${s.id}: heading wraps on ${new Set(lines).size} lines`);
    });
  });
  return bad;
});
console.log(out.join('\n') || 'all inside the safe area');
await b.close();
