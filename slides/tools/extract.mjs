// node tools/extract.mjs -> render/pptx/layout.json + one PNG (transparent) and one SVG per chart.
// Reads each slide in static mode (all fragments shown) and records, in 1920x1080 px:
// text blocks with styled runs, filled or ringed shapes, pictures (files) and SVG charts.
import {chromium} from 'playwright-core';
import path from 'node:path';
import fs from 'node:fs';
import {fileURLToPath} from 'node:url';

const root = path.resolve(import.meta.dirname, '..');
const out = path.join(root, 'render', 'pptx');
fs.rmSync(out, {recursive: true, force: true});
fs.mkdirSync(out, {recursive: true});
const exe = `${process.env.HOME}/Library/Caches/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-mac-arm64/chrome-headless-shell`;
const url = 'file://' + path.join(root, 'index.html');
const b = await chromium.launch({executablePath: exe});
const p = await b.newPage({viewport: {width: 1920, height: 1080}, deviceScaleFactor: 2});
await p.goto(url + '?static&slide=1');
const n = await p.$$eval('section.slide', (s) => s.length);
const slides = [];

for (let k = 1; k <= n; k++) {
  await p.goto(`${url}?static&slide=${k}`);
  await p.evaluate(() => document.fonts.ready);
  await p.waitForTimeout(150);
  const data = await p.evaluate(() => {
    const sec = document.querySelector('section.slide.on');
    const S = sec.getBoundingClientRect();
    const items = [];
    let xid = 0;
    const cs = (e) => getComputedStyle(e);
    const box = (r) => ({x: r.left - S.left, y: r.top - S.top, w: r.width, h: r.height});
    const visible = (e) => { const s = cs(e); return s.display !== 'none' && s.visibility !== 'hidden' && +s.opacity > 0.01; };
    const isInline = (e) => cs(e).display === 'inline' || e.tagName === 'BR';
    const content = (e) => { // content box, without padding and border
      const r = e.getBoundingClientRect(), s = cs(e);
      const L = parseFloat(s.paddingLeft) + parseFloat(s.borderLeftWidth), T = parseFloat(s.paddingTop) + parseFloat(s.borderTopWidth);
      const R = parseFloat(s.paddingRight) + parseFloat(s.borderRightWidth), B = parseFloat(s.paddingBottom) + parseFloat(s.borderBottomWidth);
      return {x: r.left - S.left + L, y: r.top - S.top + T, w: r.width - L - R, h: r.height - T - B};
    };
    const style = (e) => { const s = cs(e); return {color: s.color, size: parseFloat(s.fontSize), weight: +s.fontWeight,
      spacing: s.letterSpacing === 'normal' ? 0 : parseFloat(s.letterSpacing), italic: s.fontStyle === 'italic'}; };
    const hasText = (e) => [...e.childNodes].some((c) => (c.nodeType === 3 && c.textContent.trim()) || (c.nodeType === 1 && isInline(c) && c.tagName !== 'BR' && hasText(c)));

    function textBlock(e) {
      const s = cs(e);
      const balance = (s.textWrap || s.textWrapStyle || '').includes('balance');
      const runs = [];
      const rects = [];
      let lastTop = null;
      (function walk(node) {
        for (const c of node.childNodes) {
          if (c.nodeType === 3) {
            if (!c.textContent.length) continue;
            const r = document.createRange(); r.selectNodeContents(c);
            rects.push(...[...r.getClientRects()].filter((q) => q.width > 0));
            if (balance) { // keep the browser's line breaks for balanced headings
              const st = style(c.parentElement);
              const words = c.textContent.split(/(\s+)/);
              let off = 0;
              for (const w of words) {
                if (w.trim()) {
                  const wr = document.createRange(); wr.setStart(c, off); wr.setEnd(c, off + w.length);
                  const top = Math.round(wr.getClientRects()[0]?.top ?? 0);
                  if (lastTop !== null && top > lastTop + 4) runs.push({br: true});
                  lastTop = top;
                }
                runs.push({text: w, ...st});
                off += w.length;
              }
            } else runs.push({text: c.textContent, ...style(c.parentElement)});
          } else if (c.nodeType === 1 && c.tagName === 'BR') { runs.push({br: true}); lastTop = null; }
          else if (c.nodeType === 1 && isInline(c) && visible(c)) walk(c);
        }
      })(e);
      // collapse white space as CSS does
      const flat = [];
      let atStart = true;
      for (const r of runs) {
        if (r.br) { if (flat.length && !flat[flat.length - 1].br) flat[flat.length - 1].text = flat[flat.length - 1].text.replace(/ $/, ''); flat.push(r); atStart = true; continue; }
        let t = r.text.replace(/\s+/g, ' ');
        if (atStart) t = t.replace(/^ /, '');
        if (!t) continue;
        atStart = t.endsWith(' ');
        flat.push({...r, text: t});
      }
      while (flat.length && flat[flat.length - 1].br) flat.pop();
      if (flat.length) flat[flat.length - 1].text = flat[flat.length - 1].text.replace(/ $/, '');
      const lines = new Set(rects.map((q) => Math.round(q.top / 8))).size;
      const lh = s.lineHeight === 'normal' ? 1.2 * parseFloat(s.fontSize) : parseFloat(s.lineHeight);
      const tx = rects.length ? Math.min(...rects.map((q) => q.left)) - S.left : 0;
      const tw = rects.length ? Math.max(...rects.map((q) => q.right)) - S.left - tx : 0;
      return {type: 'text', box: content(e), tx, tw, lines, align: s.textAlign, lh, runs: flat};
    }

    (function visit(e) {
      for (const c of e.children) {
        if (c.tagName === 'ASIDE' || !visible(c)) continue;
        const s = cs(c);
        const bg = s.backgroundColor;
        const radius = parseFloat(s.borderTopLeftRadius) || 0;
        const r = c.getBoundingClientRect();
        if (bg && bg !== 'rgba(0, 0, 0, 0)' && r.width && r.height) items.push({type: 'shape', box: box(r), fill: bg, radius, opacity: +s.opacity});
        const ring = s.boxShadow.match(/(rgba?\([^)]*\)) 0px 0px 0px ([\d.]+)px inset/);
        if (ring) items.push({type: 'shape', box: box(r), line: ring[1], lw: +ring[2], radius});
        if (c.tagName.toLowerCase() === 'svg') {
          c.setAttribute('data-xid', ++xid);
          items.push({type: 'svg', box: box(r), xid, svg: c.outerHTML});
          continue;
        }
        if (c.tagName === 'IMG') {
          const cb = content(c);
          let d = cb;
          if (s.objectFit === 'contain') {
            const sc = Math.min(cb.w / c.naturalWidth, cb.h / c.naturalHeight);
            const w = c.naturalWidth * sc, h = c.naturalHeight * sc;
            const [px, py] = s.objectPosition.split(' ').map((v) => parseFloat(v) / 100);
            d = {x: cb.x + (cb.w - w) * px, y: cb.y + (cb.h - h) * py, w, h};
          }
          items.push({type: 'img', box: d, src: c.src, alt: c.alt});
          continue;
        }
        if (!isInline(c) && hasText(c)) items.push(textBlock(c));
        visit(c);
      }
    })(sec);
    return {bg: cs(sec).backgroundColor, items};
  });
  // charts: transparent PNG fallback (2x) next to the SVG source
  await p.addStyleTag({content: 'html,body,#stage,section.slide{background:transparent!important}'});
  for (const it of data.items.filter((i) => i.type === 'svg')) {
    const base = `s${String(k).padStart(2, '0')}_${it.xid}`;
    await p.locator(`[data-xid="${it.xid}"]`).screenshot({path: path.join(out, base + '.png'), omitBackground: true});
    fs.writeFileSync(path.join(out, base + '.svg'), it.svg.replace(/ data-xid="\d+"/, ''));
    it.png = base + '.png'; it.svgfile = base + '.svg'; delete it.svg;
  }
  for (const it of data.items.filter((i) => i.type === 'img')) it.src = fileURLToPath(it.src);
  slides.push(data);
}
await b.close();
fs.writeFileSync(path.join(out, 'layout.json'), JSON.stringify(slides, null, 1));
console.log(`extracted ${slides.length} slides, ${slides.reduce((a, s) => a + s.items.length, 0)} items`);
