// node tools/render.mjs [slideNumbers...]  -> render/sNN.png (static, all fragments) and, with no args, render/deck.pdf
import {chromium} from 'playwright-core';
import path from 'node:path';
import fs from 'node:fs';

const root = path.resolve(import.meta.dirname, '..');
const exe = `${process.env.HOME}/Library/Caches/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-mac-arm64/chrome-headless-shell`;
const url = 'file://' + path.join(root, 'index.html');
const b = await chromium.launch({executablePath: exe});
const p = await b.newPage({viewport: {width: 1920, height: 1080}, deviceScaleFactor: Number(process.env.SCALE || 1)});
await p.goto(url + '?static&slide=1');
const n = await p.$$eval('section.slide', (s) => s.length);
const want = process.argv.slice(2).map(Number);
fs.mkdirSync(path.join(root, 'render'), {recursive: true});
for (let k = 1; k <= n; k++) {
  if (want.length && !want.includes(k)) continue;
  await p.goto(`${url}?static&slide=${k}`);
  await p.evaluate(() => document.fonts.ready);
  await p.waitForTimeout(150);
  await p.screenshot({path: path.join(root, 'render', `s${String(k).padStart(2, '0')}.png`)});
}
if (!want.length) {
  await p.goto(url + '?print');
  await p.evaluate(() => document.fonts.ready);
  await p.pdf({path: path.join(root, 'render', 'deck.pdf'), width: '1920px', height: '1080px', printBackground: true, preferCSSPageSize: true});
}
await b.close();
console.log(`rendered ${want.length || n} slides`);
