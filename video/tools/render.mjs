// node tools/render.mjs <output> ; env: FRAMES="a-b", CONC=8, GL=angle, MUTED=1, CODEC=h264|wav
import {bundle} from '@remotion/bundler';
import {renderMedia, selectComposition} from '@remotion/renderer';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const out = path.resolve(process.argv[2]);
const e = process.env;
const serveUrl = e.BUNDLE ?? await bundle({entryPoint: path.join(root, 'src/index.ts')});
const composition = await selectComposition({serveUrl, id: 'Main', chromiumOptions: {gl: e.GL ?? null}});
const t0 = Date.now();
const frameRange = e.FRAMES ? e.FRAMES.split('-').map(Number) : null;
let last = -1;
await renderMedia({
  serveUrl, composition, outputLocation: out, codec: e.CODEC ?? 'h264', crf: 18, audioCodec: 'aac', audioBitrate: '320k',
  muted: e.MUTED === '1', frameRange, concurrency: Number(e.CONC ?? 8), timeoutInMilliseconds: 120000,
  chromiumOptions: {gl: e.GL ?? null}, hardwareAcceleration: 'if-possible',
  onProgress: ({progress, renderedFrames}) => { const p = Math.floor(progress * 10); if (p !== last) { last = p; console.log(`${(progress * 100).toFixed(0)}% ${renderedFrames} frames ${((Date.now() - t0) / 1000).toFixed(0)}s`); } },
});
console.log('done', out, `${((Date.now() - t0) / 1000).toFixed(0)}s`);
