// Render review stills: node tools/stills.mjs <outdir> [frame ...]; default = two per scene.
import {bundle} from '@remotion/bundler';
import {renderStill, selectComposition} from '@remotion/renderer';
import fs from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const out = process.argv[2] ?? path.join(root, 'review');
fs.mkdirSync(out, {recursive: true});
const tl = JSON.parse(fs.readFileSync(path.join(root, 'src/timeline.json'), 'utf8'));
let frames = process.argv.slice(3).map(Number);
if (!frames.length) frames = tl.scenes.flatMap((s) => [Math.round(s.from + s.dur * 0.4), Math.round(s.from + s.dur * 0.85)]);
const serveUrl = await bundle({entryPoint: path.join(root, 'src/index.ts')});
const composition = await selectComposition({serveUrl, id: 'Main'});
for (const frame of frames) {
  const file = path.join(out, `f${String(frame).padStart(5, '0')}.jpg`);
  await renderStill({serveUrl, composition, frame, output: file, imageFormat: 'jpeg', jpegQuality: 80, scale: 0.5});
  console.log(file);
}
