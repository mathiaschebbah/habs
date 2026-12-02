# Ten seconds · Team 12 presentation video

Remotion project for the 10-minute English video. The rendered file is not versioned (157 MB, over GitHub's 100 MB limit) and this folder is left out of `habs submit` archives. `npm install` restores the dependencies. Narration, music and sound effects come from ElevenLabs; charts read the real results through `tools/extract_data.py`.

1. Edit the narration in `script.json` (`script.md` is the readable copy with timecodes). `python3 tools/extract_data.py` refreshes the chart data from `../results`.
2. Rebuild voice and timeline (exactly 18,000 frames at 30 fps): `python3 tools/build_vo.py`, then `python3 tools/place_audio.py` and `python3 tools/check_cues.py`. Needs `ELEVENLABS_API_KEY`; unchanged scenes reuse their cached audio.
3. Preview: `npx remotion studio src/index.ts`. Review stills: `node tools/stills.mjs review`.
4. Render (about 5 minutes with `GL=angle`): `CONC=8 GL=angle node tools/render.mjs ../out/video/ten_seconds_team12_en_raw.mp4`, master the audio to -16 LUFS with ffmpeg `loudnorm`, then check it with `tools/qa.sh <video> <dir>`.
