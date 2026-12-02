"""Generate sound effects with the ElevenLabs sound-generation API (skips existing files)."""
import json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "public/audio/sfx"
SFX = {
    "heartbeat": ("A single deep human heartbeat, lub-dub, close and cinematic, low frequency, dry", 1.4),
    "monitor_beep": ("A single clean hospital patient monitor beep, soft, quiet room", 0.8),
    "clock_tick": ("A single crisp mechanical clock tick, close, dry", 0.6),
    "riser": ("Cinematic tension riser, swelling dark synth and reversed cymbal building to a peak", 4.0),
    "impact": ("Deep cinematic trailer impact boom with sub bass drop and a long dark reverb tail", 4.0),
    "whoosh_soft": ("Soft airy whoosh transition, smooth, motion graphics", 1.2),
    "whoosh_fast": ("Fast clean digital swoosh, motion graphics transition", 0.8),
    "ui_tick": ("Subtle soft digital interface tick, clean, minimal", 0.6),
    "data_blips": ("Gentle sci-fi data processing blips and soft beeps, interface, calm", 3.0),
    "glitch": ("Short digital glitch stutter with a bit-crushed buzz", 0.9),
    "stamp": ("Heavy rubber stamp thud on paper, single hit", 0.8),
    "shimmer": ("Soft magical shimmer sparkle reveal, airy, bright", 2.0),
    "typing": ("Fast laptop keyboard typing, short burst, close", 2.5),
    "notify": ("Soft modern message notification pop, two-tone", 0.8),
    "particles": ("Granular particles swirling and dispersing, airy digital texture", 3.0),
    "bass_pulse": ("Single deep sub bass pulse, warm, cinematic", 1.5),
    "flip": ("Quick mechanical flip and snap, a panel rotating into place", 0.7),
    "breath_in": ("Calm slow human inhale through the nose, close", 2.0),
    "swell": ("Warm orchestral string swell rising softly, emotional, ending gently", 5.0),
    "click_lock": ("Satisfying soft click of something locking into place", 0.6),
}
key = os.environ["ELEVENLABS_API_KEY"]

def gen(item):
    name, (text, d) = item
    out = OUT / f"{name}.mp3"
    if out.exists(): return f"{name} cached"
    body = {"text": text, "duration_seconds": d, "prompt_influence": 0.6}
    req = urllib.request.Request("https://api.elevenlabs.io/v1/sound-generation?output_format=mp3_44100_192",
                                 data=json.dumps(body).encode(), headers={"xi-api-key": key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r: out.write_bytes(r.read())
    return f"{name} ok"

with ThreadPoolExecutor(5) as ex:
    for r in ex.map(gen, SFX.items()): print(r)
