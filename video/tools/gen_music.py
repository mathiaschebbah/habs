"""Compose the score with the ElevenLabs Music API; sections follow scene boundaries."""
import json, os, sys, urllib.request, urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
tl = json.loads((ROOT / "src/timeline.json").read_text())
at = {s["id"]: s["from"] / 30 for s in tl["scenes"]}
end = tl["total"] / 30
# (start scene, name, styles)
plan = [
    ("S01", "Cold open", ["dark minimal ambient", "low sustained drone", "sparse sub-bass pulse like a slow heartbeat", "tension", "no drums"]),
    ("S02", "Title", ["cinematic impact on the downbeat", "warm wide analog synth pads bloom", "hopeful", "slow"]),
    ("S03", "Curiosity", ["minimal electronic", "soft plucked synth arpeggio", "light clean percussion", "curious documentary underscore", "100 bpm"]),
    ("S07", "Cascade", ["pulsing rhythmic electronic", "ticking hi-hats", "driving bass pulse", "forward motion", "100 bpm"]),
    ("S09", "Suspended", ["ethereal airy pads", "glassy textures", "suspended", "drums drop out"]),
    ("S10", "Testing", ["focused analytical electronic", "steady beat", "subtle tension", "arpeggiated synth", "100 bpm"]),
    ("S13", "Two clocks", ["slow reflective", "deep warm pads", "sparse piano notes", "half time"]),
    ("S14", "Newborn", ["tender felt piano", "soft strings", "emotional and gentle", "no drums"]),
    ("S15", "Journey", ["hopeful building electronic", "warm pads", "light rhythm returns", "uplifting"]),
    ("S16", "Resolve", ["uplifting final swell", "warm resolution", "clean ending that rings out and fades to silence"]),
]
sections = []
for i, (sid, name, styles) in enumerate(plan):
    a = at[sid]; b = at[plan[i + 1][0]] if i + 1 < len(plan) else end
    n = int((b - a) // 110) + 1  # sections are capped at 120 s
    for k in range(n):
        ms = round((b - a) / n * 1000)
        sections.append({"section_name": f"{name} {k+1}" if n > 1 else name, "positive_local_styles": styles,
                         "negative_local_styles": ["vocals", "lyrics"], "duration_ms": ms, "lines": []})
drift = round(end * 1000) - sum(s["duration_ms"] for s in sections)
sections[-1]["duration_ms"] += drift
body = {"model_id": os.environ.get("MUSIC_MODEL", "music_v1"),
        "composition_plan": {"positive_global_styles": ["cinematic science documentary score", "modern electronic with organic textures",
                                                         "instrumental", "high production quality", "subtle under narration"],
                             "negative_global_styles": ["vocals", "singing", "lyrics", "EDM drops", "aggressive distortion"],
                             "sections": sections}}
print(len(sections), "sections", sum(s["duration_ms"] for s in sections) / 1000, "s")
req = urllib.request.Request("https://api.elevenlabs.io/v1/music?output_format=mp3_44100_192", data=json.dumps(body).encode(),
                             headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"], "Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=1200) as r:
        (ROOT / "public/audio/music/score.mp3").write_bytes(r.read())
        print("ok", dict(r.headers).get("x-character-count") or "")
except urllib.error.HTTPError as e:
    print("HTTP", e.code, e.read()[:800].decode())
