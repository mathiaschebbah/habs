"""Narrate each scene with ElevenLabs (cached by text hash), then write src/timeline.json.

Scene length = lead + voice + tail. Extra frames needed to reach exactly TOTAL are given to
scenes listed in `stretch` (music-only beats), so the video is 10:00 sharp.
"""
import hashlib, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FPS, TOTAL = 30, 18000
VOICE, MODEL, SPEED = "JBFqnCBsd6RMkjVDRZzb", "eleven_v4", 1.05  # speed is ignored by v4; kept for cache keys
TEMPO = float(os.environ.get("VO_TEMPO", "1.06"))  # pitch-preserving time-stretch applied locally
spec = json.loads((ROOT / "script.json").read_text())
vo_dir = ROOT / "public/audio/vo"; vo_dir.mkdir(parents=True, exist_ok=True)

def dur(p): return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)]))

scenes = []
for s in spec["scenes"]:
    h = hashlib.sha1(f"{VOICE}|{MODEL}|{SPEED}|{s['text']}".encode()).hexdigest()[:10]
    stem = vo_dir / f"{s['id']}_{h}"
    if not stem.with_suffix(".mp3").exists():
        subprocess.run([sys.executable, str(ROOT / "tools/tts.py"), VOICE, str(stem), s["text"], MODEL, str(SPEED)], check=True)
    fast = stem.with_name(f"{stem.name}_t{int(TEMPO*100)}.mp3")
    if not fast.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(stem.with_suffix(".mp3")), "-af",
                        f"rubberband=tempo={TEMPO}:pitchq=quality:formant=preserved", "-b:a", "192k", str(fast)], check=True)
    norm = fast.with_name(fast.stem + "_n.mp3")
    if not norm.exists():  # two-pass linear loudness normalisation to -16 LUFS, -1.5 dBTP
        m = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(fast), "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
                           capture_output=True, text=True).stderr
        j = json.loads(m[m.rindex("{"):m.rindex("}") + 1])
        af = (f"loudnorm=I=-16:TP=-1.5:LRA=11:measured_I={j['input_i']}:measured_TP={j['input_tp']}:"
              f"measured_LRA={j['input_lra']}:measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(fast), "-af", af, "-ar", "44100", "-b:a", "192k", str(norm)], check=True)
    fast = norm
    al = json.loads(stem.with_suffix(".json").read_text())
    al = {k: ([x / TEMPO for x in v] if k != "characters" else v) for k, v in al.items()}
    chars, st, en = al["characters"], al["character_start_times_seconds"], al["character_end_times_seconds"]
    words, cur, t0, t1 = [], "", None, None
    for c, a, b in zip(chars + [" "], st + [0], en + [0]):
        if c.isspace():
            if cur: words.append({"w": cur, "t": t0, "e": t1})
            cur, t0 = "", None
        else:
            cur += c; t0 = a if t0 is None else t0; t1 = b
    scenes.append({"id": s["id"], "lead": s.get("lead", 0.5), "tail": s.get("tail", 0.7),
                   "vo_len": dur(fast), "file": f"audio/vo/{fast.name}", "words": words})

base = sum(round((s["lead"] + s["vo_len"] + s["tail"]) * FPS) for s in scenes)
extra = TOTAL - base
stretch = spec.get("stretch", {})
print(f"voice {sum(s['vo_len'] for s in scenes):.1f}s, base {base/FPS:.1f}s, extra {extra/FPS:.1f}s")
if extra < 0: sys.exit(f"Too long by {-extra/FPS:.1f}s: cut text or raise VO_SPEED")
wsum = sum(stretch.values())
out, t = [], 0
given = 0
for i, s in enumerate(scenes):
    add_lead = round(extra * stretch.get(s["id"] + ":lead", 0) / wsum) if wsum else 0
    add_tail = round(extra * stretch.get(s["id"] + ":tail", 0) / wsum) if wsum else 0
    given += add_lead + add_tail
    lead = round(s["lead"] * FPS) + add_lead
    d = lead + round(s["vo_len"] * FPS) + round(s["tail"] * FPS) + add_tail
    out.append({"id": s["id"], "from": t, "dur": d, "vo": {"file": s["file"], "from": lead},
                "words": [{"w": w["w"], "t": lead + round(w["t"] * FPS), "e": lead + round(w["e"] * FPS)} for w in s["words"]]})
    t += d
out[-1]["dur"] += TOTAL - t  # absorb rounding
assert sum(s["dur"] for s in out) == TOTAL
prev = json.loads((ROOT / "src/timeline.json").read_text()) if (ROOT / "src/timeline.json").exists() else {}
json.dump({"total": TOTAL, "scenes": out, "music": prev.get("music", []), "sfx": prev.get("sfx", [])},
          open(ROOT / "src/timeline.json", "w"), indent=1)
for s in out: print(f"{s['id']:4s} from {s['from']/FPS:6.1f}s dur {s['dur']/FPS:5.1f}s")
