"""Attach music and sound effects to narration words in src/timeline.json."""
import json, re
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "src/timeline.json"
tl = json.loads(P.read_text())
sc = {s["id"]: s for s in tl["scenes"]}
norm = lambda w: re.sub(r"[^a-z0-9.%-]", "", w.lower()).rstrip(".")

def cue(sid, word, n=1):
    seen = 0
    for w in sc[sid]["words"]:
        if norm(w["w"]) == norm(word):
            seen += 1
            if seen == n: return sc[sid]["from"] + w["t"]
    raise KeyError(f"{sid}:{word}#{n}")

def at(sid, frame): return sc[sid]["from"] + frame

sfx = []
# vol is a relative level: 0.3 sits about 8 dB under the -16 LUFS voice; files are normalised to -14 LUFS.
def add(f, name, vol):
    target = -24 + 20 * __import__("math").log10(vol / 0.3)
    sfx.append({"file": f"audio/sfx_n/{name}.mp3", "at": max(0, int(f)), "vol": round(min(1.0, 10 ** ((target + 14) / 20)), 3)})

# S01 cold open: monitor, heartbeat on the ECG R-peaks, a tick per second
add(at("S01", 12), "monitor_beep", 0.3)
for k in range(8): add(at("S01", 33 + 37.66 * k), "heartbeat", 0.9)
for s in range(1, 11): add(at("S01", 24 + 30 * s), "clock_tick", 0.22)
add(cue("S01", "newborn") - 14, "whoosh_soft", 0.35)
add(cue("S01", "sedated") - 14, "whoosh_soft", 0.3)
add(cue("S01", "bodies") - 16, "whoosh_soft", 0.3)
for w in ["brain", "heart", "skin"]: add(cue("S01", w) - 3, "bass_pulse", 0.32)
add(cue("S01", "So") - 8, "whoosh_fast", 0.25)
add(cue("S02", "Ten") - 120, "riser", 0.45)
add(cue("S02", "Ten") - 3, "impact", 0.6)
# S03-S06
add(cue("S03", "Do") - 8, "whoosh_fast", 0.3)
for w in ["Which", "Are", "how"]: add(cue("S03", w) - 4, "ui_tick", 0.35)
for w in ["314", "22,974", "84"]: add(cue("S04", w) - 5, "ui_tick", 0.35)
add(cue("S04", "62") - 4, "data_blips", 0.18)
add(cue("S04", "After") - 12, "whoosh_soft", 0.3)
add(cue("S04", "one") - 4, "click_lock", 0.4)
add(at("S05", 6), "notify", 0.35)
add(cue("S05", "Aurélien") - 6, "notify", 0.4)
add(cue("S05", "Without") - 8, "bass_pulse", 0.4)
add(cue("S05", "checked") - 10, "whoosh_soft", 0.3)
add(cue("S05", "89") - 4, "shimmer", 0.3)
add(cue("S06", "one-second") - 6, "whoosh_fast", 0.25)
for w in ["three-second", "drop"]: add(cue("S06", w) - 4, "ui_tick", 0.3)
add(cue("S06", "delineate") - 6, "whoosh_soft", 0.3)
add(cue("S06", "Ashley") - 6, "whoosh_soft", 0.3)
add(cue("S06", "284") - 8, "click_lock", 0.4)
add(cue("S06", "every", 2) - 6, "data_blips", 0.18)
# S07 cascade
add(at("S07", 4), "whoosh_soft", 0.35)
add(cue("S07", "brain") - 3, "bass_pulse", 0.35)
add(cue("S07", "heart") - 3, "heartbeat", 0.45)
add(cue("S07", "breathing") - 6, "breath_in", 0.3)
add(cue("S07", "Sweat") - 4, "shimmer", 0.25)
add(cue("S07", "control") - 10, "whoosh_soft", 0.3)
for w in ["cardiac", "sweating", "Alpha"]: add(cue("S07", w) + 2, "click_lock", 0.35)
# S08 heart
add(at("S08", 6), "heartbeat", 0.5); add(at("S08", 46), "heartbeat", 0.45)
add(cue("S08", "97") - 8, "glitch", 0.4)
add(cue("S08", "corrected") - 4, "flip", 0.45)
add(cue("S08", "twelve") - 10, "data_blips", 0.18)
add(cue("S08", "One") - 4, "click_lock", 0.4)
add(cue("S08", "milliseconds") - 30, "heartbeat", 0.4)
add(cue("S08", "PR") - 4, "ui_tick", 0.3)
add(cue("S08", "adjusted") - 2, "whoosh_fast", 0.25)
add(cue("S08", "Over") - 6, "bass_pulse", 0.4)
# S09 emotions
add(at("S09", 4), "whoosh_soft", 0.35)
for w in ["Fear", "Disgust", "Sadness"]: add(cue("S09", w) - 4, "ui_tick", 0.3)
add(cue("S09", "But") - 6, "particles", 0.35)
add(cue("S09", "t-SNE") - 8, "particles", 0.3)
add(cue("S09", "15") - 6, "click_lock", 0.35)
add(cue("S09", "differences") - 10, "whoosh_soft", 0.3)
# S10 models
add(at("S10", 4), "whoosh_soft", 0.35)
add(cue("S10", "228") - 8, "ui_tick", 0.3)
add(cue("S10", "compared") - 6, "data_blips", 0.2)
add(cue("S10", "deep") - 6, "whoosh_fast", 0.25)
add(cue("S10", "best") - 6, "shimmer", 0.3)
add(cue("S10", "0.57") - 6, "click_lock", 0.4)
# S11 trying to break it
add(cue("S11", "break") - 2, "glitch", 0.4)
add(cue("S11", "Making") - 6, "data_blips", 0.18)
for w in ["signal", "trial's", "shuffled"]: add(cue("S11", w) + 4, "stamp", 0.45)
add(cue("S11", "Scrambling") - 10, "whoosh_soft", 0.3)
for w in ["Nine", "heart"]: add(cue("S11", w) - 6, "ui_tick", 0.3)
add(cue("S11", "Removing") - 8, "click_lock", 0.35)
# S12 why simple wins
add(cue("S12", "additive") - 10, "whoosh_fast", 0.25)
add(cue("S12", "noise") - 8, "particles", 0.25)
add(cue("S12", "one", 2) - 10, "ui_tick", 0.3)
add(cue("S12", "Sensors") - 8, "whoosh_soft", 0.3)
add(cue("S12", "retraining") - 6, "click_lock", 0.3)
# S13 clocks
for s in range(0, 8): add(at("S13", 20 + 30 * s), "clock_tick", 0.18)
add(cue("S13", "orienting") - 30, "whoosh_soft", 0.3)
add(cue("S13", "short", 2) - 6, "heartbeat", 0.4)
add(cue("S13", "Time") - 8, "whoosh_soft", 0.3)
add(cue("S13", "0.68") - 4, "shimmer", 0.3)
# S14 pediatric
add(cue("S14", "two") - 10, "whoosh_soft", 0.3)
add(cue("S14", "Current") - 8, "monitor_beep", 0.3)
add(cue("S14", "Our") - 8, "whoosh_soft", 0.3)
add(cue("S14", "control") - 10, "shimmer", 0.25)
# S15 journey
add(cue("S15", "What") - 8, "whoosh_soft", 0.3)
add(cue("S15", "encoder") - 6, "glitch", 0.25)
add(cue("S15", "took") - 10, "whoosh_soft", 0.3)
add(cue("S15", "AI") - 8, "whoosh_soft", 0.3)
add(cue("S15", "centering") - 30, "typing", 0.3)
add(cue("S15", "test") - 4, "glitch", 0.25)
add(cue("S15", "biggest") - 10, "bass_pulse", 0.4)
add(cue("S15", "four") - 10, "whoosh_fast", 0.3)
for w in ["continuous", "change", "draft"]: add(cue("S15", w) - 8, "ui_tick", 0.3)
# S16 outro: one last heartbeat while the screen fades
add(cue("S16", "We") - 8, "whoosh_soft", 0.3)
add(cue("S16", "Thank") + 50, "heartbeat", 0.45)
add(cue("S16", "Thank") + 90, "monitor_beep", 0.25)

tl["sfx"] = sorted(sfx, key=lambda x: x["at"])
tl["music"] = [{"file": "audio/music/score.mp3", "from": 0, "vol": 0.55}]
P.write_text(json.dumps(tl, indent=1))
print(len(sfx), "sfx placed")
