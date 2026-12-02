"""Fail if a scene asks for a narration word that does not exist (useCue would silently return 0)."""
import json, re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]
tl = {s["id"]: s for s in json.loads((R / "src/timeline.json").read_text())["scenes"]}
norm = lambda w: re.sub(r"[^a-z0-9.%-]", "", w.lower()).rstrip(".")
bad = 0
for f in sorted((R / "src/scenes").glob("*.tsx")):
    src = f.read_text()
    for m in re.finditer(r"export const (S\d\d)", src):
        sid = m.group(1)
        end = src.find("export const S", m.end())
        body = src[m.end(): end if end > 0 else len(src)]
        words = [norm(w["w"]) for w in tl[sid]["words"]]
        for c in re.finditer(r"cue\('([^']+)'(?:,\s*(\d))?\)|cue\(\"([^\"]+)\"(?:,\s*(\d))?\)", body):
            w = c.group(1) or c.group(3); n = int(c.group(2) or c.group(4) or 1)
            if words.count(norm(w)) < n: print(f"{sid}: cue('{w}', {n}) missing"); bad += 1
# Cues passed through helper props (cue(e.n), cue(s.cue), cue(w)) are checked by hand.
print("missing:", bad); sys.exit(1 if bad else 0)
