"""Build index.html (15 slides + Q&A backups), speaker_script.md and render/notes.json.
Charts are drawn from ../video/src/data.json, the same numbers as the paper.
Grid (see deck.css): content box x 160..1760, y 128..952; 12 columns of 104 + 32 gutters.
No eyebrow labels, rules or boxes: only text, numbers and visualizations."""
import html
import json
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT.parent / "video/src/data.json").read_text())
C = dict(plum="#701034", magenta="#E0336F", brain="#E0336F", heart="#701034", breath="#C98A1B", sweat="#1F8A84",
         ink="#1E0E14", grey="#6E6166", mute="#8E8187", hair="#EBE1E5", tint="#F7F1F3", pink="#F06A98", chance="#B7AAB0",
         breath_txt="#9A6A12")
SPAN = {k: k * 104 + (k - 1) * 32 for k in range(1, 13)}  # width of k grid columns
SLIDES = []


def slide(sid, body, speaker, secs, title, notes, dark=False, backup=False, q=None):
    SLIDES.append(dict(sid=sid, body=body, speaker=speaker, secs=secs, title=title, notes=notes, dark=dark, backup=backup, q=q))


def head(text):
    return f'<h2 class="head rise">{text}</h2>'


def key(name, col, shape="sw"):
    return f'<span class="key"><span class="{shape}" style="background:{col};"></span>{name}</span>'


def keys(*items, shape="sw"):
    return '<div class="row gap32">' + "".join(key(n, c, shape) for n, c in items) + "</div>"


def two(left, right, wide=False):
    """Visual centred on columns 1-7 (or 1-8 when wide), text on columns 9-12."""
    return (f'<div class="g fill">{left.format(c=("c8" if wide else "c7") + " ctr")}'
            f'{"" if wide else "<div class=c1></div>"}<div class="c4 stack gap48">{right}</div></div>')


def block(lab, body, f=None, d=None):
    attr = f' class="stack gap16 f" data-f="{f}"' if f else (f' class="stack gap16 rise" style="--d:{d};"' if d else ' class="stack gap16"')
    return f'<div{attr}><p class="lab">{lab}</p>{body}</div>'


def smooth_path(pts):
    """Catmull-Rom through points, as an SVG cubic path."""
    d = f"M{pts[0][0]:.1f},{pts[0][1]:.1f}"
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, len(pts) - 1)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}"
    return d


def svg(w, h, inner, label=""):
    aria = f' aria-label="{html.escape(label)}"' if label else ""
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Inter, Arial, sans-serif"{aria}>{inner}</svg>'


def text(x, y, s, size=22, col=C["grey"], anchor="start", weight=400):
    return f'<text x="{x:.0f}" y="{y:.0f}" font-size="{size}" font-weight="{weight}" fill="{col}" text-anchor="{anchor}">{html.escape(s)}</text>'


def spread(ys, gap=28):
    """Push label y positions apart so none is closer than gap, keeping their order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return out


# ---------- illustrative drawings (schematic, not data) ----------
def synth(kind, n, seed=1, period=70):
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        t = i / n
        if kind == "ecg":
            u = (i % period) / period
            v = 1.0 * math.exp(-((u - .32) ** 2) / .00012) - .25 * math.exp(-((u - .35) ** 2) / .0001) \
                + .12 * math.exp(-((u - .18) ** 2) / .0012) + .25 * math.exp(-((u - .58) ** 2) / .004)
        elif kind == "eeg":
            v = .3 * math.sin(i / 3.1) + .2 * math.sin(i / 1.7 + 1) + (rnd.random() - .5) * .6 + .35 * math.sin(i / 11)
        elif kind == "breath":
            v = .8 * math.sin(t * math.pi * 2 * 3.2)
        else:
            v = (1 - math.exp(-(t - .45) * 8)) * 1.1 - .4 if t > .45 else -.4 + .02 * math.sin(i / 8)
        out.append(v)
    return out


def traces(w, lane, colors, dur=10):
    rows = []
    for k, (kind, col) in enumerate(zip(["eeg", "ecg", "breath", "eda"], colors)):
        ys = synth(kind, 280, seed=k + 3)
        amp = lane * (.28 if kind != "ecg" else .36)
        y0 = k * lane + lane / 2
        pts = " ".join(f"{i / 279 * w:.1f},{y0 - y * amp:.1f}" for i, y in enumerate(ys))
        rows.append(f'<polyline class="d" style="--d:{k}; animation-duration:{dur}s; animation-timing-function:linear; animation-delay:.32s" '
                    f'points="{pts}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
    return svg(w, lane * 4, "".join(rows))


def trial_svg(W=SPAN[7], H=456):
    """One trial, schematic: four signals during the 10-second clip, then the rating screen."""
    t0, t1, r0, lane, top = 248, 640, 704, 88, 56
    g = [text((t0 + t1) / 2, 24, "Video clip, 10 s", 20, C["mute"], "middle", 600), text(r0, 24, "Then a rating", 20, C["mute"], "start", 600)]
    for x in (t0, t1):
        g.append(f'<line x1="{x}" x2="{x}" y1="{top - 8}" y2="{top + 4 * lane}" stroke="{C["hair"]}" stroke-width="2"/>')
    sensors = [("eeg", "EEG, 62 channels", C["brain"], C["brain"]), ("ecg", "Heart (ECG)", C["heart"], C["heart"]),
               ("eda", "Skin conductance", C["sweat"], C["sweat"]), ("breath", "Breathing", C["breath"], C["breath_txt"])]
    for k, (kind, name, col, tcol) in enumerate(sensors):
        yc = top + k * lane + lane / 2
        ys = synth(kind, 240, seed=k + 3, period=22)
        amp = 34 if kind == "ecg" else 26
        pts = " ".join(f"{t0 + 8 + i / 239 * (t1 - t0 - 16):.1f},{yc - y * amp:.1f}" for i, y in enumerate(ys))
        g.append(text(0, yc + 8, name, 22, tcol, "start", 500))
        g.append(f'<polyline class="d" style="--d:{k}" points="{pts}" fill="none" stroke="{col}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')
    for k, (name, pick) in enumerate([("Valence", 3), ("Arousal", 7)]):
        y = top + 40 + k * 112
        g.append(text(r0, y, name, 22, C["ink"], "start", 500))
        for j in range(9):
            on = j + 1 == pick
            g.append(f'<circle cx="{r0 + 8 + j * 24}" cy="{y + 32}" r="7" fill="{C["magenta"] if on else "none"}" stroke="{C["magenta"] if on else "#CDBFC5"}" stroke-width="2"/>')
        g.append(text(r0, y + 72, "1 to 9", 20, C["mute"]))
    y = top + 40 + 2 * 112
    g.append(text(r0, y, "Emotions, ranked", 22, C["ink"], "start", 500) + text(r0, y + 32, "1. fear  2. disgust  3. …", 20, C["grey"]))
    for x, s in [(t0, "0 s"), ((t0 + t1) / 2, "5 s"), (t1, "10 s")]:
        g.append(text(x, H - 8, s, 20, C["mute"], "middle"))
    return svg(W, H, "".join(g), "One trial: EEG, ECG, skin conductance and breathing during a 10-second clip, then a valence, arousal and emotion rating")


def stack_svg(W=SPAN[7], H=480):
    """The six model families, each scored on its own, standardized, then averaged with equal weights."""
    fams = [("Body physiology", "heart, skin and breathing features", C["sweat"]),
            ("EEG features", "hand-built, with cross-modal terms", C["brain"]),
            ("Frozen EEG foundation models", "REVE, EEGPT, CBraMod, LaBraM", C["brain"]),
            ("Riemannian geometry", "EEG covariance, causal", C["brain"]),
            ("Small EEG networks", "EEGNet, 2.9k parameters", C["brain"]),
            ("Raw multimodal network", "24k parameters", C["plum"])]
    row, xm, ym = 80, 560, 240
    g = []
    for k, (name, sub, col) in enumerate(fams):
        yc = k * row + 40
        g.append(text(0, yc - 4, name, 22, C["ink"], "start", 500) + text(0, yc + 24, sub, 20, C["mute"]))
        g.append(f'<path class="d" style="--d:{k * .4:.1f}" d="M456,{yc} C512,{yc} 512,{ym} {xm},{ym}" fill="none" stroke="{col}" stroke-width="2.5" opacity=".75"/>')
        g.append(f'<circle cx="456" cy="{yc}" r="6" fill="{col}"/>')
    g.append(f'<line x1="{xm}" x2="{W - 200}" y1="{ym}" y2="{ym}" stroke="{C["magenta"]}" stroke-width="3"/>')
    g.append(f'<circle cx="{xm}" cy="{ym}" r="12" fill="{C["magenta"]}"/><circle cx="{W - 200}" cy="{ym}" r="6" fill="{C["magenta"]}"/>')
    g.append(text((xm + W - 200) / 2, ym - 52, "standardize each,", 20, C["grey"], "middle") + text((xm + W - 200) / 2, ym - 24, "then average", 20, C["grey"], "middle"))
    g.append(text(W - 176, ym + 8, "Stress score", 22, C["ink"], "start", 500) + text(W - 176, ym + 36, "per trial", 20, C["mute"]))
    return svg(W, H, "".join(g), "Six model families feed one equal-weight average of their standardized scores")


# ---------- charts from the paper's numbers ----------
def cascade_chart(W=SPAN[8], H=528):
    t = D["cascade_t"]
    x0, x1, y0, y1 = 0, W - 16, 48, H - 48
    fx = lambda x: x0 + (x + 3) / 15 * (x1 - x0)
    fy = lambda y: y0 + (0.22 - y) / 0.38 * (y1 - y0)
    g = []
    for a, b, col, op in [(0, 1, C["brain"], .07), (1, 3, C["chance"], .14), (4, 10, C["sweat"], .07)]:
        g.append(f'<rect x="{fx(a):.0f}" y="{y0}" width="{fx(b) - fx(a):.0f}" height="{y1 - y0}" fill="{col}" opacity="{op}"/>')
    g.append(f'<line x1="{x0}" x2="{x1}" y1="{fy(0):.0f}" y2="{fy(0):.0f}" stroke="{C["mute"]}" stroke-dasharray="4 8" stroke-width="1.5"/>')
    for x in [0, 2, 4, 6, 8, 10]:
        g.append(text(fx(x), H - 8, f"{x} s", 20, C["mute"], "middle"))
    g.append(text(0, 24, "↑ higher under stress", 20, C["mute"]))
    for k, k2 in enumerate(["eeg_central_delta", "hr", "resp_amp", "sc"]):
        col = [C["brain"], C["heart"], C["breath"], C["sweat"]][k]
        pts = [(fx(x), fy(y)) for x, y in zip(t, D["cascade"][k2]["d"])]
        g.append(f'<path class="d" style="--d:{k}" d="{smooth_path(pts)}" fill="none" stroke="{col}" stroke-width="4" stroke-linecap="round"/>')
    return svg(W, H, "".join(g), "Stress versus calm effect size, second by second, for brain delta, heart rate, breathing depth and sweat")


def beat_zoom(W=SPAN[6], H=304):
    fx = lambda ms: 16 + ms / 40 * (W - 64)

    def beat(c, col, sw):
        pts = [(fx(i / 160 * 40), H - 48 - 208 * math.exp(-((i / 160 * 40 - c) ** 2) / (2 * 4.2 ** 2))) for i in range(161)]
        return f'<path class="d" d="{smooth_path(pts)}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round"/>'
    g = [f'<line x1="{fx(m):.0f}" x2="{fx(m):.0f}" y1="16" y2="{H - 48}" stroke="{C["hair"]}" stroke-width="2"/>' + text(fx(m), H - 8, f"{m} ms", 20, C["mute"], "start" if m == 0 else "middle") for m in [0, 10, 20, 30, 40]]
    g += [beat(17, C["chance"], 3), beat(22, C["magenta"], 4)]
    return svg(W, H, "".join(g), "Schematic zoom on one heartbeat peak: the stress beat arrives about 5 ms later than the calm beat")


def split_grid(cols=16, rows=10, cell=40, gap=8):
    g = []
    for r in range(rows):
        for c in range(cols):
            test, train = r >= 7 and c >= 12, r < 7 and c < 12
            col, op = (C["magenta"], 1) if test else (C["plum"], .82) if train else (C["hair"], 1)
            g.append(f'<rect x="{c * (cell + gap)}" y="{r * (cell + gap)}" width="{cell}" height="{cell}" rx="8" fill="{col}" opacity="{op}"/>')
    return svg(cols * (cell + gap) - gap, rows * (cell + gap) - gap, "".join(g),
               "People by video themes: a training block and a test block that share no people and no themes")


def model_bars(W=SPAN[7]):
    rows = [(m["name"], m["auc"], m["auc_ci"], "m") for m in D["models"]] + [(c["name"], c["auc"], c["auc_ci"], "c") for c in D["controls"]]
    rows = [("Ridge regression" if k == 0 else n, v, ci, kind) for k, (n, v, ci, kind) in enumerate(rows)]
    lab = 288
    fx = lambda v: lab + 32 + (v - 0.48) / 0.12 * (W - lab - 160)
    g, H = [], len(rows) * 56 + 88
    g.append(f'<line x1="{fx(.5):.0f}" x2="{fx(.5):.0f}" y1="0" y2="{H - 48}" stroke="{C["mute"]}" stroke-dasharray="4 8" stroke-width="1.5"/>')
    g.append(text(fx(.5), H - 8, "0.50 = chance", 20, C["mute"], "middle"))
    for k, (name, v, ci, kind) in enumerate(rows):
        y = k * 56 + (32 if kind == "c" else 0)
        best = k == 0
        col = C["magenta"] if best else C["plum"] if kind == "m" else C["chance"]
        op = 1 if (best or kind == "c") else .4
        g.append(text(lab, y + 32, name, 22, C["ink"] if best else C["grey"], "end", 600 if best else 400))
        g.append(f'<line x1="{fx(ci[0]):.0f}" x2="{fx(ci[1]):.0f}" y1="{y + 24}" y2="{y + 24}" stroke="{C["ink"]}" stroke-width="1.5" opacity=".3"/>')
        g.append(f'<rect x="{fx(.5):.0f}" y="{y + 12}" width="{max(fx(v) - fx(.5), 2):.0f}" height="24" rx="4" fill="{col}" opacity="{op}"/>')
        g.append(text(W, y + 32, f"{v:.2f}", 22, C["magenta"] if best else C["grey"], "end", 600 if best else 400))
    return svg(W, H, "".join(g), "ROC-AUC of six classic models and three negative controls")


def deep_dots(W=SPAN[7]):
    short = {"REVE fine-tuned + raw body encoders · 13.3M": "REVE fine-tuned, 13.3M", "REVE cross-modal JEPA + fine-tuning": "REVE JEPA, fine-tuned",
             "EEGPT fine-tuned · 12.8M": "EEGPT fine-tuned, 12.8M", "Multi-scale EEGNet · 2.9k params": "EEGNet, 2.9k parameters",
             "4 frozen EEG foundation models": "4 frozen foundation models", "100% raw-signal GPU ensemble": "Raw-signal ensemble"}
    rows = [(short.get(r["name"], r["name"]), r["v"], r["kind"]) for r in D["deep"]] + [("Stack of 6 families", D["stack"]["auc"], "stack")]
    lab = 336
    fx = lambda v: lab + 32 + (v - 0.50) / 0.13 * (W - lab - 128)
    H = len(rows) * 64 + 96
    ridge = D["stack"]["ridge"][0]
    g = [f'<line x1="{fx(v):.0f}" x2="{fx(v):.0f}" y1="40" y2="{H - 48}" stroke="{C["hair"]}" stroke-width="1.5"/>' for v in (.55, .60)]
    g += [f'<line x1="{fx(ridge):.0f}" x2="{fx(ridge):.0f}" y1="40" y2="{H - 48}" stroke="{C["mute"]}" stroke-dasharray="4 8" stroke-width="1.5"/>',
          text(fx(ridge), 24, "Ridge 0.57", 20, C["mute"], "middle", 600)]
    for v in [.50, .55, .60]:
        g.append(text(fx(v), H - 8, f"{v:.2f}", 20, C["mute"], "middle"))
    for k, (name, v, kind) in enumerate(rows):
        y = 72 + k * 64 + (24 if kind != "ft" else 0)
        col = {"ft": C["chance"], "eeg": C["plum"], "ens": C["plum"], "stack": C["magenta"]}[kind]
        g.append(text(lab, y + 8, name, 22, C["magenta"] if kind == "stack" else C["mute"] if kind == "ft" else C["ink"], "end", 600 if kind == "stack" else 400))
        g.append(f'<line x1="{fx(v[1]):.0f}" x2="{fx(v[2]):.0f}" y1="{y}" y2="{y}" stroke="{col}" stroke-width="2" opacity=".5"/>')
        g.append(f'<circle cx="{fx(v[0]):.0f}" cy="{y}" r="{10 if kind == "stack" else 8}" fill="{col}"/>')
        g.append(text(W, y + 8, f"{v[0]:.2f}", 22, C["magenta"] if kind == "stack" else C["mute"] if kind == "ft" else C["grey"], "end", 600 if kind == "stack" else 400))
    return svg(W, H, "".join(g), "Within-person ROC-AUC: heavy fine-tuning below Ridge, small and frozen models above, the stack at 0.61")


def monitoring_chart(W=SPAN[8], H=528):
    x0, x1, y0, y1 = 64, W - 272, 24, H - 48
    fx = lambda s: x0 + (s - 10) / 90 * (x1 - x0)
    fy = lambda v: y0 + (0.72 - v) / 0.22 * (y1 - y0)
    g = []
    for v in [.55, .60, .65, .70]:
        g.append(f'<line x1="{x0}" x2="{x1}" y1="{fy(v):.0f}" y2="{fy(v):.0f}" stroke="{C["hair"]}" stroke-width="1.5"/>' + text(x0 - 16, fy(v) + 7, f"{v:.2f}", 20, C["mute"], "end"))
    g.append(f'<line x1="{x0}" x2="{x1}" y1="{fy(.5):.0f}" y2="{fy(.5):.0f}" stroke="{C["mute"]}" stroke-dasharray="4 8" stroke-width="1.5"/>'
             + text(x0 - 16, fy(.5) + 7, "0.50", 20, C["mute"], "end") + text(x1, fy(.5) - 12, "chance", 20, C["mute"], "end"))
    for s in [10, 40, 70, 100]:
        g.append(text(fx(s), H - 8, f"{s} s", 20, C["mute"], "middle"))
    ends = []
    for k, (m, col, sw) in enumerate(zip(D["monitoring"], [C["chance"], C["chance"], C["magenta"]], [2, 2, 4])):
        pts = [(fx(s), fy(v)) for s, v in zip(m["t"], m["auc"])]
        g.append(f'<path class="d" style="--d:{k}" d="{smooth_path(pts)}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round"/>')
        ends.append(pts[-1][1])
    for y, lab, v, main_ in zip(spread(ends), ["Strong vs relaxed", "Threat vs calm", "Our label"], [m["auc"][-1] for m in D["monitoring"]], [0, 0, 1]):
        g.append(text(x1 + 24, y + 7, f"{lab}  {v:.2f}", 20, C["magenta"] if main_ else C["mute"], "start", 600 if main_ else 400))
    p0 = (fx(10), fy(D["monitoring"][2]["auc"][0]))
    g.append(f'<circle cx="{p0[0]:.0f}" cy="{p0[1]:.0f}" r="6" fill="{C["magenta"]}"/>' + text(p0[0] + 16, p0[1] + 32, "0.57", 20, C["magenta"], "start", 600))
    return svg(W, H, "".join(g), "ROC-AUC rises from 0.57 for one 10-second clip to about 0.68 to 0.70 when ten clips are combined")


def fingerprint():
    sens = [("EEG", C["brain"]), ("Heart", C["heart"]), ("Breath", C["breath_txt"]), ("Sweat", C["sweat"])]
    dot = [C["brain"], C["heart"], C["breath"], C["sweat"]]
    rows = [("Fear", [1, 1, 1, 1]), ("Disgust", [1, 1, 0, 0]), ("Anger", [1, 0, 0, 1]), ("Sadness", [0, 0, 0, 0])]
    head_ = '<div class="row" style="padding-left:192px;">' + "".join(f'<p class="lab" style="width:136px; text-align:center; color:{t};">{n}</p>' for n, t in sens) + "</div>"
    body = "".join('<div class="row mid" style="height:80px;">'
                   f'<p style="width:192px; color:var(--ink); font-weight:500;">{e}</p>'
                   + "".join(f'<div class="row center" style="width:136px;"><span class="{"yes" if v else "no"}" style="--c:{c};"></span></div>' for v, c in zip(vals, dot))
                   + "</div>" for e, vals in rows)
    legend = ('<div class="row gap32"><span class="key"><span class="yes" style="--c:var(--plum); margin-right:16px;"></span>clear change vs calm</span>'
              '<span class="key"><span class="no" style="margin-right:16px;"></span>no clear change</span></div>')
    return f'<div class="stack gap24" style="width:736px;">{head_}<div class="stack">{body}</div>{legend}</div>'


def names(col="#fff"):
    return '<div class="row gap48">' + "".join(f'<p style="color:{col}; font-weight:500;">{n}</p>' for n in ["Mathias Chebbah", "Aurélien Saint-Grégoire", "Ashley Russo"]) + "</div>"


# ---------- slides ----------
slide("cover", f"""
<div style="position:absolute; left:1248px; top:368px;">{traces(512, 80, [C['pink'], '#FFFFFF', '#F2B66B', '#5CC8BE'])}</div>
<div class="stack gap32" style="margin-top:208px; width:1056px;">
  <p class="cap rise">HABS Neuro-AI Hackathon 2026, grand final</p>
  <h1 class="rise" style="--d:1;">Detecting acute stress<br>from brain and body signals</h1>
  <p class="lead rise" style="--d:2; width:784px;">What ten seconds of EEG, heart, skin and breathing can show, and what they cannot.</p>
</div>
<div class="fill"></div>
<div class="stack gap8 rise" style="--d:3;">{names()}<p class="cap">Team 12, mentored by Andrew Jeyathasan</p></div>""", "Aurélien", 10, "Title",
      "Good afternoon. I am Aurélien, with Ashley and Mathias, Team 12. "
      "Our question: what can ten seconds of brain and body signals tell us about acute stress?", dark=True)

slide("problem", f"""
{head('Some patients <span class="m">cannot tell us</span> how they feel.')}
<div class="g fill">
  <div class="c4 stack gap16 rise" style="--d:1;"><img class="art" src="assets/img/line_incubator_crop.png" style="width:512px; height:352px; object-position:center;" alt="Newborn in an incubator"><p class="cap" style="text-align:center;">Newborns</p></div>
  <div class="c4 stack gap16 rise" style="--d:2;"><img class="art" src="assets/img/line_icu_crop.png" style="width:512px; height:352px; object-position:center;" alt="Sedated patient in intensive care"><p class="cap" style="text-align:center;">Sedated patients in intensive care</p></div>
  <div class="c4 stack gap24 rise" style="--d:3;">
    <p class="lead">They cannot report pain or distress.</p>
    <p>Their brain, heart, skin and breathing <span class="m">still respond.</span></p>
  </div>
</div>""",
      "Aurélien", 35, "The problem",
      "Some patients cannot tell us how they feel. A newborn. A sedated patient in intensive care. "
      "At the kick-off, HABS described measuring what can't be expressed as a major challenge in healthcare. "
      "These patients cannot speak, but their brain, heart, skin and breathing still respond. "
      "So the question is whether sensors can read that response, fast and reliably enough to help clinicians.")

qs = [("Q1", "Which organs respond, and when?"), ("Q2", "Are there distinct types of stress?"), ("Q3", "How well can a model detect it?")]
slide("question", f"""
{head('Can ten seconds of signals detect acute stress <span class="m">in someone new?</span>')}
<div class="g">
  {''.join(f'<div class="c4 stack gap16 rise" style="--d:{k + 1};"><p class="n s m">{n}</p><p style="color:var(--ink); font-weight:500;">{t}</p></div>' for k, (n, t) in enumerate(qs))}
</div>
<p class="lead f" style="margin-top:96px; width:1320px;"><b>Short answer:</b> on average, a clear and ordered response. For one person and one clip, detection stays modest: <span class="m">0.61 AUC</span> on unseen people and video themes, where 0.50 is chance.</p>""",
      "Aurélien", 35, "Our question",
      "We narrowed it to one question: can ten seconds of multimodal signals detect acute stress in someone the model has never seen? "
      "We split it into three: which organs respond and when, whether there are distinct types of stress, and how well a model can detect it. "
      "[click] Our short answer, up front: on average, the body responds clearly and in order. For one person and one clip, detection stays modest: 0.61 AUC, where 0.50 is chance.")

slide("data", f"""
{head('314 adults, 22,974 ten-second trials, <span class="m">four signals.</span>')}
{two('<div class="{c} stack gap24 rise" style="--d:1;">' + trial_svg() + '<p class="cap">One trial, schematic. These four colors mark the same signals in every chart.</p></div>',
  block("Our stress label", '<p class="lead">A clip rated clearly <b>unpleasant</b> and clearly <b>activating</b></p><p class="cap">valence ≤ 4 and arousal ≥ 6</p>', d=2)
  + '''<div class="row gap48 rise" style="--d:3;">
      <div class="stack gap8"><p class="n l m">24%</p><p class="cap">of trials</p></div>
      <div class="stack gap8"><p class="n l">89%</p><p class="cap">name a negative<br>emotion first</p></div>
    </div>''')}""", "Aurélien", 35, "Data",
      "HABS gave us 314 healthy adults watching short videos: almost 23,000 ten-second trials, with EEG, ECG, skin conductance and breathing. "
      "After each clip, people rated how unpleasant and how activated they felt, and ranked the emotions they felt. We call a trial stressful when it is clearly unpleasant and clearly activating: about one trial in four. "
      "We checked that label: in 89 percent of these trials, people named a negative emotion first. "
      "We left eye tracking out, because it was misaligned with the videos.")

steps = [("Under 1 second", "Brain", "slow delta waves rise", C["brain"]), ("1 to 3 seconds", "Heart and breathing", "the heart slows, breathing gets shallower", C["heart"]),
         ("4 to 10 seconds", "Skin", "sweat rises last", C["sweat"])]
slide("cascade", f"""
{head('On average, the body responds <span class="m">in a consistent order.</span>')}
{two('<div class="{c} stack gap24 rise" style="--d:1;">' + cascade_chart() + keys(("EEG delta", C['brain']), ("Heart rate", C['heart']), ("Breathing depth", C['breath']), ("Skin conductance", C['sweat'])) + '''
    <p class="cap">Stress vs calm, effect size per second from video onset</p></div>''',
  "".join(f'<div class="stack gap8 rise" style="--d:{k + 2};"><p class="lab" style="color:{c};">{t}</p><p style="color:var(--ink);"><b>{o}</b>: {d}</p></div>' for k, (t, o, d, c) in enumerate(steps))
  + '<p class="cap f" data-f="1">Calm viewers of the same clips show no clear change in heart or sweat. Their alpha waves drop too, which fits attention.</p>', wide=True)}""",
      "Aurélien", 45, "The body responds in order",
      "First finding: on average, the body responds in a consistent order. Within one second, slow delta waves rise in the brain. "
      "Between one and three seconds, the heart slows and breathing gets shallower. Sweat comes last, from four to ten seconds. "
      "[click] A control matters here. People who stayed calm during clips that distressed most viewers showed no clear change in heart or sweat, "
      "while their alpha waves dropped just as much. So alpha tracks attention, and the heart and skin follow what people report feeling.", q="Q1")

hrows = [("2", "m", "markers change", "RR interval and heart rate"), ("6", "", "stay flat", "PR segment, QRS, short-term HRV, T wave and others"),
         ("4", "", "follow heart rate only", "QT and R-T shift, corrected QT does not")]
slide("heart", f"""
{head('One cardiac change stands out: <span class="m">the heartbeat slows.</span>')}
{two('''<div class="{c} stack gap24 rise" style="--d:1;">
    <div class="row base gap24"><p class="n xl m">+5 ms</p><p class="cap" style="width:240px;">between two beats, stress vs calm</p></div>
    ''' + beat_zoom() + keys(("calm beat", C['chance']), ("stress beat", C['magenta'])) + '''
    <p class="cap">Schematic zoom on one peak</p>
  </div>''',
  "".join(f'<div class="row base gap32 f" data-f="{k + 1}"><p class="n s {cl}" style="width:72px;">{n}</p><div class="stack gap8"><p style="color:var(--ink);">{a}</p><p class="cap">{b}</p></div></div>' for k, (n, cl, a, b) in enumerate(hrows)))}""",
      "Aurélien", 35, "The heart",
      "The heart surprised us. We measured twelve cardiac markers, beat by beat. "
      "[click] Only one change stands out: the gap between two beats grows by about five milliseconds. That fits the vagus nerve braking the heart. "
      "[click] The PR segment, the QRS and short-term heart-rate variability stay flat, [click] and the QT changes disappear once we correct for heart rate. "
      "That fits a short clip: it triggers an orienting reflex, while sustained stress or pain usually speeds the heart up. "
      "Ashley will now show what happens across emotions.", q="Q1")

slide("emotions", f"""
{head('Emotions differ on average, <span class="m">not trial by trial.</span>')}
{two('<div class="{c} stack gap24 rise" style="--d:1;"><p class="cap">Average response over thousands of trials</p>' + fingerprint() + '</div>',
  block("4,900 single trials", '''<div class="row base gap24"><p class="n l" style="width:272px;">15.0%</p><p class="cap">share the same emotion as their nearest neighbors</p></div>
      <div class="row base gap24"><p class="n l" style="width:272px; color:var(--chance);">14.3%</p><p class="cap">chance level</p></div>''', f=1)
  + block("Multimodal JEPA, 62 new people", '<p style="color:var(--ink);">One effect holds: in <span class="m">fear</span>, brain, heart and breathing predict sweat more strongly.</p>', f=2))}""",
      "Ashley", 50, "Types of stress",
      "Second question: are there distinct types of stress? On average, yes. Fear moves every sensor. Disgust slows the heart without sweat. Anger raises early delta and late sweat. Sadness shows almost no response. "
      "[click] But averages hide the single trial. When we compare 4,900 single trials, the seven emotions overlap: around any trial, 15 percent of its nearest neighbors share its emotion, against 14.3 by chance. "
      "[click] We also trained multimodal JEPA models, which learn how each organ predicts the others. One effect holds on 62 new people: in fear, the brain, the heart and breathing predict sweat more strongly. "
      "Mathias will now show how well a model can detect stress.", q="Q2")

guards = [("People and themes held out together", "in every development comparison"), ("Preprocessing fitted inside training folds", "HABS cleaned raw EEG beforehand, a limit we report"),
          ("Hard cut at 10 s", "before the rating screen appears"), ("Test sets locked", "opened once, at the end")]
slide("protocol", f"""
{head('We tested on people and videos <span class="m">the model never saw.</span>')}
{two('<div class="{c} stack gap16 rise" style="--d:1;"><p class="cap">Rows: people. Columns: video themes.</p>' + split_grid()
     + keys(("train", C['plum']), ("test", C['magenta']), ("never mixed", C['hair']), shape="sq") + '</div>',
  '<div class="stack gap32">' + "".join(f'<div class="stack gap8 f" data-f="{k + 1}"><p style="color:var(--ink);">{a}</p><p class="cap">{b}</p></div>' for k, (a, b) in enumerate(guards))
  + '<div class="row base gap24 f" data-f="5"><p class="n s" style="color:var(--mute);">0.50</p><p class="cap">controls that should know nothing: trial order, shuffled labels, pre-clip features</p></div></div>')}""",
      "Mathias", 45, "How we tested",
      "To answer the third question honestly, we had to stop the model from cheating. The HABS briefing warned that high accuracy may only reflect recognizing the video. "
      "[click] So in development, every comparison holds out people and video themes together. [click] Model preprocessing is fitted inside the training folds. "
      "[click] We cut at ten seconds, before the rating screen can appear. [click] And the final test sets stayed locked until the very end. "
      "[click] Three controls that should know nothing, the trial order, shuffled labels and features from before the clip, all land at chance.", q="Q3")

slide("baseline", f"""
{head('With 284 features, <span class="m">the simplest model works best.</span>')}
{two('<div class="{c} stack rise" style="--d:1;">' + model_bars() + '</div>',
  block("Ridge regression", '<p class="n l m">0.57</p><p class="cap">ROC-AUC, 95% CI [0.55, 0.58]</p>', d=2)
  + block("More complex, lower score", '<p class="n s">0.56 → 0.53</p><p class="cap">random forest, from depth 3 to unlimited depth. Same in all five model families we tuned.</p>', f=1))}""",
      "Mathias", 35, "Models",
      "On our 284 hand-built features, every model beats chance and every model stays modest. The best one is also the simplest: a Ridge model reaches 0.57 AUC, where 0.5 is chance. "
      "[click] In all five model families we tested, more complexity lowered the score: a random forest drops from 0.56 to 0.53 when its trees grow without limit.", q="Q3")

slide("fusion", f"""
{head('Six model families, averaged, <span class="m">beat any single model.</span>')}
{two('<div class="{c} stack rise" style="--d:1;">' + stack_svg() + '</div>',
  block("What a stack is", '<p>Each family predicts stress on its own. We standardize the six scores, then take their plain average, with no learned weights.</p>', d=2)
  + block("Result", '<p class="n xl m">0.61</p><p class="cap">95% CI [0.59, 0.62]<br>+0.04 over Ridge, 70% of people improve</p>', f=1)
  + '<p class="cap f" data-f="2">Fine-tuning large EEG models (13M parameters) scored lower: 0.52 to 0.55.</p>')}""",
      "Mathias", 40, "The stack",
      "Then we combined models. A stack here is simple: six model families each predict stress on their own. "
      "Body physiology features, hand-built EEG features, four frozen EEG foundation models, Riemannian geometry, a tiny EEG network and a small raw multimodal network. "
      "We standardize each family's scores and take the plain average, with no learned weights. "
      "[click] That gives 0.61, four points above Ridge, and seven people in ten improve. It works because body and brain predictions barely correlate, so each family adds information. "
      "[click] Fine-tuning large EEG foundation models, thirteen million parameters on 228 people, did worse: 0.52 to 0.55.", q="Q3")

cards = []
for k, (h, lab) in enumerate(zip(D["holdout"], ["New people", "New videos", "Both new"])):
    win = h["delta_ci"][0] > 0
    sg = lambda v: f"{v:+.3f}".replace("-", "−")
    delta = f"{sg(h['delta'])} [{sg(h['delta_ci'][0])}, {sg(h['delta_ci'][1])}]"
    cards.append(f'''<div class="c4 stack gap24 f" data-f="{k + 1}">
      <p class="lab">{lab}</p>
      <p class="n xl" style="{'' if win else 'color:#A88494;'}">{h["stack"][0]:.2f}</p>
      <p class="cap">{h["n"]} people. Ridge {h["ridge"][0]:.2f}</p>
      <div class="stack gap8"><p style="color:{'#fff' if win else '#C9A2B2'}; font-weight:500;">{delta}</p>
      <p class="cap">{'gain over Ridge' if win else 'no gain over Ridge, intervals overlap'}</p></div></div>''')
slide("holdout", f"""
{head('Locked test sets, <span class="m">opened once.</span>')}
<div class="g">{''.join(cards)}</div>
<p class="cap rise" style="--d:2; margin-top:64px;">Stack vs Ridge, 95% CI. Hyperparameters frozen from development. The stack trained on shuffled labels scores 0.51.</p>""",
      "Mathias", 25, "Locked test sets",
      "Then we opened the locked test sets, once. [click] The gain holds on new people, 0.59 against 0.56, [click] and on new videos, 0.67 against 0.63. "
      "[click] On the small set where both are new, only thirty people, the stack scores 0.55 against 0.57 for Ridge. We report that too.", dark=True, q="Q3")

slide("meaning", f"""
{head('Ten seconds give a signal. <span class="m">Two minutes give a trend.</span>')}
{two('<div class="{c} stack gap24 rise" style="--d:1;">' + monitoring_chart() + '<p class="cap">ROC-AUC when 1 to 10 clips of the same state are combined (offline simulation, Ridge)</p></div>',
  block("For a monitor", '<p class="lead">A trend over one to two minutes <span class="m">instead of a <span class="nw">second-by-second</span> alarm.</span></p>', f=1), wide=True)}""",
      "Mathias", 35, "What it means",
      "What does this mean in practice? A single ten-second clip is still too noisy for an alarm. "
      "In an offline simulation with Ridge, averaging ten clips of the same state, close to two minutes, lifts the score to 0.68 to 0.70. "
      "[click] So the right product is a trend over one to two minutes instead of a second-by-second alarm. Ashley will close with what this means for HABS.")

uses = [("0.50", "Evaluation protocol", "Unseen people and content, locked test sets, controls that land at chance."),
        ("9", "Signals that matter", "Nine skin-conductance features reach 0.56 AUC on their own. With EEG delta, they carry most of the signal."),
        ("52×", "Model recipe", "GPU time to fine-tune EEGPT, against its frozen version, for a lower score. Freeze, keep models small, average."),
        ("97%", "Data fix", "of raw ECG traces had an inverted lead. We correct it per recording.")]
slide("habs", f"""
{head('What HABS can <span class="m">use tomorrow.</span>')}
<div class="g" style="row-gap:80px;">
  {''.join(f'<div class="c6 row gap32 rise" style="--d:{k + 1};"><p class="n l m" style="width:240px;">{n}</p><div class="stack gap8"><h3>{t}</h3><p>{b}</p></div></div>' for k, (n, t, b) in enumerate(uses))}
</div>
<p class="cap rise" style="--d:5; margin-top:80px;">Code, aggregates and paper are public. Raw data through HABS.</p>""",
      "Ashley", 50, "For HABS",
      "Here is what HABS can use tomorrow. First, an evaluation protocol: unseen people, unseen content, locked test sets and negative controls that land at chance, ready to reuse on new datasets. "
      "Second, the signals that matter: nine skin-conductance features reach 0.56 on their own, and with EEG delta they carry most of the signal. "
      "Third, a model recipe: fine-tuning EEGPT cost fifty-two times the GPU time of its frozen version and scored lower, so freeze, keep models small, and average them. "
      "And fourth, a data fix: the ECG lead was inverted in 97 percent of raw traces. Our code, aggregates and paper are public.")

slide("pain", f"""
{head('Next: tell pain apart <span class="m">from distress.</span>')}
{two('<div class="{c} stack rise" style="--d:1;"><img class="art" src="assets/img/line_infant_care_crop.png" style="width:880px; height:512px; object-position:center;" alt="Adult hand holding a newborn hand, with a sensor on the baby foot"></div>',
  '<div class="stack gap32">'
  + block("In a young child", '<p class="lead">Acute pain = <b>nociception</b> + <span class="m">distress</span></p>', f=1)
  + block("Distress alone, in healthy adults", '<p style="color:var(--ink);">Early delta, late sweat, vagal braking, a flat PR segment, stronger fear-to-sweat coupling.</p>', f=2)
  + block("Hypothesis to test with clinicians", '<p style="color:var(--ink);">Can this profile separate distress without pain from painful procedures in children?</p>', f=3)
  + '<p class="cap f" data-f="3">EU AI Act, Article 5: emotion inference is banned at work and school, but medical and safety uses are exempt.</p></div>')}""",
      "Ashley", 40, "Next",
      "The next step goes back to the patients who cannot speak. [click] In a young child, acute pain mixes nociception, the injury signal, with fear and distress, and today's monitors struggle to separate them. "
      "[click] Our data, in healthy adults, show what distress alone does, with no pain at all: early delta, late sweat, a slower heart with a flat PR segment, and in fear, a stronger coupling into sweat. "
      "[click] The hypothesis to test with clinicians: does this profile separate distress without pain from standard painful procedures in children?")

slide("close", f"""
<div class="stack gap32" style="margin-top:240px;">
  <h1 class="rise">A ten-second window can reveal a response.<br><span class="m">It cannot yet justify an alarm.</span></h1>
</div>
<div class="fill"></div>
<div class="row between" style="align-items:flex-end;">
  <div class="stack gap8 rise" style="--d:2;">{names()}<p class="cap">Team 12, mentored by Andrew Jeyathasan</p><p class="cap">github.com/mathiaschebbah/habs</p></div>
  <img class="rise" src="assets/img/qr.png" style="--d:3; width:240px; height:240px; background:#FCFAFA; border-radius:16px; padding:16px;" alt="QR code to the GitHub repository">
</div>""", "Ashley", 15, "Thank you",
      "A ten-second window can reveal a response. It cannot yet justify an alarm. Defining that limit is what a real monitor needs. Thank you.", dark=True)


# ---------- Q&A backups ----------
def backup(sid, title, rows, notes):
    body = (head(title) + '<div class="g" style="row-gap:64px;">'
            + "".join(f'<div class="c6 stack gap16"><p class="lab">{k}</p><p class="lead">{v}</p></div>' for k, v in rows) + "</div>")
    slide(sid, body, "Any", 0, title, notes, backup=True)


def nw(*parts):
    return ", ".join(f'<span class="nw">{p}</span>' for p in parts)


backup("b_label", "Is the label really stress?", [
    ("Negative emotion first", "89% of labeled trials, 97% within the top three."),
    ("What it measures", "Brief threat appraisal. The heart slows (orienting reflex), while sustained stress or pain speeds it up."),
    ("Stricter thresholds", "Valence ≤ 2, arousal ≥ 8: sweat and delta effects about double, heart slowing shrinks."),
    ("Ground truth", "Self-report, which HABS recommended as the starting point.")],
    "The label captures self-reported unpleasant, activated moments. 89 percent name a negative emotion first. It measures brief threat appraisal rather than sustained clinical stress.")
backup("b_leak", "What does the model pick up?", [
    ("Same video, different viewers", "AUC 0.525 [0.511, 0.540]: much of the signal is the shared response to the clip."),
    ("Before the clip", "Pretrained models on the 3 s before onset: 0.537, consistent with carryover from the previous trial."),
    ("Shuffled labels", "Full stack: 0.512 [0.498, 0.526]."),
    ("Leaks we closed", "Per-person centering on all trials, a bidirectional encoder, seen video themes, post-clip seconds.")],
    "If asked whether we decode the person or the video: within the same clip, ranking viewers drops to 0.525, so much of what transfers is the shared response to the clip. The pre-clip score of 0.537 fits carryover between trials.")
slide("b_models", f"""
{head('All model scores')}
{two('<div class="{c} stack rise">' + deep_dots() + '</div>',
  block("Tabular, 284 features", '<p style="color:var(--ink);">' + nw("Ridge 0.57", "random forest 0.56", "XGBoost 0.55", "logistic 0.55", "HistGBDT 0.55", "MLP 0.53") + '</p>')
  + block("Riemannian geometry", '<p style="color:var(--ink);">0.56</p>'))}""", "Any", 0, "All model scores",
      "All scores are within-person ROC-AUC on 208 eligible development participants, out of 314 adults, with unseen people and unseen themes and a strict 10-second window.", backup=True)
backup("b_time", "Will it hold over time?", [
    ("One week later", 'Sweat alone loses about 4 points, <span class="nw">0.56 to 0.52</span>. EEG stays stable. 169 people came back.'),
    ("Personal calibration", "Naive retraining on a newcomer still scores lower than the generic model at 40 trials."),
    ("Brain-to-heart forecast", "EEG cuts heart-rate error by 0.11 bpm over a linear body model, 0.01 over boosted trees."),
    ("Ten-second HRV", "Correlates only r = 0.43 with a 60-second window. Heartbeat-evoked potentials show no stress effect.")],
    "Longitudinal: 169 people came back one week later. Personalization still lowered accuracy at 40 labeled trials. The brain-to-heart gain vanishes against a strong body model.")


# ---------- assemble ----------
main = [s for s in SLIDES if not s["backup"]]


def section(k, s):
    top = ('<div class="top"><span></span><span class="qs">' + "".join(f'<span class="{"cur" if x == s["q"] else ""}">{x}</span>' for x in ("Q1", "Q2", "Q3")) + "</span></div>") if s["q"] else ""
    page = "Backup" if s["backup"] else f"{k:02d} / {len(main):02d}"
    foot = "" if s["sid"] in ("cover", "close") else f'<div class="foot"><span></span><span>{page}</span></div>'
    body = s["body"]
    if "</h2>" in body:  # everything under the heading is centred in the remaining height
        h, rest = body.split("</h2>", 1)
        body = f'{h}</h2><div class="body">{rest}</div>'
    return (f'<section id="{s["sid"]}" class="slide{" dark" if s["dark"] else ""}" data-speaker="{s["speaker"]}" data-time="{s["secs"]}" data-title="{html.escape(s["title"])}">'
            f'{top}{body}{foot}<aside>{s["speaker"]}, {s["secs"]} s\n\n{html.escape(s["notes"])}</aside></section>')


(ROOT / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Team 12, HABS Neuro-AI Hackathon 2026, grand final</title>
<link rel="stylesheet" href="fonts.css"><link rel="stylesheet" href="deck.css"></head>
<body><div id="stage">
{chr(10).join(section(k + 1, s) for k, s in enumerate(SLIDES))}
</div><div id="presenter"></div><script src="deck.js"></script></body></html>""")

total = sum(s["secs"] for s in main)
print(f"{len(main)} slides + {len(SLIDES) - len(main)} backups, planned {total // 60}:{total % 60:02d}")
for who in ["Aurélien", "Ashley", "Mathias"]:
    t = sum(s["secs"] for s in main if s["speaker"] == who)
    w = sum(len(s["notes"].replace("[click]", "").split()) for s in main if s["speaker"] == who)
    print(f"  {who:9s} {t // 60}:{t % 60:02d}  {w} words")
visible = "".join(s["body"] for s in SLIDES)
assert "·" not in visible, "middle dot left on a slide"
assert not re.search(r'class="[^"]*\brule\b', visible), "separator rule left on a slide"

lines = ["# Team 12, HABS Neuro-AI Hackathon 2026: speaker script", "",
         f"Planned {total // 60}:{total % 60:02d} of speech for a 10:00 slot. [click] marks a click that reveals the next element.", ""]
for k, s in enumerate(main):
    lines += [f"## {k + 1}. {s['title']} ({s['speaker']}, {s['secs']} s)", "", s["notes"], ""]
lines += ["## Backup slides for questions", ""] + [f"- **{s['title']}**: {s['notes']}" for s in SLIDES if s["backup"]]
(ROOT / "speaker_script.md").write_text("\n".join(lines) + "\n")
(ROOT / "render").mkdir(exist_ok=True)
(ROOT / "render/notes.json").write_text(json.dumps([{"title": s["title"], "speaker": s["speaker"], "secs": s["secs"],
                                                     "notes": s["notes"].replace("[click] ", "")} for s in SLIDES], indent=1))
