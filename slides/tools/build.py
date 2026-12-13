"""Build index.html (v9: 16 slides + Q&A backups), speaker_script.md and render/notes.json.
Charts are drawn from ../video/src/data.json and ../results/*.json, the same numbers as the paper.
Grid (see deck.css): content box x 160..1760, y 128..952; 12 columns of 104 + 32 gutters.
Headings are one colour; magenta is kept for the data that matters on each slide."""
import html
import json
from collections import Counter
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT.parent / "video/src/data.json").read_text())
HC = json.loads((ROOT.parent / "results/deep_multimodal_stack.json").read_text())
FT = json.loads((ROOT.parent / "results/foundation_finetuning.json").read_text())
TB = json.loads((ROOT.parent / "results/tabular_benchmark.json").read_text())
C = dict(plum="#701034", magenta="#E0336F", brain="#E0336F", heart="#701034", breath="#C98A1B", sweat="#1F8A84",
         ink="#1E0E14", grey="#6E6166", mute="#8E8187", hair="#EBE1E5", tint="#F7F1F3", pink="#F06A98", chance="#B7AAB0",
         breath_txt="#9A6A12")
SPAN = {k: k * 104 + (k - 1) * 32 for k in range(1, 13)}  # width of k grid columns
SLIDES = []


def slide(sid, body, speaker, secs, title, notes, dark=False, backup=False):
    SLIDES.append(dict(sid=sid, body=body, speaker=speaker, secs=secs, title=title, notes=notes, dark=dark, backup=backup))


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


def line(x1, y1, x2, y2, col=C["hair"], w=1.5, dash=None, op=1):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{w}"{da} opacity="{op}"/>'


def dot(x, y, r=8, fill=C["plum"], stroke=None, sw=2.5):
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"{st}/>'


def spread(ys, gap=28):
    """Push label y positions apart so none is closer than gap, keeping their order."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return out


def mark(kind, col=C["plum"]):
    """Inline legend glyph matching the chart markers: filled dot, hollow dot, or grey dot."""
    if kind == "hollow":
        return f'<span class="mk" style="box-shadow:inset 0 0 0 2.5px {C["mute"]};"></span>'
    return f'<span class="mk" style="background:{col};"></span>'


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


def mini(kind, x, yc, w, amp, col, seed, n=120, period=22):
    ys = synth(kind, n, seed=seed, period=period)
    pts = " ".join(f"{x + i / (n - 1) * w:.1f},{yc - y * amp:.1f}" for i, y in enumerate(ys))
    return f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'


SENSORS = [("eeg", "EEG, 62 channels", C["brain"], C["brain"]), ("ecg", "Heart (ECG)", C["heart"], C["heart"]),
           ("eda", "Skin conductance", C["sweat"], C["sweat"]), ("breath", "Breathing", C["breath"], C["breath_txt"])]


def trial_svg(W=SPAN[7], H=456):
    """One trial, schematic: four signals during the 10-second clip, then the rating screen."""
    t0, t1, r0, lane, top = 248, 640, 704, 88, 56
    g = [text((t0 + t1) / 2, 24, "Video clip, 10 s", 20, C["mute"], "middle", 600), text(r0, 24, "Then a rating", 20, C["mute"], "start", 600)]
    for x in (t0, t1):
        g.append(line(x, top - 8, x, top + 4 * lane, C["hair"], 2))
    for k, (kind, name, col, tcol) in enumerate(SENSORS):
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
            g.append(dot(r0 + 8 + j * 24, y + 32, 7, C["magenta"] if on else "none", C["magenta"] if on else "#CDBFC5", 2))
        g.append(text(r0, y + 72, "1 to 9", 20, C["mute"]))
    y = top + 40 + 2 * 112
    g.append(text(r0, y, "Emotions, ranked", 22, C["ink"], "start", 500) + text(r0, y + 32, "1. fear  2. disgust  3. …", 20, C["grey"]))
    for x, s in [(t0, "0 s"), ((t0 + t1) / 2, "5 s"), (t1, "10 s")]:
        g.append(text(x, H - 8, s, 20, C["mute"], "middle"))
    return svg(W, H, "".join(g), "One trial: EEG, ECG, skin conductance and breathing during a 10-second clip, then a valence, arousal and emotion rating")


def mm_net_svg(W=SPAN[8], H=560):
    """Our compact four-signal network (CompactMMFBCSPNet, 24,083 parameters), drawn from its code."""
    lane, top = 136, 4
    bx, bw, bh = 248, 360, 96
    ex, fx_, fy_ = 656, 760, top + 2 * lane
    branch = {"eeg": ("Filters at 3 time scales and", "across channels, then band power"),
              "ecg": ("Two small convolutions", "on the ECG at 128 Hz"),
              "eda": ("Two small convolutions", "on skin conductance at 16 Hz"),
              "breath": ("Two small convolutions", "on the breathing belt at 16 Hz")}
    names = {"eeg": "EEG", "ecg": "Heart", "eda": "Skin", "breath": "Breathing"}
    g = []
    for k, (kind, _, col, tcol) in enumerate(SENSORS):
        yc = top + k * lane + lane / 2
        g.append(text(0, yc - 20, names[kind], 22, tcol, "start", 600))
        g.append(mini(kind, 0, yc + 24, 176, 14 if kind != "ecg" else 24, col, k + 3, 110, 18))
        g.append(line(192, yc + 4, bx - 16, yc + 4, C["hair"], 2))
        g.append(f'<rect x="{bx}" y="{yc - bh / 2 + 4:.0f}" width="{bw}" height="{bh}" rx="16" fill="{C["tint"]}"/>')
        a, b = branch[kind]
        g.append(text(bx + 24, yc - 4, a, 20, C["ink"], "start", 500) + text(bx + 24, yc + 26, b, 20, C["grey"]))
        g.append(line(bx + bw + 8, yc + 4, ex - 8, yc + 4, C["hair"], 2))
        g.append(f'<rect x="{ex - 6}" y="{yc - 28:.0f}" width="12" height="64" rx="6" fill="{col}" opacity=".85"/>')
        g.append(f'<path class="d" style="--d:{k * .4:.1f}" d="M{ex + 14},{yc + 4:.0f} C{ex + 56},{yc + 4:.0f} {fx_ - 48},{fy_} {fx_},{fy_}" fill="none" stroke="{col}" stroke-width="2.5" opacity=".7"/>')
    g.append(dot(fx_, fy_, 12, C["magenta"]))
    g.append(text(fx_ + 20, fy_ - 56, "Gate: one weight", 20, C["grey"]) + text(fx_ + 20, fy_ - 30, "per sensor", 20, C["grey"]))
    g.append(line(fx_ + 12, fy_, 872, fy_, C["magenta"], 3) + dot(872, fy_, 6, C["magenta"]))
    g.append(text(888, fy_ + 8, "Stress", 22, C["ink"], "start", 600) + text(888, fy_ + 36, "with valence", 20, C["mute"])
             + text(888, fy_ + 62, "and arousal", 20, C["mute"]))
    return svg(W, H, "".join(g), "Four raw signals, each through a small branch, fused by a learned gate into a stress score")


def stack_svg(W=SPAN[7], H=552):
    """The 29 members of the 6-family stack, grouped by family, averaged with equal weights after standardization."""
    members = HC["master_final_stack"]["meta_ensembles_dev"]["master_top_specialists_equal_z"]["weights"]
    fam_of = {m: f for f, ms in HC["master_final_stack"]["family_definitions"].items() for m in ms}
    count = Counter(fam_of[m] for m in members)
    assert sum(count.values()) == 29, count
    fams = [("Body measurements", "hand-built, heart, skin and breathing", "fam_peripheral", C["sweat"]),
            ("Brain and cross-modal measurements", "the 284 features and brain-body links", "fam_tab_eeg_xmodal", C["brain"]),
            ("Frozen foundation models", "REVE, EEGPT and CBraMod, not retrained", "fam_fm_pretrained", C["brain"]),
            ("Brain connectivity", "Riemannian geometry and band power", "fam_gpu_riemannian", C["brain"]),
            ("Small EEG networks", "EEGNet, Conformer, MultiScaleEEGNet", "fam_gpu_raw_eeg_nn", C["brain"]),
            ("Small raw-signal networks", "skin, body and our four-signal one", "fam_gpu_raw_periph_mm", C["plum"])]
    row, x_c, xm, ym, xe = 88, 536, 672, 248, W - 8
    g = []
    for k, (name, sub, kf, col) in enumerate(fams):
        yc = k * row + 64
        g.append(text(0, yc - 4, name, 22, C["ink"], "start", 500) + text(0, yc + 24, sub, 20, C["mute"]))
        g.append(text(x_c - 20, yc + 7, f"×{count[kf]}", 20, C["grey"], "end"))
        g.append(f'<path class="d" style="--d:{k * .4:.1f}" d="M{x_c},{yc} C{x_c + 64},{yc} {xm - 64},{ym} {xm},{ym}" fill="none" stroke="{col}" stroke-width="2.5" opacity=".75"/>')
        g.append(dot(x_c, yc, 6, col))
    g.append(line(xm, ym, xe, ym, C["magenta"], 3) + dot(xm, ym, 12, C["magenta"]) + dot(xe, ym, 6, C["magenta"]))
    g.append(text((xm + xe) / 2, ym + 40, "equal weights", 20, C["grey"], "middle"))
    g.append(text(xe, ym - 24, "6-family stack", 22, C["magenta"], "end", 600))
    return svg(W, H, "".join(g), "29 models from six families, standardized and averaged with equal weights into the 6-family stack")


# ---------- charts from the paper's numbers ----------
def cascade_chart(W=SPAN[8], H=560):
    t = D["cascade_t"]
    x0, x1, y0, y1 = 0, W - 216, 56, H - 48
    fx = lambda x: x0 + (x + 3) / 15 * (x1 - x0)
    fy = lambda y: y0 + (0.22 - y) / 0.36 * (y1 - y0)
    g = []
    for a, b, col, op, lab in [(0, 1, C["brain"], .08, "Brain"), (1, 3, C["heart"], .07, "Heart"), (4, 10, C["sweat"], .07, "Sweat")]:
        g.append(f'<rect x="{fx(a):.0f}" y="{y0}" width="{fx(b) - fx(a):.0f}" height="{y1 - y0}" fill="{col}" opacity="{op}"/>')
        g.append(text((fx(a) + fx(b)) / 2, 28, lab, 20, col, "middle", 600))
    g.append(line(x0, fy(0), x1, fy(0), C["mute"], 1.5, "4 8"))
    for x in [0, 2, 4, 6, 8, 10]:
        g.append(text(fx(x), H - 8, f"{x} s", 20, C["mute"], "middle"))
    names = ["EEG delta", "Heart rate", "Breathing depth", "Skin conductance"]
    cols = [C["brain"], C["heart"], C["breath"], C["sweat"]]
    tcols = [C["brain"], C["heart"], C["breath_txt"], C["sweat"]]
    ends = []
    for k, k2 in enumerate(["eeg_central_delta", "hr", "resp_amp", "sc"]):
        pts = [(fx(x), fy(y)) for x, y in zip(t, D["cascade"][k2]["d"])]
        g.append(f'<path class="d" style="--d:{k}" d="{smooth_path(pts)}" fill="none" stroke="{cols[k]}" stroke-width="4" stroke-linecap="round"/>')
        ends.append(pts[-1][1])
    for y, n, c in zip(spread(ends, 32), names, tcols):
        g.append(text(x1 + 16, y + 7, n, 20, c, "start", 600))
    return svg(W, H, "".join(g), "Stress versus calm effect size, second by second: brain delta first, heart and breathing next, sweat last")


def ecg_forest(W=SPAN[7], H=600):
    rows = D["ecg"]
    order = ["rr", "hr", "qt", "rt_pk", "qtc_baz", "qtc_frid", "pr_seg", "pr_on", "pr_pk", "qrs", "rmssd", "t_amp"]
    by = {r["key"]: r for r in rows}
    lab, x0, x1 = 232, 264, W - 24
    fx = lambda v: x0 + (v + 0.16) / 0.34 * (x1 - x0)
    g, y = [], 24
    ys = []
    for k, key_ in enumerate(order):
        if k in (2, 6):
            y += 24
        ys.append(y)
        y += 40
    yb = y + 8
    g.append(line(fx(0), 0, fx(0), yb, C["mute"], 1.5, "4 8"))
    for v in (-.1, .1):
        g.append(line(fx(v), 0, fx(v), yb, C["hair"], 1.5))
    for v, s in [(-.1, "−0.1"), (0, "0"), (.1, "+0.1")]:
        g.append(text(fx(v), yb + 32, s, 20, C["mute"], "middle"))
    g.append(text(x1, yb + 64, "effect size, stress vs calm", 20, C["mute"], "end"))
    for key_, y in zip(order, ys):
        r = by[key_]
        kind = r["kind"]
        name = {"rr": "Gap between beats", "rt_pk": "R-T interval", "pr_on": "PR interval", "pr_pk": "P-R peak"}.get(key_, r["label"])
        g.append(text(lab, y + 7, name, 20, C["ink"] if kind == "pos" else C["grey"], "end", 600 if kind == "pos" else 400))
        if kind == "pos":
            g.append(line(fx(r["lo"]), y, fx(r["hi"]), y, C["magenta"], 2.5, op=.5) + dot(fx(r["d"]), y, 9, C["magenta"]))
        elif kind == "art":
            g.append(line(fx(r["lo"]), y, fx(r["hi"]), y, C["chance"], 2, op=.6))
            g.append(line(fx(r["d"]), y, fx(r["adj"]), y, C["plum"], 1.5, "3 4"))
            g.append(dot(fx(r["d"]), y, 8, "#FCFAFA", C["mute"], 2.5) + dot(fx(r["adj"]), y, 6, C["plum"]))
        else:
            g.append(line(fx(r["lo"]), y, fx(r["hi"]), y, C["chance"], 2, op=.6) + dot(fx(r["d"]), y, 7, C["chance"]))
    return svg(W, yb + 72, "".join(g), "Twelve ECG markers: only the gap between beats and heart rate change; QT markers return to zero once corrected for heart rate; six stay flat")


def jepa_chart(W=SPAN[7]):
    emos = ["fear", "disgust", "anger", "sadness", "joy", "relaxation"]
    nets = [("physio_unseen", C["plum"]), ("reve_unseen", C["magenta"])]
    lab, x0, x1 = 184, 216, W - 24
    fx = lambda v: x0 + (v + 0.06) / 0.16 * (x1 - x0)
    row = 72
    yb = len(emos) * row + 8
    g = [line(fx(0), 0, fx(0), yb, C["mute"], 1.5, "4 8")]
    for v in (-.05, .05, .10):
        g.append(line(fx(v), 0, fx(v), yb, C["hair"], 1.5))
    for v, s in [(-.05, "−0.05"), (0, "0"), (.05, "+0.05"), (.10, "+0.10")]:
        g.append(text(fx(v), yb + 32, s, 20, C["mute"], "middle"))
    g.append(text(x1, yb + 64, "coupling into sweat, vs neutral clips", 20, C["mute"], "end"))
    for k, e in enumerate(emos):
        y = k * row + 32
        fear = e == "fear"
        g.append(text(lab, y + 7, e.capitalize(), 22, C["ink"] if fear else C["grey"], "end", 600 if fear else 400))
        for j, (net, col) in enumerate(nets):
            v, (lo, hi) = D["jepa"][net][e]
            yy = y - 10 + j * 20
            op = 1 if fear else .4
            g.append(line(fx(lo), yy, fx(hi), yy, col, 2, op=op * .6) + f'<circle cx="{fx(v):.1f}" cy="{yy}" r="7" fill="{col}" opacity="{op}"/>')
    return svg(W, yb + 72, "".join(g), "Change in coupling into sweat versus neutral clips, by emotion, on 62 unseen people, in two JEPA networks: only fear is above zero")


def params_chart(W=SPAN[8], H=600):
    """AUC against the number of parameters trained on our 228 people (log scale)."""
    gp = HC["gpu_v2"]["models"]
    rs, es = FT["reve_suite"]["models"], FT["eegpt_suite"]["models"]
    ours = [("Our EEGNet", int(gp["eegnet_multiscale_10s_v2"]["params"]), .5727),
            ("Our four-signal network", int(gp["compact_mm_fbcsp_periph_v2"]["params"]), .5643),
            ("EEG transformer", int(gp["conformer_fbcsp_delta_v2"]["params"]), .5722)]
    big = [(rs["reve_frozen_mm_encoders"]["n_trainable_params"], .525), (es["eegpt_frozen_mm_encoders"]["n_trainable_params"], .541),
           (rs["reve_ft_top4_eeg"]["n_trainable_params"], .554), (es["eegpt_ft_top50_eeg"]["n_trainable_params"], .555),
           (rs["reve_ft_top4_mm_encoders"]["n_trainable_params"], .520), (rs["reve_crossmodal_jepa"]["finetuned_multimodal"]["n_trainable_params"], .549)]
    x0, x1, y0, y1 = 80, W - 16, 16, H - 88
    fx = lambda p: x0 + (math.log10(p) - 3) / 4.5 * (x1 - x0)
    fy = lambda v: y0 + (0.60 - v) / 0.10 * (y1 - y0)
    g = []
    for v in (.55, .60):
        g.append(line(x0, fy(v), x1, fy(v), C["hair"]) + text(x0 - 16, fy(v) + 7, f"{v:.2f}", 20, C["mute"], "end"))
    g.append(line(x0, fy(.5), x1, fy(.5), C["mute"], 1.5, "4 8") + text(x0 - 16, fy(.5) + 7, "0.50", 20, C["mute"], "end"))
    ridge = D["stack"]["ridge"][0]
    g.append(line(x0, fy(ridge), x1, fy(ridge), C["plum"], 1.5, "2 6", .7)
             + text(x1, fy(ridge) - 12, f"Ridge baseline, {ridge:.2f}", 20, C["plum"], "end"))
    for p, s in [(1e3, "1k"), (1e4, "10k"), (1e5, "100k"), (1e6, "1M"), (1e7, "10M")]:
        g.append(text(fx(p), y1 + 36, s, 20, C["mute"], "middle"))
    g.append(text(x1, y1 + 76, "parameters trained on our data (log scale)", 20, C["mute"], "end"))
    for p, v in big:
        g.append(dot(fx(p), fy(v), 9, C["chance"]))
    g.append(text(fx(8e5), fy(.513) + 4, "Frozen foundation model", 20, C["grey"], "middle")
             + text(fx(8e5), fy(.513) + 30, "+ large body encoders", 20, C["grey"], "middle"))
    g.append(text(fx(1.2e7) - 24, fy(.552), "Foundation models", 20, C["grey"], "end")
             + text(fx(1.2e7) - 24, fy(.552) + 26, "fine-tuned, 13M to 20M", 20, C["grey"], "end"))
    for k, (name, p, v) in enumerate(ours):
        g.append(dot(fx(p), fy(v), 11, C["magenta"]))
        x, dy, anc = [(fx(p) - 12, -24, "start"), (fx(p) + 20, 36, "start"), (fx(p), -24, "middle")][k]
        g.append(text(x, fy(v) + dy, f"{name}, {p:,}", 20, C["magenta"], anc, 600))
    return svg(W, H, "".join(g), "AUC by number of trained parameters: our small networks between 2.9k and 100k parameters score 0.56 to 0.57; models with 0.8M to 20M parameters score 0.52 to 0.55")


def testset_svg(W=SPAN[8], H=600):
    """The split, to scale: 314 people x 84 video themes; one fifth of each is held out."""
    x0, y0, gap = 168, 56, 8
    S = D_SPLITS
    total = sum(S[k]["trials"] for k in ("dev", "test_new_person", "test_new_video", "test_new_both"))
    assert total == 22974, total
    wd = (W - x0 - gap) * 66 / 84
    wt = W - x0 - gap - wd
    hd = (H - y0 - 40 - gap) * 228 / 314
    ht = H - y0 - 40 - gap - hd
    xs, ys = [x0, x0 + wd + gap], [y0, y0 + hd + gap]
    ws, hs = [wd, wt], [hd, ht]
    ns = {"Development": TB["main_models_284"]["ridge_va_nested_no_pca"]["metrics"]["within_person_auc"]["n"],
          "New people": ho["test_new_person"]["n"], "New videos": ho["test_new_video"]["n"], "Both new": ho["test_new_both"]["n"]}
    assert list(ns.values()) == [208, 78, 71, 30], ns
    blocks = {(0, 0): ("Development", S["dev"], C["plum"]), (1, 0): ("New people", S["test_new_person"], C["magenta"]),
              (0, 1): ("New videos", S["test_new_video"], C["magenta"]), (1, 1): ("Both new", S["test_new_both"], C["pink"])}
    g = [text(xs[0] + wd / 2, 24, "66 video themes", 20, C["grey"], "middle", 600), text(xs[1] + wt / 2, 24, "18 themes", 20, C["magenta"], "middle", 600),
         text(x0 - 24, ys[0] + hd / 2 + 7, "228 people", 20, C["grey"], "end", 600), text(x0 - 24, ys[1] + ht / 2 + 7, "86 people", 20, C["magenta"], "end", 600)]
    for (r, c), (name, sp, col) in blocks.items():
        x, y, w, h = xs[c], ys[r], ws[c], hs[r]
        g.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="12" fill="{col}"/>')
        g.append(text(x + 20, y + 40, name, 22, "#FFFFFF", "start", 600) + text(x + 20, y + 84, f'{sp["trials"] / total:.0%}', 36, "#FFE1EC", "start", 300)
                 + text(x + 20, y + 116, f"n = {ns[name]}", 20, "#FFE1EC", "start", 400))
    g.append(text(x0 + (W - x0) / 2, H - 8, f"Share of the {total:,} clips", 20, C["mute"], "middle"))
    return svg(W, H, "".join(g), "Split of 314 people and 84 video themes: development 228 people by 66 themes; test on new people, new videos, and both new")


def deep_dots(W=SPAN[7]):
    short = {"REVE fine-tuned + raw body encoders · 13.3M": "REVE + body, fine-tuned, 13.3M", "REVE cross-modal JEPA + fine-tuning": "REVE JEPA, fine-tuned",
             "EEGPT fine-tuned · 12.8M": "EEGPT fine-tuned, 12.8M", "Multi-scale EEGNet · 2.9k params": "EEGNet, 2.9k parameters",
             "4 frozen EEG foundation models": "4 frozen foundation models", "100% raw-signal GPU ensemble": "Raw-signal ensemble"}
    rows = [(short.get(r["name"], r["name"]), r["v"], r["kind"]) for r in D["deep"]] + [("6-family stack", D["stack"]["auc"], "stack")]
    lab = 336
    fx = lambda v: lab + 32 + (v - 0.50) / 0.13 * (W - lab - 128)
    H = len(rows) * 64 + 96
    ridge = D["stack"]["ridge"][0]
    g = [line(fx(v), 40, fx(v), H - 48) for v in (.55, .60)]
    g += [line(fx(ridge), 40, fx(ridge), H - 48, C["mute"], 1.5, "4 8"), text(fx(ridge), 24, "Ridge 0.57", 20, C["mute"], "middle", 600)]
    for v in [.50, .55, .60]:
        g.append(text(fx(v), H - 8, f"{v:.2f}", 20, C["mute"], "middle"))
    for k, (name, v, kind) in enumerate(rows):
        y = 72 + k * 64 + (24 if kind != "ft" else 0)
        col = {"ft": C["chance"], "eeg": C["plum"], "ens": C["plum"], "stack": C["magenta"]}[kind]
        g.append(text(lab, y + 8, name, 22, C["magenta"] if kind == "stack" else C["mute"] if kind == "ft" else C["ink"], "end", 600 if kind == "stack" else 400))
        g.append(line(fx(v[1]), y, fx(v[2]), y, col, 2, op=.5) + dot(fx(v[0]), y, 10 if kind == "stack" else 8, col))
        g.append(text(W, y + 8, f"{v[0]:.2f}", 22, C["magenta"] if kind == "stack" else C["mute"] if kind == "ft" else C["grey"], "end", 600 if kind == "stack" else 400))
    return svg(W, H, "".join(g), "Within-person ROC-AUC: heavy fine-tuning below Ridge, small and frozen models above, the average at 0.61")


def sensor_chart(W=SPAN[8]):
    """Ridge AUC with one sensor at a time, against all four (cross-validation, 208 people)."""
    ab = TB["modality_ablations_284"]
    auc = lambda k: ab[k]["ridge_va"]["within_person_auc"]["mean"]
    rows = [("All four sensors", "284 measurements", TB["main_models_284"]["ridge_va_nested_no_pca"]["metrics"]["within_person_auc"]["mean"], C["chance"], C["grey"]),
            ("Sweat", "9 measurements", auc("only_eda"), C["sweat"], C["sweat"]),
            ("Brain, EEG", "225 measurements", auc("only_eeg"), C["brain"], C["brain"]),
            ("Breathing", "9 measurements", auc("only_resp"), C["breath"], C["breath_txt"]),
            ("Heart, ECG", "41 measurements", auc("only_ecg"), C["heart"], C["heart"])]
    lab, step, bh = 288, 104, 48
    x0, x1 = lab + 40, W - 96
    fx = lambda v: x0 + (v - .50) / .08 * (x1 - x0)
    H = len(rows) * step + 56
    g = [line(fx(.55), 0, fx(.55), H - 48), line(fx(.5), 0, fx(.5), H - 48, C["mute"], 1.5, "4 8")]
    g += [text(fx(v), H - 12, f"{v:.2f}", 20, C["mute"], "middle") for v in (.50, .55)]
    for k, (name, sub, v, col, tcol) in enumerate(rows):
        y = 8 + k * step
        g.append(text(lab, y + 22, name, 22, C["ink"], "end", 600) + text(lab, y + 48, sub, 20, C["mute"], "end"))
        g.append(f'<rect x="{fx(.5):.1f}" y="{y:.1f}" width="{fx(v) - fx(.5):.1f}" height="{bh}" rx="8" fill="{col}"/>')
        g.append(text(fx(v) + 16, y + 33, f"{v:.2f}", 24, tcol, "start", 600))
    return svg(W, H, "".join(g), "Ridge AUC with one sensor at a time: sweat 0.56 with 9 measurements, brain 0.55, breathing 0.52, heart 0.51, all four 0.57")


def monitoring_chart(W=SPAN[8], H=528, only_ours=False):
    x0, x1, y0, y1 = 64, W - 272, 24, H - 48
    fx = lambda s: x0 + (s - 10) / 90 * (x1 - x0)
    fy = lambda v: y0 + (0.72 - v) / 0.22 * (y1 - y0)
    g = []
    for v in [.55, .60, .65, .70]:
        g.append(line(x0, fy(v), x1, fy(v)) + text(x0 - 16, fy(v) + 7, f"{v:.2f}", 20, C["mute"], "end"))
    g.append(line(x0, fy(.5), x1, fy(.5), C["mute"], 1.5, "4 8") + text(x0 - 16, fy(.5) + 7, "0.50", 20, C["mute"], "end"))
    for s in [10, 40, 70, 100]:
        g.append(text(fx(s), H - 8, f"{s} s", 20, C["mute"], "middle"))
    ends = []
    for k, (m, col, sw) in enumerate(zip(D["monitoring"], [C["chance"], C["chance"], C["magenta"]], [2, 2, 4])):
        if only_ours and k < 2:
            continue
        pts = [(fx(s), fy(v)) for s, v in zip(m["t"], m["auc"])]
        g.append(f'<path class="d" style="--d:{k}" d="{smooth_path(pts)}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round"/>')
        ends.append(pts[-1][1])
    labs = list(zip(["Strong vs relaxed", "Threat vs calm", "Ridge baseline" if only_ours else "Our label"], [m["auc"][-1] for m in D["monitoring"]], [0, 0, 1]))[2 if only_ours else 0:]
    for y, (lab, v, main_) in zip(spread(ends), labs):
        g.append(text(x1 + 24, y + 7, f"{lab}  {v:.2f}", 20, C["magenta"] if main_ else C["mute"], "start", 600 if main_ else 400))
    p0 = (fx(10), fy(D["monitoring"][2]["auc"][0]))
    g.append(dot(p0[0], p0[1], 6, C["magenta"]) + text(p0[0] + 16, p0[1] + 32, "0.57", 20, C["magenta"], "start", 600))
    return svg(W, H, "".join(g), "ROC-AUC rises from 0.57 for one 10-second clip to about 0.68 to 0.70 when ten clips are combined")


def fingerprint():
    sens = [("EEG", C["brain"]), ("Heart", C["heart"]), ("Breath", C["breath_txt"]), ("Sweat", C["sweat"])]
    dotc = [C["brain"], C["heart"], C["breath"], C["sweat"]]
    rows = [("Fear", [1, 1, 1, 1]), ("Disgust", [1, 1, 0, 0]), ("Anger", [1, 0, 0, 1]), ("Sadness", [0, 0, 0, 0])]
    head_ = '<div class="row" style="padding-left:192px;">' + "".join(f'<p class="lab" style="width:136px; text-align:center; color:{t};">{n}</p>' for n, t in sens) + "</div>"
    body = "".join('<div class="row mid" style="height:80px;">'
                   f'<p style="width:192px; color:var(--ink); font-weight:500;">{e}</p>'
                   + "".join(f'<div class="row center" style="width:136px;"><span class="{"yes" if v else "no"}" style="--c:{c};"></span></div>' for v, c in zip(vals, dotc))
                   + "</div>" for e, vals in rows)
    legend = ('<div class="row gap32"><span class="key"><span class="yes" style="--c:var(--plum); margin-right:16px;"></span>clear change vs calm</span>'
              '<span class="key"><span class="no" style="margin-right:16px;"></span>no clear change</span></div>')
    return f'<div class="stack gap24" style="width:736px;">{head_}<div class="stack">{body}</div>{legend}</div>'


def names(col="#fff"):
    return '<div class="row gap48">' + "".join(f'<p style="color:{col}; font-weight:500;">{n}</p>' for n in ["Mathias Chebbah", "Aurélien Saint-Grégoire", "Ashley Russo"]) + "</div>"


def num(n, cap, cls="l m", f=None, d=None, w=None):
    """A key number with its caption, as one block."""
    attr = f' class="stack gap8 f" data-f="{f}"' if f else (f' class="stack gap8 rise" style="--d:{d};"' if d else ' class="stack gap8"')
    width = f' style="width:{w}px;"' if w else ""
    return f'<div{attr}><p class="n {cls}"{width}>{n}</p><p class="cap">{cap}</p></div>'


def para(s, cls="", f=None, d=None, ink=False):
    classes = " ".join(x for x in [cls, "f" if f else ("rise" if d else "")] if x)
    style = (f"--d:{d}; " if d and not f else "") + ("color:var(--ink);" if ink else "")
    attrs = (f' class="{classes}"' if classes else "") + (f' data-f="{f}"' if f else "") + (f' style="{style.strip()}"' if style else "")
    return f"<p{attrs}>{s}</p>"


stack_auc = D["stack"]
ho = {h["split"]: h for h in D["holdout"]}
D_SPLITS = json.loads((ROOT.parent / "results/monitoring_curves.json").read_text())["splits"]
EMO = [("Fear", C["magenta"]), ("Disgust", C["plum"]), ("Anger", C["breath"]), ("Sadness", C["sweat"]),
       ("Joy", C["pink"]), ("Relaxation", C["mute"]), ("Neutral", C["chance"])]


def icon(name, size=96, light=False, extra=""):
    return (f'<img class="art" src="assets/img/ico/{name}{"_light" if light else ""}.png" '
            f'style="width:{size}px; height:{size}px; flex:none;{extra}" alt="">')


def beat_shape(u):
    """One PQRST complex around the R peak (u in px from the peak)."""
    g = lambda c, w, a: a * math.exp(-((u - c) ** 2) / (2 * w * w))
    return g(-44, 9, .13) + g(-7, 2.5, -.16) + g(0, 3.2, 1) + g(7, 2.8, -.28) + g(58, 15, .26)


def ecg_strips(W=SPAN[7], H=392):
    """Calm vs stress ECG, schematic: the stress beats arrive a little later (delay exaggerated)."""
    x0, x1, per, shift = 144, W - 24, 196, 14
    rows = [("Calm", C["chance"], 112, 0), ("Stress", C["magenta"], 288, shift)]
    g = []
    calm = [x0 + 40 + k * per for k in range(4)]
    for bx in calm:
        g.append(line(bx, 24, bx, H - 40, C["hair"], 2))
    for name, col, yc, sh in rows:
        beats = [bx + k * sh for k, bx in enumerate(calm)]
        pts = " ".join(f"{x:.0f},{yc - 72 * sum(beat_shape(x - b) for b in beats):.1f}" for x in range(x0, x1, 2))
        g.append(text(0, yc + 8, name, 22, C["ink"] if sh else C["grey"], "start", 600 if sh else 400))
        g.append(f'<polyline class="d" points="{pts}" fill="none" stroke="{col}" stroke-width="{3 if sh else 2.5}" stroke-linejoin="round"/>')
    for k in range(1, 4):
        a, b = calm[k], calm[k] + k * shift
        g.append(line(a, 288 + 24, b, 288 + 24, C["magenta"], 3) + text((a + b) / 2, 288 + 56, "later", 20, C["magenta"], "middle") if k == 3 else line(a, 312, b, 312, C["magenta"], 3))
    return svg(W, H, "".join(g), "Schematic ECG: under stress each beat arrives a little later than in calm")


def cloud_svg(W=SPAN[5], H=456, n=490, seed=7):
    """Schematic of the single-trial map: seven emotion colours mixed in one cloud."""
    rnd = random.Random(seed)
    g = []
    cx, cy, rx, ry = W / 2, H / 2 - 8, W / 2 - 24, H / 2 - 32
    pts = []
    while len(pts) < n:
        x, y = rnd.uniform(-1, 1), rnd.uniform(-1, 1)
        if x * x + y * y <= 1:
            pts.append((cx + x * rx, cy + y * ry, EMO[len(pts) % 7][1]))
    rnd.shuffle(pts)
    g += [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{c}" opacity=".7"/>' for x, y, c in pts]
    return svg(W, H, "".join(g), "Illustration: dots of seven emotion colours mixed in a single cloud")


def emo_keys():
    return ('<div class="row" style="flex-wrap:wrap; gap:8px 24px; width:648px;">'
            + "".join(f'<span class="key"><span class="mk" style="background:{c}; margin-right:12px; width:14px; height:14px;"></span>{n}</span>' for n, c in EMO) + "</div>")


def coupling(W=SPAN[7], H=448):
    """Two panels, neutral vs fear: brain, heart and lungs predicting sweat (the hand); thicker arrows in fear."""
    pw, ic, hand = 432, 104, 136
    rows = [("brain", 8), ("heart", 168), ("lungs", 328)]
    hx, hy = pw - hand - 8, 160
    arrows, imgs = [], []
    for p, (title, col, sw, op) in enumerate([("Neutral clip", C["chance"], 2.5, .9), ("Fear clip", C["magenta"], 7, 1)]):
        ox = p * (pw + 56)
        imgs.append(f'<p class="lab" style="position:absolute; left:{ox}px; top:-56px; color:{C["ink"] if p else C["grey"]};">{title}</p>')
        for name, y in rows:
            imgs.append(f'<div style="position:absolute; left:{ox}px; top:{y}px;">{icon(name, ic)}</div>')
            x1, y1, x2, y2 = ox + ic + 12, y + ic / 2, ox + hx - 20, hy + hand / 2
            arrows.append(f'<path d="M{x1},{y1} C{x1 + 80},{y1} {x2 - 80},{y2} {x2},{y2}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linecap="round" opacity="{op}"/>')
            arrows.append(f'<path d="M{x2 + 2},{y2} l-16,-9 l0,18 z" fill="{col}" opacity="{op}"/>')
        imgs.append(f'<div style="position:absolute; left:{ox + hx}px; top:{hy}px;">{icon("hand", hand)}</div>')
        imgs.append(f'<p class="cap" style="position:absolute; left:{ox + hx}px; top:{hy + hand + 8}px; width:{hand}px; text-align:center;">Sweat</p>')
    return (f'<div style="position:relative; width:{W}px; height:{H}px; margin-top:56px;">'
            f'<div style="position:absolute; left:0; top:0;">{svg(W, H, "".join(arrows), "Arrows from brain, heart and lungs into sweat, thicker in fear")}</div>'
            + "".join(imgs) + "</div>")


def net_drawing(layers, W, H, col, node_r, lw, op):
    g, xs = [], [W * (k + .5) / len(layers) for k in range(len(layers))]
    ys = [[H * (j + .5) / n for j in range(n)] for n in layers]
    for k in range(len(layers) - 1):
        for ya in ys[k]:
            for yb in ys[k + 1]:
                g.append(line(xs[k], ya, xs[k + 1], yb, col, lw, op=op))
    for k, col_ys in enumerate(ys):
        g += [dot(xs[k], y, node_r, "#FCFAFA", col, 2) for y in col_ys]
    return svg(W, H, "".join(g))


def size_compare():
    """Two rows, small network against fine-tuned foundation model: drawing, name, size, score."""
    big = [("Our EEG network, MultiScaleEEGNet10s", "Trained from scratch on the raw EEG. Filters at two time scales, then across the 62 channels.",
            "2,913", .5727, C["magenta"], net_drawing([4, 3, 1], 144, 144, C["magenta"], 9, 2, .8)),
           ("REVE, an EEG foundation model", "Pretrained on 60,000 hours of EEG from 25,000 people. We retrained its top 4 of 22 layers.",
            "13 million", .5549, C["grey"], net_drawing([12, 14, 14, 14, 12, 1], 240, 144, C["mute"], 4, .5, .35))]
    out = []
    for k, (name, desc, n, v, col, drawing) in enumerate(big):
        out.append(f'<div class="g rise" style="--d:{k + 1}; align-items:center;">'
                   f'<div class="c2" style="height:144px; display:flex; align-items:center;">{drawing}</div>'
                   f'<div class="c5 stack gap8" style="padding-left:32px;"><p class="lab" style="color:{col};">{name}</p><p class="cap">{desc}</p></div>'
                   f'<div class="c3 stack gap8"><p class="n s nw" style="color:{col};">{n}</p><p class="cap">parameters trained</p></div>'
                   f'<div class="c2 stack gap8"><p class="n s" style="color:{col};">{v:.2f}</p><p class="cap">AUC</p></div></div>')
    return '<div class="stack gap48">' + "".join(out) + "</div>"


def people_svg(n, k, W=SPAN[7], cols=13):
    """n small people, the first k highlighted: the people who score higher with the stack than with Ridge."""
    sx, sy = W / cols, 80
    rows = math.ceil(n / cols)
    g = []
    for i in range(n):
        x, y = (i % cols) * sx + sx / 2, (i // cols) * sy + 20
        col = C["magenta"] if i < k else "rgba(255,255,255,.22)"
        g.append(f'<circle cx="{x:.1f}" cy="{y + 9}" r="9" fill="{col}"/>'
                 f'<path d="M{x - 16:.1f},{y + 52} C{x - 16:.1f},{y + 30} {x + 16:.1f},{y + 30} {x + 16:.1f},{y + 52} Z" fill="{col}"/>')
    return svg(W, rows * sy, "".join(g), f"{n} people, {k} of them highlighted")


def clip_task_svg(W=SPAN[12], H=432):
    """One clip as a supervised example: X is what the sensors record up to 10 s, y comes from the rating after."""
    fx = lambda t: 216 + (t + 3) / 13 * 784
    top, lane = 96, 64
    g = []
    for a, b, lab, col in [(-3, 0, "3 s before", C["chance"]), (0, 10, "the 10-second clip", C["pink"])]:
        g.append(f'<rect x="{fx(a) + 2:.1f}" y="{top}" width="{fx(b) - fx(a) - 4:.1f}" height="{4 * lane}" rx="8" fill="{col}" opacity=".10"/>')
        g.append(text((fx(a) + fx(b)) / 2, top + 4 * lane + 36, lab, 20, C["mute"], "middle"))
    for k, (kind, name, col, tcol) in enumerate(SENSORS):
        yc = top + k * lane + lane / 2
        g.append(text(0, yc + 7, name, 20, tcol, "start", 500))
        g.append(mini(kind, fx(-3) + 6, yc, fx(10) - fx(-3) - 12, 20 if kind == "ecg" else 15, col, k + 3, n=200, period=16))
    g.append(line(fx(10), top - 8, fx(10), top + 4 * lane + 8, C["ink"], 2, "6 6"))
    # brackets: X over the signals, y over the rating and the label
    def bracket(x1, x2, lab, col):
        return (f'<path d="M{x1:.0f},{top - 24} v-12 H{x2:.0f} v12" fill="none" stroke="{col}" stroke-width="2"/>'
                + text((x1 + x2) / 2, top - 52, lab, 22, col, "middle", 600))
    g.append(bracket(fx(-3), fx(10) - 8, "X, what the model reads", C["ink"]))
    r0 = 1072
    g.append(bracket(r0, W - 8, "y, what it must predict", C["magenta"]))
    for k, (name, pick) in enumerate([("Valence", 3), ("Arousal", 7)]):
        y = top + 24 + k * 104
        g.append(text(r0, y, name, 20, C["ink"], "start", 500))
        for j in range(9):
            on = j + 1 == pick
            g.append(dot(r0 + 8 + j * 26, y + 32, 7, C["magenta"] if on else "none", C["magenta"] if on else "#CDBFC5", 2))
    g.append(text(r0, top + 4 * lane + 36, "rating after the clip", 20, C["mute"]))
    ax = r0 + 256
    g.append(line(ax, top + 128, ax + 64, top + 128, C["magenta"], 3) + f'<path d="M{ax + 76},{top + 128} l-14,-8 l0,16 z" fill="{C["magenta"]}"/>')
    g.append(text(ax + 92, top + 120, "stressful", 28, C["magenta"], "start", 600))
    g.append(text(ax + 92, top + 152, "y = 1", 22, C["magenta"], "start") + text(ax + 92, top + 184, "otherwise y = 0", 20, C["mute"]))
    return svg(W, H, "".join(g), "One clip: the model reads four signals from 3 s before to the 10 s cut; the label comes from the valence and arousal rating given after the clip")


# ---------- slides ----------
slide("cover", f"""
<div style="position:absolute; left:1248px; top:368px;">{traces(512, 80, [C['pink'], '#FFFFFF', '#F2B66B', '#5CC8BE'])}</div>
<div class="stack gap32" style="margin-top:208px; width:1056px;">
  <p class="cap rise">HABS Neuro-AI Hackathon 2026, grand final</p>
  <h1 class="rise" style="--d:1;">Detecting acute stress<br>from brain and body signals</h1>
</div>
<div class="fill"></div>
<div class="stack gap8 rise" style="--d:3;">{names()}<p class="cap">Team 12, mentored by Andrew Jeyathasan</p></div>""", "Aurélien", 10, "Title",
      "Good afternoon. I am Aurélien, with Ashley and Mathias, Team 12. "
      "We asked what ten seconds of brain and body signals can tell us about acute stress.", dark=True)

slide("problem", f"""
{head('Some patients cannot tell us how they feel.')}
<div class="g fill">
  <div class="c4 stack gap16 rise" style="--d:1;"><img class="art" src="assets/img/line_incubator_crop.png" style="width:512px; height:352px; object-position:center;" alt="Newborn in an incubator"><p class="cap" style="text-align:center;">Newborns</p></div>
  <div class="c4 stack gap16 rise" style="--d:2;"><img class="art" src="assets/img/line_icu_crop.png" style="width:512px; height:352px; object-position:center;" alt="Sedated patient in intensive care"><p class="cap" style="text-align:center;">Sedated patients in intensive care</p></div>
  <div class="c4 stack gap24 rise" style="--d:3;">
    <p class="lead">They cannot report pain or distress.</p>
    <p>Their brain, heart, skin and breathing still respond. Can sensors read that response?</p>
  </div>
</div>""",
      "Aurélien", 30, "The problem",
      "Some patients cannot tell us how they feel. A newborn. A sedated patient in intensive care. "
      "At the kick-off, HABS named measuring what cannot be expressed as a major challenge in healthcare. "
      "These patients cannot speak, but their brain, heart, skin and breathing still respond. "
      "Can sensors read that response, fast and reliably enough to help clinicians?")

qs = [("heart", "What does the body do in ten seconds?"), ("brain", "Is there one stress, or several?"), ("person", "Can a model read it in a person it has never seen?")]
slide("question", f"""
{head('Can ten seconds of signals detect acute stress in someone new?')}
<div class="g">
  {''.join(f'<div class="c4 stack gap24 rise" style="--d:{k + 1};">{icon(ic, 144)}<p class="n s" style="color:var(--chance);">{k + 1}</p><h3>{t}</h3></div>' for k, (ic, t) in enumerate(qs))}
</div>""",
      "Aurélien", 25, "Our question",
      "We turned this into one question. Can ten seconds of signals detect acute stress in someone the model has never seen? "
      "We answer it in three steps. What does the body do in ten seconds? Is there one stress, or several? "
      "And can a model read it in a person it has never seen?")

sensors = [(C["brain"], "Brain", "EEG cap, 62 electrodes"), (C["heart"], "Heart", "ECG electrodes on the chest"),
           (C["breath"], "Breathing", "a belt around the chest"), (C["sweat"], "Sweat", "two electrodes on the fingers")]
slide("data", f"""
{head('314 adults watched short videos, wired to four sensors.')}
{two('<div class="{c} stack rise" style="--d:1;"><img class="art" src="assets/img/line_participant_crop.png" style="width:880px; height:560px; object-position:center;" alt="Participant with an EEG cap, chest belt and finger electrodes watching a screen"></div>',
  '<div class="stack gap24">' + "".join(f'<div class="row gap16 rise" style="--d:{k + 2}; align-items:flex-start;"><span style="padding-top:10px;">{mark("dot", c)}</span><div class="stack"><p style="color:var(--ink); font-weight:500;">{a}</p><p class="cap">{b}</p></div></div>' for k, (c, a, b) in enumerate(sensors)) + '</div>'
  + para("Dozens of 10-second clips each, from 84 video themes. After each clip, they rated how they felt.", "lead", f=1))}""",
      "Aurélien", 30, "Data",
      "To learn what these signals mean, we first need people who can tell us how they feel. HABS recorded 314 healthy adults watching ten-second videos, almost 23,000 clips in total. "
      "Four sensors: an EEG cap for the brain, ECG electrodes for the heart, a belt for breathing, and two electrodes on the fingers for sweat. "
      "[click] Each person watched dozens of clips, from 84 video themes, and rated how they felt after each one.")

slide("task", f"""
{head('A binary classification problem.')}
<div class="stack gap48">
  <div class="rise" style="--d:1;">{clip_task_svg()}</div>
  <div class="g">
    <div class="c4 stack gap8 f" data-f="1"><div class="row gap8 mid">{icon("tag", 40)}<p class="lab">Label</p></div><p>Stressful if valence\u00a0≤\u00a04 and arousal\u00a0≥\u00a06, 24% of clips</p></div>
    <div class="c4 stack gap8 f" data-f="1"><div class="row gap8 mid">{icon("magnifier", 40)}<p class="lab">Features</p></div><p>284 measurements from X, or the raw signals for our networks</p></div>
    <div class="c4 stack gap8 f" data-f="2"><div class="row gap8 mid">{icon("gauge", 40)}<p class="lab">Metric</p></div><p>ROC-AUC within each person, robust to imbalance and personal baselines</p></div>
  </div>
</div>""", "Aurélien", 45, "The task",
      "It is a binary classification problem, one prediction per ten-second clip. "
      "The input X is what the four sensors record, from three seconds before the clip up to ten seconds, never after. "
      "The target y comes from the rating given after the clip. "
      "[click] A clip is stressful when valence is 4 or less and arousal 6 or more, which is 24 percent of clips. "
      "From X we compute 284 measurements, or our networks read the raw signals. "
      "[click] The metric is ROC-AUC, computed within each person and then averaged. It needs no threshold, it handles the imbalance, and it removes each person's own baseline.")


slide("cascade", f"""
{head('Finding 1. Brain first, heart next, sweat last.')}
{two('<div class="{c} stack gap24 rise" style="--d:1;">' + cascade_chart() + '<p class="cap">Stress vs calm, average change per second from the start of the clip. Dotted line: no difference.</p></div>',
  '<div class="row gap24 rise" style="--d:2;">' + icon("brain", 88) + icon("heart", 88) + icon("hand", 88) + '</div>'
  + '<div class="stack gap24 f" data-f="1"><p class="lead">In people who stayed calm during the same clips, alpha still dropped, but their heart and sweat showed no extra change.</p>'
  '<p>So the heart and the skin follow what people feel, not just what they see.</p></div>', wide=True)}""",
      "Aurélien", 40, "The body responds in order",
      "First step: what the body does. Finding one. On average, it answers in a fixed order. In the first second, slow waves rise in the brain. "
      "Between one and three seconds, the heart slows and breathing gets shallower. Sweat comes last, from four to ten seconds. "
      "[click] A control tells us what this means. People who stayed calm during the same clips showed the same alpha drop, "
      "but their heart and sweat showed no extra change. So the heart and the skin follow what people feel, not just what they see. Ashley.")

slide("heart", f"""
{head('Finding 2. Under stress, the heart brakes harder.')}
{two('<div class="{c} stack gap24 rise" style="--d:1;">' + ecg_strips() + '</div>',
  '<div class="row gap24 rise" style="--d:2; align-items:center;">' + icon("heart", 104) + '<p class="n l m nw">+5 ms</p></div>'
  + para("Each beat comes about five milliseconds later than in calm clips. The vagus nerve slows the heart.", "lead", d=3)
  + para("We checked twelve ECG measures. Nothing else moves.", f=1, ink=True))}""",
      "Ashley", 35, "The heart",
      "Finding two. The heart surprised us. Under stress, it brakes harder than in calm clips. Each beat comes about five milliseconds later, through the vagus nerve. "
      "[click] We checked twelve ECG measures, beat by beat, and nothing else moves. "
      "This fits an orienting reflex. The body freezes a little to pay attention. Sustained stress and acute pain usually speed the heart up.")

slide("emotions", f"""
{head('Finding 3. Emotions differ on average, not clip by clip.')}
<div class="g fill">
  <div class="c6 stack gap24 rise" style="--d:1;"><p class="lab">On average, over thousands of clips</p>{fingerprint()}</div>
  <div class="c6 stack gap24 f" data-f="1"><p class="lab">Clip by clip</p>{cloud_svg()}{emo_keys()}<p class="cap" style="width:648px;">Each dot is one clip, colored by the emotion felt. Distinct emotions would form islands of color. They mix.</p></div>
</div>""",
      "Ashley", 35, "Types of stress",
      "Second step: is there one stress, or several? Finding three. On average, emotions differ. Fear moves every sensor. Disgust slows the heart without sweat. "
      "Anger raises brain waves and sweat. Sadness barely moves anything. "
      "[click] But on a single clip, these differences vanish. When we map thousands of clips by their body response, the emotions do not form islands. They mix.")

slide("jepa", f"""
{head('Finding 4. In fear, other organs predict sweat better.')}
{two('<div class="{c} rise" style="--d:1;">' + coupling() + '</div>',
  para("We trained networks, without labels, to guess one organ’s signal from the others.", "lead", d=2)
  + para("In fear, and only in fear, the brain, the heart and breathing predict sweat better.", f=1, ink=True)
  + '<div class="row gap16 mid f" data-f="2">' + icon("person", 72) + '<p>It holds on 62 people the networks never saw.</p></div>')}""",
      "Ashley", 40, "One signature",
      "Finding four. Each sensor alone cannot tell emotions apart. So we asked whether the links between organs can. We trained JEPA networks, which learn without labels to guess one organ's signal from the others. "
      "[click] In fear, and only in fear, the brain, the heart and breathing predict sweat better than in neutral clips. "
      "[click] And this holds on 62 people the networks never saw, in two different networks. "
      "Single clips are noisy, but fear leaves one pattern that replicates. Mathias will now show whether a model can read stress in a new person.")

_ab = TB["modality_ablations_284"]
_r = lambda k: _ab[k]["ridge_va"]["within_person_auc"]["mean"]
_all = TB["main_models_284"]["ridge_va_nested_no_pca"]["metrics"]["within_person_auc"]["mean"]
assert (round(_r("only_eda"), 2), round(_all, 2)) == (0.56, 0.57)
assert all(_all - _r(k) > .015 for k in ("drop_eeg", "drop_eda")) and all(_all - _r(k) < .005 for k in ("drop_ecg", "drop_resp"))
slide("sensors", f"""
{head('Finding 5. Brain waves and sweat carry the signal.')}
{two('<div class="{c} stack gap24 rise" style="--d:1;">' + sensor_chart() + '<p class="cap">Ridge trained on one sensor at a time, cross-validation on 208 people</p></div>',
  '<div class="row gap24 rise" style="--d:2;">' + icon("hand", 88) + icon("brain", 88) + '</div>'
  + para("Nine sweat measurements alone score 0.56, almost the 0.57 of all 284.", "lead", d=3)
  + para("Remove brain waves or sweat and the score drops by about two points. Remove the heart or breathing and almost nothing changes.", f=1, ink=True), wide=True)}""",
      "Mathias", 30, "Which sensors",
      "Third step, the models. Until the test set, every score comes from cross-validation, with people and video themes held out together. "
      "Finding five: brain waves and sweat carry the signal. Nine sweat measurements score 0.56 alone, almost the 0.57 of all 284. "
      "[click] Remove the heart or breathing, and almost nothing changes.")

slide("small", f"""
{head('Finding 6. Small networks beat large fine-tuned ones.')}
<div class="stack fill" style="justify-content:center; gap:80px;">
  {size_compare()}
  <div class="stack gap16" style="align-items:center; text-align:center;">
    <p class="lead f" data-f="1" style="max-width:1056px;">We think that with only 228 people to learn from, a big model memorizes the people and the clips instead of the stress.</p>
    <p class="cap f" data-f="1">Frozen, REVE also scores 0.57. Retraining it on our data is what lowers the score.</p>
    <p class="f" data-f="2" style="margin-top:16px;">This may imply that more people would help more than a bigger model.</p>
  </div>
</div>""",
      "Mathias", 35, "Small beats big",
      "Finding six: smaller wins. On top, our EEG network, 2,913 parameters trained from scratch on the raw EEG. "
      "Below, REVE, a foundation model pretrained on 60,000 hours of EEG. We retrained 13 million of its parameters on our data. "
      "The tiny one scores higher, 0.57 against 0.55. "
      "[click] Our hypothesis is that with only 228 people to learn from, a big model memorizes the people and the clips instead of the stress. "
      "Frozen, REVE also scores 0.57, so the retraining is what hurts. "
      "[click] Which may imply that more people would help more than a bigger model.")

net_steps = ""
for k, (ic, lab, t) in enumerate([
        ("network", "CompactMMFBCSPNet", "24 thousand parameters, trained from scratch on the four raw signals."),
        ("switch", "Sensor dropout", "In training, we switch sensors off at random so it does not lean on one."),
        ("gauge", "Score", "AUC 0.56, like the Ridge baseline on 284 hand-made measurements."),
        ("magnifier", "Our hypothesis", "Ten seconds carry a weak, mostly linear signal that hand-made measurements already capture.")]):
    anim = 'rise" style="--d:2;"' if k == 0 else f'f" data-f="{k}"'
    net_steps += f'<div class="stack gap8 {anim}><div class="row gap8 mid">{icon(ic, 40)}<p class="lab">{lab}</p></div><p>{t}</p></div>'
slide("network", f"""
{head('Finding 7. Raw signals match hand-made features.')}
<div class="g fill" style="align-items:center;">
  <div class="c8 rise" style="--d:1;">{mm_net_svg()}</div>
  <div class="c4 stack gap32">{net_steps}</div>
</div>""",
      "Mathias", 45, "Our network",
      "Finding seven: raw signals are enough. We built our own small network, CompactMMFBCSPNet, 24 thousand parameters, that reads all four signals at once, raw. "
      ""
      "A gate then weighs the sensors. [click] In training, we switch sensors off at random, so that it does not lean on just one. "
      "[click] With no hand-made measurements at all, it matches the 284 measurements we built by hand. "
      "[click] Our hypothesis is that ten seconds carry a weak, mostly linear signal, and hand-made measurements already capture it. "
      "Which may imply that the next gain comes from combining models that make different errors.")

steps = [("database", "Trained on", "The development block, 228 people, 66 themes, 12,693 clips. Hyperparameters set by cross-validation."),
         ("balance", "Combined", "Each model's score is standardized, then the 29 scores are averaged. No weight is learned."),
         ("lock", "Frozen before the test", "Six ways to combine were compared in cross-validation and the best kept. Nothing changed after that, and the test set was scored once.")]
steps_html = ""
for k, (ic, lab, t) in enumerate(steps):
    steps_html += f'<div class="stack gap8 f" data-f="{k + 1}"><div class="row gap8 mid">{icon(ic, 40)}<p class="lab">{lab}</p></div><p>{t}</p></div>'
slide("fusion", f"""
{head('The final model is a 6-family stack of 29 models.')}
<div class="g fill" style="align-items:center;">
  <div class="c7 rise" style="--d:1;">{stack_svg()}</div>
  <div class="c5 stack gap48">{steps_html}</div>
</div>""",
      "Mathias", 40, "The final model",
      "Our final model is the 6-family stack. It averages 29 models: hand-built body and brain measurements, frozen foundation models like REVE, brain connectivity, and small networks on the raw signals. "
      "[click] All are trained on the development block, 228 people. [click] Each model's score is standardized, then the 29 scores are averaged with equal weights. No weight is learned. "
      "[click] We picked this rule among six by cross-validation, then froze it and tested it once.")

slide("testset", f"""
{head('The test set.')}
<div class="row fill mid" style="justify-content:center;"><div class="stack gap16 rise" style="--d:1;">{testset_svg()}<p class="cap" style="text-align:center;">n is the number of people scored, those with at least three stress clips and three other clips.</p></div></div>""",
      "Mathias", 25, "The test set",
      "Here is our test set. HABS warned that a model can look good just by recognizing the video, so we hold out both people and video themes. "
      "The development block, 55 percent of the clips, is for training and every model choice. "
      "Then three test blocks: new people, our main test, new videos, and both new.")

nh, nv, nb = ho["test_new_person"], ho["test_new_video"], ho["test_new_both"]
assert (nv["n"], nb["n"], round(nv["stack"][0], 2), round(nv["ridge"][0], 2), round(nb["stack"][0], 2), round(nb["ridge"][0], 2)) == (71, 30, .67, .63, .55, .57)
lw = HC["master_final_stack"]["locked_holdout_verification"]["splits"]["test_new_person"]["locked_winner"]
assert abs(lw["within_person_auc"]["mean"] - nh["stack"][0]) < 1e-3
n_new = lw["within_person_auc"]["n"]
n_up = round(lw["paired_gains"]["ridge_va_284"]["frac_improved"] * n_new)
assert (n_new, n_up) == (78, 50), (n_new, n_up)
_cells = lambda r, cls, f: "".join(f'<p class="{cls}{" f" if f else ""}"' + (f' data-f="{f}"' if f else "") + f' style="{st}">{v}</p>' for v, st in zip(r, ("", "text-align:right;", "text-align:right;", "text-align:right;")))
res_rows = (_cells(("Test block", "n", "Stack", "Ridge"), "cap", None)
            + _cells(("New people", nh["n"], f'{nh["stack"][0]:.2f}', f'{nh["ridge"][0]:.2f}'), "lead", None)
            + "".join(_cells((name, h["n"], f'{h["stack"][0]:.2f}', f'{h["ridge"][0]:.2f}'), "", 2) for name, h in (("New videos", nv), ("Both new", nb))))
assert nh["n"] == n_new
slide("result", f"""
{head('The results.')}
<div class="g fill" style="align-items:center;">
  <div class="c5 stack gap24 rise" style="--d:1;"><p class="n xl nw" style="font-size:160px; font-weight:600; margin-left:-4px;"><span class="m" style="font-size:96px; font-weight:500; letter-spacing:-.02em;">AUC&nbsp;</span>{nh["stack"][0]:.2f}</p><p class="lead">6-family stack, new people, n = {n_new}</p>
    <div style="display:grid; grid-template-columns:repeat(4, auto); justify-content:start; column-gap:40px; row-gap:8px; margin-top:24px;">{res_rows}</div></div>
  <div class="c7 stack gap24 f" data-f="1">{people_svg(n_new, n_up)}<p class="cap"><span class="m">{n_up} of the {n_new}</span> new people score higher than with the Ridge baseline.</p></div>
</div>""",
      "Mathias", 40, "The result",
      "Here is the result. On the 78 new people of the test set, the 6-family stack reaches an AUC of 0.59, against 0.56 for the Ridge baseline. "
      "[click] 50 of these 78 people get a better score than with the Ridge baseline. "
      "[click] On new videos, 71 people, the stack reaches 0.67 against 0.63. On both new, only 30 people, there is no gain, 0.55 against 0.57. Ashley.", dark=True)

slide("trend", f"""
{head('Finding 8. Two minutes turn a signal into a trend.')}
{two('<div class="{c} stack gap24 rise" style="--d:1;">' + monitoring_chart(only_ours=True) + '<p class="cap">Ridge baseline, AUC when several clips of the same state are combined (offline simulation)</p></div>',
  '<div class="rise" style="--d:2;">' + icon("stopwatch", 120) + '</div>'
  + para("One clip is too noisy for an alarm. Two minutes of clips are much more reliable.", d=3, ink=True)
  + para("A monitor should show a trend over a minute or two, not a second-by-second alarm.", "lead", f=1), wide=True)}""",
      "Ashley", 25, "Signal to trend",
      "Finding eight. What does this mean for a monitor? One ten-second clip is still too noisy for an alarm. "
      "But combine ten clips, under two minutes, and even our Ridge baseline climbs from 0.57 to 0.68. "
      "[click] So a monitor should track a trend over a minute or two, not raise a ten-second alarm.")

slide("pain", f"""
{head('Next: tell pain apart from distress in children.')}
{two('<div class="{c} stack rise" style="--d:1;"><img class="art" src="assets/img/line_infant_care_crop.png" style="width:880px; height:512px; object-position:center;" alt="Adult hand holding a newborn hand, with a sensor on the baby foot"></div>',
  '<div class="stack gap32">'
  + para('In a young child, pain mixes the injury signal with <span class="m">distress</span>. Monitors cannot separate them.', "lead", f=1)
  + para('In healthy adults, we now have a reference for distress without pain. Brain first, a braking heart, late sweat, and fear coupling into sweat.', f=2)
  + para('Next, with clinicians, we test whether this profile separates distress from painful procedures.', f=3, ink=True)
  + '</div>')}""",
      "Ashley", 35, "Next",
      "This brings us back to the patients who cannot speak. [click] In a young child, pain mixes the injury signal with fear and distress, "
      "and today's monitors cannot separate them. [click] In healthy adults, we now have a reference for distress without pain. "
      "The brain reacts first, the heart brakes, sweat comes last, and in fear, brain, heart and breathing move with sweat. "
      "[click] Next, with clinicians, we test whether this profile separates distress from painful procedures in children.")

recap = [(f'{ho["test_new_person"]["stack"][0]:.2f}', "AUC of the 6-family stack on new people, from the test set."),
         ("+5 ms", "The heart brakes harder under stress. Nothing else on the ECG moves."), ("2,913", "parameters trained from scratch beat 13 million fine-tuned."),
         ("2 min", "turn a noisy ten-second signal into a usable trend.")]
slide("close", f"""
<h2 class="rise" style="margin-top:32px;">Ten seconds reveal a response, not yet an alarm.</h2>
<div class="g" style="margin-top:96px;">
  {''.join(f'<div class="c3 stack gap24 rise" style="--d:{k + 1};"><p class="n l m nw">{n}</p><p>{t}</p></div>' for k, (n, t) in enumerate(recap))}
</div>
<div class="fill"></div>
<div class="row between" style="align-items:flex-end;">
  <div class="stack gap8 rise" style="--d:5;">{names()}<p class="cap">Team 12, mentored by Andrew Jeyathasan. Code, aggregates and paper: github.com/mathiaschebbah/habs</p></div>
  <img class="rise" src="assets/img/qr.png" style="--d:6; width:192px; height:192px; background:#FCFAFA; border-radius:16px; padding:16px;" alt="QR code to the GitHub repository">
</div>""", "Ashley", 25, "Thank you",
      "To sum up. Our result: 0.59, the AUC of our 6-family stack on new people. "
      "Plus five milliseconds: the heart brakes harder, and nothing else on the ECG moves. 2,913 parameters beat thirteen million. And two minutes to turn the signal into a trend. "
      "Ten seconds reveal a response, not yet an alarm. Our code and paper are public. Thank you.", dark=True)


# ---------- Q&A backups ----------
def backup(sid, title, rows, notes):
    body = (head(title) + '<div class="g" style="row-gap:64px;">'
            + "".join(f'<div class="c6 stack gap16"><p class="lab">{k}</p><p class="lead">{v}</p></div>' for k, v in rows) + "</div>")
    slide(sid, body, "Any", 0, title, notes, backup=True)


def nw(*parts):
    return ", ".join(f'<span class="nw">{p}</span>' for p in parts)


backup("b_label", "Is the label really stress?", [
    ("Negative emotion first", "89% of stress trials name a negative emotion first, 97% within the top three."),
    ("What it measures", "Brief threat appraisal. The heart slows (orienting reflex), while sustained stress or pain speeds it up."),
    ("Stricter thresholds", "Valence ≤ 2, arousal ≥ 8: sweat and delta effects about double, heart slowing shrinks."),
    ("Ground truth", "Self-report, which HABS recommended as the starting point.")],
    "The label captures self-reported unpleasant, activated moments. 89 percent name a negative emotion first. It measures brief threat appraisal rather than sustained clinical stress.")
backup("b_leak", "What does the model pick up?", [
    ("Same video, different viewers", "Ranking viewers of the same clip gives 0.525 [0.511, 0.540], well below the within-person score."),
    ("Before the clip", "Pretrained models on the 3 s before onset: 0.537, consistent with carryover from the previous trial."),
    ("Shuffled labels", "Full average: 0.512 [0.498, 0.526]."),
    ("Leaks we closed", "Per-person centering on all trials, a bidirectional encoder, seen video themes, post-clip seconds.")],
    "If asked whether we decode the person or the video: within the same clip, ranking viewers drops to 0.525, which suggests that part of what transfers is the shared response to the clip. The pre-clip score of 0.537 fits carryover between trials.")
slide("b_models", f"""
{head('All model scores')}
{two('<div class="{c} stack rise">' + deep_dots() + '</div>',
  '<div class="stack gap16"><p class="lab">Tabular, 284 features</p><p style="color:var(--ink);">' + nw("Ridge 0.57", "random forest 0.56", "XGBoost 0.55", "logistic 0.55", "HistGBDT 0.55", "MLP 0.53") + '</p></div>'
  + '<div class="stack gap16"><p class="lab">Riemannian geometry</p><p style="color:var(--ink);">0.56</p></div>')}""", "Any", 0, "All model scores",
      "All scores are within-person ROC-AUC on 208 eligible development participants, out of 314 adults, with unseen people and unseen themes and a strict 10-second window.", backup=True)
slide("b_ecg", f"""
{head('Twelve ECG measures, stress vs calm')}
{two('<div class="{c} stack rise">' + ecg_forest() + '</div>',
  '<div class="stack gap16"><p class="row gap16 mid">' + mark("dot", C["magenta"]) + 'Changes: RR interval +5 ms, heart rate</p>'
  '<p class="row gap16 mid">' + mark("hollow") + 'QT measures: back to zero once heart rate is accounted for</p>'
  '<p class="row gap16 mid">' + mark("dot", C["chance"]) + 'Six others stay flat</p></div>')}""", "Any", 0, "ECG details",
      "Twelve beat-level ECG measures. Only the RR interval and heart rate change. The four QT measures follow heart rate and go back to about zero after correction.", backup=True)
slide("b_params", f"""
{head('Score against model size')}
{two('<div class="{c} stack rise">' + params_chart() + '</div>',
  '<p>Our networks, in magenta, train 3 to 100 thousand parameters. Training 0.8 to 20 million parameters on our data scores lower.</p>', wide=True)}""", "Any", 0, "Model size",
      "Score against trainable parameters. Our small networks reach 0.56 to 0.57. Frozen foundation models with large body encoders, and fine-tuned ones from 13 to 20 million parameters, score 0.52 to 0.555.", backup=True)
backup("b_simple", "More complexity, lower score", [
    ("Random forest", "Depth 3 scores 0.56. Unlimited depth falls to 0.53."),
    ("Neural network", "A strong weight penalty scores 0.55. A weak one falls to 0.51."),
    ("All five families", "Ridge, logistic regression and XGBoost also lose when regularization weakens."),
    ("Why we stop at 10 s", "The 2 s after the clip lift XGBoost by 2 points, to 0.57, while Ridge and random forest stay flat. The rating screen can appear then.")],
    "Every step toward more complexity lowers the score on new people and themes. Boosted trees are the only model that gains from the two seconds after the clip, which is why we cut at ten seconds.")
backup("b_stack", "Why averaging works", [
    ("Different errors", "Body predictions barely correlate with brain models, r = 0.045 with Riemannian geometry, 0.104 with raw-EEG networks and 0.127 with frozen foundation models."),
    ("Each family counts", "Leaving out the frozen foundation models costs 0.004 AUC, the body measurements 0.003. Both losses are significant."),
    ("Raw signals only", "Without hand-made features or pretrained models, an ensemble of raw-signal networks reaches 0.591."),
    ("EEG only", "The four frozen EEG foundation models together reach 0.588.")],
    "The gain comes from averaging families that make different errors. Body and brain predictions correlate at r = 0.045 to 0.127. Leaving out the frozen foundation models or the body measurements lowers the score significantly.")
slide("b_jepa", f"""
{head('Coupling into sweat, by emotion')}
{two('<div class="{c} stack gap24 rise">' + jepa_chart() + keys(("PhysioJEPA", C["plum"]), ("REVE multimodal JEPA", C["magenta"]), shape="mk") + '</div>',
  '<p>Gain in how well brain, heart and breathing predict sweat, compared with neutral clips. 62 held-out people, 95% intervals.</p>')}""", "Any", 0, "JEPA details",
      "PhysioJEPA plus 0.046, interval 0.015 to 0.081. REVE multimodal JEPA plus 0.050, interval 0.012 to 0.090. The other emotions are near zero.", backup=True)
backup("b_net", "Inside our four-signal network", [
    ("EEG branch", "24 temporal filters at 0.1, 0.2 and 0.4 s, one spatial filter each over 62 channels, log band power."),
    ("Body branches", "ECG at 128 Hz, skin and breathing at 16 Hz. Two convolutions each, then level and spread before, early and late in the clip."),
    ("Fusion", "Each branch gives 40 numbers. A gate weighs the sensors; the head predicts stress, valence and arousal."),
    ("Training", "Sensors dropped 25% of the time, one stress head per branch, a ranking loss within each person.")],
    "CompactMMFBCSPNet, 24,083 parameters, trained from scratch on the strict -3 to 10 s window. With large body encoders (774k parameters) the multimodal model fell to 0.525.")
backup("b_habs", "What HABS can reuse", [
    ("Evaluation protocol", "Unseen people and content, locked test sets, controls that land at chance."),
    ("Signals that matter", "Nine skin-conductance features reach 0.56 alone. With EEG delta, they carry most of the signal."),
    ("Model recipe", "Fine-tuning EEGPT cost 52 times the GPU time of its frozen version, for a lower score. Freeze, keep models small, average."),
    ("Data fix", "97% of raw ECG traces had an inverted lead. We correct it per recording.")],
    "Protocol, signals, recipe and the ECG polarity fix. Code, aggregates and paper are public; raw data stays with HABS.")
backup("b_time", "Will it hold over time?", [
    ("One week later", 'Sweat alone loses about 4 points, <span class="nw">0.56 to 0.52</span>. EEG stays stable. 169 people came back.'),
    ("Personal calibration", "Naive retraining on a newcomer still scores lower than the generic model at 40 trials."),
    ("Brain-to-heart forecast", "EEG cuts heart-rate error by 0.11 bpm over a linear body model, 0.01 over boosted trees."),
    ("Ten-second HRV", "Correlates only r = 0.43 with a 60-second window. Heartbeat-evoked potentials show no stress effect.")],
    "Longitudinal: 169 people came back one week later. Personalization still lowered accuracy at 40 labeled trials. The brain-to-heart gain vanishes against a strong body model.")


# ---------- assemble ----------
main = [s for s in SLIDES if not s["backup"]]


def section(k, s):
    page = "Backup" if s["backup"] else f"{k:02d} / {len(main):02d}"
    foot = "" if s["sid"] in ("cover", "close") else f'<div class="foot"><span></span><span>{page}</span></div>'
    body = s["body"]
    if "</h2>" in body and s["sid"] != "close":  # everything under the heading is centred in the remaining height
        h, rest = body.split("</h2>", 1)
        body = f'{h}</h2><div class="body">{rest}</div>'
    return (f'<section id="{s["sid"]}" class="slide{" dark" if s["dark"] else ""}" data-speaker="{s["speaker"]}" data-time="{s["secs"]}" data-title="{html.escape(s["title"])}">'
            f'{body}{foot}<aside>{s["speaker"]}, {s["secs"]} s\n\n{html.escape(s["notes"])}</aside></section>')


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
    print(f"  {who:9s} {t // 60}:{t % 60:02d}  {w} words, {w / max(t, 1) * 60:.0f} wpm")
visible = "".join(s["body"] for s in SLIDES)
assert "·" not in visible, "middle dot left on a slide"
assert not re.search(r'class="[^"]*\brule\b', visible), "separator rule left on a slide"
assert "—" not in visible + "".join(s["notes"] for s in SLIDES), "em dash left"

lines = ["# Team 12, HABS Neuro-AI Hackathon 2026: speaker script (v9)", "",
         f"Planned {total // 60}:{total % 60:02d} of speech for a 10:00 slot. [click] marks a click that reveals the next element.", ""]
for k, s in enumerate(main):
    lines += [f"## {k + 1}. {s['title']} ({s['speaker']}, {s['secs']} s)", "", s["notes"], ""]
lines += ["## Backup slides for questions", ""] + [f"- **{s['title']}**: {s['notes']}" for s in SLIDES if s["backup"]]
(ROOT / "speaker_script.md").write_text("\n".join(lines) + "\n")
(ROOT / "render").mkdir(exist_ok=True)
(ROOT / "render/notes.json").write_text(json.dumps([{"title": s["title"], "speaker": s["speaker"], "secs": s["secs"],
                                                     "notes": s["notes"].replace("[click] ", "")} for s in SLIDES], indent=1))
