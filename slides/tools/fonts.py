"""Static Inter TTFs for the editable PPTX: the deck's own variable Inter (latin subset, SIL OFL)
cut at the five weights the slides use, one family name per weight so PowerPoint can pick them."""
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "assets/fonts/Inter-latin-770137.woff2"
OUT = ROOT / "render/fonts"
OUT.mkdir(parents=True, exist_ok=True)
WEIGHTS = {300: "Light", 400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold"}



for w, style in WEIGHTS.items():
    f = instancer.instantiateVariableFont(TTFont(SRC), {"wght": w})
    fam = "Inter" if w == 400 else f"Inter {style}"
    name = f["name"]
    for nid in (1, 2, 3, 4, 6, 16, 17):
        name.removeNames(nameID=nid)
    for nid, s in {1: fam, 2: "Regular", 3: f"Inter-{style}-deck", 4: f"Inter {style}", 6: f"Inter-{style}"}.items():  # no typographic family: each weight is its own family
        name.setName(s, nid, 3, 1, 0x409)
        name.setName(s, nid, 1, 0, 0)
    f["OS/2"].usWeightClass = w
    f["OS/2"].fsSelection = (f["OS/2"].fsSelection & ~0b1100001) | 0b1000000  # REGULAR bit only
    f["head"].macStyle = 0
    f.flavor = None
    f.save(OUT / f"Inter-{style}.ttf")
    print("Inter", style)
