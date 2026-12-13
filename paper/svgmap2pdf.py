#!/usr/bin/env python3
"""Vector PDF of the Mermaid pipeline map (docs/design/fig/pipeline-map-1213.svg) for the paper's appendix.

Mermaid writes every label as an HTML <foreignObject>, which rsvg-convert does not draw (the PDF would have boxes and no text).
This script replaces each foreignObject by <text> lines (greedy wrap at the box width, measured with Noto Sans, font size shrunk until
the lines fit the box height Mermaid computed) and then calls `rsvg-convert -f pdf`.
Usage: svgmap2pdf.py IN.svg OUT.pdf
"""
import html, re, subprocess, sys, tempfile
from PIL import ImageFont

FONT = "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf"
LINE_H = 21.0  # Mermaid: line-height 1.5 x 14 px

def wrap(text, font_size, width):
    f = ImageFont.truetype(FONT, 100)
    def w(t): return f.getlength(t) * font_size / 100.0
    out = []
    for para in text.split("\n"):
        cur = ""
        for word in para.split(" "):
            cand = word if not cur else cur + " " + word
            if cur and w(cand) > width:
                out.append(cur); cur = word
            else:
                cur = cand
        out.append(cur)
    return out, max(w(l) for l in out)

def convert(m):
    attrs, inner = m.group(1), m.group(2)
    W = float(re.search(r'width="([\d.]+)"', attrs).group(1))
    H = float(re.search(r'height="([\d.]+)"', attrs).group(1))
    color = re.search(r'color:\s*(rgb\([^)]*\)|#[0-9a-fA-F]+)', inner)
    fill = color.group(1) if color else "#28253D"
    t = re.sub(r"<br\s*/?>", "\n", inner)
    t = html.unescape(re.sub(r"<[^>]+>", "", t)).strip()
    want = max(1, round(H / LINE_H))
    nowrap = "nowrap" in inner
    size = 14.0
    while True:
        lines, mw = wrap(t, size, W + 1e6 if nowrap else W)
        if (len(lines) <= want and mw <= W + 1) or size <= 7.5:
            break
        size -= 0.5
    lh = size * 1.5
    y0 = (H - lh * len(lines)) / 2 + lh * 0.72
    tsp = "".join('<tspan x="%.1f" y="%.1f">%s</tspan>' % (W / 2, y0 + i * lh, html.escape(l, quote=False)) for i, l in enumerate(lines))
    return ('<text text-anchor="middle" font-family="Noto Sans" font-size="%.1f" fill="%s">%s</text>' % (size, fill, tsp))

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8").read()
s, n = re.subn(r"<foreignObject([^>]*)>(.*?)</foreignObject>", convert, s, flags=re.S)
s = s.replace('width="100%"', 'width="2786" height="5241"', 1)  # absolute size for the PDF page
with tempfile.NamedTemporaryFile("w", suffix=".svg", delete=False, encoding="utf-8") as f:
    f.write(s); tmp = f.name
subprocess.run(["rsvg-convert", "-f", "pdf", "-o", dst, tmp], check=True)
print("converted %d labels -> %s" % (n, dst))
