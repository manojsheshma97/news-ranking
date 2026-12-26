"""Draws the architecture diagram, wide for computers and tall for phones.

The files work on their own, so the README, the app and a website can all use them.
Run: .venv/bin/python docs/draw_architecture.py      (writes static/architecture*.svg)
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "static"
STYLE = """<style>
.bg{fill:#fff}.box{fill:#f5f5f7}.key{fill:#0b7570}.t{fill:#1d1d1f;font-weight:600;font-size:15px}
.s{fill:#6e6e73;font-size:12.5px}.h{fill:#6e6e73;font-weight:600;font-size:13px}.key~.t{fill:#fff}.key~.s{fill:#dff1ef}
.a{stroke:#8e8e93;stroke-width:1.5;fill:none}
@media(prefers-color-scheme:dark){.bg{fill:#1c1c1e}.box{fill:#2c2c2e}.t{fill:#f5f5f7}.s,.h{fill:#a1a1a6}}
text{font-family:system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif}</style>"""
# Each row is a stage: (heading, [(title, line 1, line 2, is the main box)])
BUILD = ("Build: about 10 seconds, on this computer", [
    ("Public data", "81,634 articles from 2015", "and 2016, with share counts", False),
    ("Features", "Publisher, words, time and", "shares known at that hour", False),
    ("Train and test", "Learns from old dates,", "scored on newer ones", False),
    ("Saved results", "Rankings for five waiting", "times, and a headline model", True)])
USE = ("Use: explore a day, or try a headline", [
    ("Web pages", "Ranking and Developer,", "plain HTML and JavaScript", False),
    ("API", "FastAPI checks the topic,", "day and waiting time", False),
    ("Ranking", "Reads the saved ranking, or", "scores a new headline", True),
    ("Answer", "Ten picks, each marked", "against the real top ten", False)])
W, H = 200, 92
LABEL = ("Architecture. Build: public data becomes features, which train and test the models; rankings and a headline model are saved. "
         "Use: web pages call the API, which reads a saved ranking or scores a headline, and checks each pick against the real result.")


def box(x, y, item, width=W):
    title, one, two, key = item
    return (f'<g><rect class="{"key" if key else "box"}" x="{x}" y="{y}" width="{width}" height="{H}" rx="16"/>'
            f'<text class="t" x="{x + 16}" y="{y + 29}">{title}</text><text class="s" x="{x + 16}" y="{y + 51}">{one}</text>'
            f'<text class="s" x="{x + 16}" y="{y + 69}">{two}</text></g>')


def arrow(x1, y1, x2, y2):
    """A straight line with a small head, going right or down."""
    head = f"M{x2 - 7} {y2 - 5}L{x2} {y2}L{x2 - 7} {y2 + 5}" if y1 == y2 else f"M{x2 - 5} {y2 - 7}L{x2} {y2}L{x2 + 5} {y2 - 7}"
    return f'<path class="a" d="M{x1} {y1}L{x2} {y2}"/><path class="a" d="{head}"/>'


def picture(width, height, parts):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{LABEL}">{STYLE}'
            f'<rect class="bg" width="{width}" height="{height}" rx="18"/>{"".join(parts)}</svg>\n')


def wide():
    gap, left, parts = 28, 24, []
    x = [left + i * (W + gap) for i in range(4)]
    for (heading, items), y in ((BUILD, 52), (USE, 226)):
        parts.append(f'<text class="h" x="{left}" y="{y - 18}">{heading}</text>')
        parts += [box(x[i], y, item) for i, item in enumerate(items)]
        parts += [arrow(x[i] + W + 5, y + H / 2, x[i + 1] - 5, y + H / 2) for i in range(3)]
    # The saved models feed the prediction box.
    start, end, drop = x[3] + W / 2, x[2] + W / 2, 52 + H
    parts.append(f'<path class="a" d="M{start} {drop + 5}V{drop + 22}Q{start} {drop + 34} {start - 12} {drop + 34}H{end + 12}'
                 f'Q{end} {drop + 34} {end} {drop + 46}V221"/><path class="a" d="M{end - 5} 214L{end} 221L{end + 5} 214"/>')
    return picture(x[3] + W + left, 342, parts)


def tall():
    width, left, step, parts, y = 300, 20, H + 26, [], 46
    for heading, items in (BUILD, USE):
        parts.append(f'<text class="h" x="{left}" y="{y - 16}">{heading}</text>')
        for i, item in enumerate(items):
            parts.append(box(left, y, item, width - 2 * left))
            if i < 3:
                parts.append(arrow(width / 2, y + H + 4, width / 2, y + step - 4))
            y += step
        y += 26
    return picture(width, y - 32, parts)


(OUT / "architecture.svg").write_text(wide())
(OUT / "architecture-phone.svg").write_text(tall())
