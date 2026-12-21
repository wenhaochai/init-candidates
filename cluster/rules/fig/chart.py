"""The default look for data charts: thin black axes with outside ticks, no grid, Mono tick numbers, values and names written
at the marks, our series solid orange, the reference grey with a 45 degree hatch. Drawn as SVG, rendered by Chromium.

    from chart import *
    a = Axes('RL training step', 'Solved tasks (%)', x=(0, 125), y=(20, 75), xticks=range(0, 126, 25), yticks=range(20, 71, 10))
    a.line(steps, before, 'pass@4', REF)        # grey, hatched dots; the last value in bold with the name under it
    a.line(steps, after, 'pass@1', OURS)        # draw ours last, on top
    save('name', a)                             # name.png (white margin 8%) and name.pdf (no margin, vector)

    b = Bars('Tool calls per episode', ['Edit', 'Run tests'], {'before RL': [2.0, 1.3], 'after RL': [3.0, 2.9]}, ticks=range(0, 4))
    save('name', b)

Several panels in a row: save('name', a, b). Sizes are px of a 1600 px wide chart; save() prints the text size in pt at the
placement width. Needs Pillow and Playwright with a Chromium (CHROME=<path of the browser>), see render_schematic.py."""
import json
import math
import os
from pathlib import Path

from PIL import Image, ImageChops, ImageFont

F = Path(__file__).resolve().parent / 'fonts'
INK, ORANGE, GREY, BAND, MUTED = '#111', '#FF631F', '#CDCDCD', '#E2E2E2', '#8A8A8A'
OURS, REF = (ORANGE, ORANGE), (GREY, 'hatch')       # (stroke, fill); a further series is solid(colour)
solid = lambda colour: (colour, colour)
FACES = ''.join(f'@font-face{{font-family:{n};src:url({(F / f).as_uri()});font-weight:{w}}}' for n, f, w in (
    ('IS', 'InstrumentSans-Medium.ttf', 500), ('IS', 'InstrumentSans-SemiBold.ttf', 600), ('JM', 'JetBrainsMono.ttf', '100 800')))
NAME, TICK, AXIS, VALUE, BOLD, END = ('500 38px IS', '400 34px JM', '500 39px IS', '500 36px IS', '600 36px IS', '600 44px IS')


def text(x, y, s, font=NAME, anchor='start', fill=INK, extra=''):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" style="font:{font};fill:{fill}" {extra}>{s}</text>'


def stroke(d, colour=INK, width=3):
    return f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linejoin="round"/>'


def mark(shape, box, colour, fill, width):
    """A filled shape with an outline. The hatch is real lines clipped to the shape, not an SVG pattern: Chromium writes a
    pattern into a PDF as a coarse bitmap."""
    if fill != 'hatch':
        return f'<{shape} fill="{fill}" stroke="{colour}" stroke-width="{width}"/>'
    x0, y0, x1, y1 = box
    step, mark.n = 11 * math.sqrt(2), mark.n + 1
    ks = range(math.floor((x0 + y0) / step), math.ceil((x1 + y1) / step) + 1)
    lines = ''.join(f'M{k * step - y0:.1f} {y0:.1f}L{k * step - y1:.1f} {y1:.1f}' for k in ks)
    return (f'<clipPath id="c{mark.n}"><{shape}/></clipPath><{shape} fill="#fff"/><path d="{lines}" clip-path="url(#c{mark.n})" '
            f'stroke="{GREY}" stroke-width="5"/><{shape} fill="none" stroke="{colour}" stroke-width="{width}"/>')


mark.n = 0


def width_of(s, size=38):
    return ImageFont.truetype(str(F / 'InstrumentSans-Medium.ttf'), size).getlength(s)


def power(v):
    """Tick text of a log axis: 3×10^18 with a raised exponent."""
    e = math.floor(math.log10(v) + 1e-9)
    m = v / 10 ** e
    return ('' if abs(m - 1) < 1e-6 else f'{m:.3g}×') + f'10<tspan dy="-14" style="font-size:24px">{e}</tspan>'


class Axes:
    """A line chart. x and y are the ranges; xlog/ylog for log axes; xfmt/yfmt turn a tick value into its text."""

    def __init__(self, xlabel, ylabel, x, y, xticks, yticks, xlog=False, ylog=False, xfmt=None, yfmt='{:g}'.format, w=1155, h=730):
        self.w, self.h, self.body, self.over, self.ends = w, h, '', '', []
        s = lambda r, log: (lambda v: ((math.log(v) - math.log(r[0])) / (math.log(r[1]) - math.log(r[0]))) if log else (v - r[0]) / (r[1] - r[0]))
        fx, fy = s(x, xlog), s(y, ylog)
        self.X, self.Y = lambda v: fx(v) * w, lambda v: h - fy(v) * h
        xfmt, o = xfmt or (power if xlog else '{:g}'.format), stroke(f'M0 0V{h}H{w}')
        for v in yticks:
            o += stroke(f'M0 {self.Y(v):.1f}h-14') + text(-32, self.Y(v) + 12, yfmt(v), TICK, 'end')
        for v in xticks:
            o += stroke(f'M{self.X(v):.1f} {h}v14') + text(self.X(v), h + 60, xfmt(v), TICK, 'middle')
        left = 32 + 20.4 * max(len(yfmt(v)) for v in yticks) + 48
        self.axes = o + text(w / 2, h + 135, xlabel, AXIS, 'middle') + text(0, 0, ylabel, AXIS, 'middle', extra=f'transform="translate({-left:.0f} {h / 2}) rotate(-90)"')
        self.left, self.right, self.top, self.bottom = left + 40, 0, 40, h + 150

    def path(self, xs, ys):
        return 'L'.join(f'{self.X(a):.1f} {self.Y(b):.1f}' for a, b in zip(xs, ys))

    def band(self, xs, low, high, name='', at=None):
        """A grey range behind the lines (seed noise, a human range); name sits above its upper edge at x value `at`."""
        self.body = f'<path d="M{self.path(xs, high)}L{self.path(xs[::-1], low[::-1])}Z" fill="{BAND}"/>' + self.body
        if name:
            i = min(range(len(xs)), key=lambda k: abs(self.X(xs[k]) - self.X(at or xs[0])))
            self.over += text(self.X(xs[i]) + 20, self.Y(high[i]) - 24, name, '500 34px IS', fill=MUTED)

    def line(self, xs, ys, name='', kind=OURS, dots=True, fmt='{:.1f}'.format, start='above', fit=None, width=8):
        """dots: True for every point, or the x values that get one (a dense curve). start: 'above', 'left' or None, the
        first value. fit=(xs, ys): draw this line and keep the dots on the data. name: the value and the name at the end."""
        c, f = kind
        thin = fit and kind is REF                   # a reference fit stays visible on its band
        self.body += stroke('M' + self.path(*(fit or (xs, ys))), '#A8A8A8' if thin else c, 3 if thin else width)
        for a, b in zip(xs, ys):
            if dots is True or (dots and a in dots):
                x, y, q = self.X(a), self.Y(b), 19 if width >= 8 else 13
                self.body += mark(f'circle cx="{x:.1f}" cy="{y:.1f}" r="{q}"', (x - q, y - q, x + q, y + q), c, f, 7 if width >= 8 else 6)
        if start:
            x, y = self.X(xs[0]), self.Y(ys[0])
            self.over += text(x, y - 42, fmt(ys[0]), VALUE, 'middle') if start == 'above' else text(x - 34, y + 13, fmt(ys[0]), VALUE, 'end')
        if name:
            self.ends.append([self.Y(ys[-1]) + 4, self.X(xs[-1]) + 42, fmt(ys[-1]), name])

    def svg(self):
        self.ends.sort()
        for _ in range(50):                          # two lines of text per series: keep 96 px between them
            for p, q in zip(self.ends, self.ends[1:]):
                d = 96 - (q[0] - p[0])
                if d > 0.5:
                    p[0] -= d / 2
                    q[0] += d / 2
        o = self.body + self.axes + self.over
        for y, x, v, n in self.ends:
            o += text(x, y, v, END) + text(x, y + 40, n, '500 34px IS')
            self.right = max(self.right, x + max(width_of(n, 34), width_of(v, 46)) - self.w)
        return o


class Bars:
    """Horizontal bars from 0: one group per category, the series in order {name: values}, the last one ours. With one series,
    `ours` lists the categories in orange and the others are hatched. legend=False for the later panels of a row."""

    def __init__(self, xlabel, cats, series, ticks, ours=(), fmt='{:g}'.format, legend=True, names=True, w=1060):
        n, o, ticks = len(series), '', list(ticks)
        g, bar = (176, 60) if n > 1 else (128, 88)
        g += 70 * max(0, n - 2)
        X, self.w, self.h = (lambda v: v * w / ticks[-1]), w, g * len(cats) + 14
        kinds = [REF] * (n - 1) + [OURS]
        if n > 2:
            kinds = [REF] + [solid(INK)] * (n - 2) + [OURS]
        for i, cat in enumerate(cats):
            y, mid = 24 + g * i, 24 + g * i + (70 * n - 4 if n > 1 else bar) / 2
            o += stroke(f'M0 {mid}h-14') + (text(-34, mid + 13, cat, NAME, 'end') if names else '')
            for j, vals in enumerate(series.values()):
                c, f = kinds[j] if n > 1 else (OURS if cat in ours else REF)
                top, last = y + 70 * j + 2 * (n > 1), j == n - 1
                long = max(X(vals[i]) - 3, 4)
                o += mark(f'rect x="3" y="{top}" width="{long:.1f}" height="{bar}"', (3, top, 3 + long, top + bar), c, f, 4)
                o += text(X(vals[i]) + 20, top + bar / 2 + 13, fmt(vals[i]), BOLD if last else VALUE)
        o += stroke(f'M0 0V{self.h}H{w}')
        for v in ticks:
            o += stroke(f'M{X(v):.1f} {self.h}v14') + text(X(v), self.h + 58, f'{v:g}', TICK, 'middle')
        x = 4
        for (name, _), (c, f) in zip(series.items(), kinds):
            if legend and n > 1:
                o += mark(f'rect x="{x}" y="-89" width="34" height="34"', (x, -89, x + 34, -55), c, f, 4) + text(x + 50, -60, name, VALUE)
                x += 50 + width_of(name, 36) + 50
        self.o = o + text(w / 2, self.h + 130, xlabel, AXIS, 'middle')
        self.left = 34 + (max(width_of(c) for c in cats) if names else 0) + 10
        self.right, self.top, self.bottom = 60, 110 if n > 1 else 20, self.h + 145

    def svg(self):
        return self.o


# texts that touch one another, in px of the drawing
TOUCH = '''() => { const t = [...document.querySelectorAll('text')].map(e => [e.textContent, e.getBoundingClientRect()]), o = [];
  t.forEach(([a, p], i) => t.slice(i + 1).forEach(([b, q]) => { if (Math.min(p.right, q.right) - Math.max(p.left, q.left) > 2 &&
    Math.min(p.bottom, q.bottom) - Math.max(p.top, q.top) > 8) o.push(a + ' | ' + b); })); return o; }'''


def save(stem, *panels, gap=70, width=5.5):
    """Draw the panels in a row, then write <stem>.png (2x, an even white margin of 8%) and <stem>.pdf (vector, cut to the ink,
    `width` inches wide: the width a paper places it at)."""
    from playwright.sync_api import sync_playwright
    body, x, top = '', 0, max(p.top for p in panels) + 20
    for p in panels:
        s = p.svg()
        x += p.left + (gap if body else 0)
        body += f'<g transform="translate({x:.1f} {top})">{s}</g>'
        x += p.w + p.right
    w, h, stem = math.ceil(x + 60), math.ceil(top + max(p.bottom for p in panels) + 30), Path(stem).resolve()
    page = lambda box, size: (f'<!doctype html><meta charset="utf-8"><style>{FACES}@page{{margin:0}}body{{margin:0}}svg{{display:block}}text{{text-rendering:geometricPrecision}}</style>'
                              f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}" {size}>{body}</svg>')
    html = stem.with_suffix('.html')
    with sync_playwright() as pw:
        exe = os.environ.get('CHROME')
        b = pw.chromium.launch(args=['--no-sandbox'], **({'executable_path': exe} if exe else {}))
        g = b.new_page(viewport={'width': w, 'height': h}, device_scale_factor=2)

        def show(box, size):
            html.write_text(page(box, size))
            g.goto(html.as_uri())
            g.evaluate('document.fonts.ready')
            g.wait_for_timeout(250)

        show(f'0 0 {w} {h}', f'width="{w}" height="{h}"')
        touch = g.evaluate(TOUCH)
        g.screenshot(path=f'{stem}.png')
        im = Image.open(f'{stem}.png').convert('RGB')
        x0, y0, x1, y1 = ImageChops.difference(im, Image.new('RGB', im.size, '#fff')).getbbox()
        cut, m = im.crop((x0, y0, x1, y1)), round((x1 - x0) * .08)
        out = Image.new('RGB', (cut.width + 2 * m, cut.height + 2 * m), '#fff')
        out.paste(cut, (m, m))
        out.save(f'{stem}.png')
        x0, y0, iw, ih = x0 - 4, y0 - 4, (x1 - x0) / 2 + 4, (y1 - y0) / 2 + 4      # 2 px clear, so no glyph is shaved
        height = width * ih / iw
        show(f'{x0 / 2} {y0 / 2} {iw} {ih}', f'style="width:{width}in;height:{height:.4f}in"')
        g.pdf(path=f'{stem}.pdf', width=f'{width}in', height=f'{height + .01:.4f}in', print_background=True, page_ranges='1')
        b.close()
    html.unlink()
    print(f'{stem.name}: png {out.size[0]}x{out.size[1]}; pdf {width} x {height:.2f} in, tick text {34 * width * 72 / iw:.1f} pt, names {38 * width * 72 / iw:.1f} pt')
    if touch:
        print('  texts touch:', json.dumps(touch, ensure_ascii=False))
    if x0 < 0 or y0 < 0 or x1 == im.width or y1 == im.height:
        print('  ink reaches the edge of the canvas: a text is cut')
