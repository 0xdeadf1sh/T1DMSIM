"""Render the suite's README banners and logos from simulator traces.

Usage: python scripts/banners/render.py OUT_DIR
Writes {sim,ai,droid}.svg and logo-{sim,ai,droid}.svg; the forecast fans are illustrative.
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import logos  # noqa: E402
from simulator import SIMULATOR_WARMUP_HOURS, T1DMSimulator  # noqa: E402


def simulate():
    out = {}
    for seed in (42, 7, 11, 23, 5, 101):
        sim = T1DMSimulator(seed=seed)
        sim.generate_hours(float(SIMULATOR_WARMUP_HOURS))
        d = sim.generate_hours(36)
        out[str(seed)] = {k: [float(x) for x in d[k]] for k in ('bg', 'total_carb', 'bolus_insulin')}
    return out


DATA = {}

W, H = 1280, 640
LX = 72
PX = (72, 292, 1208, 584)
HEAD = 44
FG = '#e6edf3'
MUTED = '#9198a1'
DIM = '#6e7681'
SOFT = '#c9d1d9'
FONT = "Georgia, 'Times New Roman', 'Liberation Serif', 'DejaVu Serif', serif"
BG = PANEL = LINE = ACC = LOGO = PATTERN = ''

THEMES = {
    'sim': dict(BG='#0a1413', PANEL='#040b0a', LINE='#1f3532', ACC='#2dd4bf', LOGO=logos.sim('s')),
    'ai': dict(BG='#110e18', PANEL='#08060d', LINE='#2e2840', ACC='#a78bfa', LOGO=logos.ai('a')),
    'droid': dict(BG='#15110a', PANEL='#0b0805', LINE='#3a2f1e', ACC='#ff9e00', LOGO=logos.eye('e')),
}


def pattern(kind):
    o = []
    if kind == 'sim':
        for x in range(24, W, 24):
            for y in range(24, H, 24):
                o.append(f'M{x},{y} h2 v2 h-2 Z')
        return f'<path d="{" ".join(o)}" fill="{ACC}" fill-opacity="0.10"/>'
    if kind == 'ai':
        for x in range(32, W, 32):
            o.append(f'M{x},0 V{H}')
        return f'<path d="{" ".join(o)}" stroke="{ACC}" stroke-opacity="0.06" stroke-width="1"/>'
    for y in range(0, H, 6):
        o.append(f'M0,{y} H{W} v3 H0 Z')
    return f'<path d="{" ".join(o)}" fill="{ACC}" fill-opacity="0.025"/>'


def set_theme(kind):
    g = globals()
    g.update(THEMES[kind])
    g['PATTERN'] = pattern(kind)


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def text(x, y, s, size, fill, weight=400, anchor='start', ls=0.0):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}" letter-spacing="{ls}">{esc(s)}</text>')


def spans(parts, sep, x, y, size, fill, ls=0.0):
    s = f'<tspan fill="{DIM}">{esc(sep)}</tspan>'.join(f'<tspan>{esc(p)}</tspan>' for p in parts)
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" letter-spacing="{ls}" '
            f'xml:space="preserve">{s}</text>')


def poly(pts, stroke, width, extra=''):
    d = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    return (f'<polyline points="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" '
            f'stroke-linejoin="miter" stroke-linecap="square" {extra}/>')


def polygon(pts, fill, op):
    d = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    return f'<polygon points="{d}" fill="{fill}" fill-opacity="{op}"/>'


def sq(x, y, s, fill, extra=''):
    return f'<rect x="{x - s / 2:.1f}" y="{y - s / 2:.1f}" width="{s}" height="{s}" fill="{fill}" {extra}/>'


def left(name, kicker, tagline, chips):
    tx = LX + 184
    o = [f'<g transform="translate({LX},64) scale({160 / 32})" color="{ACC}">{LOGO}</g>',
         text(tx, 100, kicker, 20, ACC, 700, ls=4),
         text(tx - 4, 190, name, 96, FG, 700),
         text(tx, 240, tagline, 26, MUTED, ls=0.2)]
    rx = PX[2]
    for i, c in enumerate(chips):
        y = 104 + i * 52
        o.append(text(rx, y, c, 18, SOFT, anchor='end', ls=2.5))
        o.append(f'<line x1="{rx - 40}" y1="{y + 14}" x2="{rx}" y2="{y + 14}" stroke="{ACC}" stroke-width="2"/>')
    return o


def frame(label_l, label_r):
    x0, y0, x1, y1 = PX
    return [f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="{PANEL}" stroke="{LINE}"/>',
            f'<line x1="{x0}" y1="{y0 + HEAD}" x2="{x1}" y2="{y0 + HEAD}" stroke="{LINE}"/>',
            text(x0 + 18, y0 + 28, label_l, 15, MUTED, ls=2),
            text(x1 - 18, y0 + 28, label_r, 15, DIM, anchor='end', ls=2)]


class Axes:
    def __init__(self, x0, y0, x1, y1, n, lo, hi):
        self.x0, self.y0, self.x1, self.y1, self.n, self.lo, self.hi = x0, y0, x1, y1, n, lo, hi

    def x(self, i):
        return self.x0 + (self.x1 - self.x0) * i / (self.n - 1)

    def y(self, v):
        v = min(max(v, self.lo), self.hi)
        return self.y1 - (self.y1 - self.y0) * (v - self.lo) / (self.hi - self.lo)

    def target(self):
        a, b = self.y(180), self.y(70)
        line = f'stroke="{ACC}" stroke-opacity="0.5" stroke-dasharray="3 6" stroke-width="1.5"'
        return [f'<rect x="{self.x0}" y="{a:.1f}" width="{self.x1 - self.x0}" height="{b - a:.1f}" '
                f'fill="{ACC}" fill-opacity="0.07"/>',
                f'<line x1="{self.x0}" y1="{a:.1f}" x2="{self.x1}" y2="{a:.1f}" {line}/>',
                f'<line x1="{self.x0}" y1="{b:.1f}" x2="{self.x1}" y2="{b:.1f}" {line}/>',
                text(self.x1 + 8, a + 5, '180', 14, DIM),
                text(self.x1 + 8, b + 5, '70', 14, DIM)]

    def now(self, i, left_label, right_label):
        nx = self.x(i)
        return [f'<line x1="{nx:.1f}" y1="{self.y0 - 8}" x2="{nx:.1f}" y2="{self.y1 + 6}" '
                f'stroke="{FG}" stroke-opacity="0.6" stroke-width="1.5"/>',
                text(nx, self.y1 + 30, 'NOW', 14, FG, 700, 'middle', 2),
                text(self.x0, self.y1 + 30, left_label, 14, DIM, ls=2),
                text(self.x1, self.y1 + 30, right_label, 14, DIM, anchor='end', ls=2)]


def wrap(body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
            f'<rect width="{W}" height="{H}" fill="{BG}"/>\n{PATTERN}\n'
            f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" fill="none" stroke="{LINE}"/>\n'
            f'<g font-family="{FONT}">\n' + '\n'.join(body) + '\n</g>\n</svg>\n')


def sim_banner():
    o = left('polyphemus-sim', 'POLYPHEMUS SUITE / SIMULATOR', 'Synthetic T1D patients on the UVA/Padova model',
             ['SEED-DRIVEN', 'MDI | SAP | AID', '5-MIN GRID'])
    o += frame('SEED 42 | 24 H | 6 PATIENTS', 'MG/DL')
    n = 288
    hi = max(max(DATA[s]['bg'][:n]) for s in DATA) + 10
    ax = Axes(PX[0] + 20, PX[1] + HEAD + 12, PX[2] - 64, PX[3] - 62, n, 40, hi)
    o += ax.target()
    for s in ('7', '11', '23', '5', '101'):
        o.append(poly([(ax.x(i), ax.y(v)) for i, v in enumerate(DATA[s]['bg'][:n])], DIM, 1.4,
                      'stroke-opacity="0.55"'))
    o.append(poly([(ax.x(i), ax.y(v)) for i, v in enumerate(DATA['42']['bg'][:n])], ACC, 3.2))
    base = PX[3] - 26
    o.append(f'<line x1="{ax.x0}" y1="{base}" x2="{ax.x1}" y2="{base}" stroke="{LINE}"/>')
    carb, ins = DATA['42']['total_carb'][:n], DATA['42']['bolus_insulin'][:n]
    cm, im = max(carb) or 1, max(ins) or 1
    w = (ax.x1 - ax.x0) / n
    for i in range(n):
        if carb[i] > 0:
            h = 18 * carb[i] / cm
            o.append(f'<rect x="{ax.x(i):.1f}" y="{base - h:.1f}" width="{w:.2f}" height="{h:.1f}" fill="#f0883e"/>')
        if ins[i] > 0:
            h = 14 * ins[i] / im
            o.append(f'<rect x="{ax.x(i) - 1:.1f}" y="{base + 1:.1f}" width="3" height="{h:.1f}" fill="#58a6ff"/>')
    o.append(text(ax.x1 + 8, base - 4, 'CARB', 12, '#f0883e', ls=1))
    o.append(text(ax.x1 + 8, base + 14, 'BOLUS', 12, '#58a6ff', ls=1))
    return wrap(o)


def fan(seg, ctx, hor, rng):
    last = seg[ctx - 1]
    meds, sigs = [last], [0.0]
    for k in range(1, hor + 1):
        meds.append(last + (seg[ctx - 1 + k] - last) * 0.8 + rng.gauss(0, 1.5))
        sigs.append(3.0 + 4.2 * k ** 0.85)
    return meds, sigs


def ai_banner():
    o = left('polyphemus-ai', 'POLYPHEMUS SUITE / MODELS', 'Blood glucose forecasting benchmark and model zoo',
             ['QUANTILE FAN', '2 H HORIZON', 'EXECUTORCH'])
    o += frame('CONTEXT 6 H | HORIZON 2 H', 'MG/DL')
    seg = DATA['7']['bg'][140:140 + 96]
    ctx, hor = 72, 24
    ax = Axes(PX[0] + 20, PX[1] + HEAD + 16, PX[2] - 64, PX[3] - 44, ctx + hor, 40, max(300, max(seg) + 20))
    o += ax.target()
    meds, sigs = fan(seg, ctx, hor, random.Random(3))
    xs = [ax.x(ctx - 1 + k) for k in range(hor + 1)]
    bands = ((1.645, 0.16, '90%'), (1.2816, 0.22, '80%'), (0.6745, 0.34, '50%'))
    for z, op, _ in bands:
        up = [(x, ax.y(m + z * s)) for x, m, s in zip(xs, meds, sigs)]
        dn = [(x, ax.y(m - z * s)) for x, m, s in zip(xs, meds, sigs)]
        o.append(polygon(up + dn[::-1], ACC, op))
    o.append(poly([(x, ax.y(m)) for x, m in zip(xs, meds)], ACC, 3, 'stroke-dasharray="9 6"'))
    for k in range(1, hor + 1):
        o.append(sq(ax.x(ctx - 1 + k), ax.y(seg[ctx - 1 + k]), 4.5, MUTED))
    for i in range(ctx):
        o.append(sq(ax.x(i), ax.y(seg[i]), 5.5, FG))
    o += ax.now(ctx - 1, '-6 H', '+2 H')
    lx, ly = PX[0] + 300, PX[1] + 28
    for _, op, lab in bands:
        o.append(f'<rect x="{lx}" y="{ly - 12}" width="14" height="14" fill="{ACC}" fill-opacity="{op * 2:.2f}"/>')
        o.append(text(lx + 21, ly, lab, 14, MUTED))
        lx += 74
    o.append(sq(lx + 6, ly - 5, 5, MUTED))
    o.append(text(lx + 17, ly, 'TRUTH', 14, MUTED, ls=1))
    return wrap(o)


def droid_banner():
    o = left('Polyphemus', 'POLYPHEMUS SUITE / ANDROID', 'Private health records with encrypted analysis',
             ['ON-DEVICE RECORDS', 'CKKS ANALYSIS', 'CGM FORECASTS'])
    o += frame('RECORDS | SYNTHETIC', 'ON DEVICE')
    x0, y0, x1, y1 = PX[0], PX[1] + HEAD, PX[2], PX[3] - 48
    cols, rows = 3, 2
    cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
    for r in range(1, rows + 1):
        o.append(f'<line x1="{x0}" y1="{y0 + r * ch:.1f}" x2="{x1}" y2="{y0 + r * ch:.1f}" stroke="{LINE}"/>')
    for c in range(1, cols):
        o.append(f'<line x1="{x0 + c * cw:.1f}" y1="{y0}" x2="{x0 + c * cw:.1f}" y2="{y1}" stroke="{LINE}"/>')
    rng = random.Random(21)
    cells = [('WEIGHT', 'kg', 78.4, 0.25, '{:.1f}', '#58a6ff'),
             ('BLOOD PRESSURE', 'mmHg', 121, 3.0, '{:.0f}/79', '#db61a2'),
             ('SLEEP', 'h', 7.1, 0.5, '{:.1f}', '#a78bfa'),
             ('RESTING HR', 'bpm', 61, 1.5, '{:.0f}', '#3fb950'),
             ('SPO2', '%', 97.5, 0.4, '{:.0f}', '#2dd4bf'),
             ('GLUCOSE', 'mg/dL', None, 0, '{:.0f}', ACC)]
    bg = DATA['11']['bg'][:288]
    end = max(i for i, v in enumerate(bg) if 100 <= v <= 140)
    bg = bg[max(0, end - 287):end + 1]
    for k, (lab, unit, mu, sd, fmt, col) in enumerate(cells):
        cx, cy = x0 + (k % cols) * cw, y0 + (k // cols) * ch
        if mu is None:
            vals = bg
        else:
            v, vals = mu, []
            for _ in range(30):
                v += rng.gauss(0, sd) + (mu - v) * 0.2
                vals.append(v)
        o.append(text(cx + 20, cy + 30, lab, 14, MUTED, ls=2))
        o.append(text(cx + cw - 20, cy + 30, unit, 14, DIM, anchor='end'))
        o.append(text(cx + 20, cy + 76, fmt.format(vals[-1]), 36, FG, 700))
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1
        sx0, sx1, sy0, sy1 = cx + 160, cx + cw - 20, cy + 48, cy + ch - 20
        pts = [(sx0 + (sx1 - sx0) * i / (len(vals) - 1), sy1 - (sy1 - sy0) * (u - lo) / span)
               for i, u in enumerate(vals)]
        o.append(poly(pts, col, 2.2))
        o.append(sq(pts[-1][0], pts[-1][1], 7, col))
    o.append(text(PX[0] + 20, PX[3] - 18, 'ANALYZE', 14, ACC, 700, ls=2))
    o.append(spans(['photo', 'features', 'CKKS encrypt', 'server', 'decrypt on phone'], '   ->   ',
                   PX[0] + 124, PX[3] - 18, 17, SOFT))
    return wrap(o)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    DATA.update(simulate())
    for name, fn in (('sim', sim_banner), ('ai', ai_banner), ('droid', droid_banner)):
        set_theme(name)
        with open(os.path.join(out, f'{name}.svg'), 'w') as f:
            f.write(fn())
        with open(os.path.join(out, f'logo-{name}.svg'), 'w') as f:
            f.write(logos.standalone(LOGO, ACC))


if __name__ == '__main__':
    main()
