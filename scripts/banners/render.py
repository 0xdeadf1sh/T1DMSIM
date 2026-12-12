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

W, H = 1280, 320
BG = '#0d1117'
LINE = '#30363d'
FG = '#e6edf3'
MUTED = '#9198a1'
DIM = '#6e7681'
FONT = "Georgia, 'Times New Roman', 'Liberation Serif', 'DejaVu Serif', serif"
PX = (664, 40, 1232, 280)
PANEL = '#010409'
PATTERN = ''
LOGO = ''
ACC = ''

THEMES = {
    'sim': dict(BG='#0a1413', PANEL='#040b0a', LINE='#1f3532', ACC='#2dd4bf', LOGO=logos.sim('s')),
    'ai': dict(BG='#110e18', PANEL='#08060d', LINE='#2e2840', ACC='#a78bfa', LOGO=logos.ai('a')),
    'droid': dict(BG='#15110a', PANEL='#0b0805', LINE='#3a2f1e', ACC='#ff9e00', LOGO=logos.eye('e')),
}


def pattern(kind):
    o = []
    if kind == 'sim':
        for x in range(16, W, 16):
            for y in range(16, H, 16):
                o.append(f'M{x},{y} h1 v1 h-1 Z')
        return f'<path d="{" ".join(o)}" fill="{ACC}" fill-opacity="0.10"/>'
    if kind == 'ai':
        for x in range(24, W, 24):
            o.append(f'M{x},0 V{H}')
        return f'<path d="{" ".join(o)}" stroke="{ACC}" stroke-opacity="0.05" stroke-width="1"/>'
    for y in range(0, H, 4):
        o.append(f'M0,{y} H{W} v2 H0 Z')
    return f'<path d="{" ".join(o)}" fill="{ACC}" fill-opacity="0.025"/>'


def set_theme(kind):
    g = globals()
    g.update(THEMES[kind])
    g['PATTERN'] = pattern(kind)


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def text(x, y, s, size, fill, weight=400, anchor='start', ls=0):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}" letter-spacing="{ls}">{esc(s)}</text>')


def poly(pts, stroke, width, extra=''):
    d = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    return (f'<polyline points="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" '
            f'stroke-linejoin="miter" stroke-linecap="square" {extra}/>')


def polygon(pts, fill, op):
    d = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    return f'<polygon points="{d}" fill="{fill}" fill-opacity="{op}"/>'


def left(name, kicker, tagline, chips, accent):
    sep = f'<tspan fill="{DIM}">   /   </tspan>'
    spans = sep.join(f'<tspan>{esc(c)}</tspan>' for c in chips)
    s = 96 / 32
    return [f'<g transform="translate(56,98) scale({s})" color="{accent}">{LOGO}</g>',
            text(56, 74, kicker, 13, accent, 700, ls=3),
            text(174, 150, name, 70, FG, 700),
            text(176, 188, tagline, 19, MUTED, ls=0.2),
            f'<text x="56" y="262" font-size="13" fill="#c9d1d9" letter-spacing="2" '
            f'xml:space="preserve">{spans}</text>']


def frame(label_l, label_r):
    x0, y0, x1, y1 = PX
    return [f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="{PANEL}" stroke="{LINE}"/>',
            f'<line x1="{x0}" y1="{y0 + 26}" x2="{x1}" y2="{y0 + 26}" stroke="{LINE}"/>',
            text(x0 + 12, y0 + 18, label_l, 11, MUTED, ls=1.5),
            text(x1 - 12, y0 + 18, label_r, 11, DIM, anchor='end', ls=1.5)]


class Axes:
    def __init__(self, x0, y0, x1, y1, n, lo, hi):
        self.x0, self.y0, self.x1, self.y1, self.n, self.lo, self.hi = x0, y0, x1, y1, n, lo, hi

    def x(self, i):
        return self.x0 + (self.x1 - self.x0) * i / (self.n - 1)

    def y(self, v):
        v = min(max(v, self.lo), self.hi)
        return self.y1 - (self.y1 - self.y0) * (v - self.lo) / (self.hi - self.lo)

    def target(self, accent):
        a, b = self.y(180), self.y(70)
        return [f'<rect x="{self.x0}" y="{a:.1f}" width="{self.x1 - self.x0}" height="{b - a:.1f}" '
                f'fill="{accent}" fill-opacity="0.07"/>',
                f'<line x1="{self.x0}" y1="{a:.1f}" x2="{self.x1}" y2="{a:.1f}" stroke="{accent}" '
                f'stroke-opacity="0.45" stroke-dasharray="2 4"/>',
                f'<line x1="{self.x0}" y1="{b:.1f}" x2="{self.x1}" y2="{b:.1f}" stroke="{accent}" '
                f'stroke-opacity="0.45" stroke-dasharray="2 4"/>',
                text(self.x1 + 6, a + 4, '180', 10, DIM),
                text(self.x1 + 6, b + 4, '70', 10, DIM)]


def wrap(body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
            f'<rect width="{W}" height="{H}" fill="{BG}"/>\n{PATTERN}\n'
            f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" fill="none" stroke="{LINE}"/>\n'
            f'<g font-family="{FONT}">\n' + '\n'.join(body) + '\n</g>\n</svg>\n')


def sim_banner():
    acc = ACC
    o = left('T1DMSIM', 'T1DM SUITE / SIMULATOR', 'Synthetic T1D patients on the UVA/Padova model',
             ['SEED-DRIVEN', 'MDI | SAP | AID', '5-MIN GRID'], acc)
    o += frame('SEED 42 | 24 H | 6 PATIENTS', 'MG/DL')
    n = 288
    ax = Axes(PX[0] + 16, PX[1] + 40, PX[2] - 34, PX[3] - 62, n, 40, max(max(DATA[s]['bg'][:288]) for s in DATA) + 10)
    o += ax.target(acc)
    for s in ('7', '11', '23', '5', '101'):
        bg = DATA[s]['bg'][:n]
        o.append(poly([(ax.x(i), ax.y(v)) for i, v in enumerate(bg)], DIM, 1, 'stroke-opacity="0.55"'))
    bg = DATA['42']['bg'][:n]
    o.append(poly([(ax.x(i), ax.y(v)) for i, v in enumerate(bg)], acc, 2.2))
    lane = PX[3] - 44
    o.append(f'<line x1="{ax.x0}" y1="{lane + 18}" x2="{ax.x1}" y2="{lane + 18}" stroke="{LINE}"/>')
    carb = DATA['42']['total_carb'][:n]
    ins = DATA['42']['bolus_insulin'][:n]
    cm, im = max(carb) or 1, max(ins) or 1
    w = (ax.x1 - ax.x0) / n
    for i in range(n):
        if carb[i] > 0:
            h = 16 * carb[i] / cm
            o.append(f'<rect x="{ax.x(i):.1f}" y="{lane + 18 - h:.1f}" width="{w:.2f}" height="{h:.1f}" fill="#f0883e"/>')
        if ins[i] > 0:
            h = 14 * ins[i] / im
            o.append(f'<rect x="{ax.x(i) - 1:.1f}" y="{lane + 19:.1f}" width="3" height="{h:.1f}" fill="#58a6ff"/>')
    o.append(text(ax.x1 + 6, lane + 14, 'CARB', 9, '#f0883e'))
    o.append(text(ax.x1 + 6, lane + 30, 'BOLUS', 9, '#58a6ff'))
    return wrap(o)


def fan(truth, last, k, rng):
    sig = 3.0 + 4.2 * k ** 0.85
    med = last + (truth - last) * 0.8 + rng.gauss(0, 1.5)
    return med, sig


def ai_banner():
    acc = ACC
    o = left('T1DMAI', 'T1DM SUITE / MODELS', 'Blood glucose forecasting benchmark and model zoo',
             ['QUANTILE FAN', '2 H HORIZON', 'EXECUTORCH'], acc)
    o += frame('CONTEXT 6 H | HORIZON 2 H', 'MG/DL')
    bg = DATA['7']['bg']
    s0 = 140
    ctx, hor = 72, 24
    seg = bg[s0:s0 + ctx + hor]
    ax = Axes(PX[0] + 16, PX[1] + 40, PX[2] - 34, PX[3] - 34, ctx + hor, 40, max(300, max(seg) + 20))
    o += ax.target(acc)
    nx = ax.x(ctx - 1)
    rng = random.Random(3)
    last = seg[ctx - 1]
    meds, sigs = [last], [0.0]
    for k in range(1, hor + 1):
        m, s = fan(seg[ctx - 1 + k], last, k, rng)
        meds.append(m)
        sigs.append(s)
    for z, op in ((1.645, 0.16), (1.2816, 0.22), (0.6745, 0.34)):
        up = [(ax.x(ctx - 1 + k), ax.y(meds[k] + z * sigs[k])) for k in range(hor + 1)]
        dn = [(ax.x(ctx - 1 + k), ax.y(meds[k] - z * sigs[k])) for k in range(hor + 1)]
        o.append(polygon(up + dn[::-1], acc, op))
    o.append(poly([(ax.x(ctx - 1 + k), ax.y(meds[k])) for k in range(hor + 1)], acc, 2,
                  'stroke-dasharray="6 4"'))
    for k in range(1, hor + 1):
        x, y = ax.x(ctx - 1 + k), ax.y(seg[ctx - 1 + k])
        o.append(f'<rect x="{x - 1.5:.1f}" y="{y - 1.5:.1f}" width="3" height="3" fill="{MUTED}"/>')
    for i in range(ctx):
        x, y = ax.x(i), ax.y(seg[i])
        o.append(f'<rect x="{x - 2:.1f}" y="{y - 2:.1f}" width="4" height="4" fill="{FG}"/>')
    o.append(f'<line x1="{nx:.1f}" y1="{ax.y0 - 6}" x2="{nx:.1f}" y2="{ax.y1 + 4}" stroke="{FG}" stroke-opacity="0.6"/>')
    o.append(text(nx, ax.y1 + 18, 'NOW', 10, FG, 700, 'middle', 1.5))
    o.append(text(ax.x0, ax.y1 + 18, '-6 H', 10, DIM, ls=1.5))
    o.append(text(ax.x1, ax.y1 + 18, '+2 H', 10, DIM, anchor='end', ls=1.5))
    lx, ly = ax.x0 + 8, ax.y0 + 4
    for lab, op in (('90%', 0.16), ('80%', 0.22), ('50%', 0.34)):
        o.append(f'<rect x="{lx}" y="{ly}" width="10" height="10" fill="{acc}" fill-opacity="{op * 2:.2f}"/>')
        o.append(text(lx + 15, ly + 9, lab, 10, MUTED))
        lx += 52
    o.append(f'<rect x="{lx + 2}" y="{ly + 3.5}" width="3" height="3" fill="{MUTED}"/>')
    o.append(text(lx + 11, ly + 9, 'TRUTH', 10, MUTED))
    return wrap(o)


def droid_banner():
    acc = ACC
    o = left('T1DMDROID', 'T1DM SUITE / ANDROID', 'Private health records with encrypted analysis',
             ['ON-DEVICE RECORDS', 'CKKS ANALYSIS', 'CGM FORECASTS'], acc)
    o += frame('RECORDS | SYNTHETIC', 'ON DEVICE')
    x0, y0, x1, y1 = PX[0], PX[1] + 26, PX[2], PX[3] - 40
    cw, ch = (x1 - x0) / 3, (y1 - y0) / 2
    o.append(f'<line x1="{x0}" y1="{y0 + ch:.1f}" x2="{x1}" y2="{y0 + ch:.1f}" stroke="{LINE}"/>')
    for c in (1, 2):
        o.append(f'<line x1="{x0 + c * cw:.1f}" y1="{y0}" x2="{x0 + c * cw:.1f}" y2="{y1}" stroke="{LINE}"/>')
    o.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="{LINE}"/>')
    rng = random.Random(21)
    cells = [('WEIGHT', 'kg', 78.4, 0.25, '{:.1f}', '#58a6ff'),
             ('BLOOD PRESSURE', 'mmHg', 121, 3.0, '{:.0f}/79', '#db61a2'),
             ('SLEEP', 'h', 7.1, 0.5, '{:.1f}', '#a78bfa'),
             ('RESTING HR', 'bpm', 61, 1.5, '{:.0f}', '#3fb950'),
             ('SPO2', '%', 97.5, 0.4, '{:.0f}', '#2dd4bf'),
             ('GLUCOSE', 'mg/dL', None, 0, '{:.0f}', acc)]
    bg = DATA['11']['bg'][:288]
    end = max(i for i, v in enumerate(bg) if 100 <= v <= 140)
    bg = bg[max(0, end - 287):end + 1]
    for k, (lab, unit, mu, sd, fmt, col) in enumerate(cells):
        cx, cy = x0 + (k % 3) * cw, y0 + (k // 3) * ch
        if mu is None:
            vals = bg
        else:
            v, vals = mu, []
            for _ in range(30):
                v += rng.gauss(0, sd) + (mu - v) * 0.2
                vals.append(v)
        o.append(text(cx + 14, cy + 22, lab, 10, MUTED, ls=1.5))
        o.append(text(cx + 14, cy + 52, fmt.format(vals[-1]), 24, FG, 700))
        o.append(text(cx + cw - 14, cy + 22, unit, 10, DIM, anchor='end'))
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1
        sx0, sx1, sy0, sy1 = cx + 14, cx + cw - 14, cy + 64, cy + ch - 12
        pts = [(sx0 + (sx1 - sx0) * i / (len(vals) - 1), sy1 - (sy1 - sy0) * (u - lo) / span)
               for i, u in enumerate(vals)]
        o.append(poly(pts, col, 1.6))
        o.append(f'<rect x="{pts[-1][0] - 2.5:.1f}" y="{pts[-1][1] - 2.5:.1f}" width="5" height="5" fill="{col}"/>')
    steps = ['photo', 'features', 'CKKS encrypt', 'server', 'decrypt on phone']
    arrow = f'<tspan fill="{DIM}">  -&gt;  </tspan>'
    spans = arrow.join(f'<tspan>{s}</tspan>' for s in steps)
    o.append(text(PX[0] + 14, PX[3] - 15, 'ANALYZE', 10, acc, 700, ls=1.5))
    o.append(f'<text x="{PX[0] + 86}" y="{PX[3] - 15}" font-size="12" fill="#c9d1d9" xml:space="preserve">{spans}</text>')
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
