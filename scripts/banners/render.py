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


def poly(pts, stroke, width, extra=''):
    d = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    return (f'<polyline points="{d}" fill="none" stroke="{stroke}" stroke-width="{width}" '
            f'stroke-linejoin="miter" stroke-linecap="square" {extra}/>')


def polygon(pts, fill, op):
    d = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
    return f'<polygon points="{d}" fill="{fill}" fill-opacity="{op}"/>'


def sq(x, y, s, fill, extra=''):
    return f'<rect x="{x - s / 2:.1f}" y="{y - s / 2:.1f}" width="{s}" height="{s}" fill="{fill}" {extra}/>'


def left(name, tagline, chips, logo, size):
    tx = LX + 184
    o = [f'<g transform="translate({LX},64) scale({160 / 32})" color="{ACC}">{logo}</g>',
         text(tx - 4, 166, name, 96, FG, 700),
         text(tx, 218, tagline, 26, ACC, ls=0.2)]
    y0, step = (128, 50) if len(chips) == 2 else (112, 44)
    for i, c in enumerate(chips):
        o.append(text(PX[2], y0 + i * step, c, size, SOFT, anchor='end', ls=3))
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


def wrap(body, css=''):
    style = f'<style>{css}</style>\n' if css else ''
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">\n'
            f'{style}<rect width="{W}" height="{H}" fill="{BG}"/>\n{PATTERN}\n'
            f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" fill="none" stroke="{LINE}"/>\n'
            f'<g font-family="{FONT}">\n' + '\n'.join(body) + '\n</g>\n</svg>\n')


def appear(a, t, out, period):
    return a.fade([(0, 0), (t, 0), (t + 0.05, 1), (out, 1), (out + 0.3, 0)], 0, period)


def sim_banner():
    a, P = Anim(), 9.0
    o = left('polyphemus-sim', 'T1D patients on the UVA/Padova model',
             ['SEED-DRIVEN', 'MDI // SAP // AID', '5-MIN GRID'], live_cube(a), 22)
    o += frame('SEED 42 // 24 H // 6 PATIENTS', 'MG/DL')
    n = 288
    hi = max(max(DATA[s]['bg'][:n]) for s in DATA) + 10
    ax = Axes(PX[0] + 20, PX[1] + HEAD + 12, PX[2] - 64, PX[3] - 62, n, 40, hi)
    o += ax.target()
    t0, t1 = 0.3, 6.8
    top, bot = PX[1] + HEAD + 1, PX[3] - 1
    o.append(f'<defs><clipPath id="sweep"><rect x="{ax.x0 - 4}" y="{top}" width="{ax.x1 - ax.x0 + 8}" '
             f'height="{bot - top}" {a.reveal(t0, t1, P)}/></clipPath></defs>')
    o.append(f'<g clip-path="url(#sweep)"><g {a.fade([(0, 1), (8.4, 1), (8.9, 0)], 0, P)}>')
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
    o.append('</g></g>')
    o.append(text(ax.x1 + 8, base - 4, 'CARB', 12, '#f0883e', ls=1))
    o.append(text(ax.x1 + 8, base + 14, 'BOLUS', 12, '#58a6ff', ls=1))
    span = ax.x1 - ax.x0
    cur = [f'<g opacity="0" {a.move([(0, 0, 0, 0), (t0, 0, 0, 1), (t1, span, 0, 1), (t1 + 0.3, span, 0, 0)], P)}>',
           f'<line x1="{ax.x0}" y1="{top + 4}" x2="{ax.x0}" y2="{bot - 4}" stroke="{FG}" stroke-opacity="0.7" '
           f'stroke-width="1.5"/>']
    for h in range(24):
        ts = t0 + (t1 - t0) * h / 24
        st = a([(0, 'opacity:0'), (ts, 'opacity:0'), (ts + 0.001, 'opacity:1'),
                (ts + (t1 - t0) / 24, 'opacity:1'), (ts + (t1 - t0) / 24 + 0.001, 'opacity:0')], 0, P)
        cur.append(mono(ax.x0 + 8, top + 20, f'{h:02d} H', 13, FG, ls=1, extra=f'opacity="0" {st}'))
    o += cur + ['</g>']
    return wrap(o, ''.join(a.css))


def fan(seg, ctx, hor, rng):
    last = seg[ctx - 1]
    meds, sigs = [last], [0.0]
    for k in range(1, hor + 1):
        meds.append(last + (seg[ctx - 1 + k] - last) * 0.8 + rng.gauss(0, 1.5))
        sigs.append(3.0 + 4.2 * k ** 0.85)
    return meds, sigs


def ai_banner():
    a, P = Anim(), 8.0
    o = left('polyphemus-ai', 'Blood glucose forecasting benchmark and model zoo',
             ['QUANTILE FAN', '2 H HORIZON', 'EXECUTORCH'], live_fan(a), 22)
    o += frame('CONTEXT 6 H // HORIZON 2 H', 'MG/DL')
    seg = DATA['7']['bg'][140:140 + 96]
    ctx, hor = 72, 24
    ax = Axes(PX[0] + 20, PX[1] + HEAD + 16, PX[2] - 64, PX[3] - 44, ctx + hor, 40, max(300, max(seg) + 20))
    o += ax.target()
    meds, sigs = fan(seg, ctx, hor, random.Random(3))
    xs = [ax.x(ctx - 1 + k) for k in range(hor + 1)]
    bands = ((1.645, 0.16, '90%'), (1.2816, 0.22, '80%'), (0.6745, 0.34, '50%'))
    nx, out = ax.x(ctx - 1), 7.4
    o.append(f'<defs><clipPath id="fanclip"><rect x="{nx}" y="{PX[1] + HEAD}" width="{ax.x1 - nx + 2}" '
             f'height="{PX[3] - PX[1] - HEAD}" {a.reveal(2.5, 4.2, P)}/></clipPath></defs>')
    o.append(f'<g clip-path="url(#fanclip)"><g {a.fade([(0, 1), (out, 1), (out + 0.3, 0)], 0, P)}>')
    for z, op, _ in bands:
        up = [(x, ax.y(m + z * s)) for x, m, s in zip(xs, meds, sigs)]
        dn = [(x, ax.y(m - z * s)) for x, m, s in zip(xs, meds, sigs)]
        o.append(polygon(up + dn[::-1], ACC, op))
    o.append(poly([(x, ax.y(m)) for x, m in zip(xs, meds)], ACC, 3, 'stroke-dasharray="9 6"'))
    o.append('</g></g>')
    for k in range(1, hor + 1):
        o.append(sq(ax.x(ctx - 1 + k), ax.y(seg[ctx - 1 + k]), 4.5, MUTED, appear(a, 4.4 + 0.07 * k, out, P)))
    for i in range(ctx):
        o.append(sq(ax.x(i), ax.y(seg[i]), 5.5, FG, appear(a, 0.2 + 0.03 * i, out, P)))
    o.append(f'<g {appear(a, 2.35, out, P)}>')
    o += ax.now(ctx - 1, '-6 H', '+2 H')[:2]
    o.append('</g>')
    o += ax.now(ctx - 1, '-6 H', '+2 H')[2:]
    lx, ly = PX[0] + 300, PX[1] + 28
    for _, op, lab in bands:
        o.append(f'<rect x="{lx}" y="{ly - 12}" width="14" height="14" fill="{ACC}" fill-opacity="{op * 2:.2f}"/>')
        o.append(text(lx + 21, ly, lab, 14, MUTED))
        lx += 74
    o.append(sq(lx + 6, ly - 5, 5, MUTED))
    o.append(text(lx + 17, ly, 'TRUTH', 14, MUTED, ls=1))
    return wrap(o, ''.join(a.css))


LOOP = 8.0
CYAN, GREEN, MAG = '#39c5cf', '#3fb950', '#db61a2'
MONO = "'DejaVu Sans Mono', 'Liberation Mono', Menlo, Consolas, monospace"
FACE = ['...#####...',
        '..#.....#..',
        '.#.......#.',
        '#.........#',
        '#..##.##..#',
        '#.........#',
        '#....#....#',
        '#....#....#',
        '#.........#',
        '#..#...#..#',
        '.#..###..#.',
        '..#.....#..',
        '...#####...']


class Anim:
    def __init__(self):
        self.names, self.css = {}, []

    def __call__(self, stops, delay=0.0, period=LOOP, extra=''):
        stops = sorted(stops)
        if stops[0][0] > 0:
            stops.insert(0, (0.0, stops[0][1]))
        if stops[-1][0] < period:
            stops.append((period, stops[-1][1]))
        body = ''.join(f'{100 * t / period:.2f}%{{{d}}}' for t, d in stops)
        if body not in self.names:
            self.names[body] = f'k{len(self.names)}'
            self.css.append(f'@keyframes {self.names[body]}{{{body}}}')
        return f'style="animation:{self.names[body]} {period}s linear {delay:.2f}s infinite both{extra}"'

    def fade(self, pts, delay=0.0, period=LOOP):
        return self([(t, f'opacity:{v}') for t, v in pts], delay, period)

    def move(self, pts, period=LOOP):
        return self([(t, f'opacity:{o};transform:translate({x:.1f}px,{y:.1f}px)') for t, x, y, o in pts], 0, period)

    def reveal(self, t0, t1, period, axis='X'):
        return self([(0, f'transform:scale{axis}(0)'), (t0, f'transform:scale{axis}(0)'),
                     (t1, f'transform:scale{axis}(1)')], 0, period,
                    ';transform-box:fill-box;transform-origin:left')


def breathe(a):
    return a([(0, 'opacity:0.35'), (1.6, 'opacity:1'), (3.2, 'opacity:0.35')], 0, 3.2)


def drift(a):
    return a([(0, 'transform:translate(0px,0px)'), (1.333, 'transform:translate(0px,2px)')], 0, 1.333)


def about(cx, cy, tf):
    return f'transform:translate({cx}px,{cy}px) {tf} translate({-cx}px,{-cy}px)'


def live_cube(a):
    spin = a([(0, about(16, 16.5, 'rotate(0deg)')), (5.0, about(16, 16.5, 'rotate(0deg)')),
              (5.3, about(16, 16.5, 'rotate(200deg) scale(0.86)')), (5.6, about(16, 16.5, 'rotate(360deg)')),
              (6.0, about(16, 16.5, 'rotate(360deg)'))], 0, 6.0).replace('linear', 'ease-in-out')
    flash = a([(0, 'opacity:1'), (5.55, 'opacity:1'), (5.65, 'opacity:0.3'), (5.8, 'opacity:1')], 0, 6.0)
    shade = a([(0, 'opacity:1'), (5.0, 'opacity:1'), (5.3, 'opacity:0.25'), (5.6, 'opacity:1')], 0, 6.0)
    return logos.sim('lc', {'glow': breathe(a), 'stripes': drift(a), 'body': spin, 'top': flash,
                            'right': shade})


def live_fan(a):
    fan = a([(0, about(13, 16, 'scale(1,1)')), (1.5, about(13, 16, 'scale(1,0.72)')),
             (3.0, about(13, 16, 'scale(1,1)'))], 0, 3.0).replace('linear', 'ease-in-out')
    hooks = {'glow': breathe(a), 'stripes': drift(a), 'fan': fan}
    for k in range(3):
        hooks[f'dot{k}'] = a.fade([(0, 0.25), (0.3 + 0.35 * k, 0.25), (0.45 + 0.35 * k, 1), (2.4, 1), (2.7, 0.25)],
                                  0, 3.0)
    return logos.ai('lf', hooks)


def mono(x, y, s, size, fill, anchor='start', ls=0.0, extra=''):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{MONO}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" letter-spacing="{ls}" {extra}>{esc(s)}</text>')


def hexes(rng, n):
    return ''.join(rng.choice('0123456789ABCDEF') for _ in range(n))


def flicker(a, rng, x, y, n, size, fill, layers=3):
    o = []
    for k in range(layers):
        st = a([(0.0, 'opacity:1'), (0.149, 'opacity:1'), (0.15, 'opacity:0')], -0.15 * k, 0.15 * layers)
        o.append(mono(x, y, hexes(rng, n), size, fill, extra=st + (' opacity="0"' if k else '')))
    return o


def key(x, y, col):
    return (f'<g fill="none" stroke="{col}" stroke-width="2.5">'
            f'<circle cx="{x}" cy="{y}" r="8"/><path d="M{x + 8},{y} H{x + 34} M{x + 26},{y} v7 M{x + 32},{y} v7"/></g>')


LID = 'M2,16 L9,9 H23 L30,16 L23,23 H9 Z'
IRIS = 'M10.8,16 A5.2,5.2 0 1 0 21.2,16 A5.2,5.2 0 1 0 10.8,16 Z M15.1,11.6 H16.9 V20.4 H15.1 Z'
SCAN = ' '.join(f'M2,{y} H30 V{y + 1} H2 Z' for y in range(8, 26, 2))


def live_eye(a):
    def squint(s):
        return f'transform:translate(0px,16px) scale(1,{s}) translate(0px,-16px)'

    gaze = [(0.0, 0.0, 0.0), (2.4, 2.6, -0.6), (4.8, -2.2, 0.8), (7.2, 1.4, 1.0), (9.6, -2.8, -0.4), (12.0, 0.8, 0.5)]
    stops = []
    for k, (t, x, y) in enumerate(gaze):
        nx, ny = gaze[(k + 1) % len(gaze)][1:]
        stops += [(t, f'transform:translate({x}px,{y}px)'), (t + 2.4 - 0.6, f'transform:translate({x}px,{y}px)')]
        stops.append((t + 2.4 - 0.001, f'transform:translate({nx}px,{ny}px)'))
    gz =a(stops, 0, 14.4).replace('linear', 'ease-in-out')
    blink = a([(0, squint(1)), (3.2, squint(1)), (3.35, squint(0.08)), (3.5, squint(1)),
               (3.7, squint(1)), (3.8, squint(0.3)), (3.9, squint(1))], 0, 7.0)
    glow = a([(0, 'opacity:0.35'), (1.6, 'opacity:1'), (3.2, 'opacity:0.35')], 0, 3.2)
    drift = a([(0, 'transform:translate(0px,0px)'), (1.333, 'transform:translate(0px,2px)')], 0, 1.333)
    ghost = a([(0, 'opacity:0'), (1.8, 'opacity:0'), (1.85, 'opacity:1'), (1.95, 'opacity:0.2'),
               (2.05, 'opacity:1'), (2.3, 'opacity:0')], 0, 5.3)
    sweep = a([(0, 'opacity:0;transform:translate(0px,0px)'), (6.0, 'opacity:0;transform:translate(0px,0px)'),
               (6.05, 'opacity:0.7;transform:translate(0px,0px)'), (7.4, 'opacity:0.7;transform:translate(0px,32px)'),
               (7.45, 'opacity:0;transform:translate(0px,32px)')], 0, 9.0)
    return (f'<defs><clipPath id="lec"><path d="{LID}"/></clipPath></defs>'
            f'<path d="M1,4 V1 H5 M27,1 H31 V5 M31,28 V31 H27 M5,31 H1 V28" fill="none" stroke="currentColor" '
            f'stroke-width="1.4" stroke-opacity=".775"/>'
            f'<g {blink}>'
            f'<path d="{LID}" fill="none" stroke="currentColor" stroke-width="4" stroke-opacity=".35" {glow}/>'
            f'<path d="{LID}" fill="none" stroke="currentColor" stroke-width="1.6"/>'
            f'<g clip-path="url(#lec)" fill="currentColor">'
            f'<path fill-opacity=".18" d="{SCAN}" {drift}/>'
            f'<g {gz}><g opacity="0" {ghost}>'
            f'<path fill-rule="evenodd" fill="{CYAN}" fill-opacity=".85" transform="translate(-1.2,0)" d="{IRIS}"/>'
            f'<path fill-rule="evenodd" fill="{MAG}" fill-opacity=".7" transform="translate(1.2,0)" d="{IRIS}"/></g>'
            f'<path fill-rule="evenodd" d="{IRIS}"/></g></g></g>'
            f'<line x1="0" y1="0" x2="32" y2="0" stroke="currentColor" stroke-width=".5" opacity="0" {sweep}/>')


def droid_banner():
    a, rng = Anim(), random.Random(9)
    o = left('Polyphemus', 'A private health app for Android',
             ['END-TO-END ENCRYPTED', 'HEALTH ANALYSIS'], live_eye(a), 26)
    y0, y1 = 272, 586
    dev, srv = (72, 612), (680, 1208)
    for (x0, x1), lab, col in ((dev, 'DEVICE', CYAN), (srv, 'SERVER', MUTED)):
        o.append(f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="{PANEL}" '
                 f'fill-opacity="0.85" stroke="{col}" stroke-opacity="0.7" stroke-dasharray="8 6"/>')
        o.append(mono(x0 + 18, y0 + 28, lab, 14, col, ls=3))
    o.append(f'<line x1="{dev[1]}" y1="444" x2="{srv[0]}" y2="444" stroke="{ACC}" stroke-opacity="0.5" '
             f'stroke-dasharray="3 5" stroke-width="1.5"/>')

    px, py, pw, ph = 100, 314, 136, 260
    sx, sy, sw, sh = px + 8, py + 22, pw - 16, ph - 44
    o.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="16" fill="{BG}" stroke="{FG}" stroke-width="2.5"/>')
    o.append(f'<line x1="{px + pw / 2 - 14}" y1="{py + 11}" x2="{px + pw / 2 + 14}" y2="{py + 11}" '
             f'stroke="{DIM}" stroke-width="3" stroke-linecap="round"/>')
    o.append(f'<rect x="{sx}" y="{sy}" width="{sw}" height="{sh}" fill="{PANEL}" stroke="{LINE}"/>')

    c = 10
    fx, fy = sx + (sw - c * len(FACE[0])) / 2, sy + 22
    face = [f'<g {a.fade([(0, 1), (6.3, 1), (6.55, 0), (7.95, 0)])}>']
    for r, row in enumerate(FACE):
        t = 0.25 + r * 0.07
        face.append(f'<g {a.fade([(0, 0), (t, 0), (t + 0.06, 1), (7.9, 1)])}>')
        for k, ch in enumerate(row):
            op = 1 if ch == '#' else 0.12
            face.append(f'<rect x="{fx + k * c:.1f}" y="{fy + r * c:.1f}" width="{c - 2}" height="{c - 2}" '
                        f'fill="{CYAN}" fill-opacity="{op}"/>')
        face.append('</g>')
    face.append(mono(sx + sw / 2, fy + 13 * c + 30, 'PHOTO', 12, CYAN, 'middle', 3))
    face.append('</g>')
    o += face
    o.append(f'<rect x="{sx}" y="{fy - 4}" width="{sw}" height="2" fill="{CYAN}" opacity="0" '
             + a.move([(0, 0, 0, 0), (0.2, 0, 0, 0), (0.25, 0, 0, 1), (1.2, 0, 13 * c + 6, 1),
                       (1.25, 0, 13 * c + 6, 0)]) + '/>')

    res = [f'<g opacity="0" {a.fade([(0, 0), (6.6, 0), (6.8, 1), (7.7, 1), (7.95, 0)])}>',
           mono(sx + 10, sy + 24, 'RESULT', 12, CYAN, ls=2),
           mono(sx + sw - 8, sy + 24, 'SAMPLE', 9, MAG, 'end', 1)]
    for k, (lab, val) in enumerate((('AGE', '41'), ('BMI', '23.8'))):
        y = sy + 58 + k * 32
        res += [mono(sx + 10, y, lab, 11, MUTED, ls=1), mono(sx + sw - 10, y + 2, val, 20, FG, 'end')]
    for k, (lab, v) in enumerate((('heart', 0.22), ('diabetes', 0.36), ('thyroid', 0.14))):
        y = sy + 126 + k * 32
        res.append(mono(sx + 10, y, lab, 11, MUTED))
        res.append(f'<rect x="{sx + 10}" y="{y + 7}" width="{sw - 20}" height="6" fill="{LINE}"/>')
        grow = a([(0, 'transform:scaleX(0)'), (6.8 + k * 0.1, 'transform:scaleX(0)'),
                  (7.2 + k * 0.1, 'transform:scaleX(1)')])
        res.append(f'<rect x="{sx + 10}" y="{y + 7}" width="{(sw - 20) * v:.1f}" height="6" fill="{ACC}" '
                   f'{grow[:-1]};transform-box:fill-box;transform-origin:left"/>')
    res.append('</g>')
    o += res

    vx, vy, n = 280, 332, 16
    o.append(mono(vx, vy - 12, 'FEATURES', 12, MUTED, ls=2))
    for i in range(n):
        t = 1.4 + i * 0.05
        op = 0.35 + 0.65 * rng.random()
        o.append(f'<rect x="{vx + i * 18}" y="{vy}" width="16" height="16" fill="{LINE}"/>')
        o.append(f'<rect x="{vx + i * 18}" y="{vy}" width="16" height="16" fill="{CYAN}" fill-opacity="{op:.2f}" '
                 + a.fade([(0, 0), (t, 0), (t + 0.08, 1), (6.3, 1), (6.55, 0)]) + '/>')
    o.append(mono(vx, 390, 'CKKS // ENCRYPT', 12, MUTED, ls=2))
    ct = [f'<g {a.fade([(0, 0), (2.7, 0), (2.9, 1), (6.3, 1), (6.55, 0)])}>']
    for r in range(4):
        ct += flicker(a, rng, vx, 416 + r * 22, 28, 14, ACC)
    ct.append('</g>')
    o += ct
    o.append(f'<g {a.fade([(0, 0.5), (2.6, 0.5), (2.8, 1), (3.4, 0.5), (6.5, 0.5), (6.7, 1), (7.4, 0.5)])}>'
             + key(vx + 8, 530, GREEN) + mono(vx + 56, 535, 'sk // stays here', 13, GREEN) + '</g>')

    def packet(pts, label):
        g = [f'<g opacity="0" {a.move(pts)}>',
             f'<rect x="-46" y="-13" width="92" height="26" fill="{PANEL}" stroke="{ACC}" stroke-width="1.5"/>']
        g += flicker(a, rng, -38, 5, 8, 13, ACC, 2)
        g.append(mono(0, -20, label, 10, ACC, 'middle', 2))
        return g + ['</g>']

    o += packet([(0, 420, 444, 0), (3.3, 420, 444, 0), (3.5, 420, 444, 1), (4.3, 800, 444, 1),
                 (4.45, 800, 444, 0)], 'CIPHERTEXT')
    o += packet([(0, 1110, 444, 0), (5.7, 1110, 444, 0), (5.85, 1110, 444, 1), (6.6, 168, 430, 1),
                 (6.75, 168, 430, 0)], 'CIPHERTEXT')

    o.append(mono(srv[0] + 18, y0 + 52, 'no key // sees only ciphertext', 12, DIM, ls=1))
    cols = [(800, 6), (960, 7), (1110, 5)]
    pos = [[(x, 455 + (j - (m - 1) / 2) * 34) for j in range(m)] for x, m in cols]
    for L in range(2):
        edges = ''.join(f'M{x0},{y0_:.1f} L{x1},{y1_:.1f} ' for x0, y0_ in pos[L] for x1, y1_ in pos[L + 1])
        o.append(f'<path d="{edges}" stroke="{ACC}" stroke-opacity="0.13" stroke-width="1" fill="none"/>')
        t = 4.45 + L * 0.6
        o.append(f'<path d="{edges}" stroke="{ACC}" stroke-opacity="0.65" stroke-width="1" fill="none" opacity="0" '
                 + a.fade([(0, 0), (t, 0), (t + 0.25, 1), (t + 0.6, 0)]) + '/>')
    for L, col in enumerate(pos):
        t = 4.4 + L * 0.6
        pulse = a.fade([(0, 0), (t, 0), (t + 0.15, 0.9), (t + 0.6, 0)])
        for x, y in col:
            o.append(f'<circle cx="{x}" cy="{y:.1f}" r="12" fill="{BG}" stroke="{ACC}" stroke-width="1.5"/>')
            o.append(f'<circle cx="{x}" cy="{y:.1f}" r="12" fill="{ACC}" fill-opacity="0.45" opacity="0" {pulse}/>')
            o.append(mono(x, y + 4, rng.choice('0123456789ABCDEF'), 11, ACC, 'middle'))

    steps = [('01 PHOTO', 0.0, 2.6), ('02 ENCRYPT ON PHONE', 2.6, 4.4),
             ('03 COMPUTE ON CIPHERTEXT', 4.4, 5.8), ('04 DECRYPT ON PHONE', 5.8, LOOP)]
    sp = []
    for k, (s, t0, t1) in enumerate(steps):
        stops = [(t0, f'fill:{DIM}'), (t0 + 0.01, f'fill:{ACC}')] if t0 else [(0, f'fill:{ACC}')]
        if t1 < LOOP:
            stops += [(t1, f'fill:{ACC}'), (t1 + 0.01, f'fill:{DIM}')]
        sp.append(f'<tspan fill="{DIM}" {a(stops)}>{esc(s)}</tspan>')
    sep = f'<tspan fill="{LINE}">  //  </tspan>'
    o.append(f'<text x="{W / 2}" y="618" font-family="{MONO}" font-size="15" letter-spacing="1" '
             f'text-anchor="middle" xml:space="preserve">{sep.join(sp)}</text>')
    return wrap(o, ''.join(a.css))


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
