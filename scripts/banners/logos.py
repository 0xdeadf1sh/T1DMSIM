import math

BRACKETS = ('<path d="M1,4 V1 H5 M27,1 H31 V5 M31,28 V31 H27 M5,31 H1 V28" '
            'stroke-width="1.4" stroke-opacity=".775"/>')
STRIPES = ('<path fill-opacity=".18" d="M0,4 H32 V5 H0 Z M0,6 H32 V7 H0 Z M0,8 H32 V9 H0 Z '
           'M0,10 H32 V11 H0 Z M0,12 H32 V13 H0 Z M0,14 H32 V15 H0 Z M0,16 H32 V17 H0 Z '
           'M0,18 H32 V19 H0 Z M0,20 H32 V21 H0 Z M0,22 H32 V23 H0 Z M0,24 H32 V25 H0 Z '
           'M0,26 H32 V27 H0 Z M0,28 H32 V29 H0 Z"/>')


def outlined(shape, uid, glow='', brackets=True):
    return (f'<g fill="none" stroke="currentColor">{BRACKETS if brackets else ""}'
            f'<path d="{shape}" stroke-width="4" stroke-opacity=".22"{glow}/>'
            f'<path d="{shape}" stroke-width="1.6"/></g>')


def hook(anim, key):
    return f' {anim[key]}' if key in anim else ''


def sim(uid='sim', anim=None):
    anim = anim or {}
    r = 12.0
    c = (16.0, 16.5)
    p = [(c[0] + r * math.cos(math.radians(a)), c[1] + r * math.sin(math.radians(a)))
         for a in (-90, -30, 30, 90, 150, 210)]
    t, ur, lr, b, ll, ul = p
    f = lambda *q: 'M' + ' L'.join(f'{x:.2f},{y:.2f}' for x, y in q) + ' Z'
    hexp = f(t, ur, lr, b, ll, ul)
    top = f(t, ur, c, ul)
    left = f(ul, c, b, ll)
    right = f(c, ur, lr, b)
    pip = f((c[0], c[1] - 9.2), (c[0] + 3.2, c[1] - 6.0), (c[0], c[1] - 2.8), (c[0] - 3.2, c[1] - 6.0))
    inner = f'M{ul[0]:.2f},{ul[1]:.2f} L{c[0]:.2f},{c[1]:.2f} L{ur[0]:.2f},{ur[1]:.2f} M{c[0]:.2f},{c[1]:.2f} L{b[0]:.2f},{b[1]:.2f}'
    stripes = STRIPES if not anim else STRIPES.replace('"/>', f'"{hook(anim, "stripes")}/>')
    body = (outlined(hexp, uid, hook(anim, 'glow'), not anim)
            + f'<g fill="currentColor"><g clip-path="url(#{uid}l)">{stripes}</g>'
            f'<g clip-path="url(#{uid}r)"><path fill-opacity=".38" d="{right}"{hook(anim, "right")}/></g>'
            f'<path fill-rule="evenodd" d="{top} {pip}"{hook(anim, "top")}/></g>'
            f'<path d="{inner}" fill="none" stroke="currentColor" stroke-width="1.2"/>')
    if anim:
        body = (f'<g fill="none" stroke="currentColor">{BRACKETS}</g>'
                f'<g{hook(anim, "body")}>{body}</g>')
    return (f'<defs><clipPath id="{uid}l"><path d="{left}"/></clipPath>'
            f'<clipPath id="{uid}r"><path d="{right}"/></clipPath></defs>' + body)


def ai(uid='ai', anim=None):
    anim = anim or {}
    o = (13.0, 16.0)
    outer = f'M{o[0]},{o[1]} L29,8 V24 Z'
    med = f'M{o[0]},{o[1]} L29,14.4 V17.6 Z'
    dots = [f'M{x - 1.3:.1f},{y - 1.3:.1f} h2.6 v2.6 h-2.6 Z' for x, y in ((3.6, 21.0), (6.8, 19.0), (10.0, 17.4))]
    if not anim:
        return (f'<defs><clipPath id="{uid}o"><path d="{outer}"/></clipPath></defs>'
                + outlined(outer, uid)
                + f'<g fill="currentColor"><g clip-path="url(#{uid}o)">{STRIPES}</g>'
                f'<path fill-opacity=".45" d="M{o[0]},{o[1]} L29,11.2 V20.8 Z"/>'
                f'<path d="{med}"/><path d="{"".join(dots)}"/></g>')
    stripes = STRIPES.replace('"/>', f'"{hook(anim, "stripes")}/>')
    hist = ''.join(f'<path d="{d}"{hook(anim, f"dot{k}")}/>' for k, d in enumerate(dots))
    return (f'<defs><clipPath id="{uid}o"><path d="{outer}"/></clipPath></defs>'
            f'<g fill="none" stroke="currentColor">{BRACKETS}</g>'
            f'<g{hook(anim, "fan")}>' + outlined(outer, uid, hook(anim, 'glow'), False)
            + f'<g fill="currentColor"><g clip-path="url(#{uid}o)">{stripes}</g>'
            f'<path fill-opacity=".45" d="M{o[0]},{o[1]} L29,11.2 V20.8 Z"/>'
            f'<path d="{med}"/></g></g><g fill="currentColor">{hist}</g>')


EYE = ('<defs><clipPath id="{u}c"><path d="M2,16 L9,9 H23 L30,16 L23,23 H9 Z"/></clipPath></defs>'
       '<g fill="none" stroke="currentColor"><path d="M1,4 V1 H5 M27,1 H31 V5 M31,28 V31 H27 M5,31 H1 V28" '
       'stroke-width="1.4" stroke-opacity=".775"/><path d="M2,16 L9,9 H23 L30,16 L23,23 H9 Z" stroke-width="4" '
       'stroke-opacity=".22"/><path d="M2,16 L9,9 H23 L30,16 L23,23 H9 Z" stroke-width="1.6"/></g>'
       '<g clip-path="url(#{u}c)" fill="currentColor"><path fill-opacity=".18" d="M2,10 H30 V11 H2 Z M2,12 H30 '
       'V13 H2 Z M2,14 H30 V15 H2 Z M2,16 H30 V17 H2 Z M2,18 H30 V19 H2 Z M2,20 H30 V21 H2 Z M2,22 H30 V23 H2 Z"/>'
       '<path fill-opacity=".18" transform="translate(0,2)" d="M2,10 H30 V11 H2 Z M2,12 H30 V13 H2 Z M2,14 H30 '
       'V15 H2 Z M2,16 H30 V17 H2 Z M2,18 H30 V19 H2 Z M2,20 H30 V21 H2 Z M2,22 H30 V23 H2 Z"/>'
       '<path fill-rule="evenodd" d="M10.8,16 A5.2,5.2 0 1 0 21.2,16 A5.2,5.2 0 1 0 10.8,16 Z '
       'M15.1,11.6 H16.9 V20.4 H15.1 Z"/></g>')


def eye(uid='eye'):
    return EYE.replace('{u}', uid)


def standalone(body, color):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" color="{color}">'
            f'{body}</svg>\n')
