"""Clothing materials for MaterialCraft: realistic, cartoon and wild. No AI and no input images.

Same shape as `materials`: each recipe receives a Builder and connects the outputs. `galaxy` and `magma` also
write `emissive`.

Everything here was written for MeshMind: no graph, code or picture of others was copied.
"""

from __future__ import annotations

import math

from meshmind.artcraft.materials import TAU, ambient_occlusion, lin, mix, ramp, unlin


# ------------------------------------------------------------- helpers -------
def cos(g, a):
    return g.sin(g.c(a) + TAU / 4)


def mod(g, a, n):
    return a - g.floor(a / n) * n


def dye(b, name, cartoon=False):
    """Moves the colors of a recipe to the one asked for, as dye does: keeps how light and how
    colorful each tone is beside the usual one. Builder.tint changes each channel alone, and turned
    the faded parts of a black denim brown.
    """
    if b.color is None:
        return lambda srgb: srgb
    def light(c): return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    def colorful(c): return (max(c) - min(c)) / (max(c) + 1e-6)
    usual, wanted = [lin(v) for v in USUAL[name]], [lin(v) for v in b.color]

    def tone(srgb):
        c = [lin(v) for v in srgb]
        k = light(c) / light(usual)
        new = [v * k for v in wanted]
        gray = light(new)
        keep = min(1.0, colorful(c) / (colorful(usual) + 1e-6))
        new = [gray + (v - gray) * keep for v in new]
        if cartoon and k < 1.0:                           # drawn shadows lean to violet
            new = [v + (gray * s - v) * 0.35 * (1.0 - k) for v, s in zip(new, (1.6, 0.5, 4.0))]
        fit = min(1.0, lin(242) / max(max(new), 1e-6))
        return tuple(unlin(max(0.0, v * fit)) for v in new)

    return tone


def hue_turn(b):
    """Place of the color asked for in rainbow(), 0..1, or None."""
    if b.color is None:
        return None
    r, g, bl = (v / 255 for v in b.color)
    return 1.0 - math.atan2(math.sqrt(3) * (g - bl), 2 * r - g - bl) / TAU


def dome(g, t):
    """0 at both ends of 0..1, 1 in the middle: a round thread seen from the side."""
    k = t * 2.0 - 1.0
    return g.sqrt(g.clamp(1.0 - k * k))


def voronoi(b, c, x, y, n, seed, jitter=0.8):
    """(nearest, second nearest, random of the cell) on a tileable n*n grid, n a power of two."""
    g, points = c.g, b.lattice(n, n, seed)
    px, py = x * n, y * n
    ix, iy = g.floor(px), g.floor(py)
    near, second, tone = g.c(9.0), g.c(9.0), g.c(0.0)
    for ox in (-1, 0, 1):
        for oy in (-1, 0, 1):
            cx, cy = ix + float(ox), iy + float(oy)
            r = c.tex(points, (cx + 0.5) / n, (cy + 0.5) / n, False)
            dx = cx + 0.5 + (r[0] - 0.5) * jitter - px
            dy = cy + 0.5 + (r[1] - 0.5) * jitter - py
            d = g.sqrt(dx * dx + dy * dy)
            closer = g.clamp((near - d) * 1e5)
            tone = g.lerp(tone, r[2], closer)
            second = g.min(second, g.max(near, d))
            near = g.min(near, d)
    return near, second, tone


def rainbow(g, t, phase=(0.0, 0.33, 0.67), base=0.5, swing=0.5):
    """Cosine palette (Inigo Quilez): repeats at every whole t. Returns linear rgb."""
    return [g.pow(g.clamp(base + swing * cos(g, (t + p) * TAU)), 2.2) for p in phase]


def blend(g, a, b, k):
    return [g.lerp(p, q, k) for p, q in zip(a, b)]


def bands(g, t, edges, soft=0.02):
    """Flat steps instead of a gradient: 0, 1/n, 2/n ... 1."""
    out = g.c(0.0)
    for e in edges:
        out = out + g.smooth(e - soft, e + soft, t)
    return out / float(len(edges))


def finish(b, F, height, rough, normal, ao=((3, 7, 14), 1.6), metal=None, glow=None):
    """The outputs that every recipe has. height, rough and metal are fn(g, c, x, y)."""
    def one(fn):
        return lambda g, c: g.clamp(fn(g, c, *g.pos()))

    H = b.pp(one(height), [F], color=False)
    b.output("height", H)
    b.output("normal", b.add("normal", {"intensity": normal, "opengl": True, "height_alpha": False}, [H]))
    b.output("roughness", b.pp(one(rough), [F], color=False))
    b.output("ambientocclusion", ambient_occlusion(b, H, list(ao[0]), ao[1]))
    if metal:
        b.output("metallic", b.pp(one(metal), [F], color=False))
        b.metallic = True
    if glow:
        node = b.pp(lambda g, c: g.rgba(*glow(g, c, *g.pos())), [F])
        out = b.next
        b.next += 1
        b.steps.append({"id": "graph.node.add", "params": {"def": "output", "params": {"identifier": {"t": "text", "v": "emissive"}, "usage": {"t": "enum", "v": 6}}}})
        b.steps.append({"id": "graph.connect", "params": {"from": node, "to": out, "toPort": "input"}})


# ----------------------------------------------------------- realistic -------
def denim(b):
    THREADS = 128

    def weave(g, c):
        """R = height, G = 1 where the light weft shows, B = tone of the thread, A = fading"""
        x, y = g.pos()
        wx = x + (c.fbm(b, x, y, 8, 8, 3, 1) - 0.5) * 0.004
        wy = y + (c.fbm(b, x, y, 8, 8, 3, 2) - 0.5) * 0.004
        u, v = wx * THREADS, wy * THREADS
        iu, iv = g.floor(u), g.floor(v)
        fu, fv = u - iu, v - iv
        m = mod(g, iu + iv, 4.0)                          # 3/1 twill: one weft in each four crossings
        weft = 1.0 - g.clamp(m)
        run = (m - 1.0 + fv) / 3.0                        # place along the float of three
        a = c.tex(b.lattice(THREADS, 4, 3), (iu + 0.5) / THREADS, 0.125, False)
        slub = c.noise(b, x, y, THREADS, 8, 4)            # uneven thickness along each warp thread
        warp_h = dome(g, fu) * (0.55 + 0.45 * dome(g, run)) * (0.82 + 0.18 * slub)
        weft_h = dome(g, fv) * (0.30 + 0.30 * dome(g, fu))
        fibre = c.noise(b, x, y, 512, 128, 5)
        fade = c.fbm(b, x, y, 8, 8, 5, 6, gain=0.65)
        return g.rgba(g.clamp(g.lerp(warp_h, weft_h, weft) + (fibre - 0.5) * 0.12), weft,
                      a[1] * 0.45 + slub * 0.35 + fibre * 0.2, fade)

    F = b.pp(weave)
    tone = dye(b, "denim")

    def color(g, c):
        x, y = g.pos()
        f = c.tex(F, x, y)
        t = g.clamp(0.42 + (f[2] - 0.5) * 1.1 + (f[3] - 0.5) * 0.3)
        blue = ramp(g, t, [(0.0, tone((24, 34, 62))), (0.5, tone((44, 62, 104))), (1.0, tone((78, 102, 148)))])
        rubbed = g.smooth(0.55, 0.95, f[0]) * g.smooth(0.35, 0.7, f[3]) * (0.15 + 0.35 * b.wear)
        blue = mix(g, blue, tone((150, 170, 200)), g.clamp(rubbed))
        cream = ramp(g, f[2], [(0.0, tone((112, 122, 142))), (1.0, tone((176, 182, 192)))])
        col = blend(g, blue, cream, f[1] * 0.8)
        return g.rgba(*mix(g, col, tone((12, 17, 34)), (1.0 - g.smooth(0.05, 0.5, f[0])) * 0.7))

    b.output("basecolor", b.pp(color, [F]))
    finish(b, F, lambda g, c, x, y: 0.15 + c.tex(F, x, y)[0] * 0.7,
           lambda g, c, x, y: 0.90 - c.tex(F, x, y)[3] * 0.08, normal=2.2, ao=((2, 4, 8), 1.2))


def stitches(b, g, c, x, y, cols, rows):
    """Stockinette: (height, across the leg, along the leg, random of the stitch). rows up to 32."""
    u, half = x * cols, y * rows
    fu = u - g.floor(u)
    side = g.abs(fu * 2.0 - 1.0)                          # 0 in the middle of the V, 1 at its edge
    v = half - side * 1.25                                # y goes down: the legs rise to the edges
    v = v + (c.noise(b, x, y, 16, 32, 21) - 0.5) * 0.10
    iv = mod(g, g.floor(v), float(rows))
    fv = v - g.floor(v)
    rnd = c.tex(b.lattice(32, 32, 22), (g.floor(u) + 0.5) / 32, (iv + 0.5) / 32, False)
    leg = dome(g, fv) * g.pow(dome(g, side), 0.75)          # each half of the V is a plump strand
    return leg, side, fv, rnd[0]


def knit(b):
    def yarn(g, c):
        """R = height, G = strands of the yarn, B = tone, A = fuzz"""
        x, y = g.pos()
        leg, side, fv, rnd = stitches(b, g, c, x, y, 16, 24)
        ply = 0.5 + 0.5 * g.sin((fv * 2.0 + side * 0.9) * TAU)
        fuzz = c.fbm(b, x, y, 128, 128, 3, 23, gain=0.7)
        return g.rgba(g.clamp(leg * (0.78 + 0.22 * ply) + (fuzz - 0.5) * 0.16), ply,
                      rnd * 0.4 + c.fbm(b, x, y, 4, 4, 4, 24) * 0.6, fuzz)

    F = b.pp(yarn)
    tone = dye(b, "knit")

    def color(g, c):
        x, y = g.pos()
        f = c.tex(F, x, y)
        t = g.clamp(0.5 + (f[2] - 0.5) * 0.7 + (f[1] - 0.5) * 0.45 + (f[3] - 0.5) * 0.8)
        col = ramp(g, t, [(0.0, tone((118, 38, 34))), (0.5, tone((160, 58, 48))), (1.0, tone((196, 92, 76)))])
        col = mix(g, col, tone((48, 12, 14)), (1.0 - g.smooth(0.08, 0.62, f[0])) * 0.85)
        pill = g.smooth(0.66, 0.80, c.fbm(b, x, y, 64, 64, 3, 25)) * b.wear * 0.25
        return g.rgba(*mix(g, col, tone((200, 104, 88)), g.clamp(pill)))

    b.output("basecolor", b.pp(color, [F]))
    finish(b, F, lambda g, c, x, y: 0.12 + c.tex(F, x, y)[0] * 0.76,
           lambda g, c, x, y: g.c(0.95) - c.tex(F, x, y)[0] * 0.05, normal=5.0, ao=((4, 10, 20), 1.8))


def leather(b):
    def grain(g, c):
        """R = relief, G = creases, B = tone, A = rubbed"""
        x, y = g.pos()
        wx = x + (c.fbm(b, x, y, 8, 8, 4, 1) - 0.5) * 0.05
        wy = y + (c.fbm(b, x, y, 8, 8, 4, 2) - 0.5) * 0.05
        n1, n2, r = voronoi(b, c, wx, wy, 64, 3)
        m1, m2, _ = voronoi(b, c, wx, wy, 128, 4)
        pebble = g.smooth(0.0, 0.42, n2 - n1)
        small = g.smooth(0.0, 0.40, m2 - m1)
        line = g.abs(c.fbm(b, wx, wy, 4, 4, 4, 5) - 0.5)
        crease = (1.0 - g.smooth(0.0, 0.022, line)) * g.smooth(0.45, 0.65, c.fbm(b, x, y, 4, 4, 3, 6))
        rubbed = g.smooth(0.44, 0.74, c.fbm(b, x, y, 8, 8, 5, 7, gain=0.65)) * pebble
        return g.rgba(g.clamp(pebble * 0.62 + small * 0.30 + r * 0.08), crease,
                      c.fbm(b, x, y, 4, 4, 5, 8) * 0.75 + r * 0.25, g.clamp(rubbed * b.wear))

    F = b.pp(grain)
    tone = dye(b, "leather")

    def color(g, c):
        x, y = g.pos()
        f = c.tex(F, x, y)
        t = g.clamp(0.5 + (f[2] - 0.5) * 0.9)
        col = ramp(g, t, [(0.0, tone((62, 32, 18))), (0.5, tone((98, 55, 30))), (1.0, tone((134, 82, 46)))])
        col = mix(g, col, tone((34, 16, 9)), (1.0 - g.smooth(0.05, 0.6, f[0])) * 0.42)
        col = mix(g, col, tone((38, 19, 10)), f[1] * 0.6)
        return g.rgba(*mix(g, col, tone((168, 114, 70)), f[3] * 0.28))

    b.output("basecolor", b.pp(color, [F]))
    finish(b, F, lambda g, c, x, y: 0.25 + c.tex(F, x, y)[0] * 0.5 - c.tex(F, x, y)[1] * 0.18,
           lambda g, c, x, y: 0.62 - c.tex(F, x, y)[3] * 0.20 - c.tex(F, x, y)[0] * 0.10 + c.tex(F, x, y)[1] * 0.12,
           normal=2.6, ao=((3, 6, 12), 1.0))


def velvet(b):
    def pile(g, c):
        """R = fibres, G = way the pile leans, B = crushed places"""
        x, y = g.pos()
        lean = c.fbm(b, x + (c.noise(b, x, y, 4, 4, 1) - 0.5) * 0.12, y, 8, 16, 4, 2)
        crushed = g.smooth(0.52, 0.66, c.fbm(b, x, y, 8, 4, 4, 3))
        return g.rgba(c.noise(b, x, y, 512, 256, 4) * 0.6 + c.noise(b, x, y, 256, 256, 5) * 0.4, lean, crushed * b.wear)

    F = b.pp(pile)
    tone = dye(b, "velvet")

    def color(g, c):
        x, y = g.pos()
        f = c.tex(F, x, y)
        t = g.clamp(0.42 + (f[1] - 0.5) * 1.3 + (f[0] - 0.5) * 0.7 + f[2] * 0.18)
        return g.rgba(*ramp(g, t, [(0.0, tone((30, 11, 48))), (0.5, tone((62, 24, 92))), (1.0, tone((124, 72, 160)))]))

    b.output("basecolor", b.pp(color, [F]))
    finish(b, F, lambda g, c, x, y: 0.5 + (c.tex(F, x, y)[0] - 0.5) * 0.25 + (c.tex(F, x, y)[1] - 0.5) * 0.3,
           lambda g, c, x, y: 0.88 - c.tex(F, x, y)[2] * 0.12, normal=1.6, ao=((2, 4, 8), 0.6))


def brocade(b):
    def cloth(g, c):
        """R = height, G = 1 in the drawing, B = thread tone"""
        x, y = g.pos()
        def flower(px, py, size):
            """Four petals around a point, without angles: cos(4a) = (x4 - 6 x2 y2 + y4) / r4."""
            dx, dy = g.frac(px) - 0.5, g.frac(py) - 0.5
            xx, yy = dx * dx, dy * dy
            rr = xx + yy + 1e-5
            petal = (xx * xx - 6.0 * xx * yy + yy * yy) / (rr * rr)
            d, edge = g.sqrt(rr), size * (0.72 + 0.28 * petal)
            body = 1.0 - g.smooth(edge - 0.012, edge + 0.012, d)
            vein = (1.0 - g.smooth(0.006, 0.018, g.abs(d - edge * 0.70))) + (1.0 - g.smooth(0.005, 0.014, g.abs(d - 0.07)))
            return g.clamp(body - vein)
        big = g.max(flower(x * 4.0, y * 4.0, 0.36), flower(x * 4.0 + 0.5, y * 4.0 + 0.5, 0.20))
        lace = g.abs(cos(g, x * TAU * 4.0) + cos(g, y * TAU * 4.0))   # a net of diamonds between them
        drawing = g.max(big, (1.0 - g.smooth(0.05, 0.10, lace)) * (1.0 - g.clamp(big * 4.0)))
        warp, weft = x * 128, y * 128
        satin = dome(g, warp - g.floor(warp)) * 0.35 + 0.5
        k = g.floor(warp) * 1.0 + g.floor(weft) * 3.0
        rib = dome(g, weft - g.floor(weft)) * (0.6 + 0.4 * g.clamp(mod(g, k, 5.0)))
        tone = c.noise(b, x, y, 128, 8, 2) * 0.5 + c.noise(b, x, y, 8, 128, 3) * 0.5
        return g.rgba(g.lerp(satin * 0.6, 0.25 + rib * 0.7, drawing), drawing, tone)

    F = b.pp(cloth)
    tone = dye(b, "brocade")

    def color(g, c):
        x, y = g.pos()
        f = c.tex(F, x, y)
        ground = ramp(g, f[2], [(0.0, tone((14, 58, 60))), (1.0, tone((24, 88, 88)))])
        gold = ramp(g, g.clamp(f[2] * 0.6 + f[0] * 0.5), [(0.0, (112, 78, 26)), (1.0, (214, 170, 84))])
        return g.rgba(*blend(g, ground, gold, f[1]))

    b.output("basecolor", b.pp(color, [F]))
    finish(b, F, lambda g, c, x, y: 0.2 + c.tex(F, x, y)[0] * 0.6,
           lambda g, c, x, y: g.lerp(0.34, 0.42, c.tex(F, x, y)[1]) + b.wear * 0.05, normal=2.2, ao=((3, 6, 12), 1.0),
           metal=lambda g, c, x, y: c.tex(F, x, y)[1] * 0.75)


# ------------------------------------------------------------- cartoon -------
def toon_cloth(b):
    """Flat steps of color, and short brush strokes that suggest the weave only here and there."""
    N = 16

    def draw(g, c):
        """R = height, G = dark stroke, B = step of light, A = light lip beside the stroke"""
        x, y = g.pos()
        wx = x + (c.fbm(b, x, y, 4, 4, 2, 1) - 0.5) * 0.05
        wy = y + (c.fbm(b, x, y, 4, 4, 2, 2) - 0.5) * 0.05
        u, v = wx * N, wy * N
        iu, iv = g.floor(u), g.floor(v)
        fu, fv = u - iu, v - iv
        side = mod(g, iu + iv, 2.0)                       # strokes lie across and along, as threads do
        across, along = g.lerp(fu, fv, side) - 0.5, g.lerp(fv, fu, side) - 0.5
        r = c.tex(b.lattice(N, N, 3), (iu + 0.5) / N, (iv + 0.5) / N, False)
        # The patch fades by losing whole strokes, not by getting pale.
        patch = c.fbm(b, (iu + 0.5) / N, (iv + 0.5) / N, 4, 4, 2, 4)
        here = g.smooth(0.50, 0.51, patch + (r[0] - 0.5) * 0.12)
        length = 0.36 + r[1] * 0.10
        def stroke(off, wide):
            taper = g.sqrt(g.clamp(1.0 - (along / length) * (along / length)))
            return (1.0 - g.smooth(0.7, 1.0, g.abs(across - off) / (taper * wide + 0.001))) * here
        dark = g.max(stroke(-0.17, 0.10), stroke(0.17, 0.08))
        lip = g.clamp(stroke(-0.03, 0.06) - dark)
        light = bands(g, c.fbm(b, x, y, 4, 4, 2, 5), (0.40, 0.58), 0.012)
        return g.rgba(0.7 - dark * 0.45 + lip * 0.2, dark, light, lip)

    F = b.pp(draw)
    tone = dye(b, "toon_cloth", cartoon=True)

    def color(g, c):
        x, y = g.pos()
        f = c.tex(F, x, y)
        # The shadow goes to violet and the light to yellow: more alive than darker and lighter.
        steps = [(0.0, tone((62, 122, 156))), (0.5, tone((72, 142, 164))), (1.0, tone((92, 164, 172)))]
        shade = [(0.0, tone((42, 84, 132))), (0.5, tone((48, 98, 142))), (1.0, tone((58, 118, 152)))]
        col = mix(g, ramp(g, f[2], steps), tone((140, 204, 194)), f[3] * 0.8)
        return g.rgba(*blend(g, col, ramp(g, f[2], shade), f[1]))

    b.output("basecolor", b.pp(color, [F]))
    finish(b, F, lambda g, c, x, y: c.tex(F, x, y)[0],
           lambda g, c, x, y: g.c(0.85), normal=2.5, ao=((6, 14, 24), 0.5))


def toon_knit(b):
    def draw(g, c):
        """R = height, G = step of light, B = ink, A = highlight stroke"""
        x, y = g.pos()
        leg, side, fv, rnd = stitches(b, g, c, x, y, 8, 12)
        light = bands(g, rnd * 0.5 + c.fbm(b, x, y, 4, 4, 2, 5) * 0.5, (0.42, 0.58), 0.012)
        ink = 1.0 - g.smooth(0.34, 0.44, leg)
        stroke = g.smooth(0.22, 0.27, fv) * (1.0 - g.smooth(0.36, 0.41, fv)) * g.smooth(0.25, 0.32, side) * (1.0 - g.smooth(0.62, 0.72, side))
        return g.rgba(g.smooth(0.1, 0.85, leg), light, ink, stroke)

    F = b.pp(draw)
    tone = dye(b, "toon_knit", cartoon=True)

    def color(g, c):
        x, y = g.pos()
        f = c.tex(F, x, y)
        col = ramp(g, f[1], [(0.0, tone((214, 104, 48))), (0.5, tone((236, 142, 56))), (1.0, tone((246, 176, 78)))])
        col = mix(g, col, tone((255, 224, 150)), f[3] * 0.8)
        return g.rgba(*mix(g, col, tone((122, 42, 52)), f[2] * 0.95))

    b.output("basecolor", b.pp(color, [F]))
    finish(b, F, lambda g, c, x, y: 0.2 + c.tex(F, x, y)[0] * 0.6,
           lambda g, c, x, y: g.c(0.88), normal=6.0, ao=((8, 18, 32), 0.9))


def toon_leather(b):
    def draw(g, c):
        """R = height, G = step of light, B = drawn crack, A = light lip under the crack"""
        x, y = g.pos()
        def line(yy):
            wx = x + (c.fbm(b, x, yy, 4, 4, 3, 1) - 0.5) * 0.16
            wy = yy + (c.fbm(b, x, yy, 4, 4, 3, 2) - 0.5) * 0.16
            n1, n2, r = voronoi(b, c, wx, wy, 8, 3)
            # Lines get thin and vanish, as a brush does.
            press = g.smooth(0.40, 0.68, c.fbm(b, x, yy, 8, 8, 2, 4))
            return (1.0 - g.smooth(0.0, 0.012 + 0.10 * press, n2 - n1)) * g.smooth(0.03, 0.15, press), r
        crack, r = line(y)
        lip, _ = line(y - 0.007)
        light = bands(g, r * 0.35 + c.fbm(b, x, y, 4, 4, 2, 6) * 0.65, (0.42, 0.57), 0.012)
        return g.rgba(1.0 - crack, light, crack, g.clamp(lip - crack))

    F = b.pp(draw)
    tone = dye(b, "toon_leather", cartoon=True)

    def color(g, c):
        x, y = g.pos()
        f = c.tex(F, x, y)
        col = ramp(g, f[1], [(0.0, tone((130, 68, 48))), (0.5, tone((162, 92, 56))), (1.0, tone((190, 120, 68)))])
        col = mix(g, col, tone((234, 178, 112)), f[3] * 0.75)
        return g.rgba(*mix(g, col, tone((72, 30, 44)), f[2] * 0.95))

    b.output("basecolor", b.pp(color, [F]))
    finish(b, F, lambda g, c, x, y: 0.3 + c.tex(F, x, y)[0] * 0.4,
           lambda g, c, x, y: 0.60 - c.tex(F, x, y)[1] * 0.12, normal=3.0, ao=((6, 14, 24), 0.6))


# ---------------------------------------------------------------- wild -------
def galaxy(b):
    """Night cloth: clouds, stars that glow and threads you only see up close."""
    def sky(g, c):
        """R = cloud, G = hue, B = stars, A = threads"""
        x, y = g.pos()
        wx = x + (c.fbm(b, x, y, 4, 4, 4, 1) - 0.5) * 0.42
        wy = y + (c.fbm(b, x, y, 4, 4, 4, 2) - 0.5) * 0.42
        cloud = g.smooth(0.38, 0.78, c.fbm(b, wx, wy, 4, 4, 6, 3, gain=0.55))
        stars = g.c(0.0)
        for n, seed, size in ((64, 5, 0.16), (32, 6, 0.13), (16, 7, 0.10)):
            d, _, r = voronoi(b, c, x, y, n, seed)
            stars = g.max(stars, (1.0 - g.smooth(size * 0.25, size, d)) * g.smooth(0.72, 0.95, r))
        big, _, r = voronoi(b, c, x, y, 8, 8)
        halo = g.pow(g.clamp(1.0 - big * 2.4), 3.0) * g.smooth(0.78, 0.80, r)
        thread = dome(g, g.frac(x * 128)) * dome(g, g.frac(y * 128))
        return g.rgba(cloud, c.fbm(b, wx, wy, 4, 4, 3, 9), g.clamp(stars + halo), thread)

    F = b.pp(sky)
    tone = dye(b, "galaxy")

    def light(g, c, x, y):
        f = c.tex(F, x, y)
        hue = g.smooth(0.36, 0.64, f[1])
        cloud = ramp(g, hue, [(0.0, tone((34, 92, 200))), (0.5, tone((130, 50, 190))), (1.0, tone((240, 86, 150)))])
        return f, [v * f[0] * f[0] for v in cloud]

    def color(g, c):
        x, y = g.pos()
        f, cloud = light(g, c, x, y)
        col = [lin(n) + v for n, v in zip((9, 8, 26), cloud)]
        col = mix(g, col, (255, 246, 226), f[2])
        return g.rgba(*[v * (0.72 + 0.28 * f[3]) for v in col])

    b.output("basecolor", b.pp(color, [F]))

    def glow(g, c, x, y):
        f, cloud = light(g, c, x, y)
        return [v * 0.45 + f[2] * lin(k) for v, k in zip(cloud, (255, 240, 214))]

    finish(b, F, lambda g, c, x, y: 0.4 + c.tex(F, x, y)[3] * 0.2,
           lambda g, c, x, y: g.c(0.6), normal=1.2, ao=((2, 4, 8), 0.4), glow=glow)


def op_art(b):
    """Checks that swell and sink. The surface is flat: only the drawing bends."""
    N = 10

    def draw(g, c):
        """R = white or black, G = bulge, B = threads"""
        x, y = g.pos()
        bulge = g.sin(x * TAU * 2) * g.sin(y * TAU * 2)
        k = 0.052
        u = x + k * g.sin(x * TAU * 2) * (0.5 - 0.5 * cos(g, y * TAU * 2)) + 0.012 * g.sin(y * TAU)
        v = y + k * g.sin(y * TAU * 2) * (0.5 - 0.5 * cos(g, x * TAU * 2)) + 0.012 * g.sin(x * TAU)
        check = g.sin(u * TAU * N) * g.sin(v * TAU * N)
        return g.rgba(g.smooth(-0.06, 0.06, check), 0.5 + 0.5 * bulge, dome(g, g.frac(x * 128)) * dome(g, g.frac(y * 128)))

    F = b.pp(draw)
    tone = dye(b, "op_art")

    def color(g, c):
        x, y = g.pos()
        f = c.tex(F, x, y)
        lightc = ramp(g, f[1], [(0.0, tone((255, 72, 132))), (0.5, (250, 240, 226)), (1.0, tone((58, 214, 220)))])
        dark = ramp(g, f[1], [(0.0, (46, 10, 60)), (1.0, (10, 18, 66))])
        col = blend(g, dark, lightc, f[0])
        return g.rgba(*[v * (0.88 + 0.12 * f[2]) for v in col])

    b.output("basecolor", b.pp(color, [F]))
    finish(b, F, lambda g, c, x, y: 0.4 + c.tex(F, x, y)[2] * 0.2,
           lambda g, c, x, y: 0.55 + c.tex(F, x, y)[0] * 0.2, normal=1.2, ao=((2, 4, 8), 0.4))


def holo_scales(b):
    """Sequins or dragon scales, each with its own piece of the rainbow."""
    N = 16

    def scales(g, c):
        """R = height, G = place in the rainbow, B = random of the scale, A = distance to its center"""
        x, y = g.pos()
        px, py = x * N, y * N * 2
        best_h, best_r, best_d, done = g.c(0.0), g.c(0.0), g.c(1.0), g.c(0.0)
        base = g.floor(py)
        # The row above covers the one below, so the first that holds the point wins.
        for k in (2, 1, 0, -1):
            row = base + float(k)
            shift = mod(g, row, 2.0) * 0.5
            col = g.floor(px - shift)
            dx = px - shift - col - 0.5
            dy = (py - row + 1.0) * 0.5 - 0.5
            d = g.sqrt(dx * dx + dy * dy) / 0.62
            inside = (1.0 - g.smooth(0.97, 1.0, d)) * (1.0 - done)
            r = c.tex(b.lattice(32, 32, 3), (mod(g, col, float(N)) + 0.5) / 32, (mod(g, row, 2.0 * N) + 0.5) / 32, False)
            tilt = 0.35 + 0.30 * float(1) * (0.5 + dy) + 0.35 * dome(g, g.clamp(d * 0.5 + 0.5))
            best_h = g.lerp(best_h, tilt, inside)
            best_r = g.lerp(best_r, r[0], inside)
            best_d = g.lerp(best_d, d, inside)
            done = g.max(done, inside)
        flow = c.fbm(b, x, y, 4, 4, 3, 4)
        return g.rgba(best_h, best_r * 0.25 + flow * 1.6 + best_d * 0.22, best_r, best_d)

    F = b.pp(scales)
    turn = hue_turn(b)

    def color(g, c):
        x, y = g.pos()
        f = c.tex(F, x, y)
        if turn is None:
            col = rainbow(g, f[1], (0.55, 0.88, 0.22), 0.58, 0.40)
        else:                                             # a slice of the rainbow around the color
            col = rainbow(g, turn + (f[1] - 1.05) * 0.8, base=0.56, swing=0.42)
        col = mix(g, col, (18, 10, 40), g.smooth(0.84, 1.0, f[3]) * 0.8)
        return g.rgba(*[v * (0.75 + 0.4 * f[2]) for v in col])

    b.output("basecolor", b.pp(color, [F]))
    finish(b, F, lambda g, c, x, y: c.tex(F, x, y)[0],
           lambda g, c, x, y: 0.16 + c.tex(F, x, y)[2] * 0.14, normal=7.0, ao=((4, 10, 18), 1.2),
           metal=lambda g, c, x, y: g.c(0.9))


def magma(b):
    """Quilted black leather with fire in the seams."""
    def draw(g, c):
        """R = plate, G = heat, B = soot"""
        x, y = g.pos()
        wx = x + (c.fbm(b, x, y, 8, 8, 4, 1) - 0.5) * 0.07
        wy = y + (c.fbm(b, x, y, 8, 8, 4, 2) - 0.5) * 0.07
        n1, n2, r = voronoi(b, c, wx, wy, 8, 3)
        gap = n2 - n1
        pulse = 0.55 + 0.9 * c.fbm(b, x, y, 4, 4, 3, 4)
        heat = g.pow(g.c(2.718), gap * -13.0) * pulse
        soot = c.fbm(b, x, y, 32, 32, 4, 5, gain=0.65)
        return g.rgba(g.smooth(0.02, 0.30, gap) * (0.8 + 0.2 * r), g.clamp(heat), soot)

    F = b.pp(draw)
    tone = dye(b, "magma")

    def fire(g, heat):
        return ramp(g, heat, [(0.0, (0, 0, 0)), (0.18, tone((70, 8, 4))), (0.45, tone((220, 52, 10))), (0.75, tone((255, 150, 30))), (1.0, tone((255, 236, 160)))])

    def color(g, c):
        x, y = g.pos()
        f = c.tex(F, x, y)
        plate = ramp(g, f[2], [(0.2, (18, 15, 18)), (0.8, (62, 54, 56))])
        return g.rgba(*blend(g, plate, fire(g, f[1]), g.smooth(0.12, 0.45, f[1])))

    b.output("basecolor", b.pp(color, [F]))
    finish(b, F, lambda g, c, x, y: 0.15 + c.tex(F, x, y)[0] * 0.65 + (c.tex(F, x, y)[2] - 0.5) * 0.08,
           lambda g, c, x, y: 0.55 + (c.tex(F, x, y)[2] - 0.5) * 0.4, normal=9.0, ao=((6, 16, 30), 1.4),
           glow=lambda g, c, x, y: fire(g, c.tex(F, x, y)[1]))


def patchwork(b):
    """Sixteen patches, each with a pattern and two colors of its own, sewn by hand."""
    N = 4

    def draw(g, c):
        """R = height, G = second color, B = seam or thread (0.5 seam, 1 thread), A = hue"""
        x, y = g.pos()
        wx = x + (c.fbm(b, x, y, 4, 4, 2, 1) - 0.5) * 0.035
        wy = y + (c.fbm(b, x, y, 4, 4, 2, 2) - 0.5) * 0.035
        u, v = wx * N, wy * N
        iu, iv = g.floor(u), g.floor(v)
        fu, fv = u - iu, v - iv
        r = c.tex(b.lattice(N, N, 3), (iu + 0.5) / N, (iv + 0.5) / N, False)
        def wave(a, e=0.10): return g.smooth(-e, e, g.sin(a * TAU))
        stripes = wave((fu + fv) * 4.0)
        dx, dy = g.frac(fu * 4.0) - 0.5, g.frac(fv * 4.0) - 0.5
        dots = 1.0 - g.smooth(0.26, 0.30, g.sqrt(dx * dx + dy * dy))
        checks = g.smooth(-0.05, 0.05, g.sin(fu * TAU * 2.0) * g.sin(fv * TAU * 2.0))
        zigzag = wave(fv * 4.0 + g.abs(g.frac(fu * 3.0) - 0.5) * 1.6)
        cx, cy = fu - 0.5, fv - 0.5
        rings = wave(g.sqrt(cx * cx + cy * cy) * 7.0)
        pick, pattern = r[0] * 5.0, stripes
        for i, other in enumerate((dots, checks, zigzag, rings), start=1):
            pattern = g.lerp(pattern, other, g.clamp((pick - float(i)) * 1e4))
        ex, ey = g.min(fu, 1.0 - fu), g.min(fv, 1.0 - fv)
        edge = g.min(ex, ey)
        seam = 1.0 - g.smooth(0.012, 0.035, edge)
        # Stitches cross the seam: short bars, along whichever side is nearer.
        near_u = g.clamp((ey - ex) * 1e4)
        along = g.frac(g.lerp(fu, fv, near_u) * 9.0)
        bar = g.smooth(0.30, 0.38, along) * (1.0 - g.smooth(0.62, 0.70, along)) * (1.0 - g.smooth(0.070, 0.085, edge))
        puff = g.smooth(0.0, 0.22, edge)
        cloth = dome(g, g.frac(x * 128)) * dome(g, g.frac(y * 128))
        height = 0.2 + puff * 0.5 + cloth * 0.05 + pattern * 0.03 + bar * 0.35
        return g.rgba(g.clamp(height), pattern, g.max(seam * 0.5, bar), r[1])

    F = b.pp(draw)
    turn = hue_turn(b)

    def color(g, c):
        x, y = g.pos()
        f = c.tex(F, x, y)
        hue = f[3] if turn is None else turn + (f[3] - 0.5) * 0.3
        first = rainbow(g, hue, base=0.56, swing=0.36)
        second = rainbow(g, hue + 0.42, (0.05, 0.30, 0.60), 0.72, 0.26)
        col = blend(g, first, second, f[1])
        col = mix(g, col, (44, 26, 58), g.smooth(0.2, 0.5, f[2]) * 0.8)
        col = mix(g, col, (250, 236, 200), g.smooth(0.55, 0.95, f[2]))
        grime = c.fbm(b, x, y, 32, 32, 3, 9)
        return g.rgba(*[v * (0.92 + grime * 0.16) for v in col])

    b.output("basecolor", b.pp(color, [F]))
    finish(b, F, lambda g, c, x, y: c.tex(F, x, y)[0],
           lambda g, c, x, y: 0.86 - g.smooth(0.55, 0.95, c.tex(F, x, y)[2]) * 0.2, normal=7.0, ao=((6, 14, 28), 1.2))


STYLES = {
    "realistic": {"denim": denim, "knit": knit, "leather": leather, "velvet": velvet, "brocade": brocade},
    "cartoon": {"toon_cloth": toon_cloth, "toon_knit": toon_knit, "toon_leather": toon_leather},
    "wild": {"galaxy": galaxy, "op_art": op_art, "holo_scales": holo_scales, "magma": magma, "patchwork": patchwork},
}
RECIPES = {name: fn for group in STYLES.values() for name, fn in group.items()}
# Mean color of each recipe, in sRGB, or the key color of a wild one: what the color asked for replaces.
USUAL = {
    "denim": (72, 86, 117), "knit": (146, 55, 46), "leather": (98, 57, 31), "velvet": (64, 28, 92),
    "brocade": (20, 74, 75), "toon_cloth": (83, 152, 168), "toon_knit": (218, 136, 67), "toon_leather": (155, 90, 57),
    "galaxy": (130, 50, 190), "op_art": (58, 214, 220), "holo_scales": (150, 130, 190), "magma": (220, 52, 10),
    "patchwork": (170, 130, 150),
}
# Meters covered by one repetition. For cartoon and wild it is a matter of taste.
TILE_SIZE_M = {
    "denim": 0.20, "knit": 0.10, "leather": 0.12, "velvet": 0.20, "brocade": 0.24, "toon_cloth": 0.30, "toon_knit": 0.24,
    "toon_leather": 0.40, "galaxy": 0.50, "op_art": 0.40, "holo_scales": 0.20, "magma": 0.40, "patchwork": 0.60,
}
# The length of the garment runs up the image: pass it to material_from_textures as texture_direction.
# Without it, stitches and warp lie across a sleeve.
TEXTURE_DIRECTION = "vertical"
