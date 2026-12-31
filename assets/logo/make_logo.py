"""VoteMorph logo: a moving outline (orange) registered onto a fixed outline (blue) by the votes of lattice nodes.
Writes the static logo (the start of the animation), the animated logo, and the tile without the name."""
import sys
BG, BLUE, BLUE_L, ORANGE, ORANGE_L = '#16202e', '#3f7fc4', '#8fb8ea', '#f0803c', '#ffb37a'
# outlines: same path structure for fixed and moving, so that the 'd' attribute can be interpolated
FIX_OUT = [(32,10),(44,10),(53,20),(53,32),(53,45),(44,54),(32,54),(20,54),(11,45),(11,32),(11,20),(20,10),(32,10)]
MOV_OUT = [(37,12),(48,9),(58,22),(55,35),(53,48),(42,58),(31,54),(20,51),(12,41),(15,29),(17,20),(27,15),(37,12)]
FIX_L = [(30,25),(26,23),(22.5,27.5),(24.5,33),(25.5,36.5),(29,37.5),(31,34.5),(30,31),(30,28.5),(30,25)]
FIX_R = [(34,25),(38,23),(41.5,27.5),(39.5,33),(38.5,36.5),(35,37.5),(33,34.5),(34,31),(34,28.5),(34,25)]
MOV_L = [(33.5,28.5),(29.5,25.5),(25,30),(27,36),(28,39.5),(32.5,40.5),(34.5,37.5),(33.5,34),(33.5,31.5),(33.5,28.5)]
MOV_R = [(37.5,27.5),(42.5,26.5),(45,31),(43,36.5),(42,40),(38.5,40.5),(36.5,36.5),(37.5,33.5),(37.5,30.5),(37.5,27.5)]
NODES = [((20,20),(24.5,21)),((32,20),(36.5,18.5)),((44,20),(48,24)),((20,32),(22.5,35.5)),((32,32),(35.5,34.5)),
         ((44,32),(47,36.5)),((20,44),(21.5,47)),((32,44),(32.5,48.5)),((44,44),(43.5,48))]
def d(p):
    f = lambda q: f'{q[0]:g} {q[1]:g}'
    return f'M{f(p[0])} ' + ' '.join('C' + ' '.join(f(q) for q in p[i:i+3]) for i in range(1, len(p), 3)) + 'Z'
def mix(a, b, t):
    return [(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t) for (x0, y0), (x1, y1) in zip(a, b)]
KT = '0;0.14;0.52;0.9;1'                      # hold apart, register, hold aligned, release
SPL = '0 0 1 1;0.45 0 0.2 1;0 0 1 1;0.45 0 0.2 1'
DUR = '5s'
def anim(attr, a, b):
    return (f'<animate attributeName="{attr}" dur="{DUR}" repeatCount="indefinite" calcMode="spline" keyTimes="{KT}" '
            f'keySplines="{SPL}" values="{a};{a};{b};{b};{a}"/>')
def svg(animated, t=0.0, name=True):
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 {80 if name else 64}" role="img" aria-label="VoteMorph">'
         '<title>VoteMorph: the moving image (orange) is registered onto the fixed image (blue) by the votes of lattice nodes</title>',
         f'<rect width="64" height="64" rx="14" fill="{BG}"/>']
    # fixed image: outline, ventricles, node lattice
    o.append(f'<g fill="none" stroke="{BLUE}" stroke-linejoin="round"><path d="{d(FIX_OUT)}" stroke-width="2.6"/>'
             f'<path d="{d(FIX_L)}" stroke-width="1.8" fill="{BLUE}" fill-opacity=".28"/><path d="{d(FIX_R)}" stroke-width="1.8" fill="{BLUE}" fill-opacity=".28"/></g>')
    # votes: dotted lines from each fixed node to its match in the moving image
    v = [f'<g fill="none" stroke="{ORANGE_L}" stroke-width="1.25" stroke-linecap="round" stroke-dasharray="0.1 1.8">']
    if animated:
        v[0] = v[0][:-1] + '>' + anim('opacity', '1', '0')
    for f, m in NODES:
        x, y = mix([f], [m], 1 - t)[0]
        a = anim('x2', f'{m[0]:g}', f'{f[0]:g}') + anim('y2', f'{m[1]:g}', f'{f[1]:g}') if animated else ''
        v.append(f'<line x1="{f[0]:g}" y1="{f[1]:g}" x2="{x:g}" y2="{y:g}"' + (f'>{a}</line>' if a else '/>'))
    if not animated and t >= 1: v = v[:1]
    o.append(''.join(v) + '</g>')
    # moving image: outline and ventricles, morphing onto the fixed ones
    o.append(f'<g fill="none" stroke="{ORANGE}" stroke-linejoin="round">')
    for fx, mv, w, fill in ((FIX_OUT, MOV_OUT, 1.3, ''), (FIX_L, MOV_L, 1.0, f' fill="{ORANGE}" fill-opacity=".3"'), (FIX_R, MOV_R, 1.0, f' fill="{ORANGE}" fill-opacity=".3"')):
        cur = d(mix(mv, fx, t))
        o.append(f'<path d="{cur}" stroke-width="{w}"{fill}' + (f'>{anim("d", d(mv), d(fx))}</path>' if animated else '/>'))
    o.append('</g>')
    o.append(f'<g fill="{BLUE_L}">' + ''.join(f'<circle cx="{f[0]:g}" cy="{f[1]:g}" r="1.7"/>' for f, _ in NODES) + '</g>')
    o.append(f'<g fill="{ORANGE_L}">')
    for f, m in NODES:
        x, y = mix([m], [f], t)[0]
        a = anim('cx', f'{m[0]:g}', f'{f[0]:g}') + anim('cy', f'{m[1]:g}', f'{f[1]:g}') if animated else ''
        o.append(f'<circle cx="{x:g}" cy="{y:g}" r="1.05"' + (f'>{a}</circle>' if a else '/>'))
    o.append('</g>')
    if name:    # wordmark below the tile: 'Vote' in the fixed-image blue, 'Morph' in the moving-image orange
        o.append(f'<text x="32" y="76.5" text-anchor="middle" font-family="Helvetica Neue,Helvetica,Arial,sans-serif" '
                 f'font-size="10.5" font-weight="700" letter-spacing="-.2"><tspan fill="{BLUE}">Vote</tspan><tspan fill="{ORANGE}">Morph</tspan></text>')
    o.append('</svg>')
    return ''.join(o)
out = sys.argv[1]
open(out + '/votemorph-logo.svg', 'w').write(svg(False, 0.0))
open(out + '/votemorph-logo-animated.svg', 'w').write(svg(True))
open(out + '/votemorph-mark.svg', 'w').write(svg(False, 0.0, name=False))          # tile only, for small sizes
