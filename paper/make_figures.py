"""The six figures of the article, drawn at the width at which they are inserted (IEEE text width, 516 pt).
usage: python3 make_figures.py [1 2 3 4 5 6]     reads data.json, fig_data.npz and ../sudoku_ext/samples/growth_all.npz, and writes figures/fig*.pdf
The printed figures use the typeface Inter Display (SIL Open Font License 1.1). Without it, DejaVu Sans is used and the text takes more space. Lengths below are inches on the printed page."""
import os, json, sys
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt, numpy as np, matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap as LSC, to_rgb, to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle, Polygon, PathPatch, Patch
from matplotlib.path import Path
from matplotlib.transforms import Affine2D
import matplotlib.font_manager as fm
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde
HERE = os.path.dirname(os.path.abspath(__file__)); W_IN = 516 / 72.27; Z = np.load(f'{HERE}/fig_data.npz')
FONT = next((q for q in ('Inter Display', 'Inter') if any(e.name == q for e in fm.fontManager.ttflist)), 'DejaVu Sans')      # typeface of the printed figures, if it is installed
NAVY, BRICK, OCHRE, GREEN, PLUM, SLATE, INK, TEAL = '#23406F', '#A2342E', '#CF9833', '#2E6F55', '#694A7B', '#7B8692', '#20262E', '#2F7F8C'
STRIPE = '#F5F6F8'
SEQ = LSC.from_list('seq', ['#FCF8EE', '#F5E3B5', '#E5B24F', '#C4622F', '#93303A', '#3D2B56'])
DIV = LSC.from_list('div', ['#23406F', '#6E92BF', '#D5E1EE', '#FBF8F1', '#F0D3C6', '#CB7462', '#A2342E'])
mpl.rcParams.update({'font.family': FONT, 'mathtext.fontset': 'custom', 'mathtext.rm': FONT, 'mathtext.it': f'{FONT}:italic', 'mathtext.bf': f'{FONT}:bold', 'mathtext.cal': f'{FONT}:italic', 'mathtext.fallback': 'stixsans',
    'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': .7, 'axes.edgecolor': '#59626D', 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': '#363E48', 'ytick.color': '#363E48',
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.width': .7, 'ytick.major.width': .7, 'xtick.major.pad': 1.6, 'ytick.major.pad': 1.6, 'axes.labelpad': 1.2, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'legend.borderpad': 0, 'pdf.fonttype': 42, 'savefig.facecolor': 'white', 'figure.facecolor': 'white', 'lines.solid_capstyle': 'round', 'axes.axisbelow': True})
mix = lambda c, w, a: to_hex(np.array(to_rgb(c)) * (1 - a) + np.array(to_rgb(w)) * a)
light = lambda c, a=.75: mix(c, '#FFFFFF', a); dark = lambda c, a=.25: mix(c, '#000000', a)
TX = {OCHRE: '#84590F', SLATE: '#55606B', NAVY: NAVY, BRICK: '#93302B', GREEN: '#25604A', PLUM: '#5D4070', INK: INK, TEAL: '#1F6470'}      # the same hues for text, at least 5:1 on white
OURS = light(BRICK, .87)
D = json.load(open(f'{HERE}/data.json'))
NAME = {'laplace': 'Laplace noise', 'zerosum': 'Zero-sum noise', 'micro': 'Microaggregation', 'indep': 'Proportional split', 'hotdeck': 'Matched weeks', 'joint': 'Jointly matched', 'gmm': 'GMM', 'timevae': 'TimeVAE', 'faraday': 'Faraday', 'wgan': 'WGAN-GP', 'energydiff': 'Calibrated flow', 'smartmeterfm': 'Bill-guided flow', 'pcfm': 'Constrained flow', 'ours': 'Sudoku Flow'}
FAM = dict(laplace=SLATE, zerosum=SLATE, micro=SLATE, indep=SLATE, hotdeck=PLUM, joint=PLUM, gmm=OCHRE, timevae=OCHRE, faraday=OCHRE, wgan=OCHRE, energydiff=NAVY, smartmeterfm=NAVY, pcfm=NAVY, ours=BRICK, nocross=NAVY, condflow=NAVY)
FACT = {'away': 'away\nthat day', 'night': 'up at\nnight', 'wake': 'early\nriser', 'peak': 'evening\npeak'}
DAY = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
AF, BE, BA = D['after'], D['before'], D['base']
def av(T_, m, k, ds=('lcl', 'goi', 'heat')): return float(np.mean([np.mean(T_[d][m][k]) for d in ds]))
def ms(v): return float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.


# ------------------------------------------------------------------ page helpers, all in inches
class Page:
    def __init__(s, H): s.H = H; s.f = plt.figure(figsize=(W_IN, H))
    def ax(s, x, y, w, h): return s.f.add_axes([x / W_IN, y / s.H, w / W_IN, h / s.H])
    def t(s, x, y, q, **k): return s.f.text(x / W_IN, y / s.H, q, **k)
    def head(s, k, q, x, y, c=INK, dx=.19): s.t(x, y, f'({k})', fontsize=9, fontweight=600, va='baseline'); s.t(x + dx, y, q, fontsize=9, fontweight=600, va='baseline', color=c)
    def leg(s, h, x, y, n=1, **k): return s.f.legend(handles=h, loc='upper left', bbox_to_anchor=(x / W_IN, y / s.H), ncol=n, borderaxespad=0, **{**dict(handletextpad=.35, columnspacing=.9, labelspacing=.22, handlelength=1.), **k})


def mk(m, c, s=5, fc=None, lw=1.1, **k): return Line2D([], [], ls='none', marker=m, ms=s, mfc=c if fc is None else fc, mec='white' if fc is None else c, mew=.4 if fc is None else lw, **k)
def bar(ax, x1, y0, y1, c, a0=.55, z=3):
    """bar that starts at zero, shaded from a tint to the full colour"""
    ax.imshow(np.linspace(0, 1, 128)[None], extent=(0, x1, y0, y1), aspect='auto', cmap=LSC.from_list('g', [light(c, a0), c]), origin='lower', zorder=z, interpolation='none')
def cut(ax, x, y, h, back=.0775):
    """two white strokes, `back` inches before the end: the bar is longer than the axis"""
    d = np.diff(ax.get_xlim())[0] / (ax.get_position().width * W_IN)
    for q in (-back - .0225, -back + .0225): ax.plot([x + (q - .016) * d, x + (q + .016) * d], [y - h, y + h], color='white', lw=1.3, zorder=4, solid_capstyle='butt')
def fill(ax, x, y, c, a=.85):
    v = np.r_[[(x[0], 0)], np.c_[x, y], [(x[-1], 0)]]; p = PathPatch(Path(v), fc='none', ec='none', transform=ax.transData); ax.add_patch(p); lo, hi = min(0, np.min(y)), max(0, np.max(y)); g = np.linspace(0, 1, 128) if hi > 0 else np.linspace(1, 0, 128)
    im = ax.imshow(g[:, None], extent=(x[0], x[-1], lo, hi), origin='lower', aspect='auto', cmap=LSC.from_list('f', [(*to_rgb(c), .06), (*to_rgb(c), a)]), vmin=0, vmax=1, zorder=2, interpolation='bilinear'); im.set_clip_path(p)
def overlaps(f):
    f.canvas.draw(); r = f.canvas.get_renderer(); B = [(t.get_text(), t.get_window_extent(r)) for t in f.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible()]; w, h = f.canvas.get_width_height(); B = [(a, b) for a, b in B if b.width > 0]
    out = [(a, 'OUTSIDE') for a, b in B if b.x0 < -.5 or b.y0 < -.5 or b.x1 > w + .5 or b.y1 > h + .5]
    return out + [(B[i][0], B[j][0]) for i in range(len(B)) for j in range(i) if min(B[i][1].x1, B[j][1].x1) - max(B[i][1].x0, B[j][1].x0) > .5 and min(B[i][1].y1, B[j][1].y1) - max(B[i][1].y0, B[j][1].y0) > .5]
FIG = {}
def save(f, name):
    f.savefig(f'{HERE}/figures/{name}.pdf'); w, h = f.get_size_inches(); FIG[name] = f; print(f'{name}: {w * 25.4:.1f} x {h * 25.4:.1f} mm, {w / h:.2f}:1, type {sorted({round(t.get_fontsize(), 1) for t in f.findobj(mpl.text.Text) if t.get_text().strip() and t.get_visible()})} pt, text boxes that meet {overlaps(f)}')


# ------------------------------------------------------------------ Figure 1: method
def fig1():
    LO, HI = 9.5, 274.5
    f = plt.figure(figsize=(W_IN, (HI - LO) / 716 * W_IN)); ax = f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 716); ax.set_ylim(LO, HI); ax.axis('off'); r = np.random.default_rng(4)
    CR, CC, CV, CX = OCHRE, GREEN, NAVY, BRICK                                     # bills, feeder load, interaction space, release
    BL = [mix(OCHRE, '#FFFFFF', .45), OCHRE, dark(OCHRE, .38)]                     # three tariff blocks


    # ------------------------------------------------------------------ helpers
    def T(x, y, s, size=8., c=INK, w=400, ha='center', va='center', z=30, **k): return ax.text(x, y, s, fontsize=size, color=c, fontweight=w, ha=ha, va=va, zorder=z, **k)
    def zone(x0, x1, y0, y1, c, title, z=1):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=7', fc=mix(c, '#FFFFFF', .945), ec=mix(c, '#FFFFFF', .45), lw=.9, zorder=z))
        ax.add_patch(FancyBboxPatch((x0 + 7, y1 - 1.6), x1 - x0 - 14, 3.2, boxstyle='round,pad=0,rounding_size=1.6', fc=c, ec='none', zorder=z + 1)); T((x0 + x1) / 2, y1 - 11.5, title, 9., TX.get(c, dark(c, .2)), 700)
    def box(x, y, w, h, c, s=None, fc=None, size=8., r_=3.5, lw=.9, z=8, **k):
        ax.add_patch(FancyBboxPatch((x + .9, y - 1.3), w, h, boxstyle=f'round,pad=0,rounding_size={r_}', fc=INK, ec='none', alpha=.09, zorder=z - .1)); ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r_}', fc=fc or '#FFFFFF', ec=c, lw=lw, zorder=z))
        if s: T(x + w / 2, y + h / 2 - .3, s, size, dark(c, .2), 600, z=z + 1, **k)
    def arrow(p, q, c=INK, lw=1.1, rad=0, ls='-', z=12, hs=5.2, a=1): ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f'arc3,rad={rad}', arrowstyle=f'-|>,head_length={hs * .62},head_width={hs * .32}', mutation_scale=1, lw=lw, color=c, ls=ls, zorder=z, shrinkA=0, shrinkB=0, alpha=a, capstyle='round', joinstyle='round'))
    def wire(P, c, lw=1.4, z=6, head=True, rr=4., ls='-', a=1., halo=True, hs=5.2):
        """orthogonal wire with rounded corners"""
        P = [np.array(p, float) for p in P]; v, k = [P[0]], [Path.MOVETO]
        for i in range(1, len(P) - 1):
            d0, d1 = P[i] - P[i - 1], P[i + 1] - P[i]; l0, l1 = np.hypot(*d0), np.hypot(*d1); q = min(rr, l0 / 2, l1 / 2); v += [P[i] - d0 / l0 * q, P[i], P[i] + d1 / l1 * q]; k += [Path.LINETO, Path.CURVE3, Path.CURVE3]
        e = P[-1]; d = P[-1] - P[-2]; d = d / np.hypot(*d); v.append(e - d * (hs * .5 if head else 0)); k.append(Path.LINETO); pt = Path(v, k)
        if halo: ax.add_patch(PathPatch(pt, fc='none', ec='white', lw=lw + 1.8, zorder=z - .01, capstyle='butt'))
        ax.add_patch(PathPatch(pt, fc='none', ec=c, lw=lw, zorder=z, ls=ls, alpha=a, capstyle='round'))
        if head: arrow(e - d * (hs + 1), e, c, lw, z=z + .1, hs=hs)
    def dot(x, y, c, s=2.1, z=13, ec='white'): ax.add_patch(Circle((x, y), s, fc=c, ec=ec, lw=.7, zorder=z))
    def card(M, x, y, w, h, cm, sh=.0, vmin=None, vmax=None, ec=INK, z=10, a=1., shadow=True, lw=.7, grid=True):
        """matrix drawn as a slightly sheared tile (lower-left corner x,y)"""
        t = Affine2D().from_values(1, sh, 0, 1, x, y) + ax.transData
        if shadow: ax.add_patch(Polygon([(1.6, -2), (w + 1.6, -2), (w + 1.6, h - 2), (1.6, h - 2)], fc=INK, ec='none', alpha=.12 * a, transform=t, zorder=z - .1))
        n, m = M.shape; im = ax.imshow(M, extent=(0, w, 0, h), cmap=cm, vmin=vmin, vmax=vmax, transform=t, zorder=z, aspect='auto', interpolation='nearest', alpha=a); im.set_clip_path(Polygon([(0, 0), (w, 0), (w, h), (0, h)], transform=t))
        if grid:
            for i in range(1, n): ax.plot([0, w], [h * i / n] * 2, color='white', lw=.35, transform=t, zorder=z + .1, alpha=.75 * a)
            for j in range(1, m): ax.plot([w * j / m] * 2, [0, h], color='white', lw=.35, transform=t, zorder=z + .1, alpha=.75 * a)
        ax.add_patch(Polygon([(0, 0), (w, 0), (w, h), (0, h)], fc='none', ec=ec, lw=lw, transform=t, zorder=z + .2, alpha=a)); return t
    def rowbars(R, x, y, w, h, z=10, cs=BL):
        n, K = R.shape; m = R.sum(1).max(); d = h / n
        for i in range(n):
            x0 = x
            for k in range(K): l = R[i, k] / m * w; ax.add_patch(Rectangle((x0, y + h - (i + 1) * d + d * .14), l, d * .72, fc=cs[k], ec='white', lw=.3, zorder=z)); x0 += l
    def colarea(C, x, y, w, h, z=10, up=True, c=CC):
        m = len(C); d = w / m; q = C / C.max() * h
        for j in range(m): ax.add_patch(Rectangle((x + j * d + d * .1, y if up else y - q[j]), d * .8, q[j], fc=mix(c, '#FFFFFF', .62 - .62 * C[j] / C.max()), ec='none', zorder=z))
        ax.plot([x, x + w], [y, y], color=dark(c), lw=.7, zorder=z + .1)
    def house(x, y, s, c, ghost=False, z=11):
        P = np.array([(-.5, 0), (-.5, .55), (-.66, .5), (0, 1.12), (.66, .5), (.5, .55), (.5, 0)]) * s + (x, y); ax.add_patch(Polygon(P, fc='#FFFFFF' if ghost else light(c, .7), ec=c, lw=.8, zorder=z, joinstyle='round', ls=(0, (2, 1.2)) if ghost else '-'))
        ax.add_patch(Circle((x, y + .42 * s), .2 * s, fc='white', ec=c, lw=.7, zorder=z + .1)); ax.plot([x, x + .1 * s], [y + .42 * s, y + .53 * s], color=c, lw=.7, zorder=z + .2)


    # ------------------------------------------------------------------ toy matrices that really satisfy the identities they illustrate
    N, M, B = 8, 15, np.repeat([0, 1, 2], [5, 6, 4]); prof = np.array([.5, .4, .4, .55, .9, 1.3, 1.1, .8, .8, 1., 1.3, 2., 2.4, 1.8, 1.]); lev = np.array([.6, 1.5, .9, 2.0, 1.2, .7, 1.7, 1.])
    sm = lambda s: gaussian_filter(np.random.default_rng(s).normal(size=(N, M)), (.35, .75)) * 1.9
    X = np.outer(lev, prof) * np.exp(sm(3)); R = np.stack([X[:, B == k].sum(1) for k in range(3)], 1); C = X.sum(0)
    def cen(L):
        L = L.copy()
        for k in range(3): c = B == k; q = L[:, c]; L[:, c] = q - q.mean(1, keepdims=True) - q.mean(0) + q.mean()
        return L
    def ipf(A):
        for _ in range(300):
            for k in range(3): c = B == k; A[:, c] *= (R[:, k] / A[:, c].sum(1))[:, None]
            A = A * (C / A.sum(0))
        return A
    Om, Oh = cen(np.log(X)), cen(sm(21)); Eps = cen(np.random.default_rng(8).normal(size=(N, M))) * .75; Xh = ipf(np.exp(Oh)); vx = np.quantile(X, .985)

    # ------------------------------------------------------------------ zones
    Y0, Y1 = 32, 251
    Z = dict(a=(3, 122), b=(133, 258), c=(271, 479), d=(490, 595), e=(606, 713))
    ZC = dict(a=dark(SLATE, .15), b=PLUM, c=NAVY, d=dark(SLATE, .15), e=BRICK)
    for k, t in zip('abcde', ('Private meters', 'Totals, interaction', 'Generation of the interaction', 'Known totals', 'Fictional table')): zone(*Z[k], Y0, Y1, ZC[k], t)
    TB, BB = 263, 20.5
    def bus(y, c, x0=12, x1=704):
        for w, a in ((8.5, .10), (5.5, .18)): ax.plot([x0, x1], [y, y], color=c, lw=w, alpha=a, zorder=3, solid_capstyle='round')
        ax.plot([x0, x1], [y, y], color=c, lw=1.8, zorder=4)
        for q in np.arange(x0 + 178, x1 - 14, 16.5): ax.add_patch(Polygon([(q, y - 2.1), (q + 4, y), (q, y + 2.1)], fc='white', ec='none', zorder=4.1, alpha=.95))
    bus(TB, CC); bus(BB, CR)
    def tag(x, y, s, c, ha='left'): t = T(x, y - .4, s, 8.5, TX[c], 600, ha=ha, z=31); t.set_bbox(dict(boxstyle='round,pad=.24,rounding_size=.35', fc='white', ec=c, lw=.9))
    tag(14, TB, r'Feeder load  $C_t=\Sigma_i\,X_{it}$', CC); tag(14, BB, r'Bills  $R_{ik}=\Sigma_{t\in B_k}\,X_{it}$', CR)
    pw = lambda A: np.sqrt(A)

    # ------------------------------------------------------------------ zone a: homes, private matrix, sums; only the sums leave
    mx, my, mw, mh = 29, 106, 59, 80
    hy = [my + mh - (i * 2 + 1.0) * mh / N for i in range(4)]
    for i in range(4):
        house(13.5, hy[i] - 7, 12.5, SLATE)
        for d in (-.5, .5): ax.add_patch(PathPatch(Path([(21, hy[i]), (25, hy[i]), (25, hy[i] + d * mh / N), (mx - .5, hy[i] + d * mh / N)], [1, 4, 4, 4]), fc='none', ec=SLATE, lw=.8, zorder=7))
    card(pw(X), mx, my, mw, mh, SEQ, vmin=0, vmax=pw(vx)); T(mx + mw / 2, my - 8.5, r'$X$, home × time', 8, INK, 500)
    colarea(C, mx, my + mh + 3.5, mw, 34); rowbars(R, mx + mw + 3.5, my, 25, mh)
    wire([(mx + mw + 1, my + mh + 12), (114, my + mh + 12), (114, TB - 1)], CC, 1.5, z=9); dot(114, TB, CC, 2.3); wire([(mx + mw + 14, my - 1), (mx + mw + 14, BB + 2)], CR, 1.5, z=9); dot(mx + mw + 14, BB, CR, 2.3)
    lx, ly = 42, 68; ax.add_patch(FancyBboxPatch((8, 39), 89, 41, boxstyle='round,pad=0,rounding_size=4', fc='white', ec=light(SLATE, .25), lw=.8, ls=(0, (2.5, 1.5)), zorder=8))
    ax.add_patch(FancyBboxPatch((13, 48.5), 13, 11, boxstyle='round,pad=0,rounding_size=1.6', fc=OCHRE, ec=dark(OCHRE), lw=.7, zorder=10)); ax.add_patch(PathPatch(Path([(15.3, 59.5), (15.3, 70), (23.7, 70), (23.7, 59.5)], [1, 4, 4, 4]), fc='none', ec=dark(OCHRE), lw=1.4, zorder=9)); dot(19.5, 54.2, dark(OCHRE, .4), 1.4, ec='none')
    T(30, 65.5, 'readings', 8, INK, 500, ha='left'); T(30, 53, 'stay private', 8, INK, 500, ha='left')

    # ------------------------------------------------------------------ zone b: interaction of the training homes (never of the private matrix)
    bx = 140; cw, ch = 48, 34; b2 = bx + 63
    for k in range(3): house(bx + 7 + k * 12.5, 217, 10, PLUM)
    T(bx + 40.5, 222, 'training homes', 8, dark(PLUM), 600, ha='left')
    lm, lM = np.log(X).min(), np.log(X).max(); card(np.log(X), bx, 174.5, cw, ch, SEQ, z=10, vmin=lm, vmax=lM); T(bx + cw / 2, 166, r'$\log X$', 8, INK, 500); wire([(bx + 7, 216.5), (bx + 7, 209)], PLUM, 1.1, z=11, hs=4.4)
    T(bx + cw + 7.5, 191, '=', 10, INK, 600)
    E = np.log(np.stack([R[:, B[j]] / R[:, B[j]].sum() for j in range(M)], 1) * C); card(E, b2, 174.5, cw, ch, SEQ, z=10, vmin=lm, vmax=lM); T(b2 + cw / 2, 166, 'totals part', 8, INK, 500)
    T(b2 + cw / 2, 155.8, '+', 10, INK, 600)
    card(Om, b2, 115.5, cw, ch, DIV, vmin=-1.3, vmax=1.3, z=10); T(b2 + cw - .5, 107, r'interaction $\Omega\in V$', 8, INK, 600, ha='right')
    box(bx - 1, 119, 47, 28, PLUM); T(bx + 22.5, 139, 'subtract', 8, dark(PLUM), 600); T(bx + 22.5, 127.5, 'means', 8, dark(PLUM), 600)
    wire([(bx + 22.5, 159.5), (bx + 22.5, 148)], PLUM, 1.2, hs=4.6); wire([(bx + 46.5, 133), (b2 - 1, 133)], PLUM, 1.2)
    ax.add_patch(FancyBboxPatch((bx - 2, 39), 115, 59, boxstyle='round,pad=0,rounding_size=5', fc='white', ec=light(PLUM, .35), lw=.8, zorder=7)); T(bx + 55.5, 89, 'one-to-one', 8, dark(PLUM), 700)
    T(bx + 5, 70.5, r'$X$', 9, INK, 600); T(bx + 19.5, 70.5, '↔', 9, INK, 500); chips = {}
    for s, c, x0, w_ in (('R', CR, bx + 29, 20), ('C', CC, bx + 53, 20), ('Ω', CV, bx + 77, 31)): ax.add_patch(FancyBboxPatch((x0, 63), w_, 15, boxstyle='round,pad=0,rounding_size=3', fc=light(c, .72), ec=c, lw=1., zorder=9)); T(x0 + w_ / 2, 70.2, s, 9, dark(c, .3), 700, z=12); chips[s] = x0 + w_ / 2
    ax.plot([bx + 29, bx + 73], [58.5, 58.5], color=SLATE, lw=.8, zorder=9); ax.plot([bx + 77, bx + 108], [58.5, 58.5], color=NAVY, lw=.8, zorder=9); T(bx + 51, 48.5, 'known', 8, TX[SLATE], 500); T(bx + 92, 48.5, 'new', 8, NAVY, 600)
    wire([(chips['R'], 78), (chips['R'], 82.5), (135.8, 82.5), (135.8, BB + 1)], CR, 1.3, head=False, z=7.5); dot(chips['R'], 78, CR, 1.7); dot(135.8, BB, CR, 2.3)
    wire([(chips['C'], 78), (chips['C'], 82.5), (264.5, 82.5), (264.5, TB - 1)], CC, 1.3, head=False, z=7.5); dot(chips['C'], 78, CC, 1.7); dot(264.5, TB, CC, 2.3)

    # ------------------------------------------------------------------ zone c: the plane V with flow lines and the moving sample
    px0, px1, py0, py1 = 277, 473, 162, 230.5; sh = 10
    P = Polygon([(px0 + sh, py0), (px1, py0), (px1 - sh, py1), (px0, py1)], closed=True, fc=mix(NAVY, '#FFFFFF', .90), ec=light(NAVY, .35), lw=.9, zorder=3, joinstyle='round'); ax.add_patch(P)
    from scipy.interpolate import CubicSpline
    ww, hh = 39, 28.5; pos = [(283, 175.5), (330, 197), (379, 197), (427, 179.5)]; cx = [p[0] + ww / 2 for p in pos]; cy = [p[1] + hh / 2 for p in pos]; cs = CubicSpline(cx, cy); xx = np.linspace(px0 - 4, px1 + 4, 300)
    base = np.interp(xx, np.linspace(cx[0], cx[-1], 200), cs(np.linspace(cx[0], cx[-1], 200))); base = gaussian_filter(base, 14)
    for k, o in enumerate(np.linspace(-62, 44, 19)):
        yy = base + o * (.62 + .38 * np.cos((xx - 375) / 100 * np.pi * .8) ** 2) + 2.2 * np.sin(xx / 21 + k * .7); l, = ax.plot(xx, yy, color=light(NAVY, .55 if k % 2 else .68), lw=.8, zorder=4); l.set_clip_path(P)
        for q in (40 + (k * 53) % 90, 170 + (k * 37) % 90):
            a = FancyArrowPatch((xx[q], yy[q]), (xx[q + 5], yy[q + 5]), arrowstyle='-|>,head_length=2.6,head_width=1.5', mutation_scale=1, lw=.5, color=light(NAVY, .42), zorder=4.2); ax.add_patch(a); a.set_clip_path(P)
    xs = np.linspace(cx[0], cx[-1], 100)
    for w, a in ((10, .16), (5.5, .28), (2., 1)): ax.plot(xs, cs(xs), color=OCHRE if w > 2 else dark(OCHRE, .1), lw=w, alpha=a, zorder=8, solid_capstyle='round')
    for t, (x, y) in zip((0, .35, .7, 1.), pos): card((1 - t) * Eps + t * Oh, x, y, ww, hh, DIV, vmin=-1.3, vmax=1.3, z=10)
    bb = [pe.withStroke(linewidth=2.6, foreground=mix(NAVY, '#FFFFFF', .90))]
    T(cx[0] + 4, 168.7, r'noise $\varepsilon$', 8, dark(NAVY), 600, path_effects=bb); T(372.5, 187, r'$\Omega_\tau=(1-\tau)\,\varepsilon+\tau\,\Omega$', 8, dark(NAVY), 500, path_effects=[pe.withStroke(linewidth=5, foreground=mix(NAVY, '#FFFFFF', .90))]); T(cx[3], 170.8, r'$\hat\Omega$', 8.5, dark(NAVY), 700, path_effects=bb)

    # axial transformer, drawn over its early twin that provides the guidance direction
    ty0, ty1 = 38, 143
    ax.add_patch(FancyBboxPatch((281, ty0 + 3.5), 195.5, ty1 - ty0, boxstyle='round,pad=0,rounding_size=6', fc=mix(NAVY, '#FFFFFF', .93), ec=light(NAVY, .25), lw=.8, ls=(0, (2.6, 1.4)), zorder=4.9))
    ax.add_patch(FancyBboxPatch((277, ty0), 195, ty1 - ty0, boxstyle='round,pad=0,rounding_size=6', fc='white', ec=light(NAVY, .3), lw=.9, zorder=5)); T(291, ty1 - 11, 'Transformer', 8.5, dark(NAVY), 700, ha='left')
    gx, gy, dx, dy = 311, 64.5, 7.6, 7.1; nr, nc = 6, 5; g2, g3 = 364, 417; mw3 = 44; top = gy + nr * dy
    def tokens(x0, y0, hl):
        c = NAVY if hl == 'row' else BRICK
        for i in range(nr):
            for j in range(nc): on = (hl == 'row' and i == 2) or (hl == 'col' and j == 1); ax.add_patch(FancyBboxPatch((x0 + j * dx, y0 + i * dy), dx * .76, dy * .74, boxstyle='round,pad=0,rounding_size=1.3', fc=mix(c, '#FFFFFF', .2) if on else mix(c, '#FFFFFF', .78), ec='none', zorder=9))
    tokens(gx, gy, 'row'); tokens(g2, gy, 'col')
    for j in (0, 1, 3, 4):
        a_, b_ = gx + 2 * dx + 2.9, gx + j * dx + 2.9; hgt = 7 + 5 * abs(j - 2); yy = gy + 2 * dy + dy * .74; ax.add_patch(PathPatch(Path([(a_, yy), (a_, yy + hgt), (b_, yy + hgt), (b_, yy)], [1, 4, 4, 4]), fc='none', ec=NAVY, lw=1.05, zorder=10))
    for i in (0, 1, 3, 4, 5):
        a_, b_ = gy + 2 * dy + 3.3, gy + i * dy + 3.3; hgt = 8 + 5.2 * abs(i - 2); q = g2 + dx + dx * .76; ax.add_patch(PathPatch(Path([(q, a_), (q + hgt, a_), (q + hgt, b_), (q, b_)], [1, 4, 4, 4]), fc='none', ec=BRICK, lw=1.05, zorder=10))
    ax.add_patch(FancyBboxPatch((g3, gy), mw3, nr * dy - 2, boxstyle='round,pad=0,rounding_size=2.5', fc=mix(GREEN, '#FFFFFF', .93), ec=light(GREEN, .45), lw=.8, zorder=9))
    lx_ = np.array([0, .2, .2, .34, .34, .52, .52, .68, .68, .84, .84, 1]); ly_ = np.array([.16, .16, .62, .62, .24, .24, .88, .88, .3, .3, .16, .16])
    for k, (u0, u1) in enumerate(((.02, .42), (.28, .72), (.58, .98))): ax.add_patch(FancyBboxPatch((g3 + 1.5 + u0 * (mw3 - 3), gy + 3 + k * 2.2), (u1 - u0) * (mw3 - 3), nr * dy - 11, boxstyle='round,pad=0,rounding_size=2', fc=light(GREEN, .62), ec=GREEN, lw=.7, alpha=.42, zorder=9.2))
    ax.plot(g3 + 2 + lx_ * (mw3 - 4), gy + 3 + ly_ * (nr * dy - 9), color=dark(GREEN, .15), lw=1.3, zorder=10, solid_joinstyle='round')
    for x_, l1, l2, c in ((gx + nc * dx / 2 - 1, 'along', 'time', NAVY), (g2 + nc * dx / 2 - 1, 'across', 'homes', BRICK), (g3 + mw3 / 2, 'local', 'windows', dark(GREEN, .1))): T(x_, 57, l1, 8, c, 600); T(x_, 46.5, l2, 8, c, 600)
    mid = gy + 3 * dy - 1.2
    for u, v in ((gx + nc * dx - 1, g2 - 1.5), (g2 + nc * dx - 1, g3 - .5)): wire([(u, mid), (v, mid)], INK, 1.1, z=11, hs=4.4)
    wire([(g2 + nc * dx - 5, top - 1), (g2 + nc * dx - 5, 114.3), (gx - 5.5, 114.3), (gx - 5.5, mid + 5), (gx - 1.2, mid + 5)], SLATE, .9, z=8, ls=(0, (2.4, 1.4)), halo=False, hs=4.); ax.add_patch(Rectangle((329, 111.5), 48, 6, fc='white', ec='none', zorder=8.2)); T(353, 113.2, '4 layers', 8, TX[SLATE], 600)
    # conditioning chips
    for s, y_, c in (('C', 101, CC), ('τ', 83.5, NAVY), ('R', 66, CR)):
        ax.add_patch(Circle((290, y_), 7.2, fc=light(c, .75), ec=c, lw=1.1, zorder=12)); T(290, y_ - .3, s, 8.5, dark(c, .3), 700, z=14)
        for yy in (gy + 5 * dy + 3, gy + 0 * dy + 3): ax.add_patch(PathPatch(Path([(297.2, y_), (305, y_), (303, yy), (gx - 1, yy)], [1, 4, 4, 4]), fc='none', ec=light(c, .25), lw=.8, zorder=8.5))
    wire([(264.5, 101), (282, 101)], CC, 1.3, z=7.6, halo=False); dot(264.5, 101, CC, 2.); wire([(290, BB + 1), (290, 58.5)], CR, 1.4, z=7.6); dot(290, BB, CR, 2.3)
    # state goes down, velocity comes back through the projection onto V
    wire([(cx[1] - 18, pos[1][1] - 1), (cx[1] - 18, 152.5), (284, 152.5), (284, 110), (gx + 7, 110), (gx + 7, top - 1.5)], NAVY, 1.2, z=9.2, halo=False, hs=4.6)
    wire([(g3 + mw3 + .5, mid - 4), (467.3, mid - 4), (467.3, 153.3), (cx[2] + 18, 153.3), (cx[2] + 18, pos[2][1] - 1)], NAVY, 1.3, z=9.2, halo=False, hs=4.6)
    ax.add_patch(FancyBboxPatch((344, 145.6), 118, 14.6, boxstyle='round,pad=0,rounding_size=3.4', fc='white', ec=NAVY, lw=1., zorder=12)); T(403, 153.1, r'$P_V\,[\,v_\theta+w\,(v_\theta-v_{\theta^-})\,]$', 8, dark(NAVY), 600, z=13)
    # training target from the library homes
    ax.add_patch(FancyBboxPatch((388.5, ty1 - 18), 75, 14, boxstyle='round,pad=0,rounding_size=3.4', fc=light(PLUM, .82), ec=PLUM, lw=.9, ls=(0, (2.6, 1.3)), zorder=12)); T(426, ty1 - 11.2, r'$\|v_\theta-(\Omega-\varepsilon)\|^2$', 8, dark(PLUM, .2), 600, z=13)
    wire([(b2 + cw + .5, 139), (268, 139), (268, 121.3), (426, 121.3), (426, ty1 - 18.5)], PLUM, 1.1, ls=(0, (2.6, 1.5)), z=7.8, halo=False, hs=4.4)

    # ------------------------------------------------------------------ zone d: alternating scaling on the polytope, then integer rounding
    qx, qy = 494, 142
    V3 = np.array([(3, 26), (20, 4), (57, 0), (89, 15), (97, 50), (77, 80), (38, 84), (7, 64)]) + (qx, qy); ctr = np.array([(38, 38), (66, 34), (58, 60)]) + (qx, qy)
    ax.add_patch(Polygon(V3, fc=mix(BRICK, '#FFFFFF', .91), ec=light(BRICK, .25), lw=1.1, zorder=6, joinstyle='round'))
    for a_, L in ((0, (0, 1, 7, 6)), (1, (2, 3, 4, 1)), (2, (4, 5, 6))):
        for q in L: ax.plot(*zip(ctr[a_], V3[q]), color=light(BRICK, .6), lw=.7, zorder=6.1)
    for a_, c_ in ((0, 1), (1, 2), (2, 0)): ax.plot(*zip(ctr[a_], ctr[c_]), color=light(BRICK, .6), lw=.7, zorder=6.1)
    for F_, al in (((ctr[0], ctr[1], ctr[2]), .16), ((ctr[1], V3[2], V3[3], V3[4]), .10), ((ctr[0], V3[0], V3[7], V3[6]), .06)): ax.add_patch(Polygon(F_, fc=BRICK, ec='none', alpha=al, zorder=6.05))
    s_ = np.linspace(0, 1, 60); Pr = np.c_[qx + 9 + 80 * s_, qy + 55 - 13 * s_ - 13 * np.sin(s_ * 2.4)]; Pc = np.c_[qx + 11 + 78 * s_, qy + 14 + 40 * s_ ** .85]; ax.plot(*Pr.T, color=CR, lw=2.1, zorder=8); ax.plot(*Pc.T, color=CC, lw=2.1, zorder=8)
    yr, yc = (lambda x: np.interp(x, *Pr.T)), (lambda x: np.interp(x, *Pc.T)); xi = np.linspace(qx + 12, qx + 84, 2000); xs_ = xi[np.argmin(np.abs(yr(xi) - yc(xi)))]; zz = [(qx + 15., yr(qx + 15.))]
    for k in range(14): zz.append((zz[-1][0], yc(zz[-1][0]))) if k % 2 == 0 else zz.append((zz[-1][0] + .5 * (xs_ - zz[-1][0]), yr(zz[-1][0] + .5 * (xs_ - zz[-1][0]))))
    ax.plot(*np.array(zz).T, color=INK, lw=1., zorder=9, solid_joinstyle='round'); star = (xs_, yr(xs_)); ax.scatter(*star, s=62, marker='*', color=BRICK, ec='white', lw=.6, zorder=14); T(star[0] + 1, star[1] + 13, r'$\hat X$', 9, dark(BRICK), 700)
    T(qx + 51.5, qy + 68.5, 'known totals', 8, dark(BRICK), 600); T(qx + 76, qy + 23, 'rows', 8, TX[CR], 700); T(qx + 46, qy + 11, 'columns', 8, dark(CC, .2), 700)
    wire([(pos[3][0] + ww + .5, cy[3]), (qx + 13, cy[3])], NAVY, 1.6, z=15); T(539, 132, 'matrix scaling', 8, INK, 700)
    wire([(589.5, TB - 1), (589.5, qy + 55)], CC, 1.4, z=9); dot(589.5, TB, CC, 2.3); wire([(484.5, BB + 1), (484.5, qy + 38), (qx + 5, qy + 38)], CR, 1.4, z=9.1); dot(484.5, BB, CR, 2.3)
    gx0, gy0, s0 = 495, 53.5, 15.2; Fv = np.array([[.4, .6, .3, .7], [.8, .2, .5, .5], [.3, .7, .9, .1], [.5, .5, .3, .7]]); cyc = [(0, 0), (0, 2), (3, 2), (3, 0)]
    card(Fv, gx0, gy0, s0 * 4, s0 * 4, LSC.from_list('w', ['#FFFFFF', light(SLATE, .45)]), vmin=0, vmax=1.6, z=9, ec=SLATE); cp = [(gx0 + (j + .5) * s0, gy0 + (3 - i + .5) * s0) for i, j in cyc]
    for k in range(4): a, b = np.array(cp[k]), np.array(cp[(k + 1) % 4]); d = (b - a) / np.hypot(*(b - a)); arrow(a + d * 6.4, b - d * 6.4, INK, 1.1, z=12, hs=4.6)
    for k, (p, s) in enumerate(zip(cp, '+−+−')): ax.add_patch(Circle(p, 5.6, fc='white', ec=BRICK if k % 2 == 0 else NAVY, lw=1.2, zorder=13)); T(p[0], p[1] - .3, s, 9, BRICK if k % 2 == 0 else NAVY, 700, z=14)
    for y_, s in ((103.5, 'round'), (92, 'along'), (80.5, 'cycles')): T(574, y_, s, 8, INK, 700)
    T(542.5, 43.8, 'whole meter units', 8, INK, 500); wire([(589, qy + 26), (589, 121.5), (gx0 + 31, 121.5), (gx0 + 31, gy0 + 4 * s0 + 1)], BRICK, 1.4, z=7)

    # ------------------------------------------------------------------ zone e: release with identical totals
    ex0, ey0 = 612, 106; em = 58
    card(pw(Xh), ex0, ey0, em, mh, SEQ, vmin=0, vmax=pw(vx), ec=dark(BRICK)); colarea(Xh.sum(0), ex0, ey0 + mh + 3.5, em, 34); rowbars(np.stack([Xh[:, B == k].sum(1) for k in range(3)], 1), ex0 + em + 3.5, ey0, 25, mh); T(ex0 + em / 2 + 4, ey0 - 8.5, r'fictional $\hat X$', 8, INK, 600)
    wire([(gx0 + 4 * s0 + .5, 60.5), (600.5, 60.5), (600.5, 146), (ex0 - 1.5, 146)], BRICK, 1.6, z=14)
    xr = 706; wire([(xr, TB - 1), (xr, ey0 + mh + 12), (ex0 + em + 1, ey0 + mh + 12)], CC, 1.5, z=9); dot(xr, TB, CC, 2.3); wire([(ex0 + em + 15, BB + 1), (ex0 + em + 15, ey0 - 2)], CR, 1.5, z=9); dot(ex0 + em + 15, BB, CR, 2.3)
    def eq(x, y, c): ax.add_patch(Circle((x, y), 6.4, fc='white', ec=c, lw=1.3, zorder=15)); T(x, y - .2, '=', 10, dark(c, .2), 700, z=16)
    eq(689, ey0 + mh + 12, CC); eq(ex0 + em + 15, 80, CR)
    for k in range(4): house(617.5 + k * 15, 40, 12, BRICK, ghost=True)
    T(ex0 - 1, 81, 'made from', 8, INK, 500, ha='left'); T(ex0 - 1, 69, r'$(R,C)$ only', 8, INK, 500, ha='left')
    save(f, 'fig1_method')


# ------------------------------------------------------------------ Figure 2: one neighbourhood and its release
def fig2():
    Xr, Xf, blk = Z['release_real'] * .001, Z['release_fict'] * .001, Z['tariff_block']; o = np.argsort(-Xr.sum(1)); Xr, Xf = Xr[o], Xf[o]; T = np.arange(336) / 48; BLK = [light(OCHRE, .5), OCHRE, dark(OCHRE, .38)]
    H = 2.32; p = Page(H); vm = np.sqrt(np.quantile(Xr, .997)); y0, hm, yl, hl, wm, wb = .185, 1.475, 1.70, .40, 1.72, .37; Cm = Xr.sum(0).max(); m = Xr.sum(1).max() * 1.02; YT = H - .135; X0 = (.43, 2.70)
    days = lambda a: (a.set_xticks(np.arange(7) + .5, DAY), a.tick_params(axis='x', length=0, pad=2))
    for k, (X, t, c) in enumerate(((Xr, 'Real homes (private)', NAVY), (Xf, 'Fictional homes', BRICK))):
        x0 = X0[k]; a = p.ax(x0, y0, wm, hm); a.imshow(np.sqrt(X), cmap=SEQ, vmin=0, vmax=vm, aspect='auto', extent=(0, 7, 32, 0), interpolation='nearest'); days(a); a.set_yticks([.5, 7.5, 15.5, 23.5, 31.5], ['1', '8', '16', '24', '32'] if k == 0 else [''] * 5)
        for d in range(1, 7): a.axvline(d, color='white', lw=.7)
        for s in a.spines.values(): s.set_visible(True); s.set_color(c); s.set_linewidth(.8)
        b = p.ax(x0, yl, wm, hl); fill(b, T, X.sum(0), GREEN, .9); b.plot(T, X.sum(0), color=dark(GREEN, .1), lw=.9); b.set_xlim(0, 7); b.set_ylim(0, Cm * 1.02); b.set_xticks([]); b.set_yticks([5, 10], ['5', '10'] if k == 0 else ['', '']); b.spines['bottom'].set_visible(False)
        if k == 0: p.t(.012, y0 + hm / 2, 'home, by weekly use', rotation=90, va='center', ha='left', fontsize=8.5); p.t(.012, yl + hl / 2, 'kWh', rotation=90, va='center', ha='left', fontsize=8.5)
        r = p.ax(x0 + wm + .04, y0, wb, hm); R = np.stack([X[:, blk == q].sum(1) for q in range(3)], 1); L = np.zeros(32)
        for q in range(3): r.barh(np.arange(32) + .5, R[:, q], left=L, color=BLK[q], height=.8, lw=0); L += R[:, q]
        r.set_ylim(32, 0); r.set_xlim(0, m); r.set_yticks([]); r.spines['left'].set_visible(False); r.set_xticks([100], ['']); p.t(x0 + wm + .04 + wb + .085, y0 - .042, '100 kWh', fontsize=8, ha='right', va='top', color='#363E48')
        p.head('ab'[k], t, .012 if k == 0 else x0 - .005, YT, dark(c, .05))
    p.leg([Patch(fc=BLK[q], label=n) for q, n in enumerate(('night', 'day', 'peak'))], X0[0] + wm + .05, yl + hl + .005, handlelength=.7, handleheight=.8)
    cb = p.ax(X0[1] + wm + .055, yl + .03, .075, hl - .04); cb.imshow(np.linspace(0, 1, 256)[:, None], cmap=SEQ, aspect='auto', extent=(0, 1, 0, vm), origin='lower'); cb.set_xticks([]); cb.yaxis.tick_right(); cb.set_yticks([0, .5, 1.], ['0', '0.25', '1 kWh']); cb.set_ylim(0, vm); cb.spines[:].set_visible(False); cb.tick_params(length=1.5, pad=1)
    x0, w, gap = 5.415, W_IN - 5.415 - .03, .055; h1 = (yl + hl - y0 - 2 * gap) / 3; hs = [3, 15, 23]; p.head('c', 'Three homes, equal bills', x0 - .42, YT)
    for i, h in enumerate(hs):
        a = p.ax(x0, y0 + (2 - i) * (h1 + gap), w, h1); mr, mf = Xr[h].max(), Xf[h].max(); fill(a, T, Xr[h], NAVY, .8); fill(a, T, -Xf[h], BRICK, .8); a.plot(T, Xr[h], color=NAVY, lw=.8); a.plot(T, -Xf[h], color=BRICK, lw=.8); a.axhline(0, color=INK, lw=.7)
        a.set_xlim(0, 7); a.set_ylim(-mf * 1.04, mr + .30 * (mr + mf)); st = 1 if i < 2 else .5; a.set_yticks([-st, 0, st], [f'{st:g}', '0', f'{st:g}']); a.spines['bottom'].set_visible(False); days(a) if i == 2 else a.set_xticks([])
        n = [round(Xr[h].sum() * 1000), round(Xf[h].sum() * 1000)]; a.text(1., 1.02, f'home {h + 1}: {n[0]:,} = {n[1]:,} Wh', transform=a.transAxes, ha='right', va='top', fontsize=8, fontweight=500)
        if i == 0: a.text(.012, .825, 'real', transform=a.transAxes, color=TX[NAVY], fontsize=8, fontweight=700, va='top'); a.text(.012, .0, 'fictional', transform=a.transAxes, color=TX[BRICK], fontsize=8, fontweight=700, va='bottom')
    p.t(x0 - .415, (y0 + yl + hl) / 2, 'kWh per half hour', rotation=90, va='center', ha='left', fontsize=8.5); save(p.f, 'fig2_release')


# ------------------------------------------------------------------ Figure 3: main comparison
def fig3():
    DS = {'lcl': 'London', 'goi': 'Spain', 'heat': 'Denmark'}; M = list(NAME); n = len(M); y = np.arange(n)[::-1].astype(float); y[-1] -= .2; H = 2.72; p = Page(H); lo, hi = .355, 2.345; YT = H - .135
    X = dict(a=(1.24, 1.15), b=(2.55, 1.03), c=(3.70, 1.03), d=(4.85, 1.03), e=(6.03, 1.06)); ax = {k: p.ax(x, lo, w, hi - lo) for k, (x, w) in X.items()}
    for a in ax.values():
        a.set_ylim(-.85, n - .5); a.set_yticks([]); a.spines['left'].set_visible(False); a.axhspan(y[-1] - .55, y[-1] + .55, color=OURS, lw=0, zorder=.1)
        for i in range(0, n - 1, 2): a.axhspan(y[i] - .5, y[i] + .5, color=STRIPE, lw=0, zorder=0)
    Y = lambda v: lo + (v + .85) / (n + .35) * (hi - lo)
    for m, yy in zip(M, y): p.t(1.205, Y(yy) - .005, NAME[m], ha='right', va='center', fontsize=8.5 if m == 'ours' else 8, fontweight=700 if m == 'ours' else 500, color=TX[FAM[m]])
    for t, i, j in (('altered', 0, 2), ('real', 4, 5), ('generated singly', 6, 12)):
        c = {'altered': SLATE, 'real': PLUM, 'generated singly': INK}[t]; p.f.add_artist(Line2D([.155 / W_IN] * 2, [Y(y[i] + .40) / H, Y(y[j] - .40) / H], color=c, lw=1.4)); p.t(.072, Y((y[i] + y[j]) / 2), t, rotation=90, ha='center', va='center', fontsize=8, fontweight=600, color=TX[c])
    a = ax['a']; z0 = -2.; tx = lambda v: z0 - 1.15 if v < 1e-6 else np.log10(np.clip(v, 1e-2, 300))          # an error of zero has its own column
    for m, yy in zip(M, y):
        b, c = (0., 0.) if m in ('indep', 'ours') else [av(BE, m, k) for k in ('bill', 'feeder')]
        u, v = float(tx(b)), float(tx(c)); a.plot([u, v], [yy, yy], color=light(FAM[m], .5), lw=2.2, zorder=2); s = .19 if abs(u - v) < .04 else 0
        a.scatter(u, yy + s, s=19, marker='s', color=OCHRE, ec='white', lw=.4, zorder=4); a.scatter(v, yy - s, s=21, marker='o', color=GREEN, ec='white', lw=.4, zorder=4)
    a.axvline(z0 - .55, color='#98A1AB', lw=.7, ls=(0, (2, 2))); a.set_xticks([z0 - 1.15, -2, -1, 0, 1, 2], ['0', '0.01', '', '1', '', '100']); a.set_xlim(z0 - 1.6, 2.4); a.set_xlabel('error of the totals (%)')
    for k, d in zip('bcd', DS):
        a = ax[k]
        for m, yy in zip(M, y):
            (u, us), (v, vs) = ms(AF[d][m]['c2st']), ms(AF[d][m]['rocket']); c = FAM[m]; o = m == 'ours'; a.plot([u, v], [yy, yy], color=light(c, .55), lw=2.2, zorder=2, solid_capstyle='butt')
            a.scatter(v, yy, s=20, marker='o', color='white', ec=c, lw=1.1, zorder=4); a.scatter(u, yy, s=60 if o else 21, marker='*' if o else 'o', color=c, ec='white', lw=.4, zorder=5); a.errorbar([u, v], [yy, yy], xerr=[us, vs], fmt='none', ecolor=dark(c, .2), elinewidth=.8, zorder=3)
        a.set_xlim(.555, 1.02); a.set_xticks([.6, .8, 1.], ['0.6', '0.8', '1']); a.set_xticks([.7, .9], minor=True); a.tick_params(axis='x', which='minor', length=1.4)
    ax['c'].set_xlabel('AUC for single homes (0.5: chance)')
    a = ax['e']
    for m, yy in zip(M, y):
        v = [np.mean(AF[d][m]['auc8']) for d in DS]; c = FAM[m]; a.plot([min(v), max(v)], [yy, yy], color=light(c, .55), lw=2.2, zorder=2, solid_capstyle='butt')
        for q, mk_, dy in zip(v, 'os^', (.16, 0, -.16)): a.scatter(q, yy + dy, s=17, marker=mk_, color=c, ec='white', lw=.4, zorder=4)
    a.set_xlim(.555, 1.02); a.set_xticks([.6, .8, 1.], ['0.6', '0.8', '1']); a.set_xticks([.7, .9], minor=True); a.tick_params(axis='x', which='minor', length=1.4); a.set_xlabel('AUC for eight homes', x=.46)
    for k, t in zip('abcde', ['Totals', *DS.values(), 'Eight homes']): p.head(k, t, X[k][0] - .01, YT)
    p.leg([mk('s', OCHRE, 4.6, label='bills'), mk('o', GREEN, 4.8, label='feeder load')], X['a'][0], YT - .055, 2, handlelength=.6); p.leg([mk('o', INK, 4.8, label='load features'), mk('o', INK, 4.3, 'white', label='raw profile')], X['b'][0], YT - .055, 2, handlelength=.6)
    p.leg([mk('o', INK, 4.4, label='L'), mk('s', INK, 4.2, label='S'), mk('^', INK, 4.6, label='D')], X['e'][0] + .12, YT - .055, 3, handlelength=.6)
    save(p.f, 'fig3_main')


# ------------------------------------------------------------------ Figure 4: effect of how the totals enter
def fig4():
    H = 2.50; p = Page(H); YT = H - .135; lo = .355; hi = H - .40; h = hi - lo; E2 = ('lcl', 'goi'); M = ['hotdeck', 'joint', 'energydiff', 'smartmeterfm', 'other', 'pcfm', 'ours']; n = len(M); OT = D['other']
    ot = lambda c, k, ds=E2: float(np.mean([np.mean([x[c][k] for x in OT[d]]) for d in ds])); NM = {**NAME, 'other': 'for other totals'}; CL = {**FAM, 'other': BRICK}; both = lambda m, k: (ot('raw', k), ot('proj', k)) if m == 'other' else (av(BE, m, k, E2) if m not in ('ours', 'pcfm') else None, av(AF, m, k, E2))
    def rows(a, k, mark=None):
        for i in range(k): a.axhspan(k - 1 - i - .5, k - 1 - i + .5, color=OURS if i == k - 1 else STRIPE if i % 2 == 0 else 'white', lw=0, zorder=0)
        a.set_ylim(-.5, k - .5); a.set_yticks([]); a.spines['left'].set_visible(False)
    x0, w = 1.03, .98; a = p.ax(x0, lo, w, h); rows(a, n)
    for i, m in enumerate(M):
        yy = n - 1 - i; c = CL[m]; u, v = both(m, 'auc8')
        if u is not None: a.annotate('', (v - .008, yy), (u + .010, yy), arrowprops=dict(arrowstyle='-|>,head_length=.28,head_width=.16', color=c, lw=1.5, shrinkA=1.5, shrinkB=1.5), zorder=3); a.scatter(u, yy, s=24, color='white', ec=c, lw=1.2, zorder=4)
        a.scatter(v, yy, s=70 if m == 'ours' else 26, marker='*' if m == 'ours' else 'o', color=c, ec='white', lw=.4, zorder=5); p.t(x0 - .04, lo + (yy + .5) / n * h - .005, NM[m], ha='right', va='center', fontsize=8, fontweight=700 if m == 'ours' else 500, color=TX[c])
    a.set_xlim(.53, 1.03); a.set_xticks([.6, .8, 1.], ['0.6', '0.8', '1']); a.set_xticks([.7, .9], minor=True); a.tick_params(axis='x', which='minor', length=1.4); a.set_xlabel('AUC for eight homes'); p.head('a', 'Effect of the scaling', .012, YT)
    p.leg([mk('o', INK, 4.6, 'white', label='before'), mk('o', INK, 4.8, label='after')], x0, YT - .055, 2, handlelength=.7)
    x0, w = 2.24, .90; a = p.ax(x0, lo, w, h); rows(a, n); g0 = np.mean([BA[d]['corr_step'] for d in E2])
    for i, m in enumerate(M):
        yy = n - 1 - i; c = CL[m]; u, v = both(m, 'corr_step'); bar(a, v, yy - .30, yy + .30, c)
        if u is not None: a.plot([u, u], [yy - .38, yy + .38], color=INK, lw=1.7, zorder=6)
    a.axvline(g0, color=TEAL, lw=1.3, ls=(0, (4, 2)), zorder=7); a.set_xlim(0, .138); a.set_xticks([0, .05, .1], ['0', '0.05', '0.1']); a.set_xlabel('correlation'); a.set_aspect('auto'); p.head('b', 'Imprinted pattern', x0 - .02, YT)
    p.leg([Line2D([], [], ls='none', marker='|', ms=7.5, mew=1.7, color=INK, label='before'), Line2D([], [], color=TEAL, lw=1.3, ls=(0, (4, 2)), label='real')], x0, YT - .055, 2, handlelength=1.2, columnspacing=.6)
    x0, w = 4.56, .96; a = p.ax(x0, lo, w, h); L = [('energydiff', 'corrected at end', NAVY), ('pcfm', 'in each step', NAVY), ('nocross', 'known', NAVY), ('other', 'corrected at end', BRICK), ('ours', 'known', BRICK)]; k = len(L); rows(a, k)
    for i, (m, nm, c) in enumerate(L):
        yy = k - 1 - i; e = {q: [x['proj'][q] for x in OT['lcl']] for q in ('c2st', 'rocket', 'auc8')} if m == 'other' else AF['lcl'][m]; (u, us), (v, vs), (g, gs) = ms(e['c2st']), ms(e['rocket']), ms(e['auc8']); d_ = .16
        for q, qs, dy, kw in ((u, us, d_, dict(s=24, marker='o', color=c, ec='white', lw=.4)), (v, vs, 0, dict(s=22, marker='o', color='white', ec=c, lw=1.1)), (g, gs, -d_ - .02, dict(s=30, marker='D', color=c, ec='white', lw=.4))): a.errorbar(q, yy + dy, xerr=qs, fmt='none', ecolor=dark(c, .2), elinewidth=.8, zorder=3); a.scatter(q, yy + dy, zorder=4, **kw)
        p.t(x0 - .05, lo + (yy + .5) / k * h - .005, nm, ha='right', va='center', fontsize=8, fontweight=700 if m == 'ours' else 500, color=TX[c])
    a.axhline(1.5, color='#98A1AB', lw=.8, zorder=2); xs = x0 - 1.02
    for t, i, j, c in (('separately', 4, 2, NAVY), ('together', 1, 0, BRICK)): p.f.add_artist(Line2D([xs / W_IN] * 2, [(lo + (i + .92) / k * h) / H, (lo + (j + .08) / k * h) / H], color=c, lw=1.4)); p.t(xs - .083, lo + ((i + j + 1) / 2) / k * h, t, rotation=90, ha='center', va='center', fontsize=8, fontweight=600, color=TX[c])
    a.set_xlim(.60, 1.02); a.set_xticks([.6, .8, 1.], ['0.6', '0.8', '1']); a.set_xticks([.7, .9], minor=True); a.tick_params(axis='x', which='minor', length=1.4); a.set_xlabel('classifier AUC'); p.head('c', 'Role of the totals', x0 - 1.0, YT)
    p.leg([mk('o', INK, 4.8, label='load features'), mk('o', INK, 4.3, 'white', label='raw profile'), mk('D', INK, 4.4, label='eight homes')], x0 - .96, YT - .055, 3, handlelength=.6, columnspacing=.5)
    x0, w = 6.02, W_IN - 6.02 - .03; a = p.ax(x0, lo, w, h + .16); Q = ('5', '10', '15')
    for m, c, mk_, lw, ls in (('energydiff', NAVY, 'o', 1.3, '-'), ('gmm', OCHRE, 'o', 1.3, '-'), ('smartmeterfm', NAVY, 's', 1.3, (0, (3, 1.2))), ('pcfm', NAVY, '^', 1.3, (0, (1, 1))), ('hotdeck', PLUM, 'D', 1.3, '-'), ('ours', BRICK, '*', 1.8, '-')): v = [np.mean(AF['lcl'][m]['peak'][q]) for q in Q]; a.plot(range(3), v, color=c, lw=lw, marker=mk_, ms=8 if m == 'ours' else 6.4 if m == 'hotdeck' else 4.6, mec='white', mew=.4, zorder=5 if m == 'ours' else 4, ls=ls, alpha=.75 if m == 'hotdeck' else 1)
    a.axhline(0, color=TEAL, lw=1.3, ls=(0, (4, 2)), zorder=1); a.set_xticks(range(3), Q); a.set_xlim(-.25, 2.25); a.set_ylim(-20, 17); a.set_yticks([-10, 0, 10]); a.set_xlabel('homes in the group'); a.set_ylabel('deviation (%)', labelpad=.5); p.head('d', 'Peak of a group', x0 - .38, YT)
    for t, xx, yy, c in (('Calibrated flow', .18, 14.3, NAVY), ('GMM', -.12, 8.6, OCHRE), ('Matched weeks', -.17, 1.55, PLUM), ('Sudoku Flow', .10, -14.0, BRICK), ('Bill-guided flow', .10, -16.3, NAVY), ('Constrained flow', .10, -18.6, NAVY)): a.text(xx, yy, t, color=TX[c], fontsize=8, fontweight=700 if c == BRICK else 600, va='center')
    for yy, mk_, c, z_ in ((-13.9, '*', BRICK, 8), (-16.2, 's', NAVY, 4.6), (-18.5, '^', NAVY, 4.6)): a.plot(-.06, yy, color=c, marker=mk_, ms=z_, mec='white', mew=.4)
    save(p.f, 'fig4_together')


# ------------------------------------------------------------------ Figure 5: privacy
def fig5():
    L_ = AF['lcl']; B_ = BA['lcl']; SZ, CP = D['size'], D['copy']['lcl'][0]; FA = list(FACT); base = {k: np.mean([r[k] for r in B_['attr']]) for k in FA}; real = {k: np.mean([r[k] for r in B_['attr_real']]) for k in FA}; mean4 = lambda q: float(np.mean([q[k] for k in FA]))
    H = 2.44; p = Page(H); YT = H - .135; lo, top = .355, H - .235; Y2, h2, h1 = 1.105, .665, .625; yu = top - h1
    SYM = dict(laplace='^', zerosum='v', micro='s', hotdeck='D', joint='D', gmm='o', timevae='o', faraday='o', wgan='o', energydiff='h', smartmeterfm='h', pcfm='h')
    a = p.ax(.53, lo, 1.78, 1.80 - lo)
    for i, k in enumerate(FA):
        y0 = 3 - i; a.axhspan(y0 - .5, y0 + .5, color=STRIPE if i % 2 == 0 else 'white', lw=0, zorder=0); im = a.imshow(np.linspace(0, 1, 128)[None], extent=(.5, base[k], y0 - .4, y0 + .4), aspect='auto', cmap=LSC.from_list('g', [light(SLATE, .85), light(SLATE, .25)]), zorder=2, interpolation='none', origin='lower')
        a.plot([base[k]] * 2, [y0 - .4, y0 + .4], color=INK, lw=1.5, zorder=6); a.plot([real[k]] * 2, [y0 - .4, y0 + .4], color=TEAL, lw=2.8, zorder=6)
        for j, m in enumerate(('laplace', 'zerosum', 'micro')): a.scatter(np.mean(L_[m]['attr'][k]), y0 + [.25, 0, -.25][j], s=20, color=FAM[m], ec='white', lw=.4, zorder=5, marker=SYM[m])
        a.scatter(np.mean(L_['ours']['attr'][k]), y0, s=80, marker='*', color=BRICK, ec='white', lw=.5, zorder=8)
    a.set_ylim(-.5, 3.5); a.set_xlim(.5, 1.012); a.set_yticks([3, 2, 1, 0], [FACT[k] for k in FA], linespacing=.92); a.tick_params(axis='y', length=0); a.spines['left'].set_visible(False); a.set_xticks([.5, .6, .7, .8, .9, 1.], ['0.5', '0.6', '0.7', '0.8', '0.9', '1']); a.set_xlabel('AUC of the attacker')
    v = lambda c, w, l: Line2D([], [], ls='none', marker='|', ms=7.5, mew=w, color=c, label=l)
    p.leg([mk('*', BRICK, 8.5, label='Sudoku Flow'), v(INK, 1.5, 'totals only'), v(TEAL, 2.8, 'private table'), mk('^', SLATE, 5, label='Laplace noise'), mk('v', SLATE, 5, label='zero-sum noise'), mk('s', SLATE, 4.6, label='microaggregation')], .05, YT - .055, 3, columnspacing=.9, handlelength=.8, labelspacing=.14)
    p.head('a', 'Private facts', .012, YT)
    xb = 3.42; b = p.ax(xb, lo, .74, 1.80 - lo); L = [('private table', np.mean(B_['link_real']), TEAL)] + [(NAME[m], np.mean(L_[m]['link']), SLATE) for m in ('zerosum', 'laplace', 'micro')] + [(NAME[m], np.mean(L_[m]['link']), FAM[m]) for m in ('smartmeterfm', 'hotdeck', 'ours')] + [('totals only', np.mean(B_['link']), INK)]; n = len(L)
    for i, (nm, q, c) in enumerate(L):
        yy = n - 1 - i; o = nm == 'Sudoku Flow'; b.axhspan(yy - .5, yy + .5, color=OURS if o else STRIPE if i % 2 == 0 else 'white', lw=0, zorder=0); bar(b, q * 100, yy - .32, yy + .32, light(INK, .25) if c == INK else c); b.text(109, yy - .03, f'{q * 100:.0f}', va='center', ha='right', fontsize=8, color=TX[c], fontweight=700 if o else 500)
        b.text(-5, yy - .03, nm, ha='right', va='center', fontsize=8, color=TX[c], fontweight=700 if o else 500)
    b.axvline(L[-1][1] * 100, color=INK, lw=.8, ls=(0, (3, 2)), zorder=6); b.set_yticks([]); b.spines['left'].set_visible(False); b.set_xlim(0, 111); b.set_ylim(-.5, n - .5); b.set_xticks([0, 50, 100]); b.set_xlabel('homes matched (%)', x=.36); b.set_aspect('auto'); p.head('b', 'Matching to homes', 2.88, YT)
    X1, X2, w1, w2 = 4.70, 6.10, .98, W_IN - 6.10 - .10
    c = p.ax(X1, yu, w1, h1); t0, r0 = mean4(base), mean4(real)
    for m, mk_ in (('laplace', '^'), ('zerosum', 'v')):
        S = sorted({k for q in D['noise'] for k in q if k.startswith(m)}, key=lambda k: float(k.split('|')[1])); xy = np.array([[np.mean([mean4(q[k]['attr']) for q in D['noise'] if k in q]), np.mean([q[k]['proj']['c2st'] for q in D['noise'] if k in q])] for k in S]); c.plot(*xy.T, color=SLATE, lw=1.2, marker=mk_, ms=5, mec='white', mew=.4, zorder=4)
    for m in ('indep', 'joint', 'energydiff', 'smartmeterfm', 'pcfm'): c.scatter(np.mean([np.mean(L_[m]['attr'][k]) for k in FA]), np.mean(L_[m]['c2st']), s=17, marker='D' if m in ('indep', 'joint') else 'o', color=FAM[m], ec='white', lw=.35, zorder=6)
    q = D['mixnoise']['lcl'][0]; xy = np.array([[mean4(q[k]['attr']), q[k]['c2st']] for k in sorted(q, key=float)]); c.plot(*xy.T, color=GREEN, lw=1.2, marker='s', ms=4, mec='white', mew=.4, zorder=4, ls=(0, (3, 1.2)))
    c.scatter(np.mean([np.mean(L_['ours']['attr'][k]) for k in FA]), np.mean(L_['ours']['c2st']), s=80, marker='*', color=BRICK, ec='white', lw=.5, zorder=8); c.axvline(t0, color=INK, lw=.9, zorder=2); c.axvline(r0, color=TEAL, lw=2., zorder=2); c.set_xlim(.55, 1.02); c.set_ylim(.49, 1.06); c.set_xticks([.6, .8, 1.], ['0.6', '0.8', '1']); c.set_yticks([.6, .8, 1.], ['0.6', '0.8', '1']); c.set_xlabel('AUC of the attacker', labelpad=.5); c.set_ylabel('classifier', labelpad=.5)
    c.text(.78, .868, 'noise', color=TX[SLATE], fontsize=8, fontweight=600, ha='center', va='center'); c.text(.645, .655, 'Sudoku Flow', color=TX[BRICK], fontsize=8, fontweight=700, va='center'); p.head('c', 'Noise levels', X1 - .42, YT)
    c = p.ax(X2, yu, w2, h1)
    for m, col, z, lw, al, ls in (('real', INK, 3, 3.6, .30, '-'), ('ours', BRICK, 5, 1.4, 1, '-'), ('hotdeck+P', PLUM, 4, 1.5, 1, (0, (4, 1.2)))): q = np.array(D['gap_matched'] if m == 'hotdeck+P' else CP[m]['dist']); u = np.linspace(0, 100, len(q)); c.plot(np.r_[q, 1.14], np.r_[u, 100], color=col, lw=lw, alpha=al, zorder=z, ls=ls)
    c.set_xlim(0, 1.14); c.set_ylim(0, 104); c.set_yticks([0, 50, 100]); c.set_xticks([0, .5, 1.], ['0', '0.5', '1']); c.text(1.14, 82, 'matched', color=TX[PLUM], fontsize=8, fontweight=600, ha='right', va='center'); c.text(1.14, 48, 'Sudoku\nFlow', color=TX[BRICK], fontsize=8, fontweight=700, ha='right', va='center', linespacing=.95); c.text(1.14, 11, 'new homes', color=TX[SLATE], fontsize=8, fontweight=600, ha='right', va='center')
    c.set_xlabel('gap to training weeks', labelpad=.5); c.set_ylabel('weeks (%)', labelpad=.5); p.head('d', 'Closest week', X2 - .40, YT)
    c = p.ax(X1, lo, w1, h2); Ns = [4, 8, 16, 32, 64, 128]; x = np.log2(Ns); g = lambda key: [mean4(SZ[str(N)][key]) for N in Ns]; c.plot(x, g('attr_real'), color=TEAL, lw=2.2, ls=(0, (4, 1.2))); c.plot(x, g('attr_totals'), color=INK, lw=5., alpha=.22, zorder=3); c.plot(x, g('attr_release'), color=BRICK, lw=1.4, marker='*', ms=7.5, mec='white', mew=.4, zorder=6); c.set_xticks(x, [str(N) for N in Ns])
    for yy, t, col, wt in ((.915, 'private table', TEAL, 600), (.82, 'totals only', SLATE, 600), (.735, 'Sudoku Flow', BRICK, 700)): c.text(x[-1] + .1, yy, t, color=TX[col], fontsize=8, fontweight=wt, ha='right', va='center')
    c.set_ylim(.52, 1.02); c.set_yticks([.6, .8, 1.], ['0.6', '0.8', '1']); c.set_xlabel('homes on the feeder'); c.set_ylabel('attacker', labelpad=.5); p.head('e', 'Feeder size', X1 - .42, Y2 - .02)
    c = p.ax(X2, lo, w2, h2); q = [np.mean(B_['link']) * 100] + [D['coarseT'][k]['link_totals'] * 100 for k in ('1', '5', '10')]
    for i, v_ in enumerate(q): c.bar(i, v_, .66, color=light(BRICK, .15 + .18 * (3 - i)), lw=0, zorder=3); c.text(i, v_ + 2, f'{v_:.0f}', ha='center', va='bottom', fontsize=8, fontweight=600)
    c.axhline(100 / 32, color=INK, lw=.9, ls=(0, (3, 2)), zorder=5); c.set_xticks(range(4), ['no', '1', '5', '10']); c.set_ylim(0, 66); c.set_yticks([0, 25, 50]); c.set_xlabel('rounding (kWh)'); c.set_ylabel('matched (%)', labelpad=.5); p.head('f', 'Coarser bills', X2 - .40, Y2 - .02); save(p.f, 'fig5_privacy')


# ------------------------------------------------------------------ Figure 6: planning study
def fig6():
    GA = np.load(f'{HERE}/../sudoku_ext/samples/growth_all.npz'); Ur, Uf = GA['map_real'], GA['map_fict']; H = 2.52; p = Page(H); YT = H - .135
    VC = LSC.from_list('v', ['#5E1A2A', '#A2342E', '#D0702F', '#E8B450', '#F0DDA4', '#D9E6EC']); seg = Z['net_lines']; al = seg.reshape(-1, 2); c0 = al.min(0); rot = lambda q: np.c_[(q - c0)[:, 1], -(q - c0)[:, 0]]; e0, e1 = rot(al).min(0), rot(al).max(0); vmin, vmax = min(Ur.min(), Uf.min()) - .5, max(Ur.max(), Uf.max()); hm = 1.75; wm = 1.62; ym = .42
    for k, (V, n, c, x0) in enumerate(((Ur, 'Real homes', NAVY, .02), (Uf, 'Fictional homes', BRICK, 1.68))):
        a = p.ax(x0, ym, wm, hm)
        for s in seg: a.plot(*rot(s).T, color='#A7AFB9', lw=1.1, zorder=1, solid_capstyle='round')
        q = rot(Z['net_homes']); w = int(np.argmin(V)); a.scatter(*q.T, s=58, color='white', zorder=2, lw=0, alpha=.8); a.scatter(*q.T, c=V, cmap=VC, vmin=vmin, vmax=vmax, s=30, ec='#5E6974', lw=.45, zorder=4); r = rot(Z['net_root'][None])[0]; a.scatter(*r, s=48, marker='s', color=SLATE, ec=INK, lw=.6, zorder=5); a.scatter(*q[w], s=92, facecolor='none', ec=c, lw=1.4, zorder=6)
        d = 6; a.set_xlim(e0[0] - d, e1[0] + d); a.set_ylim(e0[1] - 2, e1[1] + d); a.set_aspect('equal', anchor='N'); a.axis('off'); p.head('ab'[k], n, x0 - .008, YT, c)
    cb = p.ax(1.36, .25, 1.80, .075); cb.imshow(np.linspace(0, 1, 256)[None], cmap=VC, aspect='auto', extent=(vmin, vmax, 0, 1)); cb.set_yticks([]); cb.spines[:].set_visible(False); cb.tick_params(pad=1); cb.set_xticks([t for t in (215, 220, 225, 230, 235) if vmin < t < vmax]); p.t(1.32, .287, 'lowest voltage (V)', fontsize=8, va='center', ha='right')
    PL = D['plan']; M = [m for m in NAME if m in PL]; n = len(M); lo = .355; hi = H - .235; x0, w = 4.50, .84; a = p.ax(x0, lo, w, hi - lo)
    for i, m in enumerate(M):
        yy = n - 1 - i; c = FAM[m]; o = m == 'ours'; v, l_, h_ = PL[m]['bias']; a.axhspan(yy - .5, yy + .5, color=OURS if o else STRIPE if i % 2 == 0 else 'white', lw=0, zorder=0)
        a.plot([l_, h_], [yy, yy], color=light(c, .45), lw=3.2, solid_capstyle='butt', zorder=3); a.scatter(v, yy, s=64 if o else 19, marker='*' if o else 'o', color=c, ec='white', lw=.4, zorder=5); p.t(x0 - .04, lo + (yy + .5) / n * (hi - lo) - .005, NAME[m], ha='right', va='center', fontsize=8, fontweight=700 if o else 500, color=TX[c])
    a.axvline(0, color=TEAL, lw=1.3, ls=(0, (4, 2)), zorder=2); a.set_xlim(-34, 52); a.set_ylim(-.5, n - .5); a.set_yticks([]); a.set_xticks([-25, 0, 25, 50], ['−25', '0', '25', '50']); a.set_xlabel('mean error (%)'); a.spines['left'].set_visible(False); p.head('c', 'Error of the growth factor', 3.42, YT)
    x0 = 5.75; w = W_IN - x0 - .11; a = p.ax(x0, lo, w, hi - lo); r, F, S_ = GA['real'], GA['fict'], GA['split']; mx = 5.2
    a.plot([1, mx], [1, mx], color=INK, lw=.9, ls=(0, (3, 2)), zorder=1); a.scatter(r, S_, s=12, marker='D', color='white', ec=SLATE, lw=.9, zorder=3); a.vlines(r, F.min(0), F.max(0), color=light(BRICK, .45), lw=2.2, zorder=2); a.scatter(r, F.mean(0), s=15, color=BRICK, ec='white', lw=.35, zorder=5)
    a.set_xlim(1.2, 3.5); a.set_ylim(1.0, mx); a.set_xticks([1.5, 2, 2.5, 3, 3.5], ['1.5', '2', '2.5', '3', '3.5']); a.set_yticks([1, 2, 3, 4]); a.set_xlabel('real factor'); a.set_ylabel('estimated factor', labelpad=1); p.head('d', 'Growth a street can carry', x0 - .40, YT)
    p.leg([mk('D', SLATE, 3.8, 'white', lw=.9, label='proportional split'), Line2D([], [], color=light(BRICK, .45), lw=2.2, marker='o', ms=4.4, mfc=BRICK, mec='white', mew=.35, label='Sudoku Flow')], x0 + .05, hi + .005, 1, handlelength=1.0); save(p.f, 'fig6_feeder')


if __name__ == '__main__':
    for k in (sys.argv[1:] or '123456'): globals()[f'fig{k}']()
