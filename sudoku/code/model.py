"""Axial flow network and its training / sampling. One backbone serves the proposed method, the ablations and the same-backbone baselines."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, time, math, os, sys, json
from core import *


_g = f'{ROOT}/guide.txt'; GUIDE = float(os.environ.get('GUIDE') or (open(_g).read() if os.path.exists(_g) else '.3'))     # guidance weight, chosen with validation homes by tune_guidance.py


def sinus(t, d):
    f = torch.exp(-math.log(1e4) * torch.arange(d // 2) / (d // 2)); a = 1000 * t[..., None] * f
    return torch.cat([a.cos(), a.sin()], -1)


class Block(nn.Module):
    """time attention inside a home (row) -> attention across homes at one time (column) -> MLP, all modulated by flow time and the home's bill"""
    def __init__(s, d, h, cross):
        super().__init__(); s.h, s.cross = h, cross; s.n1 = nn.LayerNorm(d, elementwise_affine=False); s.q1 = nn.Linear(d, 3 * d); s.o1 = nn.Linear(d, d)
        if cross: s.n2 = nn.LayerNorm(d, elementwise_affine=False); s.q2 = nn.Linear(d, 3 * d); s.o2 = nn.Linear(d, d)
        s.n3 = nn.LayerNorm(d, elementwise_affine=False); s.m = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(approximate='tanh'), nn.Linear(3 * d, d))
        s.ada = nn.Linear(d, d * (9 if cross else 6)); nn.init.zeros_(s.ada.weight); nn.init.zeros_(s.ada.bias)

    def att(s, x, q, o, rope=None):
        B, L, d = x.shape; a = q(x).view(B, L, 3, s.h, d // s.h).permute(2, 0, 3, 1, 4); k, v, w = a[0], a[1], a[2]
        if rope is not None: k, v = rot(k, rope), rot(v, rope)
        A = torch.softmax((torch.matmul(k, v.transpose(-1, -2)) * k.shape[-1] ** -.5).float(), -1).to(w.dtype); return o(torch.matmul(A, w).transpose(1, 2).reshape(B, L, d))

    def forward(s, x, c, rope):                                    # x [G,N,P,d]   c [G,N,1,d]
        G, N, P, d = x.shape; a = s.ada(F.silu(c)).chunk(9 if s.cross else 6, -1)
        y = s.n1(x) * (1 + a[1]) + a[0]; x = x + a[2] * s.att(y.reshape(G * N, P, d), s.q1, s.o1, rope).view(G, N, P, d)
        if s.cross:
            y = (s.n2(x) * (1 + a[7]) + a[6]).transpose(1, 2).reshape(G * P, N, d); x = x + a[8] * s.att(y, s.q2, s.o2).view(G, P, N, d).transpose(1, 2)
        return x + a[5] * s.m(s.n3(x) * (1 + a[4]) + a[3])


def make_rope(P, dh):
    t = torch.arange(P)[:, None]; f = torch.cat([2 * math.pi / torch.tensor([12., 84.]), 100. ** (-torch.arange(dh // 2 - 2) / (dh // 2 - 2))])   # daily and weekly periods + multi-scale
    a = t * f[None]; return torch.cos(a), torch.sin(a)


def rot(x, r):
    c, s = r[0].to(x.dtype), r[1].to(x.dtype); a, b = x[..., ::2], x[..., 1::2]
    return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)


class Local(nn.Module):
    """interval-resolution path made of small MLPs on overlapping windows (three patches wide): resolves base-load plateaus and switching edges across patch borders"""
    def __init__(s, nin, p, d, w=160):
        super().__init__(); s.p = p; s.a, s.b = nn.Linear(3 * p * nin, w), nn.Linear(w, d); s.c, s.e, s.o, s.f = nn.Linear(d + 3 * p * nin, w), nn.Linear(w, w), nn.Linear(w, p), nn.Linear(d, 2 * w)
        for m in (s.o, s.f): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def enc(s, x):                                                 # [G,N,T,c] -> tokens, windows
        G, N, T, c = x.shape; q = x.reshape(G, N, T // s.p, s.p * c); z = torch.zeros_like(q[:, :, :1]); h = torch.cat([torch.cat([z, q[:, :, :-1]], 2), q, torch.cat([q[:, :, 1:], z], 2)], -1); return s.b(F.gelu(s.a(h))), h

    def dec(s, y, h, c):
        a, b = s.f(F.silu(c)).chunk(2, -1); q = s.c(torch.cat([y, h], -1)); q = q * (1 + a) + b; q = q + s.e(F.gelu(q)); return s.o(F.gelu(q)).flatten(2)


class Net(nn.Module):
    """cond: 'both' (bills + feeder), 'bill', 'none'.  cross: exchange between homes.  chart: state lives in V (else standardised log load)"""
    def __init__(s, D, d=192, h=4, L=6, cond='both', cross=True, chart=True):
        super().__init__(); s.cond, s.cross, s.chart, s.p, s.T, s.K = cond, cross, chart, D.p, D.T, D.K; s.mu, s.sd = D.mu, D.sd
        s.register_buffer('B', D.B.clone()); P = D.T // D.p
        nch = 1 + (cond == 'both') * 2 + (cond == 'bill')
        s.loc = Local(nch, D.p, d); s.i = nn.Linear(D.p * nch, d); s.pos = nn.Parameter(torch.randn(P, d) * .02); s.tod = nn.Parameter(torch.randn(12, d) * .02); s.dow = nn.Parameter(torch.randn(7, d) * .02)
        s.te = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d)); s.ce = nn.Sequential(nn.Linear(D.K + 1, d), nn.SiLU(), nn.Linear(d, d)) if cond != 'none' else None
        s.b = nn.ModuleList([Block(d, h, cross) for _ in range(L)]); s.nf = nn.LayerNorm(d, elementwise_affine=False); s.af = nn.Linear(d, 2 * d); s.o = nn.Linear(d, D.p)
        for m in (s.af, s.o): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        s.d = d; s.rope = make_rope(P, d // h)

    def context(s, R, C):
        """R [G,N,K] C [G,T] kWh -> per-interval channels [G,N,T,c], home vector"""
        if s.cond == 'none': return None, None
        N = R.shape[1]; nb_ = s.B.sum(1); r = (torch.log(R / nb_ + 1e-3) - s.mu) / s.sd
        ch = [r @ s.B]
        if s.cond == 'both': c = (torch.log(C / N + 1e-3) - s.mu) / s.sd; ch.append(c[:, None].expand(-1, N, -1))
        hv = torch.cat([r, torch.full_like(r[..., :1], math.log2(N) - 5)], -1)
        return torch.stack(ch, -1).float(), hv.float()

    def forward(s, x, t, ctx):                            # x [G,N,T]  t [G] or [G,N]
        G, N, T = x.shape; ch, hv = ctx; L = [x[..., None]] + ([ch] if ch is not None else [])
        P = T // s.p
        with torch.autocast('cpu', enabled=False): y = s.i(torch.cat([a.float() for a in L], -1).view(G, N, P, -1))
        # full precision: near t=1 the noise is a few percent of the signal
        with torch.autocast('cpu', enabled=False): q, sk = s.loc.enc(torch.cat(L, -1).float()); y = y + q
        y = y + s.pos + s.tod.repeat(7, 1)[:P] + s.dow.repeat_interleave(12, 0)[:P]
        t = t[:, None].expand(G, N) if t.dim() == 1 else t; c = s.te(sinus(t, s.d)) + (s.ce(hv) if hv is not None else 0); c = c[:, :, None]
        for b in s.b: y = b(y, c, s.rope)
        a, e = s.af(F.silu(c)).float().chunk(2, -1)
        with torch.autocast('cpu', enabled=False): v = s.o(s.nf(y.float()) * (1 + a) + e).reshape(G, N, T)
        with torch.autocast('cpu', enabled=False): v = v + s.loc.dec(y.float(), sk, c.float())
        return center(v, s.B) if s.chart else v


def batch(D, rng, homes, weeks, G, N):
    h = np.stack([rng.choice(homes, N, replace=False) for _ in range(G)]); w = rng.choice(weeks, G); W = D.W[h, w[:, None]]
    X = (W + rng.uniform(-.5, .5, W.shape)) * D.unit                # undo the meter's quantisation
    return torch.tensor(np.maximum(X, D.floor), dtype=torch.float32)


def to_state(net, D, X): return encode(X, D.B, D.floor) / D.sd if net.chart else (torch.log(X) - D.mu) / D.sd


def train(D, net, steps, seed, name, lr=1.2e-3, homes_per_step=64, sizes=(8, 16, 32, 32, 64), log=500, wd=.02, ema=.9995, tm=.6, ts=1.5):
    rng = np.random.default_rng(1000 + seed); torch.manual_seed(1000 + seed)
    o = torch.optim.AdamW(net.parameters(), lr, betas=(.9, .99), weight_decay=wd); sch = torch.optim.lr_scheduler.LambdaLR(o, lambda i: min(1, (i + 1) / 300) * (.5 + .5 * math.cos(math.pi * min(1, i / steps))) + 1e-3)
    E = {k: v.clone() for k, v in net.state_dict().items()}; t0 = time.time(); run = []; hist = []
    for i in range(steps):
        N = int(rng.choice(sizes)) if net.cross else 32; G = homes_per_step // N
        X = batch(D, rng, D.tr, D.wtr, G, N); R, C = margins(X, D.B); x1 = to_state(net, D, X); e = torch.randn_like(x1); e = center(e, D.B) if net.chart else e
        t = torch.sigmoid(torch.randn(G) * ts + tm) if net.cross else torch.sigmoid(torch.randn(G, N) * ts + tm); tt = t.view(G, -1, 1); xt = (1 - tt) * e + tt * x1
        with torch.autocast('cpu', torch.bfloat16):
            ctx = net.context(R, C); v = net(xt, t, ctx)
        l = F.mse_loss(v, x1 - e); o.zero_grad(set_to_none=True); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); sch.step(); run.append(l.item())
        with torch.no_grad():
            k = min(ema, (i + 1) / (i + 10))
            for (n_, v_), e_ in zip(net.state_dict().items(), E.values()):
                if v_.dtype.is_floating_point: e_.lerp_(v_, 1 - k)
        if i + 1 == steps * 3 // 20: W0 = {k: v.clone() for k, v in E.items()}
        if (i + 1) % log == 0:
            hist.append((i + 1, float(np.mean(run[-log:])), time.time() - t0)); print(f'  {name} {i + 1}/{steps} loss {hist[-1][1]:.4f} {hist[-1][2]:.0f}s', flush=True)
    net.load_state_dict(E); net.eval(); torch.save(dict(sd=net.state_dict(), weak=W0, hist=hist), f'{ROOT}/ckpt/{name}.pt'); return net


@torch.no_grad()
def sample(net, D, R, C, steps=40, seed=0, hook=None, traj=False, x0=None, rho=1.5, w=None):
    """R [G,N,K] C [G,T] in kWh. Euler steps on a grid refined towards t = 1. hook(k,t,x,x1hat)->x1hat lets baselines alter the endpoint."""
    w = GUIDE if w is None else w; wk = net.weak[0] if getattr(net, 'weak', None) else None
    G, N = R.shape[:2]; g = torch.Generator().manual_seed(seed); x = torch.randn(G, N, D.T, generator=g) if x0 is None else x0; x = center(x, D.B) if net.chart else x
    ts = 1 - (1 - torch.linspace(0, 1, steps + 1)) ** rho; out = []
    with torch.autocast('cpu', torch.bfloat16):
        ctx = net.context(R.float(), C.float())
        for k in range(steps):
            t = ts[k].expand(G); v = net(x, t, ctx)
            if wk is not None and w: v = v + w * (v - wk(x, t, ctx))              # autoguidance; v and the difference both lie in V
            x1 = x + (1 - ts[k]) * v
            if hook is not None: x1 = hook(k, float(ts[k]), x, x1); v = (x1 - x) / (1 - ts[k])
            if traj: out.append((float(ts[k]), x.clone(), x1.clone()))
            x = x + (ts[k + 1] - ts[k]) * v
    return (x, out) if traj else x


def load(D, name, weak=True, **k):
    z = torch.load(f'{ROOT}/ckpt/{name}.pt', weights_only=False); n = Net(D, **k); n.load_state_dict(z['sd']); n.weak = None
    if weak and 'weak' in z: w = Net(D, **k); w.load_state_dict(z['weak']); n.weak = [w.eval()]      # list: not registered as a submodule
    if os.environ.get('COMPILE') == '1':
        for m in [n] + (n.weak or []): m.forward = torch.compile(m.forward)
    return n.eval()
