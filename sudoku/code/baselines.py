"""Compared methods. The generators follow the published designs in type and are implemented here from the papers; no code of their authors is used."""
import numpy as np, torch, torch.nn as nn, warnings
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from core import *
from model import GUIDE
warnings.filterwarnings('ignore')


# ---- perturbation methods: input is the real matrix (kWh)
def laplace(x, D, r, b=.5):
    m = x.mean(); return x + r.laplace(0, b * m / .216, x.shape)            # 0.5 kWh at the London mean load, kept relative to the mean load
def zerosum(x, D, r, b=.25):
    n = r.laplace(0, b * x.mean() / .216, x.shape); B = D.B.numpy(); return x + n - ((n @ B.T) / B.sum(1)) @ B
def micro(x, D, r, k=8):
    o = np.argsort(x.mean(1)); y = x.copy()
    for i in range(0, len(x), k): y[o[i:i + k]] = x[o[i:i + k]].mean(0)
    return y
def indep(R, C, D): return torch.exp(log_indep(R, C, D.B.double()))       # maximum-entropy table with the true totals


class HotDeck:
    """publishes a real week of the training home whose bills are closest (one of the 10 nearest, at random)"""
    def __init__(s, D, seed, m=40000):
        r = np.random.default_rng(seed); s.D = D; h = r.choice(D.tr, m); w = r.choice(D.wtr, m); s.X = D.W[h, w] * D.unit; s.h = h; s.R = np.log(s.X @ D.B.numpy().T + .01)
    def __call__(s, R, r):
        q = np.log(R + .01); d = ((q[:, None] - s.R[None]) ** 2).sum(-1); i = np.array([r.choice(np.argpartition(a, 10)[:10]) for a in d]); return s.X[i], s.h[i]


class GMM:
    def __init__(s, D, seed):
        s.D = D; r = np.random.default_rng(seed); h = r.choice(D.tr, 15000); x = np.log(np.maximum(D.W[h, r.choice(D.wtr, 15000)] * D.unit, D.floor)); s.pc = PCA(30, random_state=0).fit(x); z = s.pc.transform(x)
        s.g = GaussianMixture(12, covariance_type='full', reg_covar=1e-3, random_state=seed).fit(z); s.rs = (x - s.pc.inverse_transform(z)).std(0)
    def __call__(s, n, r): z = s.g.sample(n)[0][r.permutation(n)]; return np.exp(np.clip(s.pc.inverse_transform(z) + r.normal(0, 1, (n, s.D.T)) * s.rs, -8, 3.4))


class VAE(nn.Module):                                                        # TimeVAE-style; with gmm=True the latent prior is a fitted mixture (Faraday-style)
    def __init__(s, D, k=24):
        super().__init__(); T = D.T; s.D = D; s.k = k; s.e = nn.Sequential(nn.Conv1d(1, 48, 8, 4, 2), nn.ReLU(), nn.Conv1d(48, 96, 8, 4, 2), nn.ReLU(), nn.Flatten()); d = s.e(torch.zeros(1, 1, T)).shape[1]
        s.m, s.v = nn.Linear(d, k), nn.Linear(d, k); q = T // 8; s.d = nn.Sequential(nn.Linear(k, 64 * q), nn.ReLU(), nn.Unflatten(1, (64, q)), nn.ConvTranspose1d(64, 48, 4, 4), nn.ReLU(), nn.ConvTranspose1d(48, 32, 2, 2), nn.ReLU(), nn.Conv1d(32, 2, 5, padding=2)); s.g = None
    def forward(s, x): h = s.e(x[:, None]); m, v = s.m(h), s.v(h).clamp(-8, 4); return s.d(m + torch.randn_like(m) * torch.exp(v / 2)), m, v
    def fit(s, seed, it=int(os.environ.get('BLIT', '6000'))):
        D = s.D; r = np.random.default_rng(seed); torch.manual_seed(seed); o = torch.optim.Adam(s.parameters(), 1e-3)
        get = lambda n: torch.tensor((np.log(np.maximum(D.W[r.choice(D.tr, n), r.choice(D.wtr, n)] * D.unit, D.floor)) - D.mu) / D.sd, dtype=torch.float32)
        for i in range(it):
            x = get(128); y, m, lv = s(x); q = y[:, 1].clamp(-3, 2); l = (.5 * ((x - y[:, 0]) / torch.exp(q)) ** 2 + q).sum(1).mean() + .5 * (m * m + lv.exp() - lv - 1).sum(1).mean(); o.zero_grad(); l.backward(); o.step()
        with torch.no_grad(): z = s.m(s.e(get(8000)[:, None])).numpy()
        s.g = GaussianMixture(20, covariance_type='full', reg_covar=1e-3, random_state=seed).fit(z.astype(np.float64)); return s
    @torch.no_grad()
    def draw(s, n, r, gmm=False):
        z = torch.tensor(s.g.sample(n)[0][r.permutation(n)] if gmm else r.normal(size=(n, s.k)), dtype=torch.float32); y = s.d(z)
        return np.exp(np.clip((y[:, 0] + torch.tensor(r.normal(size=(n, s.D.T)), dtype=torch.float32) * torch.exp(y[:, 1].clamp(-3, 2))).numpy() * s.D.sd + s.D.mu, -8, 3.4))


class GAN:                                                                   # Wasserstein GAN with gradient penalty
    def __init__(s, D, seed, it=int(os.environ.get('BLIT', '6000'))):
        s.D = D; T = D.T; q = T // 8; r = np.random.default_rng(seed); torch.manual_seed(seed)
        s.G = nn.Sequential(nn.Linear(64, 64 * q), nn.ReLU(), nn.Unflatten(1, (64, q)), nn.Upsample(scale_factor=4), nn.Conv1d(64, 48, 9, padding=4), nn.ReLU(), nn.Upsample(scale_factor=2), nn.Conv1d(48, 32, 9, padding=4), nn.ReLU(), nn.Conv1d(32, 1, 9, padding=4))
        C = nn.Sequential(nn.Conv1d(1, 32, 9, 4, 4), nn.LeakyReLU(.2), nn.Conv1d(32, 64, 9, 4, 4), nn.LeakyReLU(.2), nn.Flatten()); C.append(nn.Linear(C(torch.zeros(1, 1, T)).shape[1], 1)); og, od = torch.optim.Adam(s.G.parameters(), 2e-4, (.5, .9)), torch.optim.Adam(C.parameters(), 2e-4, (.5, .9))
        for i in range(it):
            x = torch.tensor((np.log(np.maximum(D.W[r.choice(D.tr, 64), r.choice(D.wtr, 64)] * D.unit, D.floor)) - D.mu) / D.sd, dtype=torch.float32)[:, None]; f = s.G(torch.randn(64, 64)).detach(); a = torch.rand(64, 1, 1); u = (a * x + (1 - a) * f).requires_grad_(True)
            gp = ((torch.autograd.grad(C(u).sum(), u, create_graph=True)[0].flatten(1).norm(dim=1) - 1) ** 2).mean(); l = C(f).mean() - C(x).mean() + 10 * gp; od.zero_grad(); l.backward(); od.step()
            if i % 3 == 0: l = -C(s.G(torch.randn(64, 64))).mean(); og.zero_grad(); l.backward(); og.step()
    @torch.no_grad()
    def __call__(s, n, r): return np.exp(np.clip(s.G(torch.tensor(r.normal(size=(n, 64)), dtype=torch.float32))[:, 0].numpy() * s.D.sd + s.D.mu, -8, 3.4))


# ---- constrained sampling on a pre-trained flow whose state is the standardised log load
def guidance_hook(D, R, C, delta=1e-4, both=True):
    """SmartMeterFM inference guidance: u + w_t (P(x1hat) - x1hat), w_t = 1/(1-min(t,1-delta)), i.e. the endpoint is replaced by its projection.
    P is the scaling projection onto the totals; with both=False only each home's own bills are imposed, as in the original single-customer method."""
    B = D.B.double()
    def h(k, t, x, x1):
        L = x1.double() * D.sd + D.mu
        if both: Y = sinkhorn(L, R, C, D.B, it=30, tol=1e-4)
        else: A = torch.exp(L.clamp(-12, 5)); Y = A * ((R / (A @ B.T)) @ B)
        return ((torch.log(Y.clamp_min(1e-7)) - D.mu) / D.sd).float()
    return h


@torch.no_grad()
def pcfm(net, D, R, C, steps=40, seed=0, final=20):
    """Physics-constrained flow matching: endpoint shooting, one Gauss-Newton projection onto the linearised totals, reverse step along the interpolant to the
    initial noise, and a final Newton projection. State z = standardised log load; h(z) = (block sums, interval sums) of exp(z)."""
    G, N = R.shape[:2]; T = D.T; g = torch.Generator().manual_seed(seed); x0 = torch.randn(G, N, T, generator=g); x = x0.clone(); B = D.B.double(); K = D.K
    def gn(z):                                                               # solve (J J^T) lam = r per neighbourhood, J = d h / d z = sd * X on the active entries
        X = torch.exp((z.double() * D.sd + D.mu).clamp(-12, 5)); r1 = X @ B.T - R; r2 = X.sum(1) - C; X2 = (D.sd * X) ** 2; J = D.sd * X
        a = X2 @ B.T; b = X2.sum(1); M = torch.einsum('gnt,kt->gnkt', X2, B).reshape(G, N * K, T)
        A = torch.zeros(G, N * K + T, N * K + T, dtype=torch.float64); A[:, range(N * K), range(N * K)] = a.reshape(G, -1); A[:, range(N * K, N * K + T), range(N * K, N * K + T)] = b; A[:, :N * K, N * K:] = M; A[:, N * K:, :N * K] = M.transpose(1, 2)
        A = A + torch.eye(N * K + T, dtype=torch.float64) * 1e-8 * A.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]
        lam = torch.linalg.solve(A, torch.cat([r1.reshape(G, -1), r2], 1)[..., None])[..., 0]; l1 = lam[:, :N * K].view(G, N, K) @ B; l2 = lam[:, N * K:][:, None]
        return (z.double() - J * (l1 + l2)), max(r1.abs().max().item(), r2.abs().max().item())
    ts = 1 - (1 - torch.linspace(0, 1, steps + 1)) ** 1.5; w = GUIDE; wk = net.weak[0] if getattr(net, 'weak', None) else None
    with torch.autocast('cpu', torch.bfloat16):
        ctx = net.context(R.float(), C.float())
        for k in range(steps):
            v = net(x, ts[k].expand(G), ctx); v = v + w * (v - wk(x, ts[k].expand(G), ctx)) if wk is not None and w else v; x1 = x + (1 - ts[k]) * v
            with torch.autocast('cpu', enabled=False): p, _ = gn(x1); p = p.clamp(-12, 8).float()
            x = (1 - ts[k + 1]) * x0 + ts[k + 1] * p
    z = x.double()
    for _ in range(final):
        z, e = gn(z)
        if e < 1e-9: break
    return torch.exp(z * D.sd + D.mu), e


def calibrate(Y, D, seed, day):
    """EnergyDiff marginal calibration: match the distribution of every time of week to the training homes by quantile mapping"""
    r = np.random.default_rng(seed); X = D.W[r.choice(D.tr, 4000), r.choice(D.wtr, 4000)] * D.unit; s = Y.shape; Y = Y.reshape(-1, D.T); q = np.linspace(0, 1, 401); out = np.empty_like(Y)
    for t in range(D.T): u = np.argsort(np.argsort(Y[:, t])) / (len(Y) - 1); out[:, t] = np.interp(u, q, np.quantile(X[:, t], q))
    return out.reshape(s)
