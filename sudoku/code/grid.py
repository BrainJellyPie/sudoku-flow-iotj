"""Unbalanced three-phase power flow on the IEEE European Low Voltage Test Feeder (55 single-phase homes), plus transformer ageing.
For constant-power loads on a radial feeder the load-bus voltages obey V = V0 - Z I(V), with Z[i,j] the impedance of the path shared by i and j
(phase self or mutual entries). Fixed-point iteration, vectorised over time."""
import numpy as np, os
F = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/eulv.npz')


def build():
    """55 x 55 shared-path impedance matrix (ohm) and phase of every home, from the pandapower copy of the IEEE data"""
    import pandapower.networks as pn, networkx as nx
    n = pn.ieee_european_lv_asymmetric(); G = nx.Graph()
    for l in n.line.itertuples(): G.add_edge(l.from_bus, l.to_bus, z1=(l.r_ohm_per_km + 1j * l.x_ohm_per_km) * l.length_km, z0=(l.r0_ohm_per_km + 1j * l.x0_ohm_per_km) * l.length_km)
    root = int(n.trafo.lv_bus.iloc[0]); L = n.asymmetric_load; bus = L.bus.values.astype(int); pw = L[['p_a_mw', 'p_b_mw', 'p_c_mw']].values
    assert ((pw > 0).sum(1) == 1).all() and nx.is_tree(G); ph = pw.argmax(1); P = [set(map(frozenset, nx.utils.pairwise(nx.shortest_path(G, root, b)))) for b in bus]
    t = n.trafo.iloc[0]; zb = t.vn_lv_kv ** 2 / t.sn_mva; r = t.vkr_percent / 100 * zb; zt = r + 1j * np.sqrt((t.vk_percent / 100 * zb) ** 2 - r ** 2)
    m = len(bus); Z = np.zeros((m, m), complex); D = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            sh = P[i] & P[j]; z1 = zt + sum(G.edges[tuple(e)]['z1'] for e in sh); z0 = zt + sum(G.edges[tuple(e)]['z0'] for e in sh)
            Z[i, j] = (z0 + 2 * z1) / 3 if ph[i] == ph[j] else (z0 - z1) / 3
    np.savez(F, Z=Z, ph=ph, bus=bus, dist=np.array([sum(n.line.length_km[n.line.index[((n.line.from_bus == a) & (n.line.to_bus == b)) | ((n.line.from_bus == b) & (n.line.to_bus == a))][0]] for a, b in map(tuple, p)) for p in P])); return n, bus, Z, ph


def solve(P_kw, Z, ph, pf=.95, v0=416 / np.sqrt(3), it=25):
    """P_kw [homes, T] -> |V| in volts at every home and time"""
    S = P_kw * 1e3 * (1 + 1j * np.tan(np.arccos(pf))); a = np.exp(-2j * np.pi / 3 * ph)[:, None]; E = v0 * a * np.ones_like(S); V = E.copy()
    for _ in range(it): V = E - Z @ np.conj(S / V)
    return np.abs(V)


def ageing(C_kw, dt_h, rated_kw, amb=20.):
    """IEEE C57.91 / IEC 60076-7 hot-spot model for a distribution transformer; returns equivalent ageing hours over the window"""
    K = C_kw / .95 / rated_kw; dto, dh, R, n_, m_ = 55., 23., 5., .8, .8; to = dto * ((K[..., :48].mean(-1) ** 2 * R + 1) / (R + 1)) ** n_; A = 0.
    for t in range(K.shape[-1]):
        u = dto * ((K[..., t] ** 2 * R + 1) / (R + 1)) ** n_; to = to + (u - to) * (1 - np.exp(-dt_h / 3.)); hs = amb + to + dh * K[..., t] ** (2 * m_)
        A = A + dt_h * np.exp(15000 / 383 - 15000 / (hs + 273))
    return A


if __name__ == '__main__':
    import pandapower as pp, warnings; warnings.filterwarnings('ignore')
    n, bus, Z, ph = build(); print('Z', Z.shape, 'phases', np.bincount(ph), 'load base kW rating', n.trafo.sn_mva.iloc[0])
    rng = np.random.default_rng(0)
    for scale in (1., 3., 6.):                                      # check against the pandapower unbalanced solver
        p = rng.gamma(1.2, scale, 55); L = n.asymmetric_load; L.loc[:, ['p_a_mw', 'p_b_mw', 'p_c_mw', 'q_a_mvar', 'q_b_mvar', 'q_c_mvar']] = 0.
        for i in range(55): L.at[i, f"p_{'abc'[ph[i]]}_mw"] = p[i] / 1e3; L.at[i, f"q_{'abc'[ph[i]]}_mvar"] = p[i] / 1e3 * np.tan(np.arccos(.95))
        pp.runpp_3ph(n); v = np.array([n.res_bus_3ph.at[bus[i], f"vm_{'abc'[ph[i]]}_pu"] for i in range(55)]) * 416 / np.sqrt(3)
        m = solve(p[:, None], Z, ph, v0=n.ext_grid.vm_pu.iloc[0] * 416 / np.sqrt(3))[:, 0]
        print(f'mean load {p.mean():.2f} kW | pandapower min {v.min():.2f} V, ours min {m.min():.2f} V, max difference {np.abs(v - m).max():.4f} V, drop {n.ext_grid.vm_pu.iloc[0]*416/np.sqrt(3)-v.min():.2f} V')
