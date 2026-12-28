"""Selects the example of Figure 2 and reads the map of the test feeder for Figure 6. Writes fig_data.npz"""
import json, os, sys, numpy as np, pandapower.networks as pn
HERE = os.path.dirname(os.path.abspath(__file__)); S = f'{os.path.dirname(HERE)}/sudoku'; sys.path.insert(0, f'{S}/code')
from core import blocks
z = np.load(f'{S}/samples/lcl_0.npz'); w = z['real'].sum(-1) * .001; g = int(np.argmin(np.sort(w, 1)[:, -1] / np.median(w, 1)))      # neighbourhood in which no single home dominates the picture
G = np.load(f'{S}/data/eulv.npz'); net = pn.ieee_european_lv_asymmetric(); geo = {i: json.loads(s)['coordinates'] for i, s in net.bus.geo.items() if isinstance(s, str)}
np.savez_compressed(f'{HERE}/fig_data.npz', release_real=z['real'][g], release_fict=z['ours'][g], tariff_block=blocks('lcl'), net_lines=np.array([[geo[a], geo[b]] for a, b in zip(net.line.from_bus, net.line.to_bus) if a in geo and b in geo]), net_homes=np.array([geo[b] for b in G['bus']]), net_root=np.array(geo[int(net.line.from_bus.iloc[0])]))
print('neighbourhood of Figure 2:', g)
