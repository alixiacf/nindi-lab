import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nindis_server import NindisSim

BASE = dict(N=100, L=10.0, Rint=2.0, speed=2.5,
            Kth=8.0, Kv=8.0, Frep=8.0, dt=0.04, wMean=1.0, wSpread=0.25,
            invertForce=True, quorum=False)

SEEDS = [1, 2, 3]
TICKS = 4000
LINK = 1.25
M_MIN = 3


def components(pos_np, L, link):
    N = len(pos_np)
    parent = list(range(N))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(N):
        d = pos_np - pos_np[i]
        d -= L * np.round(d / L)
        ds = np.sqrt((d ** 2).sum(1))
        for j in np.where(ds < link)[0]:
            if j > i:
                a, b = find(i), find(j)
                if a != b:
                    parent[b] = a
    groups = {}
    for i in range(N):
        groups.setdefault(find(i), []).append(i)
    return [g for g in groups.values() if len(g) >= M_MIN]


def a_rad_of(pos_np, vel_np, members, L):
    ref = pos_np[members[0]]
    rel = pos_np[members] - ref
    rel -= L * np.round(rel / L)
    cent = rel.mean(axis=0)
    rr = np.linalg.norm(rel - cent, axis=1) + 1e-9
    rhat = (rel - cent) / rr[:, None]
    v = vel_np[members]
    vn = np.linalg.norm(v, axis=1) + 1e-9
    vhat = v / vn[:, None]
    return float(((vhat * rhat).sum(1)).mean())


print('Barrido de tracción: R_col descendente en el preset coacervado (S=2.5, Kθ=8, Kv=8, F=8, atractivo)')
print('R_col | ratio R_col/R_eco | C_paper | n clústeres | A_rad | verdict')
for rcol in [0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.05]:
    cs, ars, ncs = [], [], []
    for seed in SEEDS:
        sim = NindisSim({**BASE, 'Rcol': rcol}, seed=seed)
        L = float(sim.p['L'])
        for _ in range(TICKS):
            sim.step()
        comps = components(sim.pos.cpu().numpy(), L, LINK * rcol)
        cs.append(sum(len(c) for c in comps) / sim.N)
        ncs.append(len(comps))
        if comps:
            ars.append(np.mean([a_rad_of(sim.pos.cpu().numpy(), sim.vel.cpu().numpy(), np.array(c), L) for c in comps]))
    c = np.mean(cs)
    ar = np.mean(ars) if ars else float('nan')
    verdict = 'COACERVADO ESTABLE' if c > 0.8 and ar > 0.8 else ('PARCIAL' if c > 0.3 else 'DISUELTO')
    print(f'{rcol:5.2f} | {rcol/2.0:5.3f}          | {c:.3f}   | {np.mean(ncs):5.1f} | {ar:.3f} | {verdict}', flush=True)
