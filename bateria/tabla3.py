import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nindis_server import NindisSim

BASE = dict(N=100, L=10.0, Rint=2.0, Rcol=0.4, speed=1.2,
            Frep=4.0, dt=0.04, wMean=1.0, wSpread=0.25, quorum=False)

PHASES = [
    ('Gas', dict(Kth=0.1, Kv=0.2), False),
    ('Chimera', dict(Kth=1.3, Kv=3.0), False),
    ('Coacervate', dict(Kth=8.0, Kv=8.0, Frep=8.0, speed=2.5, invertForce=True), True),
]

SEEDS = [1, 2, 3, 4, 5]
TICKS = 4000
LINK = 1.25
M_MIN = 3
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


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


def a_rad_for_cluster(members, pos_np, vel_np, L):
    ref = pos_np[members[0]]
    rel = pos_np[members] - ref
    rel -= L * np.round(rel / L)
    cent = rel.mean(axis=0)
    rr = np.linalg.norm(rel - cent, axis=1) + 1e-9
    rhat = (rel - cent) / rr[:, None]
    v = vel_np[members]
    vn = np.linalg.norm(v, axis=1) + 1e-9
    vhat = v / vn[:, None]
    ar = (vhat * rhat).sum(1)
    perimeter = rr > 0.7 * rr.max()
    return float(ar.mean()), float(ar[perimeter].mean()) if perimeter.any() else float('nan')


def run_phase(name, over, invert):
    rows = []
    for seed in SEEDS:
        p = {**BASE, **over, 'invertForce': invert}
        sim = NindisSim(p, seed=seed)
        rs = []
        for _ in range(TICKS):
            sim.step()
            if sim.tick > TICKS // 2:
                rs.append(sim.R)
        L = float(sim.p['L'])
        pos_np = sim.pos.cpu().numpy()
        vel_np = sim.vel.cpu().numpy()
        comps = components(pos_np, L, LINK * float(sim.p['Rcol']))
        c_paper = sum(len(c) for c in comps) / sim.N
        c_max = max(len(c) for c in comps) / sim.N if comps else 0.0
        ars, ars_p = [], []
        for c in comps:
            a, ap = a_rad_for_cluster(np.array(c), pos_np, vel_np, L)
            ars.append(a)
            ars_p.append(ap)
        rows.append(dict(phase=name, seed=seed, R_mean=float(np.mean(rs)), R_sd=float(np.std(rs)),
                         C_paper=c_paper, C_max=c_max, n_clusters=len(comps),
                         A_rad=float(np.mean(ars)) if ars else float('nan'),
                         A_rad_perim=float(np.mean(ars_p)) if ars_p else float('nan')))
        print(f"{name} s{seed}: R={rows[-1]['R_mean']:.3f}±{rows[-1]['R_sd']:.3f} "
              f"C={c_paper:.3f} Cmax={c_max:.3f} n={len(comps)} "
              f"A_rad={rows[-1]['A_rad']:.3f} A_rad_perim={rows[-1]['A_rad_perim']:.3f}", flush=True)
    return rows


def main():
    fingerprint = json.dumps({k: BASE[k] for k in sorted(BASE)}, sort_keys=True)
    all_rows = []
    for name, over, invert in PHASES:
        all_rows += run_phase(name, over, invert)

    csv_path = os.path.join(OUT_DIR, 'tabla3_definitiva.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        f.write(f'# NINDI Table 3 battery · baseline fingerprint: {fingerprint} · coacervate: Kth=8 Kv=8 F=8 S=2.5 invertForce\n')
        f.write(f'# link={LINK}*R_col · M_min={M_MIN} · {TICKS} ticks · readout: second half · 5 seeds\n')
        f.write('phase,seed,R_mean,R_sd,C_paper_M3,C_max,n_clusters,A_rad_total,A_rad_perim\n')
        for r in all_rows:
            f.write(f"{r['phase']},{r['seed']},{r['R_mean']:.4f},{r['R_sd']:.4f},{r['C_paper']:.4f},"
                    f"{r['C_max']:.4f},{r['n_clusters']},{r['A_rad']:.4f},{r['A_rad_perim']:.4f}\n")

    resumen = ['## B1 · Definitive Table 3 (means ± σ, 5 seeds, 4000 ticks, second-half readout)',
               '',
               '| phase | R̄ | C_paper (M=3) | C_max | n clusters | A_rad total | A_rad perimeter |',
               '|---|---|---|---|---|---|---|']
    for name, _, _ in PHASES:
        rs = [r for r in all_rows if r['phase'] == name]
        resumen.append(f"| {name} | {np.mean([r['R_mean'] for r in rs]):.3f} ± {np.mean([r['R_sd'] for r in rs]):.3f} | "
                       f"{np.mean([r['C_paper'] for r in rs]):.3f} ± {np.std([r['C_paper'] for r in rs]):.3f} | "
                       f"{np.mean([r['C_max'] for r in rs]):.3f} ± {np.std([r['C_max'] for r in rs]):.3f} | "
                       f"{np.mean([r['n_clusters'] for r in rs]):.1f} ± {np.std([r['n_clusters'] for r in rs]):.1f} | "
                       f"{np.mean([r['A_rad'] for r in rs]):.3f} ± {np.std([r['A_rad'] for r in rs]):.3f} | "
                       f"{np.mean([r['A_rad_perim'] for r in rs]):.3f} ± {np.std([r['A_rad_perim'] for r in rs]):.3f} |")
    with open(os.path.join(OUT_DIR, 'tabla3_resumen.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(resumen) + '\n')
    print('\n'.join(resumen))


if __name__ == '__main__':
    main()
