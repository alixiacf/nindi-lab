import csv
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nindis_server import NindisSim

BASE = dict(N=100, L=10.0, Rint=2.0, Rcol=0.4, speed=2.5,
            Kth=8.0, Kv=8.0, Frep=8.0, dt=0.04, wMean=1.0, wSpread=0.25,
            invertForce=True, quorum=False)

LINK = 1.25
M_MIN = 3
PERSIST = 200
SAMPLE_EVERY = 10
HORIZON = 5000
POPULATIONS = [50, 100, 200, 300]
SEEDS = [1, 2, 3, 4, 5]
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sparse_init(sim, seed):
    gen = torch.Generator(device=sim.dev).manual_seed(seed * 77 + 13)
    N, L = sim.N, float(sim.p['L'])
    sim.pos = (torch.rand(N, 2, device=sim.dev, generator=gen) * 2 - 1) * (L / 2)
    h = (torch.rand(N, device=sim.dev, generator=gen) * 2 - 1) * torch.pi
    sim.headings = h
    sim.vel = torch.stack([float(sim.p['speed']) * torch.cos(h),
                           float(sim.p['speed']) * torch.sin(h)], dim=1)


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
    return list(groups.values())


def run_one(N, seed):
    sim = NindisSim({**BASE, 'N': N}, seed=seed)
    sparse_init(sim, seed)
    L = float(sim.p['L'])
    link = LINK * float(sim.p['Rcol'])

    snapshots = []
    next_lineage = 0
    prev_membership = np.full(N, -1, dtype=np.int64)
    prev_lineage_size = {}

    mergers = 0
    exchanges = 0
    captures = 0
    escapes = 0

    for t in range(1, HORIZON + 1):
        sim.step()
        if t % SAMPLE_EVERY:
            continue

        pos_np = sim.pos.cpu().numpy()
        comps = components(pos_np, L, link)

        membership = np.full(N, -1, dtype=np.int64)
        lineage_size_now = {}
        overlaps_per_comp = []
        for members in comps:
            overlaps = {}
            for m in members:
                pl = prev_membership[m]
                if pl != -1:
                    overlaps[pl] = overlaps.get(pl, 0) + 1
            overlaps_per_comp.append(overlaps)

        for ci, members in enumerate(comps):
            overlaps = overlaps_per_comp[ci]
            if not overlaps:
                lid = next_lineage
                next_lineage += 1
            else:
                survivors = sorted(overlaps.items(), key=lambda kv: -kv[1])
                lid = survivors[0][0]
                nindi_hits = sum(1 for pl, _ in survivors
                                 if prev_lineage_size.get(pl, 0) >= M_MIN)
                if nindi_hits >= 2:
                    mergers += nindi_hits - 1
            for m in members:
                membership[m] = lid
            lineage_size_now[lid] = len(members)

        alive_now = set(lineage_size_now.keys())
        clustered_frac = sum(s for s in lineage_size_now.values() if s >= M_MIN) / N
        snapshots.append(dict(t=t, n=len([s for s in lineage_size_now.values() if s >= M_MIN]),
                              sizes=sorted((s for s in lineage_size_now.values() if s >= M_MIN), reverse=True),
                              cfrac=clustered_frac))

        for m in range(N):
            pl = prev_membership[m]
            nl = membership[m]
            if pl == nl:
                continue
            pl_size = prev_lineage_size.get(pl, 0) if pl != -1 else 0
            nl_size = lineage_size_now.get(nl, 0) if nl != -1 else 0
            if pl == -1:
                if nl_size >= M_MIN:
                    captures += 1
            elif nl == -1:
                if pl_size >= M_MIN:
                    escapes += 1
            else:
                if nl_size >= M_MIN:
                    if pl_size >= M_MIN and pl in alive_now:
                        exchanges += 1
                    elif pl_size < M_MIN:
                        captures += 1
                    elif pl_size >= M_MIN:
                        pass
                elif pl_size >= M_MIN:
                    escapes += 1

        prev_membership = membership
        prev_lineage_size = lineage_size_now

    ns = [s_['n'] for s_ in snapshots]
    ts = [s_['t'] for s_ in snapshots]
    w = PERSIST // SAMPLE_EVERY
    t_nuc = -1
    for k in range(len(snapshots) - w):
        if all(nn >= 1 for nn in ns[k:k + w + 1]):
            t_nuc = ts[k]
            break
    t_50 = next((s_['t'] for s_ in snapshots if s_['cfrac'] >= 0.5), -1)
    t_90 = next((s_['t'] for s_ in snapshots if s_['cfrac'] >= 0.9), -1)
    snap_tnuc = next((s_ for s_ in snapshots if s_['t'] >= max(t_50, 1)), snapshots[-1])
    snap_end = snapshots[-1]
    return dict(t_nuc=t_nuc, t_50=t_50, t_90=t_90,
                n_tnuc=snap_tnuc['n'], sizes_tnuc=snap_tnuc['sizes'],
                n_5000=snap_end['n'], sizes_5000=snap_end['sizes'],
                mergers=mergers, exchanges=exchanges,
                captures=captures, escapes=escapes)


def main():
    fingerprint = json.dumps({k: BASE[k] for k in sorted(BASE)}, sort_keys=True)
    rows = []
    t_start = time.time()
    for N in POPULATIONS:
        for seed in SEEDS:
            run_id = f'N{N}_s{seed}'
            t0 = time.time()
            r = run_one(N, seed)
            r.update(run_id=run_id, N=N, seed=seed)
            rows.append(r)
            print(f"{run_id}: t_nuc={r['t_nuc']:5d} · n@t_nuc={r['n_tnuc']:3d} · n@5000={r['n_5000']:3d} · "
                  f"mergers={r['mergers']:3d} · exchanges={r['exchanges']:3d} · "
                  f"sizes5000={r['sizes_5000'][:8]} · ({time.time()-t0:.0f}s)", flush=True)

    csv_path = os.path.join(OUT_DIR, 'nucleacion_NINDI.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        f.write(f'# NINDI nucleation battery · preset fingerprint: {fingerprint}\n')
        f.write(f'# link={LINK}*R_col · M_min={M_MIN} · persistence={PERSIST} ticks · '
                f'sampling every {SAMPLE_EVERY} · horizon {HORIZON} · seeds {SEEDS}\n')
        f.write('# t_50/t_90 = first tick where the clustered fraction C>=0.5/0.9 · literal t_nuc (>=1 M-component within a 200-tick window) — trivial at this density\n')
        f.write('run_id,N,seed,t_50,t_90,t_nucleacion,n_clusters_t50,sizes_t50,n_clusters_5000,sizes_5000,mergers,exchanges,captures,escapes\n')
        for r in rows:
            f.write(f"{r['run_id']},{r['N']},{r['seed']},{r['t_50']},{r['t_90']},{r['t_nuc']},"
                    f"{r['n_tnuc']},\"{';'.join(map(str, r['sizes_tnuc']))}\","
                    f"{r['n_5000']},\"{';'.join(map(str, r['sizes_5000']))}\","
                    f"{r['mergers']},{r['exchanges']},{r['captures']},{r['escapes']}\n")

    resumen = ['# NINDI nucleation battery — summary (means ± σ, 5 seeds per N)',
               f'preset (fingerprint): {fingerprint}',
               f'protocol: link={LINK}·R_col · M={M_MIN} ·· persistence={PERSIST} ticks · '
               f'sampled every {SAMPLE_EVERY} · horizon {HORIZON}',
               '',
               '| N | t_50 | t_90 | n@t_50 | n@5000 | mergers | exchanges | F/I ratio | captures | escapes |',
               '|---|---|---|---|---|---|---|---|---|---|']
    for N in POPULATIONS:
        rs = [r for r in rows if r['N'] == N]
        t5 = [r['t_50'] for r in rs if r['t_50'] > 0]
        t9 = [r['t_90'] for r in rs if r['t_90'] > 0]
        nt = [r['n_tnuc'] for r in rs]
        n5 = [r['n_5000'] for r in rs]
        fu = [r['mergers'] for r in rs]
        ix = [r['exchanges'] for r in rs]
        ca = [r['captures'] for r in rs]
        fg = [r['escapes'] for r in rs]
        ratio = (sum(fu) / sum(ix)) if sum(ix) else float('inf')
        resumen.append(f"| {N} | {np.mean(t5):.0f} ± {np.std(t5):.0f} | {np.mean(t9):.0f} ± {np.std(t9):.0f} | {np.mean(nt):.1f} ± {np.std(nt):.1f} | "
                       f"{np.mean(n5):.1f} ± {np.std(n5):.1f} | {np.mean(fu):.1f} ± {np.std(fu):.1f} | "
                       f"{np.mean(ix):.1f} ± {np.std(ix):.1f} | {ratio:.2f} | "
                       f"{np.mean(ca):.1f} ± {np.std(ca):.1f} | {np.mean(fg):.1f} ± {np.std(fg):.1f} |")
    with open(os.path.join(OUT_DIR, 'RESUMEN.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(resumen) + '\n')
    print(f'\nTotal runtime: {time.time()-t_start:.0f}s · CSV: {csv_path}')


if __name__ == '__main__':
    main()
