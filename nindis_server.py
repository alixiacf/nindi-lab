import asyncio
import base64
import csv
import hashlib
import json
import os
import re
import struct

import numpy as np
import torch

HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nindis_lab_v5.html')
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
HOST = '0.0.0.0'
PORT = 8765
WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'
TAU = 2.0 * np.pi

LIVE_KEYS = {'L', 'Rint', 'Rcol', 'speed', 'Kth', 'Kv', 'Frep', 'dt', 'stepsPerFrame', 'invertForce',
             'quorum', 'Nc', 'delta', 'Rsense', 'mitGain', 'qForce', 'Kinj', 'injCount'}
INT_KEYS = {'N', 'stepsPerFrame', 'injCount'}

DEFAULTS = {
    'N': 100, 'L': 10.0, 'Rint': 2.0, 'Rcol': 0.4, 'speed': 1.2,
    'Kth': 1.3, 'Kv': 3.0, 'Frep': 4.0, 'dt': 0.04,
    'wMean': 1.0, 'wSpread': 0.25, 'stepsPerFrame': 2, 'invertForce': False,
    'quorum': False, 'Nc': 25.0, 'delta': 4.0, 'Rsense': 0.5, 'mitGain': 1.5, 'qForce': 8.0,
    'Kinj': 0.8, 'injCount': 20
}


class NindisSim:
    def __init__(self, params=None, seed=42):
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.p = dict(DEFAULTS)
        if params:
            self.p.update(params)
        self.reinit(seed)

    def reinit(self, seed=42):
        p = self.p
        self.seed = int(seed)
        torch.manual_seed(self.seed)
        N = int(p['N'])
        L = float(p['L'])
        self.N = N
        dev = self.dev
        self.pos = (torch.rand(N, 2, device=dev) * 2 - 1) * (L / 3.0)
        self.headings = (torch.rand(N, device=dev) * 2 - 1) * torch.pi
        self.vel = torch.stack([p['speed'] * torch.cos(self.headings),
                                p['speed'] * torch.sin(self.headings)], dim=1)
        self.omega = p['wMean'] + p['wSpread'] * torch.randn(N, device=dev)
        self.theta = torch.rand(N, device=dev) * TAU
        self.last_dth = torch.zeros(N, device=dev)
        self.last_dphi = torch.zeros(N, device=dev)
        self.last_nc = torch.ones(N, device=dev)
        self.tick = 0
        self.R = 0.0
        self.psi = 0.0
        self.matDist = torch.zeros(N, N, device=dev)
        self.matMask = torch.zeros(N, N, device=dev)
        self.matSin = torch.zeros(N, N, device=dev)
        self.matKern = torch.zeros(N, N, device=dev)
        self.chi = torch.zeros(N, device=dev)
        self.dens = torch.zeros(N, device=dev)
        self.macro_enabled = bool(self.p.get('macro', True))
        self.macro_rows = []
        self.macro_sizes = []
        self.events = []            # telemetria: log de eventos (capturas/trasvases/devoramientos/contactos)
        self.cluster_snaps = []     # telemetria: snapshots por cluster cada 25 ticks
        self._open_eps = {}         # telemetria: episodios de contacto abiertos (particula, linaje)
        self._prev_psi_by_lid = {}  # telemetria: fase colectiva por linaje del tick anterior
        self.ev_capt = self.ev_esc = self.ev_merg = self.ev_exch = 0
        self._prev_membership = None
        self._prev_lineage_size = {}
        self._prev_centroids = {}
        self._next_lineage = 0
        n_inj = min(int(p['injCount']), N)
        self.inj_idx = torch.arange(n_inj, device=dev)
        self.omega0 = self.omega.clone()
        self.inj_restore = None

    def inject(self, kind, x1=0, x2=0, trial_len=120):
        if self.inj_idx.numel() == 0:
            return
        p = self.p
        w_mean = float(p['wMean'])
        idx = self.inj_idx
        k = torch.arange(idx.numel(), device=self.dev, dtype=torch.float32)
        self.omega0 = self.omega.clone()
        if kind == 'fam':
            self.omega[idx] = w_mean
            self.theta[idx] = self.psi
        elif kind == 'anom':
            gen = torch.Generator(device=self.dev).manual_seed(int(self.tick) * 31 + 7)
            self.omega[idx] = w_mean + (torch.rand(idx.numel(), device=self.dev, generator=gen) * 2 - 1) * 5.0
            self.theta[idx] = torch.rand(idx.numel(), device=self.dev, generator=gen) * TAU
        elif kind == 'xor':
            half = idx.numel() // 2
            x1 = float(x1); x2 = float(x2)
            om = torch.where(k < half,
                             torch.full_like(k, w_mean + (0.9 if x1 else -0.9)),
                             torch.full_like(k, w_mean + (0.9 if x2 else -0.9)))
            self.omega[idx] = om
            th = torch.where(k < half,
                             torch.full_like(k, self.psi + (torch.pi/3 if x1 else -torch.pi/3)),
                             torch.full_like(k, self.psi + (torch.pi/3 if x2 else -torch.pi/3)))
            self.theta[idx] = th
        self.inj_restore = self.tick + max(1, int(trial_len))

    def step(self):
        p = self.p
        L = float(p['L'])
        N = self.N
        dev = self.dev
        diff = self.pos[:, None, :] - self.pos[None, :, :]
        diff = diff - L * torch.round(diff / L)
        dist = diff.norm(dim=-1)
        eye = torch.eye(N, dtype=torch.bool, device=dev)
        sinm = torch.sin(self.theta[None, :] - self.theta[:, None])
        maskN = (dist < float(p['Rint'])) & ~eye
        nc = maskN.sum(1).clamp(min=1).float()
        sum_sin = (sinm * maskN).sum(1)
        dth = self.omega + float(p['Kth']) * sum_sin / nc
        dphi = float(p['Kv']) * sum_sin / nc
        if float(p['Kinj']) > 0 and self.inj_idx.numel() > 1:
            sinj = sinm[self.inj_idx][:, self.inj_idx]
            dth = dth.clone()
            dth[self.inj_idx] += float(p['Kinj']) * sinj.sum(1) / (self.inj_idx.numel() - 1)
        self.theta = torch.remainder(self.theta + dth * float(p['dt']), TAU)
        self.headings = self.headings + dphi * float(p['dt'])
        maskC = (dist < float(p['Rcol'])) & ~eye
        if p['quorum']:
            rs = max(float(p['Rsense']), 1e-6)
            kern = torch.exp(-0.5 * (dist / rs) ** 2).masked_fill(eye, 0.0)
            density = kern.sum(1)
            chi = torch.tanh((density - float(p['Nc'])) / max(float(p['delta']), 1e-6))
            chiP = chi.clamp(min=0.0)
            chiN = (-chi).clamp(min=0.0)
            sgn = torch.sign(sinm)
            mit_prof = torch.where(maskC, (float(p['Rcol']) - dist).clamp(min=0.0), torch.zeros_like(dist))
            attr_prof = torch.where(dist < float(p['Rint']), kern, torch.zeros_like(kern))
            f = float(p['qForce']) * (-chiN[:, None] * attr_prof
                                      - float(p['mitGain']) * chiP[:, None] * sgn * mit_prof)
            rep = (diff * f[..., None]).sum(1)
            self.chi = chi
            self.dens = density
            self.matKern = kern
        else:
            f = torch.where(maskC, (float(p['Rcol']) - dist) / (dist + 1e-5), torch.zeros_like(dist))
            f = f * float(p['Frep']) * (-1.0 if p['invertForce'] else 1.0)
            rep = (diff * f[..., None]).sum(1)
            self.chi = torch.zeros(N, device=dev)
            self.dens = torch.zeros(N, device=dev)
            self.matKern = torch.zeros(N, N, device=dev)
        v = torch.stack([float(p['speed']) * torch.cos(self.headings),
                         float(p['speed']) * torch.sin(self.headings)], dim=1) + rep
        self.last_rep = rep.detach()          # telemetria (3.3): fuerza de repulsion neta por particula
        n = v.norm(dim=1)
        scale = torch.where(n < 1e-4, torch.zeros_like(n), float(p['speed']) / n.clamp(min=1e-12))
        self.vel = v * scale[:, None]
        self.pos = torch.remainder(self.pos + self.vel * float(p['dt']) + L / 2.0, L) - L / 2.0
        self.matDist = dist
        self.matMask = maskN.float()
        self.matSin = sinm
        self.last_dth = dth
        self.last_dphi = dphi
        self.last_nc = nc
        self.tick += 1
        if self.inj_restore is not None and self.tick >= self.inj_restore:
            self.omega[self.inj_idx] = self.omega0[self.inj_idx]
            self.inj_restore = None
        cs = torch.cos(self.theta).sum()
        sn = torch.sin(self.theta).sum()
        self.R = float(torch.hypot(cs, sn)) / N
        self.psi = float(torch.atan2(sn, cs))
        if self.macro_enabled:
            self.macro_tick()

    def macro_tick(self):
        import numpy as _np
        L = float(self.p['L'])
        link = 1.25 * float(self.p['Rcol'])
        M = 3
        N = self.N
        d = self.matDist.detach().cpu().numpy()
        th = self.theta.detach().cpu().numpy()
        pos_np = self.pos.detach().cpu().numpy()

        def angdiff(a, b):
            return float((float(a) - float(b) + _np.pi) % TAU - _np.pi)

        parent = list(range(N))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        idx = _np.arange(N)
        for i in range(N):
            for j in _np.where((d[i] < link) & (idx != i))[0]:
                a, b = find(i), find(j)
                if a != b:
                    parent[b] = a
        groups = {}
        for i in range(N):
            groups.setdefault(find(i), []).append(i)

        membership = _np.full(N, -1, dtype=_np.int64)
        psi_c = {}
        size_now = {}
        rcs = []
        for ci, members in groups.items():
            zs = _np.exp(1j * th[members])
            psi_c[ci] = float(_np.angle(zs.mean()))
            size_now[ci] = len(members)
            for m in members:
                membership[m] = ci
            if len(members) >= M:
                rcs.append(float(_np.abs(zs.mean())))

        lineage_size_now = {}
        cents = {}
        drifts = []
        psi_by_lid = {}
        members_by_lid = {}
        prev_mem = self._prev_membership if self._prev_membership is not None else _np.full(N, -1, dtype=_np.int64)
        overlaps_per_comp = []
        for members in groups.values():
            overlaps = {}
            for m in members:
                pl = prev_mem[m]
                if pl != -1:
                    overlaps[pl] = overlaps.get(pl, 0) + 1
            overlaps_per_comp.append(overlaps)
        ranked = sorted(((pl, ci, cnt) for ci, ov in enumerate(overlaps_per_comp)
                         for (pl, cnt) in ov.items()), key=lambda kv: -kv[2])
        comp_lid = {}
        used_prev = set()
        psi_vals = list(psi_c.values())          # mismo orden que groups.values()
        for pl, ci, _cnt in ranked:
            if pl in used_prev or ci in comp_lid:
                continue
            comp_lid[ci] = pl
            used_prev.add(pl)
        for ci, members in enumerate(groups and list(groups.values())):
            overlaps = overlaps_per_comp[ci]
            if ci in comp_lid:
                lid = comp_lid[ci]
            else:
                lid = self._next_lineage
                self._next_lineage += 1
            psi_by_lid[lid] = psi_vals[ci]       # telemetria: fase colectiva por linaje
            members_by_lid[lid] = members
            nindi_hits = len({pl for pl in overlaps if self._prev_lineage_size.get(pl, 0) >= M})
            if nindi_hits >= 2:
                self.ev_merg += nindi_hits - 1
            for m in members:
                membership[m] = lid
            lineage_size_now[lid] = len(members)
            if len(members) >= M:
                ref = members[0]
                rel = pos_np[members] - pos_np[ref]
                rel -= L * _np.round(rel / L)
                c = rel.mean(axis=0) + pos_np[ref]
                pc = self._prev_centroids.get(lid)
                if pc is not None:
                    dd = c - pc
                    dd -= L * _np.round(dd / L)
                    drifts.append(float(_np.hypot(dd[0], dd[1])))
                cents[lid] = c

        for m in range(N):
            pl = prev_mem[m]
            nl = membership[m]
            if pl == nl:
                continue
            ps = self._prev_lineage_size.get(pl, 0) if pl != -1 else 0
            nsz = lineage_size_now.get(nl, 0) if nl != -1 else 0
            if ps == -1:
                ps = 0
            if nl == -1:
                nsz = 0
            if pl == -1:
                if nsz >= M:
                    self.ev_capt += 1
            elif nl == -1:
                if ps >= M:
                    self.ev_esc += 1
            else:
                if ps >= M and nsz >= M and pl in lineage_size_now:
                    self.ev_exch += 1
                elif ps < M and nsz >= M:
                    self.ev_capt += 1
                elif ps >= M and nsz < M:
                    self.ev_esc += 1

        # ---------- telemetria 3.2 · eventos de transicion clasificados ----------
        trans = {}
        for m in range(N):
            pl = prev_mem[m]
            nl = membership[m]
            if pl != nl:
                trans.setdefault((pl, nl), []).append(m)
        for (pl, nl), parts in sorted(trans.items(), key=lambda kv: (kv[0][0] if kv[0][0] != -1 else 10**9, kv[0][1])):
            k = len(parts)
            psi_dest = psi_by_lid.get(nl)
            psi_src = self._prev_psi_by_lid.get(pl)
            if pl == -1:
                etipo = 'capture_lone'
            elif nl == -1:
                etipo = 'escape'
            elif k == 1:
                etipo = 'transfer_1'          # trasvase unitario: 1 particula A->B
            else:
                etipo = 'group_absorption'    # devoramiento: >=2 particulas (mini-NINDI) A->B
            d_psis = ''
            if etipo == 'group_absorption' and psi_src is not None and psi_dest is not None:
                d_psis = angdiff(psi_src, psi_dest)   # valvula MACRO: psi_A vs psi_B al absorber
            for m in parts:
                th_m = float(th[m])
                self.events.append({
                    'tick': self.tick, 'event': etipo, 'particle': int(m), 'k': k,
                    'from_lid': int(pl) if pl != -1 else '', 'to_lid': int(nl) if nl != -1 else '',
                    'from_size': int(self._prev_lineage_size.get(pl, 0)) if pl != -1 else 0,
                    'to_size': int(lineage_size_now.get(nl, 0)) if nl != -1 else 0,
                    'dtheta_dest': angdiff(th_m, psi_dest) if psi_dest is not None else '',
                    'dtheta_src': angdiff(th_m, psi_src) if psi_src is not None else '',
                    'dtheta_psis': d_psis,
                })

        # ---------- telemetria 3.2 · episodios de eco nomada<->NINDI (valvula de fase) ----------
        # Fisica: link = 1.25*Rcol > Rcol => un nomade nunca toca (Rcol) un NINDI sin ser ya
        # parte de el. La valvula opera en la zona de eco (Rint), donde el acoplo Kuramoto
        # engancha (o no) antes de la asimilacion. Entrada: d < Rint · salida: d > 1.25*Rint.
        Rint = float(self.p['Rint'])
        nindis = [lid for lid, sz in lineage_size_now.items() if sz >= M]
        nomads = [m for m in range(N) if lineage_size_now.get(membership[m], 0) < M]
        for p in nomads:
            for lid in nindis:
                dmin = float(_np.min(d[p, members_by_lid[lid]]))
                if dmin < Rint:
                    key = (p, lid)
                    if key not in self._open_eps:
                        self._open_eps[key] = {
                            'tick0': self.tick, 'dist0': dmin,
                            'dtheta0': angdiff(float(th[p]), psi_by_lid.get(lid)),
                        }
                    self._open_eps[key]['dist_last'] = dmin
        for key in list(self._open_eps.keys()):
            p, lid = key
            if membership[p] == lid:
                outcome = 'assimilated'
            elif lid not in members_by_lid:
                outcome = 'dissolved'
            elif p in nomads:
                if float(_np.min(d[p, members_by_lid[lid]])) > 1.25 * Rint:
                    outcome = 'bounced'       # salio de la zona de eco sin asimilarse
                else:
                    continue                  # episodio sigue abierto
            else:
                outcome = 'bounced'           # capturado por otro linaje entre tanto
            ep = self._open_eps.pop(key)
            self.events.append({
                'tick': self.tick, 'event': 'echo_' + outcome, 'particle': int(p), 'k': 1,
                'from_lid': '', 'to_lid': int(lid), 'from_size': 0,
                'to_size': int(lineage_size_now.get(lid, 0)),
                'dtheta_dest': ep['dtheta0'], 'dist0': ep['dist0'],
                'dwell': self.tick - ep['tick0'],
            })

        # ---------- telemetria 3.3/3.4 · snapshot de clusters cada 25 ticks ----------
        if self.tick % 25 == 0:
            vel_np = self.vel.detach().cpu().numpy()
            frep_np = self.last_rep.detach().cpu().numpy()
            for lid in nindis:
                mem_l = members_by_lid[lid]
                ref = mem_l[0]
                rel = pos_np[mem_l] - pos_np[ref]
                rel -= L * _np.round(rel / L)
                c = rel.mean(axis=0) + pos_np[ref]
                rad = _np.hypot(rel[:, 0], rel[:, 1])
                rhat = rel / (rad[:, None] + 1e-9)
                vnorm = _np.linalg.norm(vel_np[mem_l], axis=1) + 1e-9
                fnorm = _np.linalg.norm(frep_np[mem_l], axis=1) + 1e-9
                vrad = (vel_np[mem_l] * rhat).sum(1) / vnorm      # cos(v, r̂) · anclaje radial
                frad = (frep_np[mem_l] * rhat).sum(1) / fnorm     # cos(F_rep, r̂) · empuje perimetral
                perim = rad >= 0.7 * rad.max()
                Rc = float(_np.abs(_np.exp(1j * th[mem_l]).mean()))
                self.cluster_snaps.append({
                    'tick': self.tick, 'lid': int(lid), 'size': len(mem_l),
                    'psi': psi_by_lid.get(lid),
                    'cx': float(c[0]), 'cy': float(c[1]),
                    'mean_r': float(rad.mean()), 'max_r': float(rad.max()), 'Rc': Rc,
                    'a_rad_vel_perim': float(vrad[perim].mean()) if perim.any() else 0.0,
                    'a_rad_vel_global': float(vrad.mean()),
                    'a_rad_frep_perim': float(frad[perim].mean()) if perim.any() else 0.0,
                    'a_rad_frep_global': float(frad.mean()),
                    'n_perim': int(perim.sum()),
                })

        sizes = [s for s in lineage_size_now.values() if s >= M]
        C = sum(sizes) / N
        mean_drift = float(_np.mean(drifts)) if drifts else 0.0
        self.macro_sizes.append(sorted(sizes, reverse=True))
        self.macro_rows.append((self.tick, self.R, self.psi, C, sum(sizes), len(sizes),
                                max(sizes) if sizes else 0,
                                float(_np.mean(sizes)) if sizes else 0.0,
                                float(_np.mean(rcs)) if rcs else 0.0,
                                self.ev_capt, self.ev_esc, self.ev_merg, self.ev_exch,
                                mean_drift))
        self._prev_membership = membership
        self._prev_lineage_size = lineage_size_now
        self._prev_centroids = cents
        self._prev_psi_by_lid = psi_by_lid

    def summary_txt(self, tag):
        fname = f'nindis_exp_{tag}_resumen.txt'
        if not self.macro_rows:
            return fname, (f'# NINDI run summary · N={self.N} · seed={self.seed} · '
                           f'(sin datos: 0 ticks integrados desde el ultimo reinit)')
        fp = json.dumps({k: self.p[k] for k in sorted(self.p)}, sort_keys=True)
        lines = [f'# NINDI run summary · N={self.N} · seed={self.seed} · fingerprint: {fp}']

        def line_at(label, idx):
            r = self.macro_rows[idx]
            sz = self.macro_sizes[idx]
            return (f"N={self.N} | {label} | tick={r[0]} | NINDIs={int(r[5])} | "
                    f"sizes={'-'.join(map(str, sz))} | C={r[3]:.3f} | Rc={r[8]:.3f} | "
                    f"capt={int(r[9])} esc={int(r[10])} merg={int(r[11])} exch={int(r[12])} | drift={r[13]:.4f}")

        pts = []
        t_c1 = next((i for i, r in enumerate(self.macro_rows) if r[3] >= 0.9999), None)
        if t_c1 is not None:
            pts.append(('integracion (C=1: solo NINDIs, cero particulas sueltas)', t_c1))
        last = self.macro_rows[-1][0]
        for cp in (5000, 10000):
            if cp <= last:
                pts.append((f't={cp}', min(range(len(self.macro_rows)), key=lambda i: abs(self.macro_rows[i][0] - cp))))
        pts.append(('final', len(self.macro_rows) - 1))
        seen = set()
        for label, idx in pts:
            if idx in seen:
                continue
            seen.add(idx)
            lines.append(line_at(label, idx))
        return fname, '\n'.join(lines)

    def macro_csv(self):
        fp = json.dumps({k: self.p[k] for k in sorted(self.p)}, sort_keys=True)
        hdr = (f'# NINDI macro series · preset fingerprint: {fp}\n'
               f'# seed={self.seed} · dt={self.p["dt"]} (Euler-Cromer, 25 ticks/s) · N={self.N} · L={self.p["L"]}\n'
               f'# link=1.25*R_col · M=3 · event counters cumulative since run start\n'
               'tick,R,psi,C_coacervated,N_clustered,n_clusters,max_size,mean_size,mean_Rc,captures,escapes,mergers,exchanges,mean_drift\n')
        lines = [hdr]
        for r in self.macro_rows:
            lines.append(','.join(f'{x:.6g}' if isinstance(x, float) else str(x) for x in r))
        fname = f'nindis_macro_N{self.N}_seed{self.seed}_t{self.tick}.csv'
        return fname, '\n'.join(lines)

    def meta(self):
        return {
            'type': 'state',
            'device': str(self.dev),
            'N': self.N,
            'tick': self.tick,
            'R': self.R,
            'psi': self.psi,
            'theta': self.theta.cpu().tolist(),
            'omega': self.omega.cpu().tolist(),
            'headings': self.headings.cpu().tolist(),
            'dth': self.last_dth.cpu().tolist(),
            'dphi': self.last_dphi.cpu().tolist(),
            'nc': self.last_nc.cpu().tolist(),
            'chi': self.chi.cpu().tolist(),
            'dens': self.dens.cpu().tolist(),
        }

    def binary(self):
        N = self.N
        pos = self.pos.detach().cpu().numpy().ravel().astype(np.float32)
        vel = self.vel.detach().cpu().numpy().ravel().astype(np.float32)
        dist = self.matDist.detach().cpu().numpy().ravel().astype(np.float32)
        mask = self.matMask.detach().cpu().numpy().ravel().astype(np.float32)
        sinm = self.matSin.detach().cpu().numpy().ravel().astype(np.float32)
        kern = self.matKern.detach().cpu().numpy().ravel().astype(np.float32)
        return np.concatenate([pos, vel, dist, mask, sinm, kern]).tobytes()


def write_telemetry(sim, tag):
    """Escribe el event log (3.2) y los snapshots de clusters (3.3/3.4) del run actual."""
    try:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        if sim.events:
            fields = []
            for r in sim.events:
                for k in r:
                    if k not in fields:
                        fields.append(k)
            ev_f = f'nindis_exp_{tag}_eventos.csv'
            with open(os.path.join(RESULTS_DIR, ev_f), 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=fields, restval='')
                w.writeheader()
                w.writerows(sim.events)
            print(f'[export] results/{ev_f} · {len(sim.events)} eventos', flush=True)
        if sim.cluster_snaps:
            fields = []
            for r in sim.cluster_snaps:
                for k in r:
                    if k not in fields:
                        fields.append(k)
            cl_f = f'nindis_exp_{tag}_clusters.csv'
            with open(os.path.join(RESULTS_DIR, cl_f), 'w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=fields, restval='')
                w.writeheader()
                w.writerows(sim.cluster_snaps)
            print(f'[export] results/{cl_f} · {len(sim.cluster_snaps)} snapshots', flush=True)
    except Exception as e:
        print('[warn] telemetry write failed:', e, flush=True)


def save_results(fname, data):
    fname = re.sub(r'[^A-Za-z0-9._-]', '_', os.path.basename(fname or 'export.csv'))
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, fname)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(data)
    print(f'[export] results/{fname} · {len(data)} bytes', flush=True)
    return fname


def encode_frame(op, payload):
    n = len(payload)
    if n < 126:
        header = struct.pack('!BB', 0x80 | op, n)
    elif n < 65536:
        header = struct.pack('!BBH', 0x80 | op, 126, n)
    else:
        header = struct.pack('!BBQ', 0x80 | op, 127, n)
    return header + payload


def mask_payload(mask, payload):
    return bytes(b ^ mask[i % 4] for i, b in enumerate(payload))


class WSReader:
    def __init__(self, reader):
        self.reader = reader
        self.buf = bytearray()
        self.pong_seen = False

    async def _fill(self, timeout=None):
        if timeout is not None:
            chunk = await asyncio.wait_for(self.reader.read(65536), timeout=timeout)
        else:
            chunk = await self.reader.read(65536)
        if not chunk:
            raise EOFError
        self.buf.extend(chunk)

    async def frame(self, timeout=None):
        while len(self.buf) < 2:
            await self._fill(timeout)
        b0 = self.buf[0]
        op = b0 & 0x0F
        fin = bool(b0 & 0x80)
        masked = bool(self.buf[1] & 0x80)
        ln = self.buf[1] & 0x7F
        off = 2
        if ln == 126:
            while len(self.buf) < 4:
                await self._fill(timeout)
            ln = struct.unpack('>H', bytes(self.buf[2:4]))[0]
            off = 4
        elif ln == 127:
            while len(self.buf) < 10:
                await self._fill(timeout)
            ln = struct.unpack('>Q', bytes(self.buf[2:10]))[0]
            off = 10
        need = off + (4 if masked else 0) + ln
        while len(self.buf) < need:
            await self._fill(timeout)
        payload = bytes(self.buf[off + (4 if masked else 0):need])
        if masked:
            key = bytes(self.buf[off:off + 4])
            payload = mask_payload(key, payload)
        del self.buf[:need]
        return op, fin, payload

    async def message(self, timeout=None):
        """Lee un mensaje ws completo reensamblando fragmentos (RFC 6455, op 0x0).
        Los navegadores modernos trocean los envios grandes en varios frames."""
        op_first = None
        parts = []
        while True:
            op, fin, payload = await self.frame(timeout)
            if op == 0x8:
                return 0x8, b''
            if op == 0x9:
                return 0x9, payload
            if op == 0xA:
                self.pong_seen = True
                continue
            if op in (0x1, 0x2):
                if op_first is None:
                    op_first = op
                    parts = [payload]
                else:
                    parts.append(payload)
            elif op == 0x0:
                parts.append(payload)
            if fin:
                return (op_first if op_first is not None else op), b''.join(parts)


async def send_ws(writer, op, payload):
    writer.write(encode_frame(op, payload))
    await writer.drain()


def queue_ack(writer, obj):
    """Encola un mensaje corto (ack) en la cola del cliente: nunca bloquea el
    bucle lector ni se mezcla con los broadcasts del emisor."""
    q = clients.get(writer)
    if q is None:
        return
    try:
        q.put_nowait((0x1, json.dumps(obj).encode('utf-8')))
    except asyncio.QueueFull:
        print('[warn] cola llena · ack descartado', flush=True)

clients = {}
csv_rx = {}
state = {'playing': True}
sim = None


async def client_sender(writer, q):
    try:
        while True:
            item = await q.get()
            if item is None:
                break
            op, payload = item
            writer.write(encode_frame(op, payload))
            await writer.drain()
    except Exception:
        pass
    finally:
        clients.pop(writer, None)
        try:
            writer.close()
        except Exception:
            pass


async def broadcast_state(sim):
    if not clients:
        return
    meta = json.dumps(sim.meta()).encode()
    blob = sim.binary()
    for w, q in list(clients.items()):
        try:
            q.put_nowait((0x1, meta))
            q.put_nowait((0x2, blob))
        except asyncio.QueueFull:
            print('cliente lento/muerto podado (cola llena)')
            q.put_nowait(None)


async def sim_loop(sim):
    while True:
        if state['playing'] and clients:
            n = max(1, int(sim.p['stepsPerFrame']))
            for _ in range(n):
                sim.step()
            await broadcast_state(sim)
        await asyncio.sleep(1.0 / 60.0)


async def handle_msg(sim, msg, writer):
    t = msg.get('type')
    if t == 'params':
        for k, v in msg.get('params', {}).items():
            if k in LIVE_KEYS:
                sim.p[k] = int(v) if k in INT_KEYS else v
    elif t == 'reinit':
        for k, v in msg.get('params', {}).items():
            sim.p[k] = int(v) if k in INT_KEYS else v
        sim.reinit(msg.get('seed', sim.seed))
        print(f"[reinit] N={sim.N} seed={sim.seed} · tick a 0", flush=True)
        await broadcast_state(sim)
    elif t == 'set':
        state['playing'] = bool(msg.get('playing', True))
    elif t == 'step':
        n = max(1, int(msg.get('n', 1)))
        for _ in range(n):
            sim.step()
        await broadcast_state(sim)
    elif t == 'inject':
        sim.inject(msg.get('kind', 'fam'), msg.get('x1', 0), msg.get('x2', 0), msg.get('trialLen', 120))
        await broadcast_state(sim)
    elif t == 'export_summary':
        fname, data = sim.summary_txt(msg.get('tag', f'N{sim.N}_s{sim.seed}'))
        print(f'--- run summary ({fname}):', flush=True)
        print(data, flush=True)
        save_results(fname, data)
        write_telemetry(sim, msg.get('tag', f'N{sim.N}_s{sim.seed}'))
        queue_ack(writer, dict(type='export_ok', filename=fname))
    elif t == 'export_macro':
        fname, data = sim.macro_csv()
        if msg.get('tag'):
            fname = f"nindis_exp_{msg['tag']}_series.csv"
        save_results(fname, data)
        queue_ack(writer, dict(type='export_ok', filename=fname))
    elif t == 'save_csv':
        fname = msg.get('filename', 'nindis_matrices.csv')
        entry = csv_rx.setdefault(writer, {}).setdefault(fname, {'total': 1, 'parts': []})
        entry['total'] = max(1, int(msg.get('total', 1)))
        entry['parts'].append(str(msg.get('data', '')))
        if len(entry['parts']) >= entry['total']:
            save_results(fname, ''.join(entry['parts']))
            csv_rx[writer].pop(fname, None)
            queue_ack(writer, dict(type='export_ok', filename=fname))


async def handle_conn(reader, writer):
    try:
        head = await reader.readuntil(b'\r\n\r\n')
    except Exception:
        writer.close()
        return
    text = head.decode('latin1', 'replace')
    if 'upgrade: websocket' not in text.lower():
        path = text.split(' ')[1] if ' ' in text else '/'
        here = os.path.dirname(HTML_PATH)
        if path.startswith('/v5'):
            page = os.path.join(here, 'nindis_lab_v5.html')
        elif path.startswith('/v4'):
            page = os.path.join(here, 'nindis_lab_v4.html')
        elif path.startswith('/v3'):
            page = os.path.join(here, 'nindis_lab_v3.html')
        else:
            page = HTML_PATH
        try:
            body = open(page, 'rb').read()
            writer.write(b'HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n'
                         b'Content-Length: ' + str(len(body)).encode() + b'\r\nConnection: close\r\n\r\n' + body)
            await writer.drain()
        except Exception:
            pass
        writer.close()
        return
    key = ''
    for line in text.split('\r\n'):
        if line.lower().startswith('sec-websocket-key:'):
            key = line.split(':', 1)[1].strip()
    accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
    writer.write(b'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n'
                 b'Connection: Upgrade\r\nSec-WebSocket-Accept: ' + accept.encode() + b'\r\n\r\n')
    await writer.drain()
    q = asyncio.Queue(maxsize=8)
    clients[writer] = q
    sender = asyncio.create_task(client_sender(writer, q))
    ws = WSReader(reader)
    print(f'[+] conexion WS desde {writer.get_extra_info("peername")} · clientes activos: {len(clients)}', flush=True)
    try:
        await broadcast_state(sim)
        idle_probes = 0
        while True:
            try:
                op, payload = await ws.message(timeout=20.0)
                idle_probes = 0
            except asyncio.TimeoutError:
                idle_probes += 1
                if idle_probes == 1 or ws.pong_seen:
                    if ws.pong_seen:
                        ws.pong_seen = False      # el cliente contesto el ping: vivo
                        idle_probes = 1
                    writer.write(encode_frame(0x9, b'ka'))
                    try:
                        await asyncio.wait_for(writer.drain(), timeout=1.0)
                        continue
                    except Exception:
                        break
                print('cliente sin respuesta (socket muerto), cerrando')
                break
            if op == 0x8:
                break
            if op == 0x9:
                await send_ws(writer, 0xA, payload)
            elif op == 0x1:
                try:
                    msg = json.loads(payload.decode('utf-8'))
                except Exception as e:
                    print(f'[warn] mensaje json invalido, ignorado ({e})', flush=True)
                    continue
                await handle_msg(sim, msg, writer)
    except (EOFError, ConnectionError, asyncio.IncompleteReadError):
        pass
    except Exception as e:
        print('conn error:', e)
    finally:
        clients.pop(writer, None)
        csv_rx.pop(writer, None)
        sender.cancel()
        print(f'[-] conexion cerrada · clientes activos: {len(clients)}', flush=True)
        try:
            writer.close()
        except Exception:
            pass


async def main():
    global sim
    os.makedirs(RESULTS_DIR, exist_ok=True)
    sim = NindisSim()
    print(f'nindis server · device: {sim.dev}')
    if sim.dev.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(0))
    print(f'NINDI Lab v5 → http://localhost:{PORT}   (también /v5 · legacy: /v3 /v4)')
    print(f'resultados: {RESULTS_DIR}', flush=True)
    asyncio.create_task(sim_loop(sim))
    server = await asyncio.start_server(handle_conn, HOST, PORT)
    async with server:
        await server.serve_forever()


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print('bye')
