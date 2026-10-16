import asyncio
import base64
import hashlib
import json
import os
import struct

import numpy as np
import torch

HTML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nindis_lab.html')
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
        return op, payload


async def send_ws(writer, op, payload):
    writer.write(encode_frame(op, payload))
    await writer.drain()


clients = {}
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
            page = HTML_PATH if os.path.exists(HTML_PATH) else os.path.join(here, 'nindis_lab_v5.html')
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
    try:
        await broadcast_state(sim)
        idle_probes = 0
        while True:
            try:
                op, payload = await ws.frame(timeout=20.0)
                idle_probes = 0
            except asyncio.TimeoutError:
                idle_probes += 1
                if idle_probes == 1:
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
                msg = json.loads(payload.decode('utf-8'))
                await handle_msg(sim, msg, writer)
    except (EOFError, ConnectionError, asyncio.IncompleteReadError):
        pass
    except Exception as e:
        print('conn error:', e)
    finally:
        clients.pop(writer, None)
        sender.cancel()
        try:
            writer.close()
        except Exception:
            pass


async def main():
    global sim
    sim = NindisSim()
    print(f'nindis server · device: {sim.dev}')
    if sim.dev.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(0))
    print(f'http://localhost:{PORT}  ·  v3 quórum: http://localhost:{PORT}/v3')
    asyncio.create_task(sim_loop(sim))
    server = await asyncio.start_server(handle_conn, HOST, PORT)
    async with server:
        await server.serve_forever()


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print('bye')
