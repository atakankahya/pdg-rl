"""Python side of env.cpp, plus the policy network. The other scripts import this file."""
import ctypes as C
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'out' / 'learning'
HOLD = 10                      # the network decides every 10 simulator steps = 20 Hz
DT = 0.005 * HOLD              # 0.05 s
TMAX = float(os.environ.get('PDG_TMAX', 25))   # s, flights longer than this count as failures
STEPS = int(round(TMAX / DT))
THREADS = os.cpu_count() or 8
GIMBAL = 12.0                  # deg, hard limit for every controller
TMIN, TFULL = 80e3, 250e3
STATS = ['landed', 'success', 'time', 'xy', 'vz', 'vxy', 'tilt', 'rate', 'fuel', 'planned']


def load():
    build = ROOT / os.environ.get('PDG_BUILD', 'build-release')
    frozen = (build / 'FROZEN').exists()                 # a long experiment is using this library
    if not frozen and not (build / 'CMakeCache.txt').exists():
        subprocess.run(['cmake', '-S', ROOT, '-B', build, '-DCMAKE_BUILD_TYPE=Release'], check=True,
                       stdout=subprocess.DEVNULL)
    if not frozen:
        subprocess.run(['cmake', '--build', build, '--target', 'pdg_env', '--parallel', '8'], check=True,
                       stdout=subprocess.DEVNULL)
    lib = C.CDLL(str(next(build.glob('libpdg_env.*'))))
    lib.env_create.restype = C.c_void_p
    lib.set_gimbal(C.c_double(GIMBAL))
    return lib


lib = load()


def ptr(a):
    return None if a is None else a.ctypes.data_as(C.c_void_p)


def arrays(ids, level):
    ids = np.ascontiguousarray(ids, np.int32)
    return ids, np.ascontiguousarray(np.broadcast_to(level, ids.shape), np.float64)


class Env:
    """n rockets that step together."""

    def __init__(self, n):
        self.n = n
        self.h = C.c_void_p(lib.env_create(n, THREADS))
        self.x = np.zeros((n, 14))
        self.plant = np.zeros((n, 5))
        self.stats = np.zeros((n, 10))
        self.done = np.zeros(n, np.uint8)

    def reset(self, seed, ids, level):
        ids, level = arrays(ids, level)
        assert len(ids) == self.n
        self.stats[:] = 0
        lib.env_reset(self.h, C.c_uint64(seed), ptr(ids), ptr(level), ptr(self.x), ptr(self.plant))
        return self.x.copy(), self.plant.copy()

    def step(self, u):
        u = np.ascontiguousarray(u, np.float64)
        lib.env_step(self.h, ptr(u), HOLD, C.c_double(TMAX), ptr(self.x), ptr(self.done), ptr(self.stats))
        return self.x.copy(), self.done.astype(bool)

    def __del__(self):
        lib.env_free(self.h)


def teacher_label(seed, ids, level, lengths, x, margin, period=1.5):
    ids, level = arrays(ids, level)
    n, T = x.shape[:2]
    x = np.ascontiguousarray(x, np.float64)
    lengths = np.ascontiguousarray(lengths, np.int32)
    u, ok = np.zeros((n, T, 3)), np.zeros((n, T), np.uint8)
    lib.teacher_label(n, T, C.c_uint64(seed), ptr(ids), ptr(level), ptr(lengths), ptr(x), HOLD,
                      C.c_double(margin), C.c_double(period), THREADS, ptr(u), ptr(ok))
    return u, ok.astype(bool)


def baseline(seed, ids, level, margin, period, hold=1, noise=0.0, log=False):
    ids, level = arrays(ids, level)
    n = len(ids)
    stats = np.zeros((n, 10))
    x = u = length = None
    if log:
        x, u, length = np.zeros((n, STEPS, 14)), np.zeros((n, STEPS, 3)), np.zeros(n, np.int32)
    lib.baseline(n, STEPS, C.c_uint64(seed), ptr(ids), ptr(level), C.c_double(margin), C.c_double(period), hold,
                 C.c_double(noise), C.c_double(TMAX), THREADS, ptr(stats), ptr(x), ptr(u), ptr(length))
    return (stats, x, u, length) if log else stats


# ---------------------------------------------------------------------------
# state -> network input, network output -> thrust
# ---------------------------------------------------------------------------
def features(x):
    """Only the 14 states go in: no clock, no plan, no reference trajectory.

    Position and velocity appear twice. The plain value matters at 500 m, the
    asinh value keeps 1 m and 0.5 m/s visible close to the ground.
    """
    m, r, v, q, w = x[:, :1], x[:, 1:4], x[:, 4:7], x[:, 7:11], x[:, 11:14]
    q = q * np.where(q[:, :1] < 0, -1.0, 1.0)                 # q and -q are the same attitude
    z = np.maximum(r[:, 2:], 0.0)
    down = np.maximum(-v[:, 2:], 0.0)
    need = down ** 2 / (2 * (z + 1.0)) / 9.81                 # deceleration needed to stop, in g
    return np.concatenate([(m - 14500) / 500, r / [150, 100, 250], v / [20, 10, 30],
                           np.arcsinh(r / 2) / 3, np.arcsinh(v) / 3, q[:, :1] * 10 - 9.5, q[:, 1:] * 5,
                           w * 5, np.minimum(need, 5.0)], 1).astype(np.float32)


NF = features(np.zeros((1, 14))).shape[1]
SINMAX = np.sin(np.radians(GIMBAL))


def to_thrust(a):
    """Action in [-1, 1]^3 (throttle, two nozzle directions) -> body thrust in N."""
    a = np.asarray(a, np.float64)
    mag = 0.5 * (TMIN + TFULL) + 0.5 * (TFULL - TMIN) * np.clip(a[:, 0], -1, 1)
    s = a[:, 1:3] * SINMAX
    norm = np.linalg.norm(s, axis=1, keepdims=True)
    s = s * np.minimum(1, SINMAX / np.maximum(norm, 1e-9))
    return mag[:, None] * np.concatenate([s, np.sqrt(1 - (s ** 2).sum(1, keepdims=True))], 1)


def to_action(u):
    mag = np.linalg.norm(u, axis=1)
    thr = (mag - 0.5 * (TMIN + TFULL)) / (0.5 * (TFULL - TMIN))
    return np.stack([thr, u[:, 0] / mag / SINMAX, u[:, 1] / mag / SINMAX], 1).astype(np.float32)


def mlp(nin, nout, width=256, scale=0.01):
    net = nn.Sequential(nn.Linear(nin, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                        nn.Linear(width, width), nn.SiLU(), nn.Linear(width, nout))
    with torch.no_grad():
        net[-1].weight *= scale
        net[-1].bias *= 0
    return net


def rollout(policy, seed, ids, level, log=False):
    """Fly the deterministic policy. No solver and no PD in the loop."""
    env = Env(len(ids))
    x, _ = env.reset(seed, ids, level)
    alive = np.ones(env.n, bool)
    length = np.zeros(env.n, np.int32)
    xs = np.zeros((env.n, STEPS, 14)) if log else None
    for k in range(STEPS):
        if log:
            xs[alive, k] = x[alive]
        length[alive] = k + 1
        with torch.no_grad():
            a = policy(torch.from_numpy(features(x))).numpy()
        x, done = env.step(to_thrust(a))
        alive &= ~done
        if not alive.any():
            break
    return (env.stats.copy(), xs, length) if log else env.stats.copy()


def describe(s):
    ok = s[:, 1] > 0
    landed = s[:, 0] > 0
    med = lambda j: float(np.median(s[landed, j])) if landed.any() else float('nan')
    return dict(success=round(float(100 * ok.mean()), 1), no_touchdown=int((~landed).sum()), xy=round(med(3), 2),
                vz=round(med(4), 2), vxy=round(med(5), 2), tilt=round(med(6), 2),
                fuel=round(float(s[ok, 8].mean()), 0) if ok.any() else None)
