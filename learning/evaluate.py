"""Final comparison. Bank 900 is used here and nowhere else.

usage: python evaluate.py [number_of_rockets]
"""
import csv
import sys

from pdg_env import *

TEST_BANK = 900
LEVELS = (0.0, 1.0, 2.0, 3.0)          # 0: perfect engine, 1: nominal, 2-3: multiples


def timing(policy):
    x = torch.from_numpy(features(np.array([[14500, 100, 50, 250, -20, 5, -40, 1, 0, 0, 0, 0, 0, 0.0]])))
    layers = [m for m in policy if isinstance(m, nn.Linear)]
    w = np.concatenate([np.r_[m.weight.detach().numpy().ravel(), m.bias.detach().numpy()] for m in layers])
    dims = np.array([layers[0].in_features] + [m.out_features for m in layers], np.int32)
    y = np.zeros(3, np.float32)
    lib.policy_run.restype = C.c_double
    us = lib.policy_run(ptr(w), ptr(dims), len(layers), ptr(x.numpy()), ptr(y), 20000)
    assert np.abs(y - policy(x).detach().numpy()).max() < 1e-4       # C++ and PyTorch agree
    cold, warm = C.c_double(), C.c_double()
    lib.solver_timing(20, C.c_uint64(TEST_BANK), C.byref(cold), C.byref(warm))
    return us, cold.value, warm.value


def main(n=1000):
    ids = np.arange(n)
    rows = []

    def add(name, seed, level, s):
        d = describe(s)
        rows.append(dict(controller=name, seed=seed, level=level, n=n, ok=int(s[:, 1].sum()), **d,
                         vz_p95=round(float(np.quantile(s[:, 4], .95)), 2), xy_p95=round(float(np.quantile(s[:, 3], .95)), 2)))
        np.save(OUT / f'test-{name}-{seed}-{level:g}.npy', s)
        print(rows[-1], flush=True)

    nets = {}
    for name, folder in {'BC': 'bc', 'BC+PPO': 'ppo', 'PPO scratch': 'scratch',
                         'BC (no margin)': 'bcm0', 'BC (no margin)+PPO': 'ppom0'}.items():
        for f in sorted(OUT.glob(f'{folder}-[0-9]/best.pt')):
            net = mlp(NF, 3)
            net.load_state_dict(torch.load(f))
            nets[name, int(f.parent.name.split('-')[-1])] = net
    for level in LEVELS:
        for (name, seed), net in nets.items():
            add(name, seed, level, rollout(net, TEST_BANK, ids, level))
        for margin in (0.0, 0.1, 0.2):
            add(f'SCvx+PD {margin:.0%}', 0, level, baseline(TEST_BANK, ids, level, margin, 0.0))
    for level in LEVELS:
        add('SCvx replanning+PD 20%', 0, level, baseline(TEST_BANK, ids, level, 0.2, 2.0))
    with (OUT / 'summary.csv').open('w') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    if nets:
        us, cold, warm = timing(nets.get(('BC+PPO', 0)) or next(iter(nets.values())))
        print(f'one thread: network {us:.1f} us per command, SCvx first plan {cold:.0f} ms, replan {warm:.0f} ms')


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:]))
