"""Final test of the robustness experiments on bank 900, which no training or checkpoint choice has used.

One difficulty at a time: sensors, starting tilt, air. Writes out/learning/robust.csv.
usage: python evaluate_robust.py [part of the experiment name, default: all] [number_of_rockets]
"""
import csv
import sys
from pdg_env import *

BANK = 900
BASE = dict(engine=1.0, sensors=1, scale=1.0, tilt=2.0, air=0, wind=0.0)
CASES = [('sensors', 'true state', dict(sensors=0)), ('sensors', 'sensors 1x', {}), ('sensors', 'sensors 1x, engine 2x', dict(engine=2.0)),
         ('sensors', 'sensors 2x', dict(scale=2.0)), ('sensors', 'sensors 4x', dict(scale=4.0)), ('sensors', 'IMU alone', dict(sensors=2)),
         *[('tilt', f'tilt 0-{t} deg', dict(tilt=float(t))) for t in (2, 10, 20, 30, 45)],
         ('air', 'no air', {}), ('air', 'still air', dict(air=1)), ('air', 'ordinary wind', dict(air=1, wind=4.0)),
         ('air', 'strong wind', dict(air=1, wind=8.0))]
NETWORKS = {'sensors': ['bc', 'ppo', 'scratch'], 'tilt': ['bc', 'ppo', 'ppotilt', 'scratch'], 'air': ['ppo', 'ppotilt', 'bcair', 'ppoair']}


def conditions(engine, sensors, scale, tilt, air, wind):
    lib.set_start_tilt(C.c_double(tilt))
    lib.set_air(air, C.c_double(wind))


def fly(policy, n, case):
    conditions(**case)
    env = Env(n)
    lib.env_sensors(env.h, case['sensors'], C.c_double(case['scale']))
    x, _ = env.reset(BANK, np.arange(n), case['engine'])
    y, alive = np.zeros((n, 14)), np.ones(n, bool)
    while alive.any():
        lib.env_estimate(env.h, ptr(y))
        with torch.no_grad():
            action = policy(torch.from_numpy(features(y if case['sensors'] else x))).numpy()
        x, done = env.step(to_thrust(action))
        alive &= ~done
    return env.stats.copy()


if __name__ == '__main__':
    want, n = (sys.argv[1:] + ['', '1000'][len(sys.argv) - 1:])
    n, path = int(n), OUT / 'robust.csv'
    rows = [r for r in csv.DictReader(path.open()) if want not in r['experiment']] if path.exists() else []
    for experiment, name, change in CASES:
        if want not in experiment:
            continue
        for folder in NETWORKS[experiment]:
            for f in sorted(OUT.glob(f'{folder}-[0-9]/' + ('data.npz' if folder[:2] == 'bc' else 'last.pt'))):
                net = mlp(NF, 3)
                net.load_state_dict(torch.load(f.with_name('best.pt')))
                s = fly(net, n, BASE | change)
                rows.append(dict(experiment=experiment, case=name, controller=folder, seed=f.parent.name[-1], n=n,
                                 ok=int(s[:, 1].sum()), **describe(s)))
            mine = [r for r in rows if (r['experiment'], r['case'], r['controller']) == (experiment, name, folder)]
            print(f'{name:22s} {folder:8s}', [r['success'] for r in mine], 'fuel', [r['fuel'] for r in mine], 'miss', [r['xy'] for r in mine], flush=True)
    with path.open('w') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
