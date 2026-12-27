"""Start higher than in training (500 m), with sensors and 1x engine errors.

'same speed' keeps the descent at 50 m/s. 'faster' scales it with the square root of the height, so that the
braking needed per metre stays the same. Writes out/learning/height_*.csv.
usage: python evaluate_height.py networks|scvx [number_of_rockets]
"""
import pdg_env
from evaluate_robust import *

pdg_env.TMAX = 90.0
HEIGHTS = (500, 600, 750, 1000, 1500, 2000)
STARTS = [('same speed', h, 50.0) for h in HEIGHTS] + [('faster', h, 50.0 * (h / 500) ** 0.5) for h in HEIGHTS[1:]]
TESTS = {'networks': [('ppo', {}), ('ppoair', dict(air=1, wind=4.0))], 'scvx': [('no air', {}), ('wind 5 m/s', dict(air=1, wind=4.0))]}

if __name__ == '__main__':
    kind, n = (sys.argv[1:] + ['networks', '1000'][len(sys.argv) - 1:])
    n, rows = int(n), []
    lib.set_baseline_sensors(1)
    for name, change in TESTS[kind]:
        for start, h, v in STARTS:
            lib.set_start_height(C.c_double(h), C.c_double(v))
            out = []
            if kind == 'scvx':
                conditions(**(BASE | change))
                out.append(baseline(BANK, np.arange(n), 1.0, 0.20, 1.5))
            else:
                for f in sorted(OUT.glob(f'{name}-[0-9]/last.pt')):
                    net = mlp(NF, 3)
                    net.load_state_dict(torch.load(f.with_name('best.pt')))
                    out.append(fly(net, n, BASE | change))
            for seed, s in enumerate(out):
                rows.append(dict(controller=name, start=start, height=h, descent=round(v, 1), seed=seed, n=n,
                                 planned=int(s[:, 9].sum()), ok=int(s[:, 1].sum()), **describe(s)))
            mine = rows[-len(out):]
            print(f'{name:10s} {start:10s} {h:5d} m {v:4.0f} m/s', *[[r[k] for r in mine] for k in ('success', 'no_touchdown', 'xy', 'vz', 'vxy', 'tilt', 'fuel', 'planned')], flush=True)
    with (OUT / f'height_{kind}.csv').open('w') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
