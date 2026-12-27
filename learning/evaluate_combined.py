"""All difficulties at once: sensors, engine errors, starting tilt, air and wind. Same rockets as evaluate_robust.py.

No network was trained on this combination. Writes out/learning/combined.csv.
usage: python evaluate_combined.py [number_of_rockets]
"""
from evaluate_robust import *

ALL = [('wind 5 m/s, tilt 10, engine 1x', dict(air=1, wind=4.0, tilt=10.0)),
       ('wind 5 m/s, tilt 10, engine 2x', dict(air=1, wind=4.0, tilt=10.0, engine=2.0)),
       ('wind 5 m/s, tilt 30, engine 2x', dict(air=1, wind=4.0, tilt=30.0, engine=2.0)),
       ('wind 10 m/s, tilt 30, engine 2x, sensors 2x', dict(air=1, wind=8.0, tilt=30.0, engine=2.0, scale=2.0))]

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    rows = []
    for name, change in ALL:
        for folder in ('ppo', 'ppotilt', 'ppoair'):
            for f in sorted(OUT.glob(f'{folder}-[0-9]/last.pt')):
                net = mlp(NF, 3)
                net.load_state_dict(torch.load(f.with_name('best.pt')))
                s = fly(net, n, BASE | change)
                rows.append(dict(case=name, controller=folder, seed=f.parent.name[-1], n=n, ok=int(s[:, 1].sum()), **describe(s)))
            mine = [r for r in rows if (r['case'], r['controller']) == (name, folder)]
            print(f'{name:45s} {folder:8s}', [r['success'] for r in mine], 'miss', [r['xy'] for r in mine], flush=True)
    with (OUT / 'combined.csv').open('w') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
