"""Final test of the networks trained with a wide range of starts (train_height.py).

The rockets come from a bank that no training, checkpoint choice or earlier test has used. All flights use the
sensors and the filter. Writes out/learning/final_networks.csv and final_scvx.csv.
usage: python evaluate_final.py networks|scvx [number_of_rockets] [bank]
"""
import evaluate_robust
import pdg_env
from evaluate_robust import *

pdg_env.TMAX = 90.0
WIDE = (400, 1000, 100, 10)                 # the training range: height, extra sideways position and speed
AIR = dict(air=1, wind=5.0)                 # the wind of the training
# name, conditions, start: a range or (height, descent speed), also flown by SCvx
CASES = [('wide starts, engine 1x', AIR, WIDE, True),
         ('wide starts, engine 2x', AIR | dict(engine=2.0), WIDE, True),
         ('wide starts, tilt 10, engine 1x', AIR | dict(tilt=10.0), WIDE, False),
         ('wide starts, wind 10 m/s, engine 1x', dict(air=1, wind=8.0), WIDE, True),
         ('wide starts, tilt 30, engine 2x', AIR | dict(tilt=30.0, engine=2.0), WIDE, False),
         ('wide starts, wind 10, tilt 30, engine 2x, sensors 2x', dict(air=1, wind=8.0, tilt=30.0, engine=2.0, scale=2.0), WIDE, False),
         ('500 m, no air', {}, (500, 50.0), False),
         ('500 m, still air', dict(air=1), (500, 50.0), False),
         ('500 m, wind 5 m/s', dict(air=1, wind=4.0), (500, 50.0), False),
         ('500 m, wind 10 m/s', dict(air=1, wind=8.0), (500, 50.0), False),
         *[(f'{h} m, wind 5 m/s', dict(air=1, wind=4.0), (h, 50.0 * (h / 500) ** 0.5), h == 1000) for h in (750, 1000, 1250, 1500)]]


def start(s):
    lib.set_start_range(*map(C.c_double, s if len(s) == 4 else (0, 0, 0, 0)))
    lib.set_start_height(*map(C.c_double, s if len(s) == 2 else (500, 50)))


if __name__ == '__main__':
    kind, n, bank = (sys.argv[1:] + ['networks', '1000', '2700'][len(sys.argv) - 1:])
    n, evaluate_robust.BANK = int(n), int(bank)
    rows = []
    lib.set_baseline_sensors(1)
    for name, change, s0, classic in CASES:
        if kind == 'scvx' and not classic:
            continue
        start(s0)
        case = BASE | change
        for folder in (['ppoair', 'bcheight', 'ppoheight'] if kind == 'networks' else ['SCvx replanning + PD']):
            if kind == 'scvx':
                conditions(**case)
                flights = [baseline(evaluate_robust.BANK, np.arange(n), case['engine'], 0.20, 1.5)]
            else:
                flights = []
                for f in sorted(OUT.glob(f'{folder}-[0-9]/' + ('data.npz' if folder[:2] == 'bc' else 'last.pt'))):
                    net = mlp(NF, 3)
                    net.load_state_dict(torch.load(f.with_name('best.pt')))
                    flights.append(fly(net, n, case))
            mine = [dict(case=name, controller=folder, seed=i, n=n, planned=int(s[:, 9].sum()), ok=int(s[:, 1].sum()), **describe(s))
                    for i, s in enumerate(flights)]
            rows += mine
            print(f'{name:36s} {folder:10s}', *[[r[k] for r in mine] for k in ('success', 'planned', 'xy', 'vz', 'tilt', 'fuel')], flush=True)
        with (OUT / f'final_{kind}.csv').open('w') as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
