"""Final test of SCvx + PD from tilted starts and in air: same rockets and sensors as evaluate_robust.py.

The planner keeps 20% of the thrust in reserve and knows nothing about the air. For the tilted starts its
35 deg angle-of-attack limit is off, because with the limit it finds no plan for many of these starts.
Writes out/learning/classic.csv.
usage: python evaluate_classic.py [number_of_rockets]
"""
from evaluate_robust import *

CONTROLLERS = (('one plan + PD', 0.0), ('replanning + PD', 1.5))

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    rows = []
    lib.set_baseline_sensors(1)
    for experiment, name, change in CASES:
        if experiment == 'sensors' or name == 'no air':      # 'no air' is the same test as 'tilt 0-2 deg'
            continue
        case = BASE | change
        conditions(**case)
        lib.set_aoa_limit(int(experiment != 'tilt'))
        for controller, period in CONTROLLERS:
            s = baseline(BANK, np.arange(n), case['engine'], 0.20, period)
            rows.append(dict(experiment=experiment, case=name, controller=controller, n=n, planned=int(s[:, 9].sum()),
                             ok=int(s[:, 1].sum()), **describe(s)))
            print(rows[-1], flush=True)
            with (OUT / 'classic.csv').open('w') as f:
                w = csv.DictWriter(f, rows[0].keys())
                w.writeheader()
                w.writerows(rows)
