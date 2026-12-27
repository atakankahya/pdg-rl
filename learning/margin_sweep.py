"""Does the teacher's thrust margin change how well a network can copy it?

Same network, data size and training for every margin; only the teacher's planned maximum
thrust changes. The teacher itself is flown on the same rockets, which separates
a weak teacher from one that is hard to copy. Writes out/learning/margin_sweep.csv.

usage: python margin_sweep.py [number_of_rockets]      (after run_margin.sh)
"""
import csv
import sys

from pdg_env import *

TEST_BANK = 900
FOLDERS = {0.0: 'bcm0', 0.05: 'bcm5', 0.10: 'bcm10', 0.15: 'bc', 0.20: 'bcm20'}


def main(n=1000):
    ids, rows = np.arange(n), []

    def add(who, margin, seed, level, s):
        rows.append(dict(who=who, margin=margin, seed=seed, level=level, n=n, ok=int(s[:, 1].sum()), **describe(s)))
        print(rows[-1], flush=True)

    for margin, folder in FOLDERS.items():
        for level in (0.0, 1.0):
            # Same setup as the demonstrations: 20 Hz, a new plan every 1.5 s.
            add('teacher', margin, 0, level, baseline(TEST_BANK, ids, level, margin, 1.5, hold=HOLD))
            for f in sorted(OUT.glob(f'{folder}-[0-9]/round4.pt')):
                net = mlp(NF, 3)
                for name in ('round0', 'round4'):      # plain cloning, then after DAgger
                    net.load_state_dict(torch.load(f.with_name(name + '.pt')))
                    add(name, margin, int(f.parent.name.split('-')[-1]), level, rollout(net, TEST_BANK, ids, level))
    with (OUT / 'margin_sweep.csv').open('w') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main(*(int(a) for a in sys.argv[1:]))
