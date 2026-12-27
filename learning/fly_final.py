"""Flies the three final networks (networks/final-*.pt) without training anything first.

Starts between 400 and 1000 m, in wind, with sensors and engine errors, as in the first row of the
wide-start table in learning/README.md.
usage: python fly_final.py [number_of_rockets]
"""
import evaluate_robust
from evaluate_final import AIR, WIDE, start
from evaluate_robust import *

if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    evaluate_robust.BANK = 2700              # the rockets of the final test
    start(WIDE)
    for f in sorted(Path(__file__).with_name('networks').glob('final-*.pt')):
        net = mlp(NF, 3)
        net.load_state_dict(torch.load(f, weights_only=True))
        print(f.stem, describe(fly(net, n, BASE | AIR)), flush=True)
