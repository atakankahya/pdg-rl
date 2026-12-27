"""Full pipeline with a wide range of starts, in air and wind.

Height 400 to 1000 m, descent 45 m/s or more for the higher starts, and up to 100 m and 10 m/s of extra
sideways position and speed per axis.

usage: python train_height.py [seed] [low] [high] [wind]     -> out/learning/bcheight-<seed>/ and ppoheight-<seed>/
"""
import os
import sys
os.environ.setdefault('PDG_TMAX', '45')       # higher starts fly longer
import imitate
import ppo


def setup(low=400, high=1000, wind=5, side_pos=100, side_vel=10):
    ppo.lib.set_air(1, ppo.C.c_double(wind))       # sigma of the steady wind per axis [m/s]
    ppo.lib.set_start_range(*map(ppo.C.c_double, (low, high, side_pos, side_vel)))


if __name__ == '__main__':
    seed, low, high, wind = [int(a) for a in sys.argv[1:]] + [0, 400, 1000, 5][len(sys.argv) - 1:]
    setup(low, high, wind)
    imitate.main(seed, 4, 300, 0.15, 'bcheight')
    ppo.main(f'bcheight-{seed}/best.pt', seed, 150, 'ppoheight')
