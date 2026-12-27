"""Continue PPO with the rocket starting tilted by 0 to 45 degrees.

usage: python train_tilt.py [seed] [iterations] [largest_tilt]     -> out/learning/ppotilt-<seed>/
"""
import sys
import ppo

if __name__ == '__main__':
    seed, iterations, tilt = [int(a) for a in sys.argv[1:]] + [0, 150, 45][len(sys.argv) - 1:]
    ppo.lib.set_start_tilt(ppo.C.c_double(tilt))
    ppo.main(f'ppo-{seed}/best.pt', seed, iterations, 'ppotilt')
