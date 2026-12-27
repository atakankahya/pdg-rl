"""Full pipeline in air: drag, side force, wind and gusts.

The planner of the teacher has no knowledge of the air. Its PD controller corrects the deviation
and the network copies these corrections. PPO continues from the cloned network.

usage: python train_air.py [seed] [wind]     -> out/learning/bcair-<seed>/ and ppoair-<seed>/
"""
import sys
import imitate
import ppo

if __name__ == '__main__':
    seed, wind = [int(a) for a in sys.argv[1:]] + [0, 5][len(sys.argv) - 1:]
    ppo.lib.set_air(1, ppo.C.c_double(wind))       # sigma of the steady wind per axis [m/s]
    imitate.main(seed, 4, 300, 0.15, 'bcair')
    ppo.main(f'bcair-{seed}/best.pt', seed, 150, 'ppoair')
