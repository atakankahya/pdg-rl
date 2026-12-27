"""Compares the estimate of the navigation filter with the true state."""
from pdg_env import *

DEG = np.pi / 180
ROWS = (('position x, y', [0, 1], 'm', 1), ('height', [2], 'm', 1), ('velocity', [3, 4, 5], 'm/s', 1),
        ('tilt', [6, 7], 'deg', DEG), ('heading', [8], 'deg', DEG), ('gyro bias', [9, 10, 11], 'deg/h', DEG / 3600))


def fly(policy, mode, scale, n=1000):
    """Returns error and filter sigma, n * STEPS * 12, NaN after the landing."""
    env = Env(n)
    lib.env_sensors(env.h, mode, C.c_double(scale))
    env.reset(200, np.arange(n), 1.0)
    y = np.zeros((n, 14))
    e, s = np.full((2, STEPS, n, 12), np.nan)
    alive = np.ones(n, bool)
    height = np.full((STEPS, n), np.nan)
    for k in range(STEPS):
        lib.env_estimate(env.h, ptr(y))
        with torch.no_grad():
            x, done = env.step(to_thrust(policy(torch.from_numpy(features(y))).numpy()))
        alive &= ~done
        a, b = np.zeros((n, 12)), np.zeros((n, 12))
        lib.env_nav_check(env.h, ptr(a), ptr(b))
        e[k, alive], s[k, alive], height[k, alive] = a[alive], b[alive], x[alive, 3]
    return e, s, height


if __name__ == '__main__':
    policy = mlp(NF, 3)
    policy.load_state_dict(torch.load(OUT / 'ppo-0' / 'best.pt'))

    e, _, _ = fly(policy, 2, 1e-9)
    worst = np.nanmax(np.abs(e), (0, 1))
    print('perfect IMU, nothing else: worst position error %.4f m, velocity %.5f m/s, tilt %.5f deg'
          % (worst[:3].max(), worst[3:6].max(), worst[6:9].max() / DEG))
    assert worst[:3].max() < 0.02 and worst[3:6].max() < 0.01 and worst[6:9].max() < 0.01 * DEG

    e, s, z = fly(policy, 1, 1.0)
    late, _, _ = fly(policy, 2, 1.0)
    near = z < 20
    print('\n               filter below 20 m  believed   ratio   IMU alone after 10 s')
    for name, i, unit, scale in ROWS:
        rms = lambda a: float(np.sqrt((a[near][:, i] ** 2).mean())) / scale
        alone = np.sqrt(np.nanmean(late[200:, :, i] ** 2)) / scale
        print(f'{name:14s} {rms(e):9.3f} {rms(s):12.3f} {rms(e) / rms(s):9.2f} {alone:10.3f}  {unit}')
