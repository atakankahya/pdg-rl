from pdg_env import *


def fly(policy, mode):          # 0: true state, 1: IMU + GNSS + radar, 2: IMU alone
    n = 1000
    env = Env(n)
    lib.env_sensors(env.h, mode, C.c_double(1.0))
    x, _ = env.reset(200, np.arange(n), 1.0)
    y = np.zeros((n, 14))
    for k in range(STEPS):
        lib.env_estimate(env.h, ptr(y))
        seen = y if mode else x
        with torch.no_grad():
            action = policy(torch.from_numpy(features(seen))).numpy()
        x, done = env.step(to_thrust(action))
    return describe(env.stats)


policy = mlp(NF, 3)
policy.load_state_dict(torch.load(OUT / 'ppo-0' / 'best.pt'))
print('true state:', fly(policy, 0))
print('filter:    ', fly(policy, 1))
print('IMU alone: ', fly(policy, 2))
