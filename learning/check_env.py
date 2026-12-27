"""The batched environment must fly exactly like RocketSim, and teacher labels must match."""
import numpy as np
from pdg_env import *

ids = np.arange(40)
for level in (0.0, 1.0):
    # Teacher flight logged at 20 Hz, then replayed command by command through Env.
    s, x, u, n = baseline(5, ids, level, 0.1, 1.0, hold=HOLD, log=True)
    env = Env(len(ids))
    env.reset(5, ids, level)
    worst = 0.0
    for k in range(n.max()):
        live = n > k
        worst = max(worst, np.abs(env.x[live] - x[live, k]).max())
        env.step(np.where(live[:, None], u[:, k], [0, 0, 1e5]))
    good = s[:, 9] > 0
    print('level', level, 'state mismatch', worst, 'stat mismatch', np.abs(env.stats[good, :9] - s[good, :9]).max())
    assert worst < 1e-9
    lab, ok = teacher_label(5, ids, level, n, x, 0.1, 1.0)
    mask = np.arange(STEPS)[None] < n[:, None]
    err = np.abs(lab - u)[mask & ok].max()
    print('  label mismatch [N]', err, 'usable', ok[mask].mean())
    assert err < 1e-6
    a = to_action(u[mask])
    print('  action round trip [N]', np.abs(to_thrust(a) - u[mask]).max())
