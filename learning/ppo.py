"""Phase 2: critic pre-training. Phase 3: PPO fine-tuning.

The actor starts from the imitation network. The critic is only a training aid, so it
may see what the actor cannot: the clock and the hidden engine errors.

usage: python ppo.py [start.pt or scratch] [seed] [iterations] [name]
"""
import sys
import time

from pdg_env import *

TRAIN_BANK, VAL_BANK = 300, 200
EPISODES = 1024              # flights per update
LIMITS = np.array([5.0, 4.0, 2.0, 7.0])     # xy [m], vz [m/s], vxy [m/s], tilt [deg]
FUEL = 0.005                 # reward per kg


def touchdown_reward(s, far=False):
    """+10 for a landing inside all four limits, minus a cost that keeps shrinking inside them.

    The cost is flat beyond 5 limits, which a policy that already lands never notices.
    A policy that starts from nothing would get no signal there, so far=True lets the
    cost keep growing (slowly) with the size of the miss.
    """
    m = np.abs(s[:, 3:7]) / LIMITS
    miss = np.minimum(m, 5.0).sum(1)
    if far:
        miss += 5 * np.log(np.maximum(m / 5, 1.0)).sum(1)
    return np.where(s[:, 0] > 0, 10.0 * s[:, 1] - miss, -25.0)


def critic_input(x, plant, t):
    h = (plant - [1, 1, 0, 0, 0.05]) / [0.04, 0.02, 0.006, 0.006, 0.05]
    return np.concatenate([features(x), h, np.full((len(x), 1), t / 10 - 0.7)], 1).astype(np.float32)


def collect(actor, log_std, seed, ids, level, rng, far=False):
    """Fly noisy episodes. Returns per-step arrays, each padded to (steps, flights)."""
    n = len(ids)
    env = Env(n)
    x, plant = env.reset(seed, ids, level)
    alive = np.ones(n, bool)
    std = log_std.detach().exp().numpy()
    F, V, Act, Rew, Live = [], [], [], [], []
    for k in range(STEPS):
        f = features(x)
        with torch.no_grad():
            mu = actor(torch.from_numpy(f)).numpy()
        a = mu + std * rng.standard_normal(mu.shape, np.float32)
        F.append(f)
        V.append(critic_input(x, plant, k * DT))
        Act.append(a)
        Live.append(alive.copy())
        mass = x[:, 0]
        x, done = env.step(to_thrust(a))
        r = -FUEL * (mass - x[:, 0])
        r[done] += touchdown_reward(env.stats[done], far)
        Rew.append(np.where(alive, r, 0.0))
        alive &= ~done
        if not alive.any():
            break
    return map(np.stack, (F, V, Act, Rew, Live)), env.stats.copy()


def gae(rew, val, live, lam=0.97):
    """gamma = 1: the reward comes at the end of the flight, so it is not discounted."""
    adv, last = np.zeros_like(val), np.zeros(val.shape[1])
    for k in range(len(rew) - 1, -1, -1):
        nxt = val[k + 1] * live[k + 1] if k + 1 < len(rew) else 0.0
        last = (rew[k] + nxt - val[k]) * live[k] + lam * last
        adv[k] = last
    return adv


def score(actor):
    """Validation flights. The number that picks the checkpoint trades fuel against success
    exactly like the reward does: 10 per landing, FUEL per kg."""
    flights = [rollout(actor, VAL_BANK, np.arange(1000), level) for level in (1.0, 2.0)]
    total = sum(10 * s[:, 1].mean() - FUEL * s[:, 8].mean() for s in flights)
    return describe(flights[0]), describe(flights[1]), total


def main(start='bc-0/best.pt', seed=0, iterations=150, name='ppo'):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out = OUT / f'{name}-{seed}'
    out.mkdir(parents=True, exist_ok=True)
    actor = mlp(NF, 3)
    scratch = start == 'scratch'
    if not scratch:
        actor.load_state_dict(torch.load(OUT / start))
    # Small steps for a cloned actor, more exploration and a larger step from scratch.
    std0, std_max, lr = ([0.4, 0.3, 0.3], 0.6, 3e-4) if scratch else ([0.08, 0.10, 0.10], 0.2, 5e-5)
    log_std = nn.Parameter(torch.tensor(std0).log())
    critic = mlp(NF + 6, 1)
    opt_a = torch.optim.Adam([{'params': actor.parameters()}, {'params': [log_std], 'lr': 1e-3}], lr)
    opt_c = torch.optim.Adam(critic.parameters(), 5e-4)

    def batch(it):
        ids = np.arange(EPISODES) + EPISODES * it + 10_000_000 * seed
        return collect(actor, log_std, TRAIN_BANK, ids, rng.uniform(0, 2, EPISODES), rng, scratch)

    def values(V):
        with torch.no_grad():
            return critic(torch.from_numpy(V).flatten(0, 1)).numpy().reshape(V.shape[:2]) * 10

    def fit_critic(V, target, live, epochs):
        v, y = torch.from_numpy(V[live]), torch.from_numpy((target[live] / 10).astype(np.float32))
        for _ in range(epochs):
            for i in torch.randperm(len(v)).split(8192):
                loss = ((critic(v[i])[:, 0] - y[i]) ** 2).mean()
                opt_c.zero_grad()
                loss.backward()
                opt_c.step()

    # Phase 2: the actor is frozen, the critic learns the value of its states.
    t0 = time.time()
    for it in range(8):
        (F, V, Act, Rew, Live), s = batch(it)
        ret = np.cumsum(Rew[::-1], 0)[::-1]
        err = 1 - np.var((ret - values(V))[Live]) / np.var(ret[Live])
        fit_critic(V, ret, Live, 4)
        print(f'critic {it} explained variance before fit {err:.2f} {time.time() - t0:.0f}s', flush=True)

    d1, d2, best = score(actor)
    print('start', d1, d2, flush=True)
    torch.save(actor.state_dict(), out / 'best.pt')
    # Phase 3
    for it in range(8, 8 + iterations):
        (F, V, Act, Rew, Live), s = batch(it)
        val = values(V)
        adv = gae(Rew, val, Live)
        fit_critic(V, val + adv, Live, 3)
        f, a = torch.from_numpy(F[Live]), torch.from_numpy(Act[Live])
        g = torch.from_numpy(((adv[Live] - adv[Live].mean()) / adv[Live].std()).astype(np.float32))
        old_std = log_std.detach().clone()
        with torch.no_grad():
            old_mu = actor(f)
            old_lp = -0.5 * (((a - old_mu) / old_std.exp()) ** 2).sum(1) - old_std.sum()
        kl = 0.0
        for _ in range(4):
            if kl > 0.015:
                break
            for i in torch.randperm(len(f)).split(8192):
                mu, sd = actor(f[i]), log_std.exp()
                ratio = (-0.5 * (((a[i] - mu) / sd) ** 2).sum(1) - log_std.sum() - old_lp[i]).exp()
                loss = -torch.min(ratio * g[i], ratio.clamp(0.8, 1.2) * g[i]).mean()
                opt_a.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                opt_a.step()
                log_std.data.clamp_(np.log(0.02), np.log(std_max))
            with torch.no_grad():
                sd = log_std.exp()
                kl = float((((actor(f) - old_mu) ** 2 + old_std.exp() ** 2) / (2 * sd ** 2)
                            + log_std - old_std - 0.5).sum(1).mean())
        if it % 10 == 7:
            d1, d2, total = score(actor)
            print(f'it {it - 7} train {100 * s[:, 1].mean():.1f}% reward {Rew.sum(0).mean():.2f} kl {kl:.4f} '
                  f'std {log_std.exp().detach().numpy().round(3)} 1x {d1} 2x {d2} {time.time() - t0:.0f}s', flush=True)
            if total > best:
                best = total
                torch.save(actor.state_dict(), out / 'best.pt')
    torch.save(actor.state_dict(), out / 'last.pt')


if __name__ == '__main__':
    kinds = [str, int, int, str]
    main(*(k(a) for k, a in zip(kinds, sys.argv[1:])))
