"""Phase 1: behaviour cloning, then DAgger.

Round 0   the teacher (SCvx + PD) flies and the network copies it.
Round 1+  the network flies, the teacher says what it would have done in the states
          the network reached, and the network is trained on everything so far.

usage: python imitate.py [seed] [rounds] [flights_per_round] [margin] [name]
"""
import sys
import time

from pdg_env import *

TRAIN_BANK, VAL_BANK = 100, 200      # random seeds of the rockets; the final test uses another


def fit(policy, X, A, epochs, lr, batch=4096):
    X, A = torch.from_numpy(X), torch.from_numpy(A)
    opt = torch.optim.Adam(policy.parameters(), lr)
    steps = epochs * int(np.ceil(len(X) / batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, lr * 0.02)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(batch):
            loss = ((policy(X[i]) - A[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        return float(((policy(X) - A) ** 2).mean() ** 0.5)


def main(seed=0, rounds=4, flights=300, margin=0.15, name='bc'):
    torch.manual_seed(seed)
    out = OUT / f'{name}-{seed}'
    out.mkdir(parents=True, exist_ok=True)
    policy = mlp(NF, 3, scale=0.1)
    X, A = [], []
    best, start = -1.0, time.time()
    for r in range(rounds + 1):
        ids = np.arange(r * flights, (r + 1) * flights) + 1_000_000 * seed
        level = np.random.default_rng(1000 * seed + r).uniform(0, 1.5, flights)   # engine errors in training
        if r == 0:
            _, x, u, n = baseline(TRAIN_BANK, ids, level, margin, 1.5, hold=HOLD, noise=0.03, log=True)
            keep = np.arange(STEPS)[None] < n[:, None]
        else:
            _, x, n = rollout(policy, TRAIN_BANK, ids, level, log=True)
            u, ok = teacher_label(TRAIN_BANK, ids, level, n, x, margin)
            keep = ok & (np.arange(STEPS)[None] < n[:, None])
        X.append(features(x[keep]))
        A.append(to_action(u[keep]))
        t_label = time.time() - start
        rmse = fit(policy, np.concatenate(X), np.concatenate(A), 60 if r == 0 else 25, 1e-3)
        val = rollout(policy, VAL_BANK, np.arange(500), 1.0)
        d = describe(val)
        print(f'seed {seed} round {r} rows {sum(map(len, X))} rmse {rmse:.3f} {d} '
              f'label@{t_label:.0f}s total {time.time() - start:.0f}s', flush=True)
        torch.save(policy.state_dict(), out / f'round{r}.pt')
        if d['success'] > best:
            best = d['success']
            torch.save(policy.state_dict(), out / 'best.pt')
    np.savez_compressed(out / 'data.npz', X=np.concatenate(X), A=np.concatenate(A))


if __name__ == '__main__':
    kinds = [int, int, int, float, str]
    main(*(k(a) for k, a in zip(kinds, sys.argv[1:])))
