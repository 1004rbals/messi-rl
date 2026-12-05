"""평탄한 배치 [N, F] (PPO 업데이트 형태)에서 attention actor가 한 행씩과 같은지 (forward + gradient)."""
import jax, jax.numpy as jnp, numpy as np, pickle, sys
from rl.model import actor_dist, N_SLOTS, SLOT_DIM, ON_PITCH_COL
p = jax.tree.map(jnp.asarray, pickle.load(open(sys.argv[1], "rb"))["actor"])
rng = np.random.default_rng(1)
for N in (2640, 4096, 5600):
    f = rng.normal(0, 0.5, (N, 1056)).astype(np.float32)
    t = f[:, :N_SLOTS * SLOT_DIM].reshape(N, N_SLOTS, SLOT_DIM); t[..., ON_PITCH_COL] = 1; f[:, :N_SLOTS * SLOT_DIM] = t.reshape(N, -1)
    x, av = jnp.asarray(f), jnp.ones((N, 6), bool)
    full = np.asarray(jax.jit(lambda x: actor_dist(p, x, av)[0])(x))
    ref = np.concatenate([np.asarray(jax.jit(lambda x: actor_dist(p, x, jnp.ones((8, 6), bool))[0])(x[i:i + 8])) for i in range(0, N, 8)])
    d = np.abs(full - ref).max(1)
    g = jax.jit(jax.grad(lambda pp: actor_dist(pp, x, av)[0].sum()))(p)
    gn = float(jnp.sqrt(sum(jnp.sum(l ** 2) for l in jax.tree.leaves(g))))
    print(N, "max diff %.3g bad rows %d grad norm %.3g finite %s" % (d.max(), (d > 0.05).sum(), gn, np.isfinite(gn)), flush=True)
