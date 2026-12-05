"""attention actor 수치 검증: 큰 배치 한 번 vs 한 행씩 결과 비교 (env 없이)."""
import jax, jax.numpy as jnp, numpy as np, pickle, sys
from rl.model import actor_dist, N_SLOTS, SLOT_DIM, ON_PITCH_COL
ck = pickle.load(open(sys.argv[1], "rb")); actor = jax.tree.map(jnp.asarray, ck["actor"])
rng = np.random.default_rng(0)
for B in (24, 240, 288, 336):
    f = rng.normal(0, 0.5, (B, 11, 1056)).astype(np.float32)
    tok = f[..., :N_SLOTS * SLOT_DIM].reshape(B, 11, N_SLOTS, SLOT_DIM); tok[..., ON_PITCH_COL] = 1.0
    f[..., :N_SLOTS * SLOT_DIM] = tok.reshape(B, 11, -1)
    av = np.ones((B, 11, 6), bool)
    full = jax.jit(jax.vmap(lambda x, a: actor_dist(actor, x, a)))(jnp.asarray(f), jnp.asarray(av))
    one = jax.jit(lambda x, a: actor_dist(actor, x, a))
    rows = [one(jnp.asarray(f[i]), jnp.asarray(av[i])) for i in range(B)]
    d_logit = np.array([np.abs(np.asarray(full[0][i]) - np.asarray(rows[i][0])).max() for i in range(B)])
    d_mean = np.array([np.abs(np.asarray(full[1][i]) - np.asarray(rows[i][1])).max() for i in range(B)])
    bad = np.flatnonzero((d_logit > 1e-2) | (d_mean > 1e-2))
    print(B, "max diff logits %.3g means %.3g" % (d_logit.max(), d_mean.max()), "bad rows", len(bad), bad[:12].tolist(), flush=True)
