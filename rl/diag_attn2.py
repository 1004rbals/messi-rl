import jax, jax.numpy as jnp, numpy as np, pickle, sys
from rl import model as M
ck = pickle.load(open(sys.argv[1], "rb")); p = jax.tree.map(jnp.asarray, ck["actor"])
rng = np.random.default_rng(0)
B = 240
f = rng.normal(0, 0.5, (B, 11, 1056)).astype(np.float32)
x = jnp.asarray(f)
av = jnp.ones((B, 11, 6), bool)
stages = {
  "enc+head": lambda x: M.mlp(p["head"], jnp.concatenate(M._attn_encode(p, x), -1)),
  "dist_logits": lambda x: M.actor_dist(p, x, jnp.ones((11, 6), bool))[0],
  "dist_means": lambda x: M.actor_dist(p, x, jnp.ones((11, 6), bool))[1],

  "tok_in": lambda x: jnp.dot(x[..., :M.N_SLOTS * M.SLOT_DIM].reshape(*x.shape[:-1], M.N_SLOTS, M.SLOT_DIM), p["tok_in"]["w"]),
  "ln": lambda x: M._ln(p["ln_f"], x[..., :128]),
  "encode_self": lambda x: M._attn_encode(p, x)[0],
  "head": lambda x: M.mlp(p["head"], jnp.concatenate([x[..., :128], x[..., 128:256]], -1)),
}
for name, fn in stages.items():
    full = np.asarray(jax.jit(jax.vmap(fn))(x))
    one = jax.jit(fn)
    rows = np.stack([np.asarray(one(x[i])) for i in range(B)])
    d = np.abs(full - rows).reshape(B, -1).max(1)
    print(f"{name:12s} max diff {d.max():.3g} bad rows {(d > 1e-2).sum()}", flush=True)
