"""학습 래퍼 스모크 테스트: 무작위 actor, B=8, segment 3개, 행 교체 1회."""
import time
import jax, jax.numpy as jnp, numpy as np
from footballworld import FootballWorld
from rl.league import plan_code
from rl.match_setup import TACTICS
from rl.model import init_actor
from rl.pool import load
from rl.train_env import TrainEnv

env = FootballWorld()
F = 1056
def sampler(rng, k):
    out = []
    for _ in range(k):
        s = int(rng.integers(900000, 900024)); p = (TACTICS[rng.integers(5)], TACTICS[rng.integers(5)])
        out.append((load("eval24", s, p), int(rng.integers(1 << 30)), (plan_code(p[0]), plan_code(p[1])),
                    int(rng.integers(2)), bool(rng.integers(2))))
    return out
actor = init_actor(jax.random.key(0), F)
te = TrainEnv(env, actor, F, batch=8, T=64, sampler=sampler)
te.reset(actor, actor)
te.set_params(actor, actor, salt=1)
for i in range(3):
    t = time.time(); seg = te.run_segment()
    b = seg.buf
    print(f"seg {i}: {time.time()-t:.1f}s steps {seg.steps.tolist()} term {seg.terminated.sum()}",
          "feat finite", bool(np.isfinite(b.feat.astype(np.float32)).all()),
          "active/step", b.active.sum((1, 2)).mean() / 64,
          "intent hist", np.bincount(b.intent[b.active], minlength=6).tolist(),
          "rule hist", np.bincount(b.rule_intent[b.active], minlength=6).tolist(),
          "ball_x", float(b.ball_x.mean()), "logp", float(b.logp[b.active].mean()), flush=True)
    te.set_params(actor, actor, salt=i + 2)
te.replace_rows(np.array([0, 3, 5]), actor, actor)
seg = te.run_segment()
print("after replace steps", seg.steps.tolist(), "our", seg.our_team.tolist(), "opp_nn", seg.opp_nn.tolist())
