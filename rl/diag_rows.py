"""진단: 같은 체크포인트를 여러 행(경기)에서 결정적으로 3,000 step 돌려 행별 점수를 본다."""
import sys
import jax, jax.numpy as jnp, numpy as np
from footballworld import FootballWorld
from rl.eval_nn import load_actor, our_manager_plan
from rl.league import plan_code
from rl.pool import load
from rl.train_env import TrainEnv

ckpt, det, n = sys.argv[1], sys.argv[2] == "det", int(sys.argv[3]) if len(sys.argv) > 3 else 3000
actor, ck = load_actor(ckpt)
rows = []
import os
OPPS = os.environ.get("OPPS", "gegenpress").split(",")
for opp in OPPS:
  for s in range(900000, 900000 + int(os.environ.get("NSEED", "4"))):
    for side in (0, 1):
        mp = [None, None]; mp[side], mp[1 - side] = our_manager_plan(s), opp
        pp = (plan_code(mp[0]), plan_code(mp[1]))
        rows.append((load("eval24", s, tuple(mp)), s, pp, side, False, pp, 0, det))
env = FootballWorld()
opp_paths = sys.argv[4:]
opps = [load_actor(p)[0] for p in opp_paths]
te = TrainEnv(env, actor, 1056, len(rows), T=1, sampler=None, opp_nn_enabled=bool(opps))
te.reset(actor, actor, rows=rows)
te.set_params(actor, opp_list=opps or None, deterministic=det, salt=1)
done = 0
while done < n:
    te.run_steps(6000); done += 6000
    sc = np.asarray(jax.device_get(te.state.rollout.state.score))
    tick = np.asarray(jax.device_get(te.state.rollout.state.control_tick))
    ga = np.array([int(sc[i, 1 - r[3]]) for i, r in enumerate(rows)])
    print("det" if det else "stoch", done, "B", len(rows), "rows conceding>=3:", int((ga >= 3).sum()),
          "idx", np.flatnonzero(ga >= 3)[:24].tolist(), flush=True)
