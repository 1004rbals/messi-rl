"""리그 러너(행별 전술, 합성 감독)가 전술 고정 러너와 같은 경기를 만드는지 확인."""
import jax
import jax.numpy as jnp
import numpy as np

from footballworld import FootballWorld, initialize_policy_state
from rl.league import make_league_runner, play_matches, plan_code
from rl.match_setup import rule_policies, stack
from rl.pool import load
from rl.vmap_managed import make_vmap_managed_batch_runner

STEPS = 1500
env = FootballWorld()
cases = [(900000, ("gegenpress", "catenaccio")), (900001, ("catenaccio", "zona_mista"))]
ops = [load("eval24", s, p) for s, p in cases]
keys = jnp.stack([jax.random.key(o.seed) for o in ops])
plans = np.array([[plan_code(a), plan_code(b)] for _, (a, b) in cases])

runner, player, init_player = make_league_runner(env)
res = play_matches(env, runner, init_player, ops, keys, plans, num_steps=STEPS)
print("league score", res.score.tolist(), "steps", res.steps.tolist(), "counts", res.counts.sum(-1).tolist())

# 기준: 전술을 config에 고정한 일반 규칙 정책/감독으로 한 경기씩
for i, (o, (seed, p)) in enumerate(zip(ops, cases)):
    pl, mg = rule_policies(env, p)
    r = make_vmap_managed_batch_runner(env, player_policy=pl, manager_policy=mg, chunk_steps=100)
    d = lambda x: jax.tree.map(lambda a: jnp.asarray(a)[None], x)
    ps = d(initialize_policy_state(env, pl, jax.tree.map(jnp.asarray, o.rollout), jax.tree.map(jnp.asarray, o.roster)))
    st = r.initialize(d(o.rollout), d(o.setup), d(o.squad), d(o.management), d(o.roster), ps)
    out = r.run(st, d(o.squad), keys[i:i + 1], num_steps=STEPS)
    ref_pos = np.asarray(out.state.rollout.state.players.position[0])
    diff = float(np.abs(ref_pos - res.final_position[i]).max())
    print(i, "ref score", np.asarray(out.state.rollout.state.score[0]).tolist(),
          "steps", int(out.steps_executed[0]), "max |pos diff|", diff, "PASS" if diff < 1e-3 else "FAIL")
