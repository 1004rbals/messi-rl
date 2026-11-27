import jax, jax.numpy as jnp, numpy as np
from footballworld import FootballWorld, initialize_policy_state
from rl.league import make_league_runner, plan_code
from rl.match_setup import rule_policies
from rl.pool import load
from rl.vmap_managed import make_vmap_managed_batch_runner

env = FootballWorld()
seed, p = 900000, ("gegenpress", "catenaccio")
o = load("eval24", seed, p)
key = jnp.stack([jax.random.key(seed)])
d = lambda x: jax.tree.map(lambda a: jnp.asarray(a)[None], x)
plans = jnp.asarray([[plan_code(p[0]), plan_code(p[1])]], jnp.int32)

# league
runner, player, init_player = make_league_runner(env)
ps = init_player(d(o.rollout), d(o.roster))
ps = ps._replace(rule=ps.rule._replace(team_tactical_plan=plans))
sl = runner.initialize(d(o.rollout), d(o.setup), d(o.squad), d(o.management), d(o.roster), ps)
sl = sl._replace(manager=sl.manager._replace(policy=sl.manager.policy._replace(plans=plans)))
# reference
pl, mg = rule_policies(env, p)
rr = make_vmap_managed_batch_runner(env, player_policy=pl, manager_policy=mg, chunk_steps=100)
pr = d(initialize_policy_state(env, pl, jax.tree.map(jnp.asarray, o.rollout), jax.tree.map(jnp.asarray, o.roster)))
sr = rr.initialize(d(o.rollout), d(o.setup), d(o.squad), d(o.management), d(o.roster), pr)

# 초기 정책 state 비교
la, ra = jax.tree.leaves(sl.player_policy_state.rule), jax.tree.leaves(sr.player_policy_state)
bad = [i for i, (a, b) in enumerate(zip(la, ra)) if not np.array_equal(np.asarray(a), np.asarray(b))]
print("init policy-state leaves differing:", bad, "of", len(la))
names = type(sr.player_policy_state)._fields
print("fields differing:", [names[i] for i in bad] if len(names) == len(la) else "n/a")
done = 0
for n in (1, 4, 20, 75, 200, 300, 300, 300, 300):
    sl = runner.run(sl, d(o.squad), key, num_steps=n).state
    sr = rr.run(sr, d(o.squad), key, num_steps=n).state
    done += n
    diff = float(np.abs(np.asarray(sl.rollout.state.players.position) - np.asarray(sr.rollout.state.players.position)).max())
    print("after", done, "steps: max pos diff", diff, flush=True)
