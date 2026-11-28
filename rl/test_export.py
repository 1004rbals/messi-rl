"""export한 정책이 학습 때 정책과 같은 행동을 내는지 검증 (결정적 모드)."""
import sys
import jax, jax.numpy as jnp, numpy as np
from footballworld import FootballWorld
from rl.export import NNPlayerPolicy, export, load_exported, make_act
from rl.features import encode, tactics_for_team
from rl.model import actor_forward
from rl.eval_nn import load_actor
from rl.pool import load
from rl.train_env import team_slots

ckpt, out = sys.argv[1], sys.argv[2]
env = FootballWorld()
meta = export(ckpt, out, env)
params, meta2 = load_exported(out)
actor, _ = load_actor(ckpt)
print("obs_schema", meta2.get("obs_schema"), "feature", meta2["feature_version"])
act = jax.jit(make_act(env), static_argnums=(4, 6))
worst = 0
for seed, plans in [(900000, ("gegenpress", "catenaccio")), (900005, ("zona_mista", "salida_lavolpiana"))]:
    o = load("eval24", seed, plans)
    ro, roster, mg = (jax.tree.map(jnp.asarray, x) for x in (o.rollout, o.roster, o.management))
    tac = tactics_for_team(env, ro, mg, roster)
    obs = env.observe_all_si(ro)
    for team in (0, 1):
        i, c, sel = act(params, obs, roster, tac, team, jax.random.key(0), True)
        feats, avail, _ = encode(env, obs, roster, tac)
        logits, mean, _ = actor_forward(actor, feats, avail)
        ref_i = jnp.argmax(logits, -1)[sel]; ref_c = jnp.clip(mean, -1, 1)[sel]
        d = float(jnp.abs(c - ref_c).max()); worst = max(worst, d)
        print(seed, team, "intent equal", bool((i == ref_i).all()), "cont max diff", d, "slots", np.asarray(sel).tolist()[:3])
    pol = NNPlayerPolicy(env, params, team=1)
    st = pol.apply_management_tactics(env, ro, mg, roster, pol.initialize(obs, roster))
    step = pol.step(obs, roster, st, jax.random.key(1))
    sel = team_slots(roster.team_id, 1)
    i, c, _ = act(params, obs, roster, tac, 1, jax.random.key(0), True)
    print("  PlayerPolicy adapter intent equal", bool((step.action.intent[sel] == i).all()),
          "cont diff", float(jnp.abs(step.action.as_continuous_array()[sel] - c).max()))
print("PASS" if worst < 1e-5 else "FAIL", worst)
