"""같은 배치 크기에서 다른 행의 내용이 한 행의 결과에 영향을 주지 않는지 확인."""
import jax, jax.numpy as jnp, numpy as np
from footballworld import FootballWorld
from rl.league import make_league_runner, play_matches, plan_code
from rl.pool import load

env = FootballWorld()
a = (900000, ("gegenpress", "catenaccio"))
b = (900001, ("catenaccio", "zona_mista"))
runner, player, init_player = make_league_runner(env)
def go(cases):
    ops = [load("eval24", s, p) for s, p in cases]
    keys = jnp.stack([jax.random.key(o.seed) for o in ops])
    plans = np.array([[plan_code(x), plan_code(y)] for _, (x, y) in cases])
    return play_matches(env, runner, init_player, ops, keys, plans, num_steps=1500, log=lambda *_: None)
r1 = go([a, b]); r2 = go([a, a])
print("row0 [a,b] vs [a,a] max diff", float(np.abs(r1.final_position[0] - r2.final_position[0]).max()))
print("[a,a] row0 vs row1", float(np.abs(r2.final_position[0] - r2.final_position[1]).max()))
