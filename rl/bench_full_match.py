"""Step 0: 전체 90분 managed match(규칙 기반 선수+감독, 교체, 하프타임, 추가시간) 시간 측정."""
from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from rl.match_setup import opening, rule_policies, stack
from rl.vmap_managed import make_vmap_managed_batch_runner
from footballworld import FootballWorld, initialize_policy_state, make_managed_batch_runner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=300)
    ap.add_argument("--vmap", action="store_true")
    ap.add_argument("--plans", nargs=2, default=["gegenpress", "catenaccio"])
    ap.add_argument("--seed0", type=int, default=5000)
    ap.add_argument("--unique", type=int, default=32, help="호스트 오프닝 생성 수 (경기당 ~5.7s, ~75MB 누수)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    env = FootballWorld()
    plans = tuple(a.plans)
    player, manager = rule_policies(env, plans)
    uniq = [opening(env, a.seed0 + i, plans) for i in range(min(a.batch, a.unique))]
    rows = [uniq[i % len(uniq)] for i in range(a.batch)]  # 로스터는 반복, 경기 key는 행마다 다름
    created = [r[0] for r in rows]
    rosters = [r[1] for r in rows]
    keys = jnp.stack([jax.random.key(a.seed0 + i) for i in range(a.batch)])
    factory = make_vmap_managed_batch_runner if a.vmap else make_managed_batch_runner
    runner = factory(env, player_policy=player, manager_policy=manager, chunk_steps=a.chunk)
    pstate = stack([initialize_policy_state(env, player, c.reset.rollout, r) for c, r in zip(created, rosters)])
    squads = stack([c.management.squad for c in created])
    state = runner.initialize(
        stack([c.reset.rollout for c in created]), stack([c.reset.setup for c in created]),
        squads, stack([c.management.state for c in created]), stack(rosters), pstate,
    )
    t0 = time.perf_counter()
    total_steps = np.zeros(a.batch, np.int64)
    total_dec = np.zeros(a.batch, np.int64)
    seg = 3000  # 진행 상황을 보기 위해 5분(경기 시간) 단위로 나눠 실행
    while True:
        res = runner.run(state, squads, keys, num_steps=seg)
        state = res.state
        total_steps += res.steps_executed
        total_dec += res.manager_decisions
        el = time.perf_counter() - t0
        print(json.dumps(dict(elapsed_s=round(el, 1), steps_mean=float(total_steps.mean()))), flush=True)
        if np.all(res.steps_executed < seg):
            break
    wall = time.perf_counter() - t0
    score = np.asarray(jax.device_get(state.rollout.state.score))
    rec = dict(batch=a.batch, vmap=a.vmap, chunk=a.chunk, plans=plans, wall_s=round(wall, 1),
               match_steps=total_steps.tolist(), manager_decisions=total_dec.tolist(),
               score=score.tolist(), env_steps_per_s=round(total_steps.sum() / wall, 1),
               note="wall_s includes JIT compile")
    print(json.dumps(rec), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
