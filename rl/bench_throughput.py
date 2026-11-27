"""Step 0: 11대11 처리량 측정.

mode=advance : 감독 없는 make_advance (lax.map 배치, footballworld 기본)
mode=vmap    : make_advance를 jax.vmap으로 배치 (실험)
mode=managed : make_managed_batch_runner (규칙 기반 감독/교체 포함)
결과는 JSONL 한 줄씩 out 파일에 추가한다.
"""
from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np

from rl.match_setup import opening, rule_policies, stack
from footballworld import FootballWorld, initialize_policy_state, make_advance, make_managed_batch_runner
from footballworld.batching import batch_rollout
from rl.vmap_managed import make_vmap_managed_batch_runner


def build(env, B, plans, seed0=1000):
    uniq = [opening(env, seed0 + i, plans) for i in range(min(B, 64))]
    rows = [uniq[i % len(uniq)] for i in range(B)]  # 64개 넘는 배치는 로스터를 반복 사용 (처리량 측정용)
    created = [r[0] for r in rows]
    rosters = [r[1] for r in rows]
    keys = jnp.stack([jax.random.key(seed0 + i) for i in range(B)])
    return created, rosters, keys


def block(x):
    jax.tree.map(lambda a: a.block_until_ready() if hasattr(a, "block_until_ready") else a, x)


def noop_policy():
    """모든 선수가 MOVE+0을 내는 정책: 환경 step만의 비용을 재기 위함."""
    from footballworld.core.action import IntentAction
    from footballworld.policies.player import FunctionalPlayerPolicy, PlayerPolicyStep

    def init(obs, roster):
        return jnp.zeros((), jnp.int32)

    def step(obs, roster, state, key):
        n = roster.team_id.shape[-1]
        act = IntentAction.from_array(jnp.zeros((n,), jnp.int32), jnp.zeros((n, 7), jnp.float32))
        return PlayerPolicyStep(act, state)

    return FunctionalPlayerPolicy(init, step)


def run_advance(env, B, T, reps, plans, use_vmap, noop=False):
    player = noop_policy() if noop else rule_policies(env, plans)[0]
    created, rosters, keys = build(env, B, plans)
    rollouts = stack([c.reset.rollout for c in created])
    setups = stack([c.reset.setup for c in created])
    roster = stack(rosters)
    pstate = stack([initialize_policy_state(env, player, c.reset.rollout, r) for c, r in zip(created, rosters)])
    one = make_advance(env, player, num_steps=T)
    fn = jax.jit(jax.vmap(one) if use_vmap else batch_rollout(one))
    t0 = time.perf_counter()
    out = fn(rollouts, setups, roster, pstate, keys)
    block(out)
    compile_s = time.perf_counter() - t0
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn(out.final_rollout if hasattr(out, "final_rollout") else out.rollout, setups, roster,
                 out.final_policy_state if hasattr(out, "final_policy_state") else out.policy_state, keys)
        block(out)
        times.append(time.perf_counter() - t0)
    return compile_s, times


def run_managed(env, B, T, reps, plans, chunk, use_vmap=False):
    player, manager = rule_policies(env, plans)
    created, rosters, keys = build(env, B, plans)
    factory = make_vmap_managed_batch_runner if use_vmap else make_managed_batch_runner
    runner = factory(env, player_policy=player, manager_policy=manager, chunk_steps=chunk)
    pstate = stack([initialize_policy_state(env, player, c.reset.rollout, r) for c, r in zip(created, rosters)])
    squads = stack([c.management.squad for c in created])
    state = runner.initialize(
        stack([c.reset.rollout for c in created]), stack([c.reset.setup for c in created]),
        squads, stack([c.management.state for c in created]), stack(rosters), pstate,
    )
    t0 = time.perf_counter()
    res = runner.run(state, squads, keys, num_steps=T)
    block(res.state.rollout)
    compile_s = time.perf_counter() - t0
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        res = runner.run(res.state, squads, keys, num_steps=T)
        block(res.state.rollout)
        times.append(time.perf_counter() - t0)
    return compile_s, times, int(res.manager_decisions.sum()), int(res.steps_executed.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["advance", "vmap", "vmap_noop", "managed", "managed_vmap"], required=True)
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=300)
    ap.add_argument("--plans", nargs=2, default=["gegenpress", "catenaccio"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    env = FootballWorld()
    for B in a.batch:
        extra = {}
        if a.mode.startswith("managed"):
            c, times, dec, ex = run_managed(env, B, a.steps, a.reps, tuple(a.plans), a.chunk, a.mode == "managed_vmap")
            extra["manager_decisions_last_rep"] = dec
            extra["steps_executed_last_rep"] = ex
            extra["chunk"] = a.chunk
        else:
            c, times = run_advance(env, B, a.steps, a.reps, tuple(a.plans), a.mode != "advance", a.mode == "vmap_noop")
        best = min(times)
        rec = dict(mode=a.mode, batch=B, steps=a.steps, compile_plus_first_s=round(c, 2),
                   run_s=[round(t, 3) for t in times], env_steps_per_s=round(B * a.steps / best, 1),
                   player_decisions_per_s=round(22 * B * a.steps / best, 1), **extra)
        print(json.dumps(rec), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
