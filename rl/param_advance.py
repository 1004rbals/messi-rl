"""신경망 파라미터를 경기마다 복사하지 않는 managed advance.

footballworld.rollout.make_managed_advance와 같은 로직(같은 내부 헬퍼 사용)이지만,
정책 step이 `step(params, observations, roster, state, key)`로 파라미터를 따로 받는다.
파라미터는 while_loop carry에 들어가지 않고 클로저로만 쓰이므로 vmap에서 in_axes=None으로
경기 축 없이 공유된다. (라이브러리 버전은 정책 state 안에 파라미터를 둬야 해서 B=512에서
파라미터 복사만 1.4GB, 실행 중 최대 메모리 약 12GB였다.)

src/footballworld는 수정하지 않는다. ManagedBatchRunner의 `_advance`만 이 커널로 바꿔 끼운다.
"""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

import footballworld.rollout as R
from footballworld.policies.player import validate_player_policy_step


def make_param_managed_advance(env, policy, num_steps: int):
    fulltime_tick, _ = env.match.clock_ticks(env.timebase)
    minimum_team_players = env.match.minimum_team_players

    def kernel(params, initial_rollout, setup, roster, initial_policy_state, manager_state, step_budget, match_key):
        safe_budget = R._runtime_step_budget(step_budget, num_steps)
        initial_boundary = R._management_boundary(initial_rollout, manager_state, fulltime_tick=fulltime_tick,
                                                  minimum_team_players=minimum_team_players)
        initial_terminated, initial_truncated = R._terminal_status(env, initial_rollout)

        def continue_running(carry):
            _, _, steps_executed, boundary, terminated, truncated = carry
            return (~boundary.required) & (steps_executed < safe_budget) & (~terminated) & (~truncated)

        def advance(carry):
            current_rollout, policy_state, steps_executed, _, _, _ = carry
            observations = env.observe_all_si(current_rollout)
            policy_step = policy.step_with_params(params, observations, roster, policy_state, match_key,
                                                  rollout=current_rollout)
            validate_player_policy_step(policy_step, policy_state)
            step = R._step_assuming_live(env, current_rollout, setup, policy_step.action,
                                         R._transition_key(match_key, current_rollout))
            next_boundary = R._management_boundary(step.rollout, manager_state, fulltime_tick=fulltime_tick,
                                                   minimum_team_players=minimum_team_players)
            return (step.rollout, policy_step.state, steps_executed + jnp.int32(1), next_boundary,
                    step.terminated, step.truncated)

        final_rollout, final_policy_state, steps_executed, boundary, terminated, truncated = jax.lax.while_loop(
            continue_running, advance,
            (initial_rollout, initial_policy_state, jnp.int32(0), initial_boundary, initial_terminated,
             initial_truncated))
        return R.ManagedAdvanceResult(
            final_rollout=final_rollout, final_policy_state=final_policy_state, steps_executed=steps_executed,
            manager_required=boundary.required, restart_required=boundary.restart_required,
            goalkeeper_team_mask=boundary.goalkeeper_team_mask, manager_team_mask=boundary.team_mask,
            budget_exhausted=steps_executed >= safe_budget, terminated=terminated, truncated=truncated)

    return kernel


class _AdvanceWithParams:
    """runner._advance 자리에 들어가는 호출 객체. run() 전에 .params를 설정한다."""

    def __init__(self, fn):
        self.fn = fn
        self.params = None

    def __call__(self, *args):
        return self.fn(self.params, *args)


def with_param_advance(runner, policy):
    fn = jax.jit(jax.vmap(make_param_managed_advance(runner.env, policy, runner.chunk_steps),
                          in_axes=(None, 0, 0, 0, 0, 0, 0, 0)))
    adv = _AdvanceWithParams(fn)
    return dataclasses.replace(runner, _advance=adv), adv
