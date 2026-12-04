"""여러 경기를 한 배치로 돌리는 managed match 러너 (행마다 전술/정책이 다를 수 있음).

- 선수: 규칙 기반 정책 하나를 22명 전체에 대해 돌린다. 전술 코드는 정책 state의
  `team_tactical_plan` 배열이므로 행마다 다르게 넣어도 재컴파일이 없다.
  (선택) 신경망이 맡는 팀은 `override` 함수가 행동을 덮어쓴다.
- 감독: 전술별 규칙 감독 5개를 모두 돌리고, 팀마다 자기 전술 감독의 명령을 고른다.
  감독 명령/상태는 모두 팀 축(2)이 맨 앞이다. 감독은 재개 때만 돌아서 비용이 작다.
- 배치는 rl.vmap_managed (lax.map 대신 vmap)로 묶는다.
- 의도별 요청 횟수를 팀별로 센다 (경기장 위 선수만).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from footballworld import FootballWorld
from footballworld.policies.manager import NO_POLICY_PARAMETERS, ManagerPolicyStep
from footballworld.policies.player import PlayerPolicyStep
from footballworld.rollout import apply_management_tactics, refresh_policy_state

from rl.match_setup import TACTICS, rule_policies, stack
from rl.pool import Opening
from rl.vmap_managed import make_vmap_managed_batch_runner

NUM_INTENTS = 6
INTENT_NAMES = ("MOVE", "CONTROL", "PASS", "SHOT", "CLEAR", "CHALLENGE")
FULL_MATCH_STEPS = 80_000  # 상한. 실제 경기는 종료 휘슬에서 끝난다 (~56,500)


def plan_code(name: str) -> int:
    return TACTICS.index(name)


class LeagueState(NamedTuple):
    rule: Any              # RulePolicyState (team_tactical_plan 포함)
    counts: jax.Array      # [2, 6] int32 팀별 의도 요청 횟수
    extra: Any             # override 정책의 state (없으면 0)


@dataclass(frozen=True)
class LeaguePlayer:
    """PlayerPolicy 계약을 따르는 합성 선수 정책."""

    env: FootballWorld
    rule: Any
    # override(obs, roster, rule_action, extra, key, params) -> (action, extra)
    override: Callable | None = None
    extra_init: Callable | None = None

    def initialize(self, observations, roster):
        extra = jnp.zeros((), jnp.int32) if self.extra_init is None else self.extra_init(observations, roster)
        return LeagueState(self.rule.initialize(observations, roster),
                           jnp.zeros((2, NUM_INTENTS), jnp.int32), extra)

    def step(self, observations, roster, state, match_key):
        return self.step_with_params(None, observations, roster, state, match_key)

    def step_with_params(self, params, observations, roster, state, match_key, rollout=None):
        out = self.rule.step(observations, roster, state.rule, match_key)
        action, extra = out.action, state.extra
        if self.override is not None:
            if rollout is None:
                action, extra = self.override(observations, roster, action, extra, match_key, params)
            else:
                action, extra = self.override(observations, roster, action, extra, match_key, params, rollout=rollout)
        n = roster.team_id.shape[-1]
        idx = jnp.arange(n)
        active = observations.valid & observations.players.on_pitch[idx, idx] & ~observations.players.sent_off[idx, idx]
        onehot = jax.nn.one_hot(action.intent, NUM_INTENTS, dtype=jnp.int32) * active[:, None]
        team = jax.nn.one_hot(roster.team_id, 2, dtype=jnp.int32)  # [n, 2]
        counts = state.counts + team.T @ onehot
        return PlayerPolicyStep(action, LeagueState(out.state, counts, extra))

    # managed batch runner 훅 (교체/전술 변경 시)
    def refresh_roster_state(self, env, rollout, old_roster, roster, state):
        return state._replace(rule=refresh_policy_state(env, self.rule, rollout, old_roster, roster, state.rule))

    def apply_management_tactics(self, env, rollout, management, roster, state):
        return state._replace(rule=apply_management_tactics(env, self.rule, rollout, management, roster, state.rule))


class MultiPlanManagerState(NamedTuple):
    inner: Any
    plans: jax.Array  # [2] int32


@dataclass(frozen=True)
class MultiPlanManager:
    managers: tuple

    def initialize(self, observations, parameters):
        return MultiPlanManagerState(self.managers[0].initialize(observations, parameters),
                                     jnp.zeros((2,), jnp.int32))

    def step(self, observations, match_key, state, parameters):
        outs = [m.step(observations, match_key, state.inner, parameters) for m in self.managers]
        teams = jnp.arange(2)

        def pick(*leaves):
            return jnp.stack(leaves)[state.plans, teams]

        command = jax.tree.map(pick, *[o.command for o in outs])
        inner = jax.tree.map(pick, *[o.state for o in outs])
        return ManagerPolicyStep(command, MultiPlanManagerState(inner, state.plans))


def make_league_runner(env: FootballWorld, chunk: int = 100, override=None, extra_init=None):
    rule_player, _ = rule_policies(env, (TACTICS[0], TACTICS[0]))
    managers = tuple(rule_policies(env, (t, t))[1] for t in TACTICS)
    player = LeaguePlayer(env, rule_player, override, extra_init)
    runner = make_vmap_managed_batch_runner(env, player_policy=player,
                                            manager_policy=MultiPlanManager(managers), chunk_steps=chunk)
    init_player = jax.jit(jax.vmap(lambda ro, r: player.initialize(env.observe_all_si(ro), r)))
    return runner, player, init_player


class MatchResults(NamedTuple):
    score: np.ndarray        # [B, 2]
    steps: np.ndarray        # [B]
    counts: np.ndarray       # [B, 2, 6]
    manager_decisions: np.ndarray
    wall_s: float
    final_position: np.ndarray  # [B, 22, 2] 검증용


def play_matches(env, runner, init_player, openings: Sequence[Opening], match_keys: jax.Array,
                 plans: np.ndarray, num_steps: int = FULL_MATCH_STEPS, log=print) -> MatchResults:
    """openings[i]를 plans[i]=(team0 전술코드, team1 전술코드)로 끝까지 진행."""
    import time

    to_dev = lambda name: jax.tree.map(jnp.asarray, stack([getattr(o, name) for o in openings]))
    rollout, setup, squad, management, roster = (to_dev(n) for n in
                                                 ("rollout", "setup", "squad", "management", "roster"))
    plans = jnp.asarray(plans, jnp.int32)
    pstate = init_player(rollout, roster)
    pstate = pstate._replace(rule=pstate.rule._replace(team_tactical_plan=plans))
    state = runner.initialize(rollout, setup, squad, management, roster, pstate)
    state = state._replace(manager=state.manager._replace(
        policy=state.manager.policy._replace(plans=plans)))
    B = len(openings)
    steps = np.zeros(B, np.int64)
    decisions = np.zeros(B, np.int64)
    t0 = time.perf_counter()
    seg = 6000  # 10분(경기 시간)마다 진행 상황 출력
    remaining = num_steps
    while remaining > 0:
        res = runner.run(state, squad, match_keys, num_steps=min(seg, remaining))
        state = res.state
        steps += res.steps_executed
        decisions += res.manager_decisions
        remaining -= seg
        log(f"  steps mean {steps.mean():.0f}  elapsed {time.perf_counter() - t0:.0f}s")
        if np.all(res.steps_executed < seg):
            break
    score, counts, pos = jax.device_get((state.rollout.state.score, state.player_policy_state.counts,
                                         state.rollout.state.players.position))
    return MatchResults(np.asarray(score), steps, np.asarray(counts), decisions,
                        time.perf_counter() - t0, np.asarray(pos))
