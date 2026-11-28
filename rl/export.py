"""제출용 export: "선수 관측을 받아 행동을 내는 순수 함수"와 FootballWorld PlayerPolicy 어댑터.

파일 형식 (pickle dict): actor(numpy 파라미터), n_feat, hidden, feature_version, obs_schema(관측 layout fingerprint).

순수 함수:
    act(params, obs_si, roster, tactics, team, key, deterministic) -> (intent[11], continuous[11,7], slots[11])
  - obs_si: env.observe_all_si(rollout) (관측자 축 22), roster: env.roster_metadata_si(...)
  - tactics: rl.features.Tactics (감독이 정한 포메이션 위치/역할). 없으면 empty_tactics()를 쓰되,
    학습 때와 입력 분포가 달라지므로 가능하면 실제 값을 준다.
PlayerPolicy 어댑터(make_player_policy): 22명 행동을 내고 우리 팀 슬롯만 신경망, 나머지는 MOVE/0.
  교체/전술 변경 때 apply_management_tactics 훅으로 tactics를 갱신한다.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.action import IntentAction
from footballworld.policies.player import PlayerPolicyStep

from rl.features import FEATURE_VERSION, Tactics, empty_tactics, encode, tactics_for_team
from rl.model import sample_action
from rl.train_env import team_slots



def export(ckpt_path, out_path, env=None):
    ck = pickle.load(open(ckpt_path, "rb"))
    meta = dict(actor=jax.tree.map(np.asarray, ck["actor"]), n_feat=ck["n_feat"], hidden=ck.get("hidden"),
                feature_version=FEATURE_VERSION, source=str(ckpt_path))
    if env is not None:
        from rl.pool import load
        o = load("eval24", 900000, ("gegenpress", "gegenpress"))
        obs = env.observe_all(jax.tree.map(jnp.asarray, o.rollout))
        meta["obs_schema"] = env.player_observation_spec(jax.tree.map(lambda x: x[0], obs)).fingerprint
    with open(out_path, "wb") as f:
        pickle.dump(meta, f)
    return meta


def load_exported(path):
    meta = pickle.load(open(path, "rb"))
    return jax.tree.map(jnp.asarray, meta["actor"]), meta


def make_act(env):
    def act(params, obs_si, roster, tactics: Tactics, team, key, deterministic=True):
        feats, avail, _ = encode(env, obs_si, roster, tactics)
        sel = team_slots(roster.team_id, team)
        intent, cont, _ = sample_action(params, feats[sel], avail[sel], key, deterministic)
        return intent, jnp.clip(cont, -1.0, 1.0), sel
    return act


class ExportedState(NamedTuple):
    params: object
    tactics: Tactics


@dataclass(frozen=True)
class NNPlayerPolicy:
    """FootballWorld PlayerPolicy. params는 state 안에 둔다(가중치 교체 시 재컴파일 없음)."""
    env: object
    params: object
    team: int
    deterministic: bool = True

    def initialize(self, observations, roster):
        return ExportedState(self.params, empty_tactics(roster.team_id.shape[-1]))

    def step(self, observations, roster, state, match_key):
        tick = jnp.asarray(observations.match.control_tick, jnp.int32).reshape(-1)[0]
        intent, cont, sel = make_act(self.env)(state.params, observations, roster, state.tactics, self.team,
                                               jax.random.fold_in(match_key, tick), self.deterministic)
        n = roster.team_id.shape[-1]
        full_i = jnp.zeros((n,), jnp.int32).at[sel].set(intent)
        full_c = jnp.zeros((n, 7), jnp.float32).at[sel].set(cont)
        return PlayerPolicyStep(IntentAction.from_array(full_i, full_c), state)

    def apply_management_tactics(self, env, rollout, management, roster, state):
        return state._replace(tactics=tactics_for_team(env, rollout, management, roster))

    def refresh_roster_state(self, env, rollout, old_roster, roster, state):
        return state
