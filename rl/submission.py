"""리그 제출용 팀 정책 (submissions/README.md 규약).

- 입력: 자기 팀 11명의 SI 관측 행, 22명 SI 로스터, 상태, match_key.
- 상태: 감독이 정한 포메이션 정보(자기 팀 anchor/role, 정규화) — apply_tactics로 갱신. 수백 바이트.
- 출력: 11명의 IntentAction (결정적: 최빈 의도, 그 의도의 평균 연속값을 [-1, 1]로 clip).
학습 때와 같은 특성 인코딩(rl.features.encode)과 actor(rl.model.sample_action)를 쓴다.

사용:
  python -m rl.submission --ckpt champions/<이름>/policy_export.pkl --handle <github-id> --name "..." [--dry-run]
  --dry-run이면 임시 폴더에 저장해 계산량만 보고한다.
"""
from __future__ import annotations

import argparse
import pickle
import tempfile
from typing import NamedTuple

import jax
import jax.numpy as jnp

import footballworld as fw
from footballworld.core.action import IntentAction
from footballworld.environment.normalization import normalize_player_tactics
from footballworld.policies.player import PlayerPolicyStep

from rl.features import Tactics, encode
from rl.model import sample_action

N_SLOTS = 22


class SubState(NamedTuple):
    anchor: jax.Array  # [2, 22, 2] 정규화 포메이션 위치 (자기 팀 줄만 채움)
    role: jax.Array    # [2, 22] int32, 없으면 -1


class NNTeamPolicy:
    def __init__(self, actor, env=None):
        self.actor = jax.tree.map(jnp.asarray, actor)
        self.env = env or fw.FootballWorld()
        self.ctx = self.env.normalization_context()

    def initialize(self, observations, roster):
        return SubState(jnp.zeros((2, N_SLOTS, 2), jnp.float32), jnp.full((2, N_SLOTS), -1, jnp.int32))

    def step(self, observations, roster, state, match_key):
        feats, avail, _ = encode(self.env, observations, roster, Tactics(state.anchor, state.role))
        intent, cont, _ = sample_action(self.actor, feats, avail, match_key, True)
        action = IntentAction.from_array(intent, jnp.clip(cont, -1.0, 1.0))
        return PlayerPolicyStep(action=action, state=state)

    def apply_tactics(self, tactics, roster, state):
        """SI 포메이션 관측(자기 팀) → 학습 때와 같은 정규화 값으로 상태에 저장."""
        n = normalize_player_tactics(tactics, self.ctx)
        team = jnp.clip(jnp.asarray(n.team, jnp.int32).reshape(-1)[0], 0, 1)
        own = roster.team_id == team
        anchor = jnp.where(own[:, None], jnp.asarray(n.formation_anchor, jnp.float32).reshape(N_SLOTS, 2), 0.0)
        role = jnp.where(own, jnp.asarray(n.formation_role, jnp.int32).reshape(N_SLOTS), -1)
        valid = jnp.asarray(n.valid).reshape(-1)[0]
        new = SubState(state.anchor.at[team].set(anchor), state.role.at[team].set(role))
        return jax.tree.map(lambda a, b: jnp.where(valid, a, b), new, state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--handle", default="dryrun")
    ap.add_argument("--name", default=None)
    ap.add_argument("--description", default="MESSI league entry (attention actor, PPO + self-play league)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    actor = pickle.load(open(a.ckpt, "rb"))["actor"]
    policy = NNTeamPolicy(actor)
    out = tempfile.mkdtemp() if a.dry_run else f"submissions/{a.handle}"
    try:
        sub = fw.save_submission(policy, out, name=a.name or a.handle, description=a.description)
        print(f"OK {out}: {sub.size_bytes:,} bytes, {sub.flops_per_decision:,.0f} flops/decision, "
              f"{sub.decision_memory_bytes:,} bytes memory, {sub.state_bytes:,} bytes state", flush=True)
    except Exception as e:  # 제한 초과 등
        print(f"REJECTED: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
