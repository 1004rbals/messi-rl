"""토너먼트 '크랙' 점검용 손으로 짠 상대 (평가 전용).

다른 학생 정책 중 학습 때 본 적 없는 유형을 흉내 낸다. 대부분 규칙 선수 정책의 행동(rule_action)을 바탕으로
일부만 바꾼다. 좌표는 각 선수의 공격 방향 기준(자기 골 x=-52.5, 상대 골 x=+52.5).
의도 번호: MOVE 0, CONTROL 1, PASS 2, SHOT 3, CLEAR 4, CHALLENGE 5. 연속값: move(2), force_to_ball(2), launch, spin(2).

사용: install() 후 TrainEnv 행의 opp_idx를 BASE + k로 주고 opp_nn=True로 둔다.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

import rl.train_env as TE

BASE = 100
MOVE, CONTROL, PASS, SHOT, CLEAR, CHALLENGE = range(6)
GOAL_X = 52.5

NAMES = [
    "random",        # 0 완전 무작위 (학습이 거의 안 된 정책)
    "statue",        # 1 가만히 서 있음 (재개만 시간 초과로 강제 처리)
    "swarm",         # 2 전원 공 쫓기 + 닿으면 슛/태클 (동네 축구)
    "bus",           # 3 전원 자기 페널티 박스 앞으로 내려가 수비, 공 오면 걷어내기 (극단적 수비)
    "rule_shooter",  # 4 규칙 정책인데 패스할 상황에서 모두 슛 (우리와 비슷한 원거리 슛형)
    "rule_hoofer",   # 5 규칙 정책인데 패스/슛을 전방 롱볼 걷어내기로
    "rule_tackler",  # 6 규칙 정책 + 공 근처면 무조건 태클 (거친 압박, 파울 유도)
    "rule_noisy",    # 7 규칙 정책 + 연속값 잡음, 20% 무작위 의도 (어설프게 모방한 정책)
    "rule_highline", # 8 규칙 정책 + 전원 앞으로 끌어올림 (높은 수비 라인)
    "rule_deep",     # 9 규칙 정책 + 전원 뒤로 (깊은 수비 블록)
]


def _unit(v, eps=1e-6):
    n = jnp.linalg.norm(v, axis=-1, keepdims=True)
    return v / jnp.maximum(n, eps), n


def scripted(obs, roster, osel, rule_action, key, opp_idx):
    """상대 팀 11명(osel)의 (intent[11], cont[11,7], 적용 여부)."""
    pos = obs.self_state.position[osel]                 # [11,2]
    ball = obs.ball.relative_state[osel]                # [11,9] (상대 위치 3, 속도 3, 회전 3)
    brel = ball[:, :2]
    bdir, bdist = _unit(brel)
    bdist = bdist[:, 0]
    ball_abs = pos + brel
    to_goal, _ = _unit(jnp.stack([GOAL_X - ball_abs[:, 0], -ball_abs[:, 1]], -1))
    r_int = rule_action.intent[osel]
    r_c = rule_action.as_continuous_array()[osel]
    gk = roster.is_goalkeeper[osel] if hasattr(roster, "is_goalkeeper") else jnp.zeros((osel.shape[0],), bool)
    k1, k2, k3 = jax.random.split(key, 3)
    coin = jax.random.bernoulli(k1, 0.5, (osel.shape[0],))
    near = bdist < 2.0
    zeros = jnp.zeros_like(r_c)

    def cont(move, force, launch):
        c = zeros.at[:, 0:2].set(move).at[:, 2:4].set(force).at[:, 4].set(launch)
        return jnp.clip(c, -1.0, 1.0)

    def random_():
        return (jax.random.randint(k2, (osel.shape[0],), 0, 6),
                jax.random.uniform(k3, r_c.shape, minval=-1.0, maxval=1.0))

    def statue():
        return jnp.full_like(r_int, MOVE), zeros

    def swarm():
        i = jnp.where(near, jnp.where(coin, SHOT, CHALLENGE), MOVE)
        return i, cont(bdir, to_goal, 0.2)

    def bus():
        tgt = jnp.stack([jnp.full_like(pos[:, 0], -44.0), jnp.clip(pos[:, 1], -18.0, 18.0)], -1)
        d, dn = _unit(tgt - pos)
        mv = d * jnp.minimum(dn, 1.0)
        # 공이 우리 진영 30m 안이면 가까운 선수는 공으로
        mv = jnp.where(((ball_abs[:, 0] < -22.0) & (bdist < 12.0))[:, None], bdir, mv)
        i = jnp.where(near, jnp.where(coin, CLEAR, CHALLENGE), MOVE)
        i = jnp.where(gk, r_int, i)
        c = jnp.where(gk[:, None], r_c, cont(mv, jnp.broadcast_to(jnp.array([1.0, 0.0]), mv.shape), 0.5))
        return i, c

    def rule_shooter():
        sh = r_int == PASS
        i = jnp.where(sh, SHOT, r_int)
        c = jnp.where(sh[:, None], r_c.at[:, 2:4].set(to_goal), r_c)
        return i, c

    def rule_hoofer():
        hf = (r_int == PASS) | (r_int == SHOT)
        i = jnp.where(hf, CLEAR, r_int)
        c = jnp.where(hf[:, None], r_c.at[:, 2:4].set(jnp.array([1.0, 0.0])).at[:, 4].set(0.6), r_c)
        return i, c

    def rule_tackler():
        t = (bdist < 2.5) & ~gk
        return jnp.where(t, CHALLENGE, r_int), jnp.where(t[:, None], r_c.at[:, 0:2].set(bdir), r_c)

    def rule_noisy():
        rnd = jax.random.bernoulli(k1, 0.2, (osel.shape[0],))
        i = jnp.where(rnd, jax.random.randint(k2, (osel.shape[0],), 0, 6), r_int)
        return i, jnp.clip(r_c + 0.5 * jax.random.normal(k3, r_c.shape), -1.0, 1.0)

    def shift(dx):
        def f():
            c = r_c.at[:, 0].add(jnp.where(gk, 0.0, dx))
            return r_int, jnp.clip(c, -1.0, 1.0)
        return f

    fns = [random_, statue, swarm, bus, rule_shooter, rule_hoofer, rule_tackler, rule_noisy, shift(0.5), shift(-0.5)]
    k = jnp.clip(opp_idx - BASE, 0, len(fns) - 1)
    i, c = jax.lax.switch(k, fns)
    return i.astype(jnp.int32), c.astype(jnp.float32), opp_idx >= BASE


def install():
    TE.SCRIPTED = scripted
