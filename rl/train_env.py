"""학습용 경기 래퍼: 우리 신경망 팀 vs 교체 가능한 상대, managed match 경로.

- 행(경기)마다: 우리 팀 쪽(team0/team1), 양 팀 규칙 전술(감독 포메이션 + 규칙 상대 행동),
  상대가 신경망(과거 체크포인트)인지 여부가 다르다. 재컴파일 없이 바뀐다.
- 정책 state(Extra) 안에 고정 크기 궤적 버퍼 [T, 11]를 두고 매 step 기록한다.
  managed advance는 프레임별 출력을 주지 않기 때문이다.
- 보상 원료(점수, 공 위치, 재개/라이브 여부)를 기록하고 보상 계산은 학습 코드가 한다.
- segment(T step)가 끝나면 버퍼를 꺼내고, 경기가 끝난 행은 pool의 새 로스터 + 새 경기 key로 교체한다.
  terminated(경기 종료, bootstrap 0)와 truncated(segment 절단, 다음 상태 가치로 bootstrap)를 구분한다.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from footballworld import FootballWorld
from footballworld.core.action import IntentAction
from footballworld.policies.manager import NO_POLICY_PARAMETERS, initialize_manager_boundary_state

from rl.features import Tactics, empty_tactics, encode, tactics_for_team
from rl.league import LeaguePlayer, MultiPlanManager, LeagueState
from rl.match_setup import TACTICS, rule_policies, stack
from rl.model import N_CONT, sample_action
from rl.pool import Opening
from rl.param_advance import with_param_advance
from rl.vmap_managed import make_vmap_managed_batch_runner

TEAM = 11  # 팀당 슬롯 수 (11대11)


class Buffer(NamedTuple):
    feat: jax.Array      # [T, 11, F] bfloat16
    avail: jax.Array     # [T, 11, 6] bool
    active: jax.Array    # [T, 11] bool
    intent: jax.Array    # [T, 11] int32
    cont: jax.Array      # [T, 11, 7] float32 (clip 전 샘플)
    logp: jax.Array      # [T, 11] float32
    rule_intent: jax.Array  # [T, 11] int32 (같은 상황의 규칙 정책 행동: BC/KL 참고용)
    rule_cont: jax.Array    # [T, 11, 7]
    score: jax.Array     # [T, 2] int32 (우리, 상대) — 행동 전 관측의 점수
    ball_x: jax.Array    # [T] float32 공 위치, 우리 골라인 0 → 상대 골라인 1
    live: jax.Array      # [T] bool 인플레이
    restart: jax.Array   # [T] int32 재개 종류
    period: jax.Array    # [T] int32
    glob: jax.Array      # [T, G] bfloat16 MAPPO critic용 전역 상태 특성 (기록 안 하면 G=1)
    slots: jax.Array     # [T, 11] int32 우리 팀 선수의 로스터 슬롯 (critic 선수 식별용)


class Extra(NamedTuple):
    our_team: jax.Array  # int32, -1이면 신경망 없음(규칙 대 규칙)
    opp_nn: jax.Array    # bool, 상대도 신경망인지
    opp_idx: jax.Array   # int32, 상대 신경망 파라미터 묶음(K개) 중 몇 번째인지
    opp_det: jax.Array   # bool, 상대 신경망이 결정적으로 행동하는지
    deterministic: jax.Array  # bool
    act_rule: jax.Array  # bool, True면 우리 팀도 규칙 정책이 행동하고 기록만 한다 (BC 데이터 수집)
    salt: jax.Array      # int32, segment마다 바꿔 샘플링 난수를 갱신
    tactics: Tactics
    t: jax.Array         # int32 버퍼 위치
    buf: Buffer


def team_slots(roster_team, team):
    return jnp.argsort(roster_team != team, stable=True)[:TEAM]


def make_buffer(T, n_feat, g_dim=1):
    z = lambda *s, dt=jnp.float32: jnp.zeros(s, dt)
    return Buffer(z(T, TEAM, n_feat, dt=jnp.bfloat16), z(T, TEAM, 6, dt=jnp.bool_), z(T, TEAM, dt=jnp.bool_),
                  z(T, TEAM, dt=jnp.int32), z(T, TEAM, N_CONT), z(T, TEAM), z(T, TEAM, dt=jnp.int32),
                  z(T, TEAM, N_CONT), z(T, 2, dt=jnp.int32), z(T), z(T, dt=jnp.bool_), z(T, dt=jnp.int32),
                  z(T, dt=jnp.int32), z(T, g_dim, dt=jnp.bfloat16), z(T, TEAM, dt=jnp.int32))


def group_opponents(actors):
    """상대 actor 목록 → (구조가 같은 것끼리 앞 축으로 쌓은 묶음들, 각 묶음 원소의 전역 번호).
    MLP와 attention 체크포인트가 섞여 있어도 된다. 전역 번호 = 목록에서의 위치(opp_idx)."""
    groups, index = [], []
    for i, a in enumerate(actors):
        st = jax.tree.structure(a)
        for g, (gst, members) in enumerate(groups):
            if gst == st:
                members.append(a); index[g].append(i); break
        else:
            groups.append((st, [a])); index.append([i])
    stacks = tuple(jax.tree.map(lambda *x: jnp.stack(x), *m) for _, m in groups)
    return stacks, tuple(tuple(ix) for ix in index)


SCRIPTED = None  # rl/scripted_opps.install()이 설정 (평가 전용, 학습 경로에는 영향 없음)


def make_override(env, T, opp_nn_enabled=True, global_encoder=None):
    """opp_nn_enabled=False(정적)면 상대 신경망 계산을 아예 하지 않고 우리 팀 11명 특성만 만든다.
    global_encoder가 있으면 매 step 전역 상태 특성(MAPPO critic 입력)을 기록한다."""
    half_len = float(env.stadium.half_length)

    def override(obs, roster, rule_action, extra: Extra, match_key, params, rollout=None):
        """params = (우리 actor, (상대 묶음 stack들), (묶음별 전역 번호들)). 경기마다 복사되지 않는다."""
        actor, opp_stacks, opp_index = params
        our0 = jnp.maximum(extra.our_team, 0)
        sel0 = team_slots(roster.team_id, our0)
        if opp_nn_enabled:
            feats, avail, active = encode(env, obs, roster, extra.tactics)
        else:  # 우리 팀만 계산해서 22칸 배열 자리에 넣는다
            f_s, a_s, ac_s = encode(env, obs, roster, extra.tactics, observers=sel0)
            n = roster.team_id.shape[0]
            feats = jnp.zeros((n, f_s.shape[-1]), f_s.dtype).at[sel0].set(f_s)
            avail = jnp.zeros((n, a_s.shape[-1]), bool).at[sel0].set(a_s)
            active = jnp.zeros((n,), bool).at[sel0].set(ac_s)
        tick = jnp.asarray(obs.match.control_tick, jnp.int32).reshape(-1)[0]
        key = jax.random.fold_in(jax.random.fold_in(match_key, tick), extra.salt)
        ko, kp = jax.random.split(key)
        our = jnp.maximum(extra.our_team, 0)
        sel = team_slots(roster.team_id, our)
        osel = team_slots(roster.team_id, 1 - our)
        i, c, lp = sample_action(actor, feats[sel], avail[sel], ko, extra.deterministic)
        oi = jnp.zeros((TEAM,), jnp.int32)
        oc = jnp.zeros((TEAM, N_CONT), jnp.float32)
        if opp_nn_enabled:
            for stack, idxs in zip(opp_stacks, opp_index):
                for k, gi in enumerate(idxs):
                    o_i, o_c, _ = sample_action(jax.tree.map(lambda x: x[k], stack), feats[osel], avail[osel], kp,
                                                extra.opp_det)
                    hit = extra.opp_idx == gi
                    oi = jnp.where(hit, o_i, oi)
                    oc = jnp.where(hit, o_c, oc)
        use = extra.our_team >= 0
        act = use & ~extra.act_rule
        intent = rule_action.intent
        cont = rule_action.as_continuous_array()
        rule_i, rule_c = intent[sel], cont[sel]
        intent = intent.at[sel].set(jnp.where(act, i, intent[sel]))
        cont = cont.at[sel].set(jnp.where(act, jnp.clip(c, -1.0, 1.0), cont[sel]))
        if SCRIPTED is not None:  # 평가 전용: 손으로 짠 상대(opp_idx >= 100), rl/scripted_opps.py
            s_i, s_c, s_hit = SCRIPTED(obs, roster, osel, rule_action, kp, extra.opp_idx)
            oi = jnp.where(s_hit, s_i, oi)
            oc = jnp.where(s_hit, s_c, oc)
        use_o = use & extra.opp_nn
        intent = intent.at[osel].set(jnp.where(use_o, oi, intent[osel]))
        cont = cont.at[osel].set(jnp.where(use_o, jnp.clip(oc, -1.0, 1.0), cont[osel]))
        action = IntentAction.from_array(intent, cont)

        # 기록 (관측자 = 우리 팀 첫 슬롯; 점수/공 위치는 관측자와 무관하게 같은 사실)
        o0 = sel[0]
        score = jnp.asarray(obs.match.score[o0], jnp.int32)
        ball_x_m = obs.self_state.position[o0, 0] + obs.ball.relative_state[o0, 0]
        b = extra.buf
        t = jnp.minimum(extra.t, T - 1)
        rec = Buffer(feats[sel].astype(jnp.bfloat16), avail[sel], active[sel], i, c, lp, rule_i, rule_c,
                     jnp.stack([score[our], score[1 - our]]),
                     jnp.clip((ball_x_m + half_len) / (2 * half_len), 0.0, 1.0),
                     jnp.asarray(obs.ball.live[o0], jnp.bool_),
                     jnp.asarray(obs.restart.kind[o0], jnp.int32),
                     jnp.asarray(obs.match.clock.period[o0], jnp.int32),
                     (global_encoder(rollout).astype(jnp.bfloat16) if global_encoder is not None
                      else jnp.zeros((1,), jnp.bfloat16)),
                     sel.astype(jnp.int32))
        write = (extra.t < T) & use
        buf = jax.tree.map(lambda arr, v: jnp.where(write, arr.at[t].set(v), arr), b, rec)
        return action, extra._replace(buf=buf, t=extra.t + write.astype(jnp.int32))

    return override


class TrainLeaguePlayer(LeaguePlayer):
    """LeaguePlayer + 전술 변경/교체 때 신경망 입력용 포메이션 정보도 갱신."""

    def apply_management_tactics(self, env, rollout, management, roster, state):
        state = LeaguePlayer.apply_management_tactics(self, env, rollout, management, roster, state)
        return state._replace(extra=state.extra._replace(tactics=tactics_for_team(env, rollout, management, roster)))


class Segment(NamedTuple):
    buf: Buffer            # numpy, 앞 축 B
    steps: np.ndarray      # [B] 이번 segment에 실제 진행한 step
    terminated: np.ndarray  # [B] 경기가 이번 segment 안에서 끝남
    final_score: np.ndarray  # [B, 2] (우리, 상대) segment 끝 점수
    next_feat: np.ndarray  # [B, 11, F] segment 끝 관측 (truncated bootstrap용)
    next_avail: np.ndarray
    next_active: np.ndarray
    our_team: np.ndarray
    opp_plan: np.ndarray
    opp_nn: np.ndarray
    opp_idx: np.ndarray
    next_glob: object = None   # [B, G] segment 끝 전역 특성 (MAPPO critic bootstrap용)
    next_slots: object = None  # [B, 11]


class TrainEnv:
    def __init__(self, env: FootballWorld, actor_params, n_feat: int, batch: int, T: int,
                 sampler, chunk: int = 100, opp_nn_enabled: bool = True, record_global: bool = False):
        """sampler(rng, k) -> list of (Opening, match_key_int, manager_plans(2,), our_team, opp_nn
                                       [, player_plans(2,)[, opp_idx[, opp_det]]])
        player_plans: 규칙 선수 정책의 팀별 전술(생략 시 manager_plans). BC 교사 전술을 감독 전술과 따로 둘 때 쓴다."""
        self.env, self.B, self.T, self.n_feat, self.sampler = env, batch, T, n_feat, sampler
        rule_player, _ = rule_policies(env, (TACTICS[0], TACTICS[0]))
        managers = tuple(rule_policies(env, (t, t))[1] for t in TACTICS)
        self.global_encoder, g_dim = None, 1
        if record_global:
            from rl.features import make_global_encoder
            from rl.pool import load as _load
            sample = jax.tree.map(jnp.asarray, _load("eval24", 900000, ("gegenpress", "gegenpress")).rollout)
            self.global_encoder = make_global_encoder(env, sample)
            g_dim = int(self.global_encoder(sample).shape[0])
        self.g_dim = g_dim
        self.player = TrainLeaguePlayer(env, rule_player, make_override(env, T, opp_nn_enabled, self.global_encoder),
                                        extra_init=lambda o, r: None)
        lib_runner = make_vmap_managed_batch_runner(env, player_policy=self.player,
                                                    manager_policy=MultiPlanManager(managers), chunk_steps=chunk)
        self.runner, self._adv = with_param_advance(lib_runner, self.player)
        self._template_params = actor_params
        env_ = env

        def init_row(rollout, management, roster, plans, our, opp_nn, opp_idx, opp_det):
            obs = env_.observe_all_si(rollout)
            rule = rule_player.initialize(obs, roster)._replace(team_tactical_plan=plans)  # 선수 전술
            extra = Extra(our, opp_nn, opp_idx, opp_det, jnp.bool_(False), jnp.bool_(False), jnp.int32(0),
                          tactics_for_team(env_, rollout, management, roster), jnp.int32(0),
                          make_buffer(T, n_feat, g_dim))
            return LeagueState(rule, jnp.zeros((2, 6), jnp.int32), extra)

        self._init_rows = jax.jit(jax.vmap(init_row))

        genc = self.global_encoder

        def final_obs(rollout, roster, tactics, our):
            feats, avail, active = encode(env_, env_.observe_all_si(rollout), roster, tactics)
            sel = team_slots(roster.team_id, jnp.maximum(our, 0))
            g = genc(rollout).astype(jnp.bfloat16) if genc is not None else jnp.zeros((1,), jnp.bfloat16)
            return feats[sel].astype(jnp.bfloat16), avail[sel], active[sel], g, sel.astype(jnp.int32)

        self._final_obs = jax.jit(jax.vmap(final_obs))
        self.rng = np.random.default_rng(0)
        self.state = None

    # ----- 행 초기화/교체 -----
    def _build_rows(self, k, actor_params, opp_params, rows=None):
        rows = self.sampler(self.rng, k) if rows is None else rows
        ops = [r[0] for r in rows]
        dev = lambda name: jax.tree.map(jnp.asarray, stack([getattr(o, name) for o in ops]))
        rollout, setup, squad, management, roster = (dev(n) for n in ("rollout", "setup", "squad", "management", "roster"))
        plans = jnp.asarray([r[2] for r in rows], jnp.int32)
        our = jnp.asarray([r[3] for r in rows], jnp.int32)
        opp_nn = jnp.asarray([r[4] for r in rows], jnp.bool_)
        keys = jnp.stack([jax.random.key(r[1]) for r in rows])
        pplans = jnp.asarray([r[5] if len(r) > 5 else r[2] for r in rows], jnp.int32)
        opp_idx = jnp.asarray([r[6] if len(r) > 6 else 0 for r in rows], jnp.int32)
        opp_det = jnp.asarray([r[7] if len(r) > 7 else False for r in rows], jnp.bool_)
        pstate = self._init_rows(rollout, management, roster, pplans, our, opp_nn, opp_idx, opp_det)
        mstate = self.runner._manager_initialize((rollout, squad, management), NO_POLICY_PARAMETERS)
        mstate = mstate._replace(plans=plans)
        boundary = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (k, *leaf.shape)),
                                initialize_manager_boundary_state())
        meta = dict(our=np.asarray([r[3] for r in rows]), opp_plan=np.asarray([r[2][1 - max(r[3], 0)] for r in rows]),
                    opp_nn=np.asarray([r[4] for r in rows]),
                    opp_idx=np.asarray([r[6] if len(r) > 6 else 0 for r in rows]))
        return (rollout, setup, squad, management, roster, pstate, boundary, mstate, keys), meta

    def reset(self, actor_params, opp_params, rows=None):
        (rollout, setup, squad, management, roster, pstate, boundary, mstate, keys), meta = \
            self._build_rows(self.B, actor_params, opp_params, rows)
        from footballworld.policies.manager import ManagedManagerState
        from footballworld.managed_batch import ManagedBatchState
        self.state = ManagedBatchState(rollout, setup, management, roster, pstate,
                                       ManagedManagerState(boundary, mstate), np.ones(self.B, np.bool_))
        self.squad, self.keys, self.meta = squad, keys, meta

    def replace_rows(self, rows: np.ndarray, actor_params, opp_params):
        """끝난 행을 새 경기로 교체. 컴파일 수를 줄이려고 2의 거듭제곱 크기로 채운다."""
        k = len(rows)
        if k == 0:
            return
        kp = 1 << (k - 1).bit_length()
        (rollout, setup, squad, management, roster, pstate, boundary, mstate, keys), meta = \
            self._build_rows(kp, actor_params, opp_params)
        idx = jnp.asarray(rows)
        put = lambda old, new: jax.tree.map(lambda a, b: a.at[idx].set(b[:k]), old, new)
        s = self.state
        self.state = s._replace(
            rollout=put(s.rollout, rollout), setup=put(s.setup, setup), management=put(s.management, management),
            roster=put(s.roster, roster), player_policy_state=put(s.player_policy_state, pstate),
            manager=s.manager._replace(boundary=put(s.manager.boundary, boundary), policy=put(s.manager.policy, mstate)))
        self.squad = put(self.squad, squad)
        self.keys = self.keys.at[idx].set(keys[:k])
        for name in self.meta:
            self.meta[name][rows] = meta[name][:k]

    # ----- segment 진행 -----
    def set_params(self, actor_params, opp_params=None, deterministic=False, salt=0, act_rule=False,
                   opp_list=None):
        """opp_list: 상대 actor 목록(전역 번호 = 위치, 구조가 섞여도 됨). 생략하면 opp_params 하나(없으면 우리 actor).
        묶음 구성(구조별 개수)이 바뀌면 재컴파일되므로 한 실행 안에서는 개수를 고정해서 쓴다."""
        if opp_list is None:
            opp_list = [actor_params if opp_params is None else opp_params]
        stacks, index = group_opponents(opp_list)
        self._adv.params = (actor_params, stacks, index)
        ex = self.state.player_policy_state.extra
        ex = ex._replace(deterministic=jnp.broadcast_to(jnp.asarray(deterministic, jnp.bool_), (self.B,)),
                         act_rule=jnp.broadcast_to(jnp.asarray(act_rule, jnp.bool_), (self.B,)), salt=jnp.full((self.B,), salt, jnp.int32))
        self.state = self.state._replace(player_policy_state=self.state.player_policy_state._replace(extra=ex))

    def run_steps(self, n: int) -> np.ndarray:
        """버퍼와 무관하게 n step 진행 (평가용). 행별 실제 진행 step을 반환."""
        res = self.runner.run(self.state, self.squad, self.keys, num_steps=n, apply_opening_formation=False)
        self.state = res.state
        return np.asarray(res.steps_executed)

    def run_segment(self, to_host: bool = True) -> Segment:
        ps = self.state.player_policy_state
        self.state = self.state._replace(player_policy_state=ps._replace(extra=ps.extra._replace(t=jnp.zeros((self.B,), jnp.int32))))
        res = self.runner.run(self.state, self.squad, self.keys, num_steps=self.T, apply_opening_formation=False)
        self.state = res.state
        ex = self.state.player_policy_state.extra
        nf, na, nact, ng, nsl = self._final_obs(self.state.rollout, self.state.roster, ex.tactics, ex.our_team)
        score = np.asarray(jax.device_get(self.state.rollout.state.score))
        our = self.meta["our"]
        final_score = np.stack([score[np.arange(self.B), np.maximum(our, 0)],
                                score[np.arange(self.B), 1 - np.maximum(our, 0)]], -1)
        steps = np.asarray(res.steps_executed)
        nxt = jax.device_get((nf, na, nact)) if to_host else (nf, na, nact)
        return Segment(jax.device_get(ex.buf) if to_host else ex.buf, steps, steps < self.T, final_score,
                       *nxt, our.copy(), self.meta["opp_plan"].copy(),
                       self.meta["opp_nn"].copy(), self.meta["opp_idx"].copy(), ng, nsl)
