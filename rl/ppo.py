"""Step 3: PPO 미세조정 (BC 정책에서 출발, MAPPO식 공유 actor + critic).

- 수집: TrainEnv (전체 90분 managed match, 행마다 우리 쪽/상대 전술/감독 전술 무작위).
  B경기 × T step × 우리 11명. 신경망은 확률적으로 행동한다.
- 보상(팀 공유): 득점 +1, 실점 −1, 공 위치 전진 보조 α·m·(γΦ' − Φ).
  Φ = 공 x 위치(우리 골라인 0 → 상대 골라인 1). m = 0: 득점이 난 전이, 인플레이가 아닌 전이(재개),
  전후반이 바뀌는 전이, segment 마지막 step.
- 종료: 경기 종료(terminated) → bootstrap 0. segment 절단(truncated) → V(다음 관측)로 bootstrap.
- 업데이트: GAE(γ, λ), advantage 정규화, clip, 엔트로피(이산/연속 따로), 근사 KL이 목표 초과 시 그 iteration의
  남은 미니배치 중단, 비활성 선수/유효하지 않은 step은 손실에서 제외.
- critic 워밍업: 처음 `--critic-warmup` iteration은 critic만.
- BC KL 정규화: KL(π_BC || π) 계수를 `--bc-kl`에서 `--bc-kl-decay` iteration 동안 0으로 선형 감소.
- 매 iteration metrics.csv, 끝난 경기 결과는 matches.csv(상대 전술별 승패, 확률적 정책 기준).
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from footballworld import FootballWorld
from rl.features import FEATURE_VERSION
from rl.league import INTENT_NAMES, plan_code
from rl.match_setup import TACTICS
from rl.model import (N_INTENT, N_SLOTS, action_logp, actor_dist, central_trunk, central_value, critic_forward,
                      gauss_logp, init_central_critic, init_critic, is_central, mlp, n_params, pick)
from rl.pool import load, parse_seeds
from rl.train_env import TrainEnv

N_FEAT = 1056


class OppPool:
    """상대 pool: 규칙 전술 5개 + 체크포인트 슬롯 K개. 최근 성적이 나쁜 상대를 더 자주 뽑는다(prioritized)."""

    def __init__(self, opp_weights, ckpt_frac, prioritized=True):
        self.rule_w = {t: opp_weights[t] for t in TACTICS}
        self.ckpt_frac = ckpt_frac
        self.slot_names: list[str] = []   # 슬롯별 이름 (같은 이름이 여러 슬롯에 있으면 첫 슬롯만 뽑힘)
        self.results: dict[str, list[float]] = {}
        self.prioritized = prioritized

    def record(self, name, gf, ga):
        pts = 3.0 * (gf > ga) + 1.0 * (gf == ga)
        self.results.setdefault(name, []).append(pts)
        self.results[name] = self.results[name][-40:]

    def _prio(self, name):
        r = self.results.get(name)
        if not self.prioritized or not r or len(r) < 5:
            return 1.0
        return 1.5 - float(np.mean(r)) / 3.0   # 승점률 0 → 1.5배, 3 → 0.5배

    def distinct_slots(self):
        seen, out = set(), []
        for i, n in enumerate(self.slot_names):
            if n not in seen:
                seen.add(n); out.append(i)
        return out

    def draw(self, rng):
        """반환: (rule_tactic or None, slot or None)"""
        slots = self.distinct_slots()
        if slots and rng.random() < self.ckpt_frac:
            w = np.array([self._prio(self.slot_names[i]) for i in slots]); w /= w.sum()
            return None, int(slots[rng.choice(len(slots), p=w)])
        w = np.array([self.rule_w[t] * self._prio(t) for t in TACTICS]); w /= w.sum()
        return TACTICS[rng.choice(5, p=w)], None

    def weights_report(self):
        return {n: round(float(np.mean(r)), 2) for n, r in self.results.items() if r}


def make_sampler(pool, seeds, opp_pool: OppPool, scripted=(), scripted_frac=0.0):
    """scripted: 손으로 짠 상대 이름들(rl/scripted_opps.NAMES). scripted_frac 비율로 그중 하나를 상대로 (prioritized)."""
    from rl import scripted_opps as SO

    def sampler(rng, k):
        rows = []
        for _ in range(k):
            s = int(rng.choice(seeds)); our = int(rng.integers(2))
            if scripted and rng.random() < scripted_frac:
                w = np.array([opp_pool._prio("scripted:" + n) for n in scripted]); w /= w.sum()
                name = scripted[rng.choice(len(scripted), p=w)]
                mp = [None, None]
                mp[our] = TACTICS[rng.integers(5)]
                mp[1 - our] = TACTICS[rng.integers(5)]
                pp = (plan_code(mp[0]), plan_code(mp[1]))
                rows.append((load(pool, s, tuple(mp)), int(rng.integers(1 << 30)), pp, our, True, pp,
                             SO.BASE + SO.NAMES.index(name), True))
                continue
            tactic, slot = opp_pool.draw(rng)
            mp = [None, None]
            mp[our] = TACTICS[rng.integers(5)]
            mp[1 - our] = tactic if tactic is not None else TACTICS[rng.integers(5)]
            pp = (plan_code(mp[0]), plan_code(mp[1]))
            rows.append((load(pool, s, tuple(mp)), int(rng.integers(1 << 30)), pp, our, slot is not None, pp,
                         slot if slot is not None else 0, bool(rng.random() < 0.5)))
        return rows

    return sampler


def cat_kl(logits_p, logits_q):
    lp, lq = jax.nn.log_softmax(logits_p), jax.nn.log_softmax(logits_q)
    p = jnp.exp(lp)
    return jnp.sum(jnp.where(p > 0, p * (lp - lq), 0.0), -1)


def gauss_kl(m1, ls1, m2, ls2):  # KL(N1 || N2), 차원 합
    return jnp.sum(ls2 - ls1 + (jnp.exp(2 * ls1) + (m1 - m2) ** 2) / (2 * jnp.exp(2 * ls2)) - 0.5, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", required=True, help="BC 체크포인트 (actor)")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--pool", default="train")
    ap.add_argument("--seeds", default="0-39")
    ap.add_argument("--opp-gegenpress", type=float, default=0.4, help="gegenpress 상대 비율, 나머지는 균등")
    ap.add_argument("--scripted-opps", nargs="*", default=[], help="손으로 짠 상대(rl/scripted_opps.NAMES)도 섞음")
    ap.add_argument("--scripted-frac", type=float, default=0.0, help="손짠 상대 비율")
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--alpha", type=float, default=0.05, help="전진 보조 보상 계수")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--init-std", type=float, default=0.15, help="PPO 시작 시 연속값 std 하한 (BC는 0.06으로 너무 작음)")
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--target-kl", type=float, default=0.02)
    ap.add_argument("--ent-disc", type=float, default=0.01)
    ap.add_argument("--ent-cont", type=float, default=0.001)
    ap.add_argument("--max-grad", type=float, default=0.5)
    ap.add_argument("--critic-warmup", type=int, default=20)
    ap.add_argument("--bc-kl", type=float, default=1.0)
    ap.add_argument("--bc-kl-decay", type=int, default=400)
    ap.add_argument("--hidden-critic", type=int, nargs="+", default=[512, 512, 256])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init-ppo", default=None, help="PPO 체크포인트의 actor/critic/옵티마이저에서 시작 (iteration 0부터)")
    ap.add_argument("--opp-ckpts", nargs="*", default=[], help="고정 상대 체크포인트들 (export 또는 ckpt .pkl)")
    ap.add_argument("--ckpt-frac", type=float, default=0.0, help="체크포인트 상대 비율")
    ap.add_argument("--pool-slots", type=int, default=7, help="상대 신경망 슬롯 수 K (고정 + 스냅샷 순환)")
    ap.add_argument("--snapshot-every-min", type=float, default=60)
    ap.add_argument("--eval-every-min", type=float, default=120)
    ap.add_argument("--eval-opps", nargs="*", default=[], help="중간 평가에 넣을 체크포인트 상대")
    ap.add_argument("--no-prioritized", action="store_true")
    ap.add_argument("--dual-clip", type=float, default=3.0, help="0이면 끔")
    ap.add_argument("--final-eval", action="store_true",
                    help="학습이 끝나면 최종 체크포인트를 규칙 전술 + --eval-opps로 바로 평가 (seed 24개)")
    ap.add_argument("--anchor-kl", type=float, default=0.0,
                    help=">0이면 KL 기준을 BC 대신 --init-ppo 정책으로 두고 이 계수를 계속 건다(표류 방지)")
    ap.add_argument("--central-critic", action="store_true",
                    help="MAPPO 중앙집중 critic(전역 상태 + 선수 식별). 체크포인트 critic이 다른 종류면 새로 만든다")
    ap.add_argument("--anchor-ppo", default=None, help="KL 기준 정책 체크포인트 (생략 시 --init-ppo)")
    ap.add_argument("--lr-decay-iters", type=int, default=0, help=">0이면 actor lr을 이 iteration 동안 0까지 선형 감소")
    ap.add_argument("--no-stagger", action="store_true",
                    help="기본은 첫 세대 경기를 무작위 시점에 잘라(truncated) 경기 시간대를 분산시킨다")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "ckpt.pkl"
    if not a.resume:
        (out / "config.json").write_text(json.dumps(vars(a), indent=1))
        (out / "git_commit.txt").write_text(subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout)

    init_ck = pickle.load(open(a.init, "rb"))
    assert init_ck.get("feature_version", FEATURE_VERSION) == FEATURE_VERSION
    bc_actor = jax.tree.map(jnp.asarray, init_ck["actor"])
    actor = dict(bc_actor, log_std=jnp.maximum(bc_actor["log_std"], jnp.log(a.init_std)))
    key = jax.random.key(a.seed)
    critic = init_critic(jax.random.fold_in(key, 1), N_FEAT, tuple(a.hidden_critic))
    lr_sched = (optax.linear_schedule(a.lr, a.lr * 0.1, a.lr_decay_iters * a.epochs * a.minibatches)
                if a.lr_decay_iters > 0 else a.lr)
    a_opt = optax.chain(optax.clip_by_global_norm(a.max_grad), optax.adam(lr_sched))
    c_opt = optax.chain(optax.clip_by_global_norm(a.max_grad), optax.adam(a.critic_lr))
    a_state, c_state = a_opt.init(actor), c_opt.init(critic)
    it, elapsed0 = 0, 0.0
    if a.init_ppo:
        ck = pickle.load(open(a.init_ppo, "rb"))
        actor, critic = jax.tree.map(jnp.asarray, ck["actor"]), jax.tree.map(jnp.asarray, ck["critic"])
        a_state, c_state = jax.tree.map(jnp.asarray, ck["a_state"]), jax.tree.map(jnp.asarray, ck["c_state"])
        print(f"init from PPO {a.init_ppo} (iteration {ck['iteration']})", flush=True)
        if a.lr_decay_iters > 0:  # 스케줄 카운터를 새로 시작
            a_state = a_opt.init(actor)
    if a.resume and ckpt_path.exists():
        ck = pickle.load(open(ckpt_path, "rb"))
        actor, critic = jax.tree.map(jnp.asarray, ck["actor"]), jax.tree.map(jnp.asarray, ck["critic"])
        a_state, c_state = jax.tree.map(jnp.asarray, ck["a_state"]), jax.tree.map(jnp.asarray, ck["c_state"])
        it, elapsed0 = ck["iteration"], ck["elapsed_s"]
        print(f"resumed at iteration {it}", flush=True)
    if a.central_critic and not is_central(critic):
        from rl.features import make_global_encoder
        from rl.pool import load as _load
        _s = jax.tree.map(jnp.asarray, _load("eval24", 900000, ("gegenpress", "gegenpress")).rollout)
        g_dim = int(make_global_encoder(FootballWorld(), _s)(_s).shape[0])
        critic = init_central_critic(jax.random.fold_in(key, 2), g_dim)
        c_state = c_opt.init(critic)
        print(f"new central critic (G={g_dim}); critic warmup {a.critic_warmup} it", flush=True)
    print(f"actor {n_params(actor):,} critic {n_params(critic):,}", flush=True)
    ref_actor = bc_actor  # KL 기준 정책
    if a.anchor_kl > 0 and (a.anchor_ppo or a.init_ppo):  # 없으면 --init actor(예: 증류된 정책)가 기준
        ref_actor = jax.tree.map(jnp.asarray, pickle.load(open(a.anchor_ppo or a.init_ppo, "rb"))["actor"])

    opp_w = {t: (a.opp_gegenpress if t == "gegenpress" else (1 - a.opp_gegenpress) / 4) for t in TACTICS}
    opp_pool = OppPool(opp_w, a.ckpt_frac, prioritized=not a.no_prioritized)
    if a.scripted_opps:
        from rl import scripted_opps as SO
        SO.install()
    use_nn_opp = a.ckpt_frac > 0 and len(a.opp_ckpts) > 0
    K = a.pool_slots if use_nn_opp else 1
    fixed = [(Path(p).parent.name + "/" + Path(p).stem, jax.tree.map(jnp.asarray, pickle.load(open(p, "rb"))["actor"]))
             for p in a.opp_ckpts]
    slot_params = [f[1] for f in fixed] or [actor]
    opp_pool.slot_names = [f[0] for f in fixed]
    n_fixed = len(slot_params)
    while len(slot_params) < K:   # 빈 슬롯은 마지막 고정 상대로 채움 (이름이 같아 뽑히지 않음)
        slot_params.append(slot_params[n_fixed - 1]); opp_pool.slot_names.append(opp_pool.slot_names[-1] if fixed else "self")
    slot_params = slot_params[:K]
    next_rot = n_fixed  # 다음 스냅샷이 들어갈 슬롯
    te = TrainEnv(FootballWorld(), actor, N_FEAT, a.batch, a.T, make_sampler(a.pool, parse_seeds(a.seeds), opp_pool, tuple(a.scripted_opps), a.scripted_frac),
                  opp_nn_enabled=use_nn_opp, record_global=a.central_critic)
    te.rng = np.random.default_rng(a.seed + 7919 * it)
    te.reset(actor, actor)

    G, LAM, T = a.gamma, a.lam, a.T

    @jax.jit
    def values(critic, feat, glob, slots, our):
        """feat [B,(T),11,F] / glob [B,(T),G], slots [B,(T),11], our [B] → 가치 [B,(T),11]."""
        if is_central(critic):
            o = our.reshape(our.shape + (1,) * (slots.ndim - 2))
            return central_value(critic, central_trunk(critic, glob), slots, jnp.broadcast_to(o, slots.shape[:-1]))
        return critic_forward(critic, feat)

    def prepare(critic, buf, steps, final_score, next_feat, terminated, next_glob, next_slots, our):
        B = steps.shape[0]
        tt = jnp.arange(T)[None, :]
        valid = tt < steps[:, None]                                   # [B, T]
        has_next = (tt + 1) < steps[:, None]
        sh = lambda x: jnp.concatenate([x[:, 1:], x[:, -1:]], 1)       # t+1 (마지막 칸은 자리표시)
        next_score = jnp.where(has_next[..., None], sh(buf.score), final_score[:, None, :])
        d = (next_score - buf.score).astype(jnp.float32)
        r_goal = d[..., 0] - d[..., 1]
        m = (has_next & buf.live & sh(buf.live) & (buf.period == sh(buf.period)) & (r_goal == 0)
             & (next_score.sum(-1) == buf.score.sum(-1)))
        r_shape = a.alpha * m * (G * sh(buf.ball_x) - buf.ball_x)
        reward = (r_goal + r_shape) * valid                            # [B, T]
        v = values(critic, buf.feat, buf.glob, buf.slots, our)           # [B, T, 11]
        v_next_seg = values(critic, next_feat, next_glob, next_slots, our)  # [B, 11]
        # 다음 상태 가치: segment 안이면 v[t+1], 마지막 유효 step이면 truncated → V(next), terminated → 0
        last = valid & ~has_next
        boot = jnp.where(terminated[:, None, None], 0.0, v_next_seg[:, None, :])
        v_next = jnp.where(has_next[..., None], sh(v), jnp.where(last[..., None], boot, 0.0))
        nonterm = jnp.where(last & terminated[:, None], 0.0, 1.0)[..., None]
        delta = reward[..., None] + G * v_next * nonterm - v
        cont = (has_next[..., None]).astype(jnp.float32)  # GAE 연결 여부

        def back(carry, x):
            dl, c = x
            g = dl + G * LAM * c * carry
            return g, g
        _, adv = jax.lax.scan(back, jnp.zeros_like(delta[:, 0]), (jnp.swapaxes(delta, 0, 1), jnp.swapaxes(cont, 0, 1)),
                              reverse=True)
        adv = jnp.swapaxes(adv, 0, 1)
        ret = adv + v
        mask = valid[..., None] & buf.active
        stats = dict(r_goal=(r_goal * valid).sum() / B, r_shape=(r_shape * valid).sum() / B,
                     v_mean=(v * mask).sum() / mask.sum(), ret_mean=(ret * mask).sum() / mask.sum())
        return adv, ret, mask, stats

    def loss_fn(actor, critic, mb, glob, kl_coef, train_actor):
        logp, logits, mean, log_std = action_logp(actor, mb["feat"], mb["avail"], mb["intent"], mb["cont"])
        log_ratio = jnp.clip(logp - mb["logp"], -10.0, 10.0)  # 극단적인 비율 폭발 방지
        ratio = jnp.exp(log_ratio)
        adv = mb["adv"]
        w = mb["mask"].astype(jnp.float32); n = jnp.maximum(w.sum(), 1.0)
        adv = (adv - (adv * w).sum() / n) / (jnp.sqrt((((adv - (adv * w).sum() / n) ** 2) * w).sum() / n) + 1e-8)
        obj = jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - a.clip, 1 + a.clip) * adv)
        if a.dual_clip > 0:  # dual-clip PPO: advantage<0일 때도 손실 하한(=목적 하한)을 둔다
            obj = jnp.where(adv < 0, jnp.maximum(obj, a.dual_clip * adv), obj)
        pg = -obj
        p = jax.nn.softmax(logits)
        ent_d = -jnp.sum(jnp.where(p > 0, p * jax.nn.log_softmax(logits), 0.0), -1)
        ent_c = jnp.sum(log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e), -1)
        bl, bmeans, bls = actor_dist(ref_actor, mb["feat"], mb["avail"])
        bm, _ = pick(bmeans, bls, mb["intent"])
        # 연속값 쪽은 평균 차이만 (std는 현재 값, gradient 없음): BC의 작은 std로 끌어내리지 않게
        sd = jax.lax.stop_gradient(jnp.exp(log_std))
        kl_bc = cat_kl(bl, logits) + jnp.sum((mean - bm) ** 2 / (2 * sd ** 2), -1)
        if is_central(critic):
            trunk = central_trunk(critic, glob[mb["gidx"]])
            ident = jnp.concatenate([jax.nn.one_hot(mb["slot"], N_SLOTS), jax.nn.one_hot(mb["our"], 2)], -1)
            v = mlp(critic["head"], jax.nn.gelu(trunk + ident @ critic["id"]["w"] + critic["id"]["b"]))[..., 0]
        else:
            v = critic_forward(critic, mb["feat"])
        v_loss = 0.5 * (v - mb["ret"]) ** 2
        avg = lambda x: (x * w).sum() / n
        a_loss = avg(pg) - a.ent_disc * avg(ent_d) - a.ent_cont * avg(ent_c) + kl_coef * avg(kl_bc)
        total = jnp.where(train_actor, a_loss, 0.0) + avg(v_loss)
        approx_kl = avg((ratio - 1) - log_ratio)
        clipfrac = avg((jnp.abs(ratio - 1) > a.clip).astype(jnp.float32))
        return total, dict(pg=avg(pg), v_loss=avg(v_loss), ent_d=avg(ent_d), ent_c=avg(ent_c), kl_bc=avg(kl_bc),
                           approx_kl=approx_kl, clipfrac=clipfrac)

    @jax.jit
    def update(actor, critic, a_state, c_state, data, glob, kl_coef, train_actor, k):
        N = data["mask"].shape[0]
        mbs = N // a.minibatches

        def epoch(carry, ke):
            perm = jax.random.permutation(ke, N)[: mbs * a.minibatches].reshape(a.minibatches, mbs)

            def one(carry, idx):
                actor, critic, a_state, c_state, stopped = carry
                mb = jax.tree.map(lambda x: x[idx], data)
                (_, st), (ga, gc) = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(
                    actor, critic, mb, glob, kl_coef, train_actor)
                ua, na = a_opt.update(ga, a_state, actor)
                uc, nc = c_opt.update(gc, c_state, critic)
                do_a = train_actor & ~stopped
                actor = jax.tree.map(lambda p, u: jnp.where(do_a, p + u, p), actor, ua)
                a_state = jax.tree.map(lambda o, n_: jnp.where(do_a, n_, o), a_state, na)
                critic = optax.apply_updates(critic, uc)
                stopped = stopped | (st["approx_kl"] > a.target_kl)
                st["stopped"] = stopped.astype(jnp.float32)
                return (actor, critic, a_state, nc, stopped), st
            return jax.lax.scan(one, carry, perm)

        carry = (actor, critic, a_state, c_state, jnp.bool_(False))
        carry, st = jax.lax.scan(epoch, carry, jax.random.split(k, a.epochs))
        actor, critic, a_state, c_state, _ = carry
        return actor, critic, a_state, c_state, jax.tree.map(lambda x: x.mean(), st), jax.tree.map(lambda x: x[-1, -1], st)

    @jax.jit
    def flatten(actor, buf, adv, ret, mask, our):
        """이전 정책 log-prob은 저장된(bfloat16) 특성으로 다시 계산한다. 행동할 때는 float32 특성이었으므로
        그대로 쓰면 연속값 std가 작을 때 비율이 크게 틀어진다(스모크 테스트에서 근사 KL 0.3~0.9)."""
        f = lambda x: x.reshape(-1, *x.shape[3:])
        B, T_ = buf.intent.shape[:2]
        d = dict(feat=f(buf.feat), avail=f(buf.avail), intent=f(buf.intent), cont=f(buf.cont),
                 adv=f(adv), ret=f(ret), mask=f(mask), slot=f(buf.slots),
                 gidx=jnp.repeat(jnp.arange(B * T_), 11),
                 our=jnp.repeat(our, T_ * 11))
        # 전체 샘플을 한 번에 넣으면 attention 모델에서 GPU 메모리 부족 → 4,096개씩 나눠 계산
        N = d["intent"].shape[0]; C = 4096; pad = (-N) % C
        padf = lambda x: jnp.concatenate([x, jnp.zeros((pad, *x.shape[1:]), x.dtype)]).reshape(-1, C, *x.shape[1:])
        lp = jax.lax.map(lambda xs: action_logp(actor, *xs)[0],
                         (padf(d["feat"]), padf(d["avail"]), padf(d["intent"]), padf(d["cont"])))
        d["logp"] = lp.reshape(-1)[:N]
        glob = buf.glob.reshape(B * T_, -1)
        return d, glob

    mf = open(out / "metrics.csv", "a", newline=""); mw = None
    gf = open(out / "matches.csv", "a", newline=""); gw = csv.writer(gf)
    if gf.tell() == 0:
        gw.writerow(["iteration", "elapsed_s", "opp", "our_side", "goals_for", "goals_against"])
    recent = []  # 최근 끝난 경기 (opp, gf, ga)
    stag_rng = np.random.default_rng(a.seed + 99)
    row_steps = np.zeros(a.batch, np.int64)
    cut_at = (np.full(a.batch, np.iinfo(np.int64).max) if a.no_stagger
              else stag_rng.integers(0, 56_000, a.batch))
    budget = a.minutes * 60
    last_snap_min, last_eval_min, eval_proc = 0.0, 0.0, None
    t_start = time.time() - elapsed0
    while time.time() - t_start < budget:
        te.set_params(actor, opp_list=slot_params, deterministic=False, salt=it)
        t0 = time.time()
        seg = te.run_segment(to_host=False)
        t_env = time.time() - t0
        steps = jnp.asarray(seg.steps); term = jnp.asarray(seg.terminated)
        our_rows = jnp.asarray(np.maximum(seg.our_team, 0), jnp.int32)
        adv, ret, mask, rst = prepare(critic, seg.buf, steps, jnp.asarray(seg.final_score), seg.next_feat, term,
                                      seg.next_glob, seg.next_slots, our_rows)
        data, glob = flatten(actor, seg.buf, adv, ret, mask, our_rows)
        kl_coef = (a.anchor_kl if a.anchor_kl > 0
                   else a.bc_kl * max(0.0, 1.0 - max(0, it - a.critic_warmup) / a.bc_kl_decay))
        train_actor = it >= a.critic_warmup
        key, k = jax.random.split(key)
        t1 = time.time()
        actor, critic, a_state, c_state, st, st_last = update(actor, critic, a_state, c_state, data, glob,
                                                               jnp.float32(kl_coef), jnp.bool_(train_actor), k)
        st, st_last, rst = jax.device_get((st, st_last, rst))
        t_upd = time.time() - t1
        # 끝난 경기 기록 후 교체
        done = np.flatnonzero(seg.terminated)
        for i in done:
            fgf, fga = int(seg.final_score[i, 0]), int(seg.final_score[i, 1])
            oidx = int(seg.opp_idx[i])
            if seg.opp_nn[i] and oidx >= 100:
                from rl import scripted_opps as SO
                opp = "scripted:" + SO.NAMES[oidx - 100]
            else:
                opp = (opp_pool.slot_names[oidx] if seg.opp_nn[i] else TACTICS[int(seg.opp_plan[i])])
            opp_pool.record(opp, fgf, fga)
            gw.writerow([it, round(time.time() - t_start), opp, int(seg.our_team[i]), fgf, fga])
            recent.append((opp, fgf, fga))
        gf.flush()
        recent = recent[-300:]
        row_steps += seg.steps
        cut = np.flatnonzero((~seg.terminated) & (row_steps >= cut_at))  # 첫 세대 분산용 절단 (truncated 처리)
        repl = np.union1d(done, cut).astype(np.int64)
        te.replace_rows(repl, actor, actor)
        row_steps[repl] = 0
        cut_at[repl] = np.iinfo(np.int64).max
        intents = np.bincount(np.asarray(jax.device_get(data["intent"]))[np.asarray(jax.device_get(data["mask"]))],
                              minlength=N_INTENT)
        log_std = np.asarray(actor["log_std"])
        pts = [3 * (x[1] > x[2]) + (x[1] == x[2]) for x in recent]
        row = dict(iteration=it, elapsed_s=round(time.time() - t_start, 1), t_env=round(t_env, 2), t_upd=round(t_upd, 2),
                   train_actor=int(train_actor), kl_coef=round(kl_coef, 4), r_goal_per_row=rst["r_goal"],
                   r_shape_per_row=rst["r_shape"], v_mean=rst["v_mean"], ret_mean=rst["ret_mean"],
                   pg=st["pg"], v_loss=st["v_loss"], ent_disc=st["ent_d"], ent_cont=st["ent_c"], kl_bc=st["kl_bc"],
                   approx_kl=st["approx_kl"], clipfrac=st["clipfrac"], early_stop=st_last["stopped"],
                   std_mean=float(np.exp(log_std).mean()), matches_done=len(done), rows_cut=len(cut),
                   recent_n=len(recent), recent_points=float(np.mean(pts)) if pts else float("nan"),
                   recent_gd=float(np.mean([x[1] - x[2] for x in recent])) if recent else float("nan"),
                   nan=int(not all(np.isfinite(float(v)) for v in st.values())))
        for c, name in enumerate(INTENT_NAMES):
            row[f"frac_{name}"] = intents[c] / max(intents.sum(), 1)
        row = {k_: (round(float(v), 6) if isinstance(v, (float, np.floating, np.ndarray)) else v) for k_, v in row.items()}
        if mw is None:
            mw = csv.DictWriter(mf, fieldnames=list(row))
            if mf.tell() == 0:
                mw.writeheader()
        mw.writerow(row); mf.flush()
        if it % 10 == 0:
            print(json.dumps({k_: row[k_] for k_ in ("iteration", "elapsed_s", "t_env", "t_upd", "kl_coef", "r_goal_per_row",
                                                     "r_shape_per_row", "v_loss", "approx_kl", "clipfrac", "kl_bc",
                                                     "ent_disc", "recent_n", "recent_points", "recent_gd", "nan")}), flush=True)
        it += 1
        if use_nn_opp or a.eval_every_min > 0:
            now_min = (time.time() - t_start) / 60
            if now_min - last_snap_min >= a.snapshot_every_min:
                last_snap_min = now_min
                snap = out / f"snap_{it:05d}.pkl"
                pickle.dump(dict(actor=jax.device_get(actor), critic=jax.device_get(critic), a_state=jax.device_get(a_state),
                                 c_state=jax.device_get(c_state), iteration=it, elapsed_s=time.time() - t_start,
                                 n_feat=N_FEAT, hidden=init_ck.get("hidden"), feature_version=FEATURE_VERSION,
                                 init=a.init), open(snap, "wb"))
                if use_nn_opp and K > n_fixed:
                    slot_params[next_rot] = actor
                    opp_pool.slot_names[next_rot] = f"snap_{it:05d}"
                    next_rot = n_fixed + (next_rot + 1 - n_fixed) % (K - n_fixed)
                print(json.dumps(dict(snapshot=str(snap), slots=opp_pool.slot_names,
                                      opp_points=opp_pool.weights_report())), flush=True)
                if a.eval_every_min > 0 and now_min - last_eval_min >= a.eval_every_min and \
                        (eval_proc is None or eval_proc.poll() is not None):
                    last_eval_min = now_min
                    cmd = [sys.executable, "-m", "rl.eval_nn", "--ckpt", str(snap), "--seeds", "900000-900011",
                           "--modes", "det", "--opponents", *TACTICS, *a.eval_opps,
                           "--out", str(out / f"eval_snap_{it:05d}.json")]
                    eval_proc = subprocess.Popen(cmd, stdout=open(out / f"eval_snap_{it:05d}.log", "w"),
                                                 stderr=subprocess.STDOUT)
        if row["nan"]:
            print("NaN detected, stopping without overwriting ckpt", flush=True)
            raise SystemExit(1)
        if it % 20 == 0:
            pickle.dump(dict(actor=jax.device_get(actor), critic=jax.device_get(critic), a_state=jax.device_get(a_state),
                             c_state=jax.device_get(c_state), iteration=it, elapsed_s=time.time() - t_start,
                             n_feat=N_FEAT, hidden=init_ck.get("hidden"), feature_version=FEATURE_VERSION,
                             init=a.init), open(str(ckpt_path) + ".tmp", "wb"))
            Path(str(ckpt_path) + ".tmp").replace(ckpt_path)
            if it % 100 == 0:
                import shutil
                shutil.copy(ckpt_path, out / f"ckpt_{it:05d}.pkl")
        if row["nan"]:
            print("NaN detected, stopping", flush=True)
            break
    pickle.dump(dict(actor=jax.device_get(actor), critic=jax.device_get(critic), a_state=jax.device_get(a_state),
                     c_state=jax.device_get(c_state), iteration=it, elapsed_s=time.time() - t_start, n_feat=N_FEAT,
                     hidden=init_ck.get("hidden"), feature_version=FEATURE_VERSION, init=a.init),
                open(ckpt_path, "wb"))
    print("done", it, flush=True)
    if a.final_eval:
        if eval_proc is not None and eval_proc.poll() is None:
            eval_proc.wait()
        cmd = [sys.executable, "-m", "rl.eval_nn", "--ckpt", str(ckpt_path), "--modes", "det",
               "--opponents", *TACTICS, *a.eval_opps, "--out", str(out / "eval_final.json")]
        print("final eval:", " ".join(cmd), flush=True)
        subprocess.run(cmd, stdout=open(out / "eval_final.log", "w"), stderr=subprocess.STDOUT)
        print("final eval done", flush=True)


if __name__ == "__main__":
    main()
