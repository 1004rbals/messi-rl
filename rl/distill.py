"""새 actor 구조(attention + 의도별 연속값)를 현 champion(교사)에 맞추는 증류.

- 경기는 TrainEnv로 돌린다(상대: 규칙 전술 + champion 체크포인트들, 무작위 쪽/전술).
- 우리 팀은 처음에는 교사가 뛰고, `--student-from` 이후에는 segment를 번갈아 학생이 뛴다(DAgger:
  학생이 만든 상황에서도 교사 행동을 정답으로 배운다).
- 정답은 버퍼에 저장된 특성에 교사 신경망을 그 자리에서 돌려 얻는다(교사의 의도 분포 전체 + 연속값 평균).
- 손실: 의도 KL(교사 || 학생, 가용 마스크 적용) + 연속값 평균 MSE(학생의 6개 의도 평균 모두를 교사 평균에,
  교사가 의도별 평균을 가지면 의도별로). log-std는 교사 값으로 복사하고 학습하지 않는다.
- 샘플 선택/링 버퍼는 rl/bc.py와 같은 방식.
사용: python -m rl.distill --teacher champions/<이름>/policy_export.pkl --out runs/<이름> --minutes 90
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from footballworld import FootballWorld
from rl.features import FEATURE_VERSION
from rl.match_setup import TACTICS
from rl.model import N_CONT, N_INTENT, actor_dist, init_attn_actor, n_params
from rl.pool import parse_seeds
from rl.ppo import OppPool, make_sampler
from rl.train_env import TrainEnv

N_FEAT = 1056


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opp-ckpts", nargs="*", default=[])
    ap.add_argument("--ckpt-frac", type=float, default=0.4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--minutes", type=float, default=90)
    ap.add_argument("--student-from", type=float, default=0.2, help="전체 시간 중 이 비율 이후 학생이 번갈아 뜀")
    ap.add_argument("--select", type=int, default=60_000)
    ap.add_argument("--ring", type=int, default=400_000)
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--mb", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--head-hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    (out / "git_commit.txt").write_text(subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout)

    teacher = jax.tree.map(jnp.asarray, pickle.load(open(a.teacher, "rb"))["actor"])
    key = jax.random.key(a.seed)
    student = init_attn_actor(key, d=a.d, layers=a.layers, head_hidden=a.head_hidden)
    t_ls = jnp.broadcast_to(teacher["log_std"], (N_INTENT, N_CONT))
    student = dict(student, log_std=t_ls)
    print(f"student params {n_params(student):,}", flush=True)
    # log_std는 고정: 옵티마이저에서 제외
    mask_tree = jax.tree.map(lambda _: True, student); mask_tree["log_std"] = False
    opt = optax.masked(optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(a.lr, weight_decay=1e-4)), mask_tree)
    opt_state = opt.init(student)

    pool = OppPool({t: 0.2 for t in TACTICS}, a.ckpt_frac, prioritized=False)
    opp_actors = [jax.tree.map(jnp.asarray, pickle.load(open(p, "rb"))["actor"]) for p in a.opp_ckpts]
    pool.slot_names = [Path(p).parent.name for p in a.opp_ckpts]
    te = TrainEnv(FootballWorld(), teacher, N_FEAT, a.batch, a.T,
                  make_sampler("train", parse_seeds("0-39"), pool), opp_nn_enabled=bool(opp_actors))
    te.rng = np.random.default_rng(a.seed + 5)
    te.reset(teacher, teacher)

    R, M = a.ring, a.select
    ring = dict(feat=jnp.zeros((R, N_FEAT), jnp.bfloat16), avail=jnp.zeros((R, N_INTENT), jnp.bool_))

    @jax.jit
    def select(buf, steps, k):
        T = buf.active.shape[1]
        valid = buf.active & (jnp.arange(T)[None, :, None] < steps[:, None, None])
        interesting = buf.avail[..., 1:].any(-1)
        prio = jax.random.uniform(k, valid.shape) - 2.0 * interesting + 5.0 * (~valid)
        idx = jnp.argsort(prio.reshape(-1))[:M]
        flat = lambda x: x.reshape(-1, *x.shape[3:])[idx]
        return dict(feat=flat(buf.feat), avail=flat(buf.avail)), flat(valid)

    @jax.jit
    def push(ring, new, ptr):
        idx = (ptr + jnp.arange(M)) % R
        return jax.tree.map(lambda r, n: r.at[idx].set(n), ring, new)

    def loss_fn(student, b):
        tl, tm, _ = actor_dist(teacher, b["feat"], b["avail"])
        sl, sm, _ = actor_dist(student, b["feat"], b["avail"])
        tl, tm = jax.lax.stop_gradient(tl), jax.lax.stop_gradient(tm)
        tp = jax.nn.softmax(tl)
        kl = jnp.sum(jnp.where(tp > 0, tp * (jax.nn.log_softmax(tl) - jax.nn.log_softmax(sl)), 0.0), -1)
        mse = ((sm - tm) ** 2).sum(-1).mean(-1)
        return kl.mean() + mse.mean(), (kl.mean(), mse.mean())

    @jax.jit
    def train(student, opt_state, ring, filled, k):
        def one(carry, kk):
            s, o = carry
            idx = jax.random.randint(kk, (a.mb,), 0, filled)
            b = jax.tree.map(lambda x: x[idx], ring)
            (loss, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(s, b)
            u, o = opt.update(g, o, s)
            return (optax.apply_updates(s, u), o), jnp.stack([loss, aux[0], aux[1]])
        (student, opt_state), st = jax.lax.scan(one, (student, opt_state), jax.random.split(k, a.updates))
        return student, opt_state, st.mean(0)

    @jax.jit
    def validate(student, new, mask):
        tl, tm, _ = actor_dist(teacher, new["feat"], new["avail"])
        sl, sm, _ = actor_dist(student, new["feat"], new["avail"])
        multi = (new["avail"].sum(-1) > 1) & mask
        agree = ((jnp.argmax(tl, -1) == jnp.argmax(sl, -1)) & multi).sum() / jnp.maximum(multi.sum(), 1)
        ti = jnp.argmax(tl, -1)
        pk = lambda m: jnp.take_along_axis(m, ti[:, None, None], -2)[:, 0, :]
        mse = (((pk(sm) - pk(tm)) ** 2).sum(-1) * mask).sum() / jnp.maximum(mask.sum(), 1)
        tp = jax.nn.softmax(tl)
        kl = (jnp.sum(jnp.where(tp > 0, tp * (jax.nn.log_softmax(tl) - jax.nn.log_softmax(sl)), 0.0), -1) * mask).sum() \
            / jnp.maximum(mask.sum(), 1)
        return dict(agree_multi=agree, mse_taken=mse, kl=kl)

    mf = open(out / "metrics.csv", "w", newline=""); mw = None
    t_start = time.time(); seg_i = 0; ptr = filled = 0
    while time.time() - t_start < a.minutes * 60:
        frac = (time.time() - t_start) / (a.minutes * 60)
        student_acts = frac >= a.student_from and seg_i % 2 == 1
        te.set_params(student if student_acts else teacher, opp_list=opp_actors or None, salt=seg_i)
        t0 = time.time()
        seg = te.run_segment(to_host=False)
        t_env = time.time() - t0
        key, k1, k2 = jax.random.split(key, 3)
        new, mask = select(seg.buf, jnp.asarray(seg.steps), k1)
        # 검증은 일부(1/7, 약 8,500개)만: attention에 6만 개를 한 번에 넣으면 GPU 메모리 부족 (4.4GB 할당)
        val = jax.device_get(validate(student, jax.tree.map(lambda x: x[::7], new), mask[::7]))
        ring = push(ring, new, ptr); ptr = (ptr + M) % R; filled = min(filled + M, R)
        student, opt_state, st = train(student, opt_state, ring, filled, k2)
        st = np.asarray(jax.device_get(st))
        te.replace_rows(np.flatnonzero(seg.terminated), teacher, teacher)
        row = dict(segment=seg_i, elapsed_s=round(time.time() - t_start, 1), t_env=round(t_env, 2),
                   student_acts=int(student_acts), loss=float(st[0]), kl=float(st[1]), mse=float(st[2]),
                   val_agree_multi=float(val["agree_multi"]), val_mse_taken=float(val["mse_taken"]),
                   val_kl=float(val["kl"]), nan=int(not np.isfinite(st).all()))
        if mw is None:
            mw = csv.DictWriter(mf, fieldnames=list(row)); mw.writeheader()
        mw.writerow(row); mf.flush()
        if seg_i % 10 == 0:
            print(json.dumps(row), flush=True)
        if row["nan"]:
            print("NaN, stopping", flush=True); break
        seg_i += 1
        if seg_i % 25 == 0:
            pickle.dump(dict(actor=jax.device_get(student), n_feat=N_FEAT, hidden=None, arch="attn",
                             feature_version=FEATURE_VERSION, teacher=a.teacher, segment=seg_i),
                        open(out / "ckpt.pkl", "wb"))
    pickle.dump(dict(actor=jax.device_get(student), n_feat=N_FEAT, hidden=None, arch="attn",
                     feature_version=FEATURE_VERSION, teacher=a.teacher, segment=seg_i), open(out / "ckpt.pkl", "wb"))
    print("done", seg_i, flush=True)


if __name__ == "__main__":
    main()
