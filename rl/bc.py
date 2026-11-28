"""Step 2: 모방학습(BC). GPU에서 규칙 대 규칙 경기를 돌리며 바로 학습한다(디스크 저장 없음).

- 교사: 우리 팀 규칙 선수 정책(기본 gegenpress). 상대 전술, 양 팀 감독 전술은 무작위.
- 매 segment(B경기 × T step × 우리 11명)에서 학습 샘플을 고른다:
  접촉 의도가 가능하거나 교사가 MOVE가 아닌 행동을 한 샘플은 모두, 나머지는 무작위로 채워 M개.
  고른 샘플은 GPU 링 버퍼(R개)에 넣고, 버퍼에서 미니배치를 뽑아 K번 업데이트한다.
- 손실: 의도 교차엔트로피(클래스 빈도^-0.5 가중치, 가용 마스크 적용) + 연속값 MSE
  (교사가 접촉 의도일 때 가중치 5배) + log-std는 평균을 고정한 Gaussian NLL로 맞춘다.
- 검증: 새 segment 샘플로 학습 전에 정확도/클래스별 재현율·정밀도/연속 MSE를 잰다(학습에 안 쓴 데이터).
- DAgger: 전체의 `--dagger-start` 이후에는 절반 행에서 신경망이 직접 뛰고, 그 상황의 교사 행동을 정답으로 쓴다.
- 체크포인트에서 이어 하기(--resume) 지원.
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
from rl.league import INTENT_NAMES, plan_code
from rl.match_setup import TACTICS
from rl.model import N_CONT, N_INTENT, actor_forward, gauss_logp, init_actor, n_params
from rl.pool import load, parse_seeds
from rl.train_env import TrainEnv
from rl.features import FEATURE_VERSION

N_FEAT = 1056


def make_sampler(pool, seeds, teacher):
    tcode = plan_code(teacher)

    def sampler(rng, k):
        rows = []
        for _ in range(k):
            s = int(rng.choice(seeds))
            our = int(rng.integers(2))
            mplans = [TACTICS[rng.integers(5)], TACTICS[rng.integers(5)]]
            pplans = [plan_code(mplans[0]), plan_code(mplans[1])]
            pplans[our] = tcode
            rows.append((load(pool, s, tuple(mplans)), int(rng.integers(1 << 30)),
                         (plan_code(mplans[0]), plan_code(mplans[1])), our, False, tuple(pplans)))
        return rows

    return sampler


def save_ckpt(path, actor, opt_state, meta):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(dict(actor=jax.device_get(actor), opt_state=jax.device_get(opt_state), **meta), f)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--minutes", type=float, default=100)
    ap.add_argument("--teacher", default="gegenpress")
    ap.add_argument("--pool", default="train")
    ap.add_argument("--seeds", default="0-39")
    ap.add_argument("--select", type=int, default=120_000, help="segment당 링에 넣는 샘플 수 M")
    ap.add_argument("--ring", type=int, default=1_000_000)
    ap.add_argument("--updates", type=int, default=300, help="segment당 업데이트 수 K")
    ap.add_argument("--mb", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    ap.add_argument("--contact-weight", type=float, default=5.0)
    ap.add_argument("--dagger-start", type=float, default=0.6)
    ap.add_argument("--dagger-frac", type=float, default=0.5, help="DAgger 때 신경망이 직접 뛰는 행 비율")
    ap.add_argument("--init", default=None, help="이 체크포인트의 actor로 시작 (옵티마이저는 새로)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "ckpt.pkl"
    if not a.resume:
        (out / "config.json").write_text(json.dumps(vars(a), indent=1))
        (out / "git_commit.txt").write_text(subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout)

    env = FootballWorld()
    key = jax.random.key(a.seed)
    actor = init_actor(key, N_FEAT, tuple(a.hidden))
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(a.lr))
    opt_state = opt.init(actor)
    seg_i, elapsed0 = 0, 0.0
    if a.init:
        actor = jax.tree.map(jnp.asarray, pickle.load(open(a.init, "rb"))["actor"])
        opt_state = opt.init(actor)
        print(f"init from {a.init}", flush=True)
    if a.resume and ckpt_path.exists():
        ck = pickle.load(open(ckpt_path, "rb"))
        actor, opt_state = jax.tree.map(jnp.asarray, ck["actor"]), jax.tree.map(jnp.asarray, ck["opt_state"])
        seg_i, elapsed0 = ck["segment"], ck["elapsed_s"]
        print(f"resumed at segment {seg_i}", flush=True)
    print(f"actor params {n_params(actor):,}", flush=True)

    te = TrainEnv(env, actor, N_FEAT, a.batch, a.T, make_sampler(a.pool, parse_seeds(a.seeds), a.teacher))
    te.rng = np.random.default_rng(a.seed + 1000 * seg_i)
    te.reset(actor, actor)

    R, M = a.ring, a.select
    ring = dict(feat=jnp.zeros((R, N_FEAT), jnp.bfloat16), avail=jnp.zeros((R, N_INTENT), jnp.bool_),
                label=jnp.zeros((R,), jnp.int32), cont=jnp.zeros((R, N_CONT), jnp.float32))

    @jax.jit
    def select(buf, steps, k):
        B, T = buf.active.shape[:2]
        valid = buf.active & (jnp.arange(T)[None, :, None] < steps[:, None, None])
        interesting = buf.avail[..., 1:].any(-1) | (buf.rule_intent != 0)
        prio = jax.random.uniform(k, valid.shape) - 2.0 * interesting + 5.0 * (~valid)
        idx = jnp.argsort(prio.reshape(-1))[:M]
        flat = lambda x: x.reshape(-1, *x.shape[3:])[idx]
        return dict(feat=flat(buf.feat), avail=flat(buf.avail), label=flat(buf.rule_intent),
                    cont=flat(buf.rule_cont)), flat(valid), interesting.sum(), valid.sum()

    @jax.jit
    def push(ring, new, ptr):
        idx = (ptr + jnp.arange(M)) % R
        return jax.tree.map(lambda r, n: r.at[idx].set(n), ring, new)

    @jax.jit
    def class_weights(labels, avail, mask):
        multi = (avail.sum(-1) > 1) & mask
        cnt = jnp.bincount(jnp.where(multi, labels, N_INTENT), length=N_INTENT + 1)[:N_INTENT] + 1.0
        p = cnt / cnt.sum()
        w = p ** -0.5
        return jnp.clip(w / (w * p).sum(), 0.0, 50.0)

    def losses(actor, b, w_cls):
        avail = b["avail"] | jax.nn.one_hot(b["label"], N_INTENT, dtype=jnp.bool_)
        logits, mean, log_std = actor_forward(actor, b["feat"], avail)
        logp = jax.nn.log_softmax(logits)
        ce = -jnp.take_along_axis(logp, b["label"][:, None], -1)[:, 0] * w_cls[b["label"]]
        cw = 1.0 + (a.contact_weight - 1.0) * (b["label"] != 0)
        mse = (cw * ((mean - b["cont"]) ** 2).sum(-1))
        nll = -gauss_logp(b["cont"], jax.lax.stop_gradient(mean), log_std)
        return ce.mean() + mse.mean() / cw.mean() + 0.1 * nll.mean(), (ce.mean(), mse.mean(), nll.mean(), logits, mean)

    @jax.jit
    def train(actor, opt_state, ring, filled, w_cls, k):
        def one(carry, kk):
            actor, opt_state = carry
            idx = jax.random.randint(kk, (a.mb,), 0, filled)
            b = jax.tree.map(lambda x: x[idx], ring)
            (loss, aux), g = jax.value_and_grad(losses, has_aux=True)(actor, b, w_cls)
            upd, opt_state = opt.update(g, opt_state, actor)
            return (optax.apply_updates(actor, upd), opt_state), jnp.stack([loss, aux[0], aux[1], aux[2]])
        (actor, opt_state), stats = jax.lax.scan(one, (actor, opt_state), jax.random.split(k, a.updates))
        return actor, opt_state, stats.mean(0)

    @jax.jit
    def validate(actor, new, mask):
        logits, mean, log_std = actor_forward(actor, new["feat"], new["avail"])
        pred = jnp.argmax(logits, -1)
        lab = new["label"]
        multi = (new["avail"].sum(-1) > 1) & mask
        in_avail = jnp.take_along_axis(new["avail"], lab[:, None], -1)[:, 0]
        acc = ((pred == lab) & multi).sum() / jnp.maximum(multi.sum(), 1)
        recall = jnp.stack([((pred == c) & (lab == c) & mask).sum() / jnp.maximum(((lab == c) & mask).sum(), 1) for c in range(N_INTENT)])
        prec = jnp.stack([((pred == c) & (lab == c) & mask).sum() / jnp.maximum(((pred == c) & mask).sum(), 1) for c in range(N_INTENT)])
        nlab = jnp.stack([((lab == c) & mask).sum() for c in range(N_INTENT)])
        se = ((mean - new["cont"]) ** 2)
        mse_move = (se.sum(-1) * mask * (lab == 0)).sum() / jnp.maximum((mask & (lab == 0)).sum(), 1)
        mse_contact = (se.sum(-1) * mask * (lab != 0)).sum() / jnp.maximum((mask & (lab != 0)).sum(), 1)
        label_ok = (in_avail & mask).sum() / jnp.maximum(mask.sum(), 1)
        return dict(acc_multi=acc, recall=recall, precision=prec, n_label=nlab, mse_move=mse_move,
                    mse_contact=mse_contact, label_in_mask=label_ok, std=jnp.exp(log_std))

    metrics_f = open(out / "metrics.csv", "a", newline="")
    writer = None
    budget = a.minutes * 60
    t_start = time.time() - elapsed0
    ptr, filled = 0, 0
    w_cls = jnp.ones((N_INTENT,))
    while True:
        elapsed = time.time() - t_start
        if elapsed > budget:
            break
        frac = elapsed / budget
        dagger = frac >= a.dagger_start
        act_rule = np.ones(a.batch, bool)
        if dagger:
            act_rule[: int(a.batch * a.dagger_frac)] = False
        te.set_params(actor, actor, salt=seg_i, act_rule=act_rule)
        t0 = time.time()
        seg = te.run_segment(to_host=False)
        t_env = time.time() - t0
        key, k1, k2 = jax.random.split(key, 3)
        new, mask, n_int, n_valid = select(seg.buf, jnp.asarray(seg.steps), k1)
        val = jax.device_get(validate(actor, new, mask))
        ring = push(ring, dict(new, label=jnp.where(mask, new["label"], 0)), ptr)
        ptr = (ptr + M) % R
        filled = min(filled + M, R)
        w_cls = class_weights(ring["label"], ring["avail"], jnp.arange(R) < filled)
        t1 = time.time()
        actor, opt_state, st = train(actor, opt_state, ring, filled, w_cls, k2)
        st = np.asarray(jax.device_get(st))
        t_train = time.time() - t1
        done_rows = np.flatnonzero(seg.terminated)
        te.replace_rows(done_rows, actor, actor)
        row = dict(segment=seg_i, elapsed_s=round(time.time() - t_start, 1), t_env=round(t_env, 2),
                   t_train=round(t_train, 2), dagger=int(dagger), loss=st[0], ce=st[1], mse=st[2], nll=st[3],
                   val_acc_multi=val["acc_multi"], val_mse_move=val["mse_move"], val_mse_contact=val["mse_contact"],
                   label_in_mask=val["label_in_mask"], interesting=int(n_int), valid=int(n_valid),
                   matches_done=len(done_rows), nan=int(not np.isfinite(st).all()),
                   std_mean=float(np.mean(val["std"])))
        for c, name in enumerate(INTENT_NAMES):
            row[f"recall_{name}"] = val["recall"][c]; row[f"prec_{name}"] = val["precision"][c]
            row[f"n_{name}"] = int(val["n_label"][c])
        row = {k: (round(float(v), 5) if isinstance(v, (float, np.floating, np.ndarray, jax.Array)) else v)
               for k, v in row.items()}
        if writer is None:
            writer = csv.DictWriter(metrics_f, fieldnames=list(row));
            if metrics_f.tell() == 0:
                writer.writeheader()
        writer.writerow(row); metrics_f.flush()
        if seg_i % 10 == 0:
            print(json.dumps({k: row[k] for k in ("segment", "elapsed_s", "t_env", "t_train", "dagger", "loss", "ce", "mse",
                                                  "val_acc_multi", "recall_PASS", "prec_PASS", "recall_SHOT",
                                                  "val_mse_move", "val_mse_contact", "nan")}), flush=True)
        seg_i += 1
        if seg_i % 25 == 0:
            save_ckpt(ckpt_path, actor, opt_state, dict(segment=seg_i, elapsed_s=time.time() - t_start,
                                                         n_feat=N_FEAT, hidden=a.hidden, teacher=a.teacher,
                                                 feature_version=FEATURE_VERSION))
        if not np.isfinite(st).all():
            print("NaN detected, stopping", flush=True)
            break
    save_ckpt(ckpt_path, actor, opt_state, dict(segment=seg_i, elapsed_s=time.time() - t_start,
                                                 n_feat=N_FEAT, hidden=a.hidden, teacher=a.teacher,
                                                 feature_version=FEATURE_VERSION))
    print("done", seg_i, flush=True)


if __name__ == "__main__":
    main()
