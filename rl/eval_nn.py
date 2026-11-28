"""신경망 정책 평가: 체크포인트 vs 규칙 전술들, 고정 평가 seed, 홈/원정(선축) 교대.

모드:
  det     신경망, 결정적(최빈 의도, 평균 연속값)
  stoch   신경망, 확률적 샘플
  teacher 같은 조건에서 우리 팀 선수를 규칙 정책(--teacher 전술)이 맡음 → 비교 기준
우리 팀 감독 전술은 seed로 정해진다(모든 모드/상대에서 같음). 상대 팀은 선수, 감독 모두 그 전술.

사용: python -m rl.eval_nn --ckpt runs/.../ckpt.pkl --out runs/.../eval.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from footballworld import FootballWorld
from rl.league import INTENT_NAMES, plan_code
from rl.match_setup import TACTICS
from rl.pool import load, parse_seeds
from rl.train_env import TrainEnv


def our_manager_plan(seed: int) -> str:
    return TACTICS[(seed * 7 + 3) % len(TACTICS)]


def load_actor(path):
    ck = pickle.load(open(path, "rb"))
    return jax.tree.map(jnp.asarray, ck["actor"]), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--opponents", nargs="+", default=list(TACTICS))
    ap.add_argument("--pool", default="eval24")
    ap.add_argument("--seeds", default="900000-900023")
    ap.add_argument("--modes", nargs="+", default=["det", "stoch", "teacher"])
    ap.add_argument("--teacher", default="gegenpress")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    actor, ck = load_actor(a.ckpt)
    n_feat = ck["n_feat"]
    seeds = parse_seeds(a.seeds)
    # 상대: 규칙 전술 이름 또는 체크포인트 경로(.pkl). 체크포인트 상대 팀 감독 전술은 seed로 정한다.
    ckpt_opps = [o for o in a.opponents if o.endswith(".pkl")]
    opp_actors = [load_actor(p)[0] for p in ckpt_opps]
    games, rows = [], []
    for mode in a.modes:
        for opp in a.opponents:
            is_ck = opp in ckpt_opps
            if is_ck and mode == "teacher":
                continue
            for s in seeds:
                for side in (0, 1):
                    mp = [None, None]
                    mp[side] = our_manager_plan(s)
                    mp[1 - side] = TACTICS[(s * 3 + 1) % len(TACTICS)] if is_ck else opp
                    pp = [plan_code(mp[0]), plan_code(mp[1])]
                    if mode == "teacher":
                        pp[side] = plan_code(a.teacher)
                    games.append(dict(mode=mode, opp=opp, seed=s, side=side, manager_plans=mp))
                    rows.append((load(a.pool, s, tuple(mp)), s, (plan_code(mp[0]), plan_code(mp[1])),
                                 -1 if mode == "teacher" else side, is_ck, tuple(pp),
                                 ckpt_opps.index(opp) if is_ck else 0, mode == "det"))
    print(f"{len(rows)} matches", flush=True)
    env = FootballWorld()
    te = TrainEnv(env, actor, n_feat, len(rows), T=1, sampler=None, opp_nn_enabled=bool(ckpt_opps))
    te.reset(actor, actor, rows=rows)
    opp_stack = (jax.tree.map(lambda *x: jnp.stack(x), *opp_actors) if opp_actors
                 else jax.tree.map(lambda x: x[None], actor))
    te.set_params(actor, opp_stack, opp_stacked=True,
                  deterministic=np.array([g["mode"] == "det" for g in games]), salt=12345)
    t0 = time.time()
    steps = np.zeros(len(rows), np.int64)
    while True:
        done = te.run_steps(6000)
        steps += done
        print(f"  steps mean {steps.mean():.0f}  elapsed {time.time() - t0:.0f}s", flush=True)
        if np.all(done < 6000):
            break
    score = np.asarray(jax.device_get(te.state.rollout.state.score))
    counts = np.asarray(jax.device_get(te.state.player_policy_state.counts))
    for i, g in enumerate(games):
        sd = g["side"]
        g.update(goals_for=int(score[i, sd]), goals_against=int(score[i, 1 - sd]), steps=int(steps[i]),
                 intents=counts[i, sd].tolist(), opp_intents=counts[i, 1 - sd].tolist())
    table, summary = {}, {}
    for mode in a.modes:
        pts_all, pts_rule, pts_ck = [], [], []
        for opp in a.opponents:
            gs = [g for g in games if g["mode"] == mode and g["opp"] == opp]
            if not gs:
                continue
            gf = np.array([g["goals_for"] for g in gs]); ga = np.array([g["goals_against"] for g in gs])
            it = np.array([g["intents"] for g in gs]).mean(0)
            pts = ((gf > ga) * 3 + (gf == ga)).mean()
            pts_all.append(pts)
            (pts_ck if opp.endswith(".pkl") else pts_rule).append(pts)
            table[f"{mode} vs {opp}"] = dict(n=len(gs), win=float((gf > ga).mean()), draw=float((gf == ga).mean()),
                                             loss=float((gf < ga).mean()), points_per_match=float(pts),
                                             goal_diff=float((gf - ga).mean()), goals_for=float(gf.mean()),
                                             goals_against=float(ga.mean()),
                                             intents_per_match={k: float(v) for k, v in zip(INTENT_NAMES, it)})
        summary[mode] = dict(avg_points=float(np.mean(pts_all)), worst_points=float(np.min(pts_all)),
                             rule_avg=float(np.mean(pts_rule)) if pts_rule else None,
                             ckpt_avg=float(np.mean(pts_ck)) if pts_ck else None)
    out = dict(ckpt=a.ckpt, pool=a.pool, seeds=a.seeds, opponents=a.opponents, modes=a.modes, teacher=a.teacher,
               wall_s=round(time.time() - t0, 1), summary=summary, table=table, matches=games)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(summary), flush=True)
    for k, v in table.items():
        print(f"{k[-60:]:60s} W{v['win']:.2f} D{v['draw']:.2f} L{v['loss']:.2f} pts {v['points_per_match']:.2f} "
              f"GD {v['goal_diff']:+.2f} PASS {v['intents_per_match']['PASS']:.0f} SHOT {v['intents_per_match']['SHOT']:.1f}")
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
