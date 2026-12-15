"""토너먼트 '크랙' 점검: 손으로 짠 이상한 상대(rl/scripted_opps.py)와 전체 90분 managed match.

상대 팀 감독은 규칙 감독(전술은 seed로 정함), 상대 선수 행동만 손으로 짠 함수가 정한다. 결정적 모드.
사용: python -m rl.eval_scripted --ckpt champions/<이름>/policy_export.pkl --out runs/.../scripted.json
      [--opps random statue ...] [--seeds 900024-900035]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np

from footballworld import FootballWorld
from rl import scripted_opps as SO
from rl.eval_nn import load_actor, our_manager_plan
from rl.league import plan_code
from rl.match_setup import TACTICS
from rl.pool import load, parse_seeds
from rl.train_env import TrainEnv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--opps", nargs="+", default=SO.NAMES)
    ap.add_argument("--seeds", default="900024-900035")
    ap.add_argument("--max-steps", type=int, default=80_000)
    ap.add_argument("--stoch", action="store_true", help="우리 정책을 확률적 모드로")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    SO.install()
    actor, ck = load_actor(a.ckpt)
    seeds = parse_seeds(a.seeds)
    games, rows = [], []
    for name in a.opps:
        k = SO.NAMES.index(name)
        for s in seeds:
            for side in (0, 1):
                mp = [None, None]
                mp[side] = our_manager_plan(s)
                mp[1 - side] = TACTICS[(s * 3 + 1) % len(TACTICS)]
                pp = (plan_code(mp[0]), plan_code(mp[1]))
                games.append(dict(opp=name, seed=s, side=side))
                rows.append((load("eval24", s, tuple(mp)), s, pp, side, True, pp, SO.BASE + k, True))
    print(f"{len(rows)} matches", flush=True)
    env = FootballWorld()
    te = TrainEnv(env, actor, ck["n_feat"], len(rows), T=1, sampler=None, opp_nn_enabled=False)
    te.reset(actor, actor, rows=rows)
    te.set_params(actor, opp_list=None, deterministic=not a.stoch, salt=7)
    t0 = time.time()
    steps = np.zeros(len(rows), np.int64)
    while True:
        n = min(6000, a.max_steps - int(steps.max()))
        done = te.run_steps(n)
        steps += done
        print(f"  steps mean {steps.mean():.0f}  elapsed {time.time() - t0:.0f}s", flush=True)
        if np.all(done < n) or steps.max() >= a.max_steps:
            break
    st = te.state.rollout.state
    score = np.asarray(jax.device_get(st.score))
    for i, g in enumerate(games):
        sd = g["side"]
        g.update(goals_for=int(score[i, sd]), goals_against=int(score[i, 1 - sd]), steps=int(steps[i]))
    table = {}
    for name in a.opps:
        gs = [g for g in games if g["opp"] == name]
        gf = np.array([g["goals_for"] for g in gs]); ga = np.array([g["goals_against"] for g in gs])
        table[name] = dict(n=len(gs), points=float(((gf > ga) * 3 + (gf == ga)).mean()), win=float((gf > ga).mean()),
                           draw=float((gf == ga).mean()), loss=float((gf < ga).mean()),
                           goal_diff=float((gf - ga).mean()), goals_for=float(gf.mean()), goals_against=float(ga.mean()),
                           early_end=int(sum(g["steps"] < 54000 for g in gs)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(ckpt=a.ckpt, seeds=a.seeds, stoch=a.stoch, table=table, matches=games), indent=1))
    for k, v in table.items():
        print(f"{k:14s} pts {v['points']:.2f} W{v['win']:.2f} D{v['draw']:.2f} L{v['loss']:.2f} GD {v['goal_diff']:+.2f} "
              f"GF {v['goals_for']:.1f} GA {v['goals_against']:.1f} early_end {v['early_end']}", flush=True)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
