"""강건성 점검: 인원이 줄거나 필드 선수가 골키퍼를 맡는 상황에서도 정책이 정상 동작하는지.

경기 시작 상태(오프닝 pool)에서 일부 선수를 퇴장 처리한 뒤 전체 90분 managed match를 치른다.
골키퍼를 퇴장시키면 규칙 감독이 필드 선수를 대체 골키퍼로 지정한다(managed match의 골키퍼 경계 처리).
시나리오:
  base       11 대 11
  our10      우리 필드 선수 1명 퇴장 (10 대 11)
  our9       우리 필드 선수 2명 퇴장 (9 대 11)
  our_gk     우리 골키퍼 퇴장 → 필드 선수가 골키퍼 (10 대 11)
  opp10      상대 필드 선수 1명 퇴장 (11 대 10)
상대: 규칙 전술(목록) + 체크포인트(목록). 결정적 모드. 결과 JSON: 시나리오 × 상대별 승점/골득실.
사용: python -m rl.robustness --ckpt champions/<이름>/policy_export.pkl --out runs/<이름>/robust.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from footballworld import FootballWorld
from rl.eval_nn import load_actor, our_manager_plan
from rl.league import plan_code
from rl.match_setup import TACTICS
from rl.pool import load, parse_seeds
from rl.train_env import TrainEnv

SCENARIOS = ("base", "our10", "our9", "our_gk", "opp10")


def apply_scenario(op, scenario, side):
    """오프닝의 rollout.state.players에서 지정 선수를 퇴장 처리한 새 Opening."""
    if scenario == "base":
        return op
    pl = op.rollout.state.players
    team = np.asarray(pl.team_id)
    gk = np.asarray(pl.is_goalkeeper)
    sent = np.asarray(pl.sent_off).copy()
    on = np.asarray(pl.on_pitch).copy()
    tgt_team = side if scenario.startswith("our") else 1 - side
    field = [i for i in np.flatnonzero((team == tgt_team) & on & ~gk)]
    if scenario == "our_gk":
        idx = list(np.flatnonzero((team == tgt_team) & on & gk)[:1])
    else:
        n = 2 if scenario == "our9" else 1
        idx = field[len(field) // 2: len(field) // 2 + n]  # 가운데(미드필드 쪽) 슬롯
    sent[idx] = True
    on[idx] = False
    pl2 = pl._replace(sent_off=sent, on_pitch=on)
    st2 = op.rollout.state._replace(players=pl2)
    return op._replace(rollout=op.rollout._replace(state=st2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rule-opps", nargs="*", default=["gegenpress", "catenaccio"])
    ap.add_argument("--ckpt-opps", nargs="*", default=[])
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--seeds", default="900000-900011")
    ap.add_argument("--max-steps", type=int, default=80_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    actor, ck = load_actor(a.ckpt)
    opp_actors = [load_actor(p)[0] for p in a.ckpt_opps]
    seeds = parse_seeds(a.seeds)
    games, rows = [], []
    for sc in a.scenarios:
        for opp in [*a.rule_opps, *a.ckpt_opps]:
            is_ck = opp in a.ckpt_opps
            for s in seeds:
                for side in (0, 1):
                    mp = [None, None]
                    mp[side] = our_manager_plan(s)
                    mp[1 - side] = TACTICS[(s * 3 + 1) % len(TACTICS)] if is_ck else opp
                    pp = (plan_code(mp[0]), plan_code(mp[1]))
                    op = apply_scenario(load("eval24", s, tuple(mp)), sc, side)
                    games.append(dict(scenario=sc, opp=opp, seed=s, side=side))
                    rows.append((op, s, pp, side, is_ck, pp, a.ckpt_opps.index(opp) if is_ck else 0, True))
    print(f"{len(rows)} matches", flush=True)
    env = FootballWorld()
    te = TrainEnv(env, actor, ck["n_feat"], len(rows), T=1, sampler=None, opp_nn_enabled=bool(opp_actors))
    te.reset(actor, actor, rows=rows)
    te.set_params(actor, opp_list=opp_actors or None, deterministic=True, salt=7)
    t0 = time.time(); steps = np.zeros(len(rows), np.int64)
    while True:
        n = min(6000, a.max_steps - int(steps.max()))
        done = te.run_steps(n); steps += done
        print(f"  steps mean {steps.mean():.0f}  elapsed {time.time() - t0:.0f}s", flush=True)
        if np.all(done < n) or steps.max() >= a.max_steps:
            break
    score = np.asarray(jax.device_get(te.state.rollout.state.score))
    active = np.asarray(jax.device_get(te.state.rollout.state.players.on_pitch & ~te.state.rollout.state.players.sent_off))
    team = np.asarray(jax.device_get(te.state.rollout.state.players.team_id))
    gkflag = np.asarray(jax.device_get(te.state.rollout.state.players.is_goalkeeper))
    for i, g in enumerate(games):
        g["our_gk_count"] = int((gkflag[i] & active[i] & (team[i] == g["side"])).sum())
        sd = g["side"]
        g.update(goals_for=int(score[i, sd]), goals_against=int(score[i, 1 - sd]), steps=int(steps[i]),
                 our_active_end=int((active[i] & (team[i] == sd)).sum()), our_gk_end=g["our_gk_count"])
    table = {}
    for sc in a.scenarios:
        for opp in [*a.rule_opps, *a.ckpt_opps]:
            gs = [g for g in games if g["scenario"] == sc and g["opp"] == opp]
            gf = np.array([g["goals_for"] for g in gs]); ga = np.array([g["goals_against"] for g in gs])
            table[f"{sc} vs {opp}"] = dict(n=len(gs), points=float(((gf > ga) * 3 + (gf == ga)).mean()),
                                           win=float((gf > ga).mean()), loss=float((gf < ga).mean()),
                                           goal_diff=float((gf - ga).mean()), goals_for=float(gf.mean()),
                                           goals_against=float(ga.mean()),
                                           early_end=int(sum(g["steps"] < 54000 for g in gs)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(ckpt=a.ckpt, table=table, matches=games), indent=1))
    for k, v in table.items():
        print(f"{k[-50:]:50s} pts {v['points']:.2f} W{v['win']:.2f} L{v['loss']:.2f} GD {v['goal_diff']:+.2f} "
              f"GF {v['goals_for']:.1f} GA {v['goals_against']:.1f} early_end {v['early_end']}", flush=True)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
