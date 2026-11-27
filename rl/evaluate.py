"""평가: 참가자 목록끼리 고정 평가 seed로 경기하고 홈/원정을 교대한다.

참가자 형식: "rule:<전술>" (나중에 "ckpt:<경로>"를 추가한다).
모든 순서쌍 (A=team0, B=team1)을 같은 seed 목록으로 치르므로, 서로 다른 두 참가자는
홈/원정을 같은 수만큼 치른다. team0이 항상 선축이다.

사용:
  python -m rl.evaluate --pool eval24 --seeds 900000-900023 \
      --players rule:salida_lavolpiana rule:juego_de_posicion ... --out runs/.../eval.json
결과 JSON: matches(경기별 기록), table(참가자 쌍별 승/무/패, 골득실, 득점, 의도 빈도).
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from footballworld import FootballWorld
from rl.league import INTENT_NAMES, make_league_runner, play_matches, plan_code
from rl.pool import load, parse_seeds


def schedule(players, seeds, pairs="all"):
    """(seed, team0 참가자, team1 참가자) 목록. 기본은 자기 자신 포함 모든 순서쌍."""
    combos = list(itertools.product(players, players))
    return [(s, a, b) for a, b in combos for s in seeds]


def tactic_of(player: str) -> str:
    kind, _, arg = player.partition(":")
    if kind != "rule":
        raise NotImplementedError(f"아직 지원하지 않는 참가자: {player}")
    return arg


def summarize(matches, players):
    table = {}
    for x in players:
        for y in players:
            rows = []
            for m in matches:
                if m["team0"] == x and m["team1"] == y:
                    rows.append((m["score"][0], m["score"][1], m["intents"][0]))
                if m["team1"] == x and m["team0"] == y and x != y:
                    rows.append((m["score"][1], m["score"][0], m["intents"][1]))
            if not rows:
                continue
            gf = np.array([r[0] for r in rows]); ga = np.array([r[1] for r in rows])
            it = np.array([r[2] for r in rows], dtype=np.float64).sum(0)
            n = len(rows)
            table[f"{x} vs {y}"] = dict(
                n=n, win=float((gf > ga).mean()), draw=float((gf == ga).mean()), loss=float((gf < ga).mean()),
                points_per_match=float(((gf > ga) * 3 + (gf == ga)).mean()),
                goal_diff=float((gf - ga).mean()), goals_for=float(gf.mean()), goals_against=float(ga.mean()),
                intent_share={k: float(v / max(it.sum(), 1)) for k, v in zip(INTENT_NAMES, it)},
                intents_per_match={k: float(v / n) for k, v in zip(INTENT_NAMES, it)},
            )
    # 같은 참가자끼리는 team0(선축) 관점으로 센다 → 승≈패여야 평가가 공정하다
    s = np.array([m["score"] for m in matches])
    table["_side_team0_all"] = dict(n=len(s), win=float((s[:, 0] > s[:, 1]).mean()),
                                    draw=float((s[:, 0] == s[:, 1]).mean()),
                                    loss=float((s[:, 0] < s[:, 1]).mean()),
                                    goal_diff=float((s[:, 0] - s[:, 1]).mean()))
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="eval24")
    ap.add_argument("--seeds", default="900000-900023")
    ap.add_argument("--players", nargs="+", required=True)
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=80_000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = parse_seeds(a.seeds)
    games = schedule(a.players, seeds)
    print(f"{len(games)} matches", flush=True)
    env = FootballWorld()
    runner, player, init_player = make_league_runner(env, chunk=a.chunk)
    ops = [load(a.pool, s, (tactic_of(x), tactic_of(y))) for s, x, y in games]
    keys = jnp.stack([jax.random.key(s) for s, _, _ in games])
    plans = np.array([[plan_code(tactic_of(x)), plan_code(tactic_of(y))] for _, x, y in games])
    t0 = time.time()
    res = play_matches(env, runner, init_player, ops, keys, plans, num_steps=a.max_steps,
                       log=lambda s: print(s, flush=True))
    matches = [dict(seed=s, team0=x, team1=y, score=res.score[i].tolist(), steps=int(res.steps[i]),
                    intents=res.counts[i].tolist(), manager_decisions=int(res.manager_decisions[i]))
               for i, (s, x, y) in enumerate(games)]
    out = dict(players=a.players, pool=a.pool, seeds=a.seeds, batch=len(games), wall_s=round(time.time() - t0, 1),
               note="team0 is always the kickoff team; every ordered pair is played on the same seeds",
               table=summarize(matches, a.players), matches=matches)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
