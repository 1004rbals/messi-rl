"""우리 정책 vs 규칙 전술 경기 영상 (managed match, examples/render_full_match.py와 같은 렌더러).

사용: python -m rl.render_match --ckpt champions/ppo_test1h/policy_export.pkl --opp gegenpress \
        --seed 900003 --side 0 --steps 6000 --out runs/.../video
--steps를 생략하면 전체 경기(약 15분 이상 걸림).
"""
from __future__ import annotations

import argparse
import json
import pickle
from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld import FootballWorld
from footballworld.core.action import IntentAction
from footballworld.managed import make_managed_runner
from footballworld.rendering import render_managed_event_match

from rl.eval_nn import our_manager_plan
from rl.features import Tactics, empty_tactics, encode, tactics_for_team
from rl.league import LeaguePlayer, LeagueState, MultiPlanManager, plan_code
from rl.match_setup import TACTICS, rule_policies
from rl.model import sample_action
from rl.pool import load
from rl.train_env import team_slots


class VExtra(NamedTuple):
    tactics: Tactics


class VideoPlayer(LeaguePlayer):
    def apply_management_tactics(self, env, rollout, management, roster, state):
        state = LeaguePlayer.apply_management_tactics(self, env, rollout, management, roster, state)
        return state._replace(extra=VExtra(tactics_for_team(env, rollout, management, roster)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--opp", default="gegenpress")
    ap.add_argument("--seed", type=int, default=900003)
    ap.add_argument("--side", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ck = pickle.load(open(a.ckpt, "rb"))
    actor = jax.tree.map(jnp.asarray, ck["actor"])
    env = FootballWorld()
    side = a.side

    def override(obs, roster, rule_action, extra, key, params):
        sel = team_slots(roster.team_id, side)
        f, av, _ = encode(env, obs, roster, extra.tactics, observers=sel)
        i, c, _ = sample_action(actor, f, av, key, True)
        intent = rule_action.intent.at[sel].set(i)
        cont = rule_action.as_continuous_array().at[sel].set(jnp.clip(c, -1, 1))
        return IntentAction.from_array(intent, cont), extra

    mp = [None, None]
    mp[side], mp[1 - side] = our_manager_plan(a.seed), a.opp
    plans = jnp.asarray([plan_code(mp[0]), plan_code(mp[1])], jnp.int32)
    o = load("eval24", a.seed, tuple(mp))
    rollout, setup, squad, management, roster = (jax.tree.map(jnp.asarray, x) for x in
                                                 (o.rollout, o.setup, o.squad, o.management, o.roster))
    rule, _ = rule_policies(env, (TACTICS[0], TACTICS[0]))
    player = VideoPlayer(env, rule, override, extra_init=lambda ob, r: VExtra(empty_tactics()))
    managers = MultiPlanManager(tuple(rule_policies(env, (t, t))[1] for t in TACTICS))
    runner = make_managed_runner(env, player_policy=player, manager_policy=managers, chunk_steps=300)
    pstate = player.initialize(env.observe_all_si(rollout), roster)
    pstate = LeagueState(pstate.rule._replace(team_tactical_plan=plans), pstate.counts,
                         VExtra(tactics_for_team(env, rollout, management, roster)))
    managed = runner.initialize(rollout, setup, squad, management, roster, pstate)
    managed = managed._replace(manager=managed.manager._replace(policy=managed.manager.policy._replace(plans=plans)))
    res = render_managed_event_match(runner, managed, squad, jax.random.key(a.seed), a.out,
                                     maximum_steps=a.steps, workers=4)
    print(json.dumps(dict(outputs=[str(x.video) for x in res.outputs], steps=res.steps_executed, done=bool(res.done),
                          ours_team=side, opp=a.opp, manager_plans=mp)))


if __name__ == "__main__":
    main()
