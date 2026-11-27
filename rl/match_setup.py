"""render_full_match.py와 같은 방식으로 11대11 managed match를 만드는 헬퍼.

src/footballworld는 건드리지 않고 공개 API만 쓴다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from footballworld import (  # noqa: E402
    FootballWorld,
    RuleBasedOpeningManagerPolicy,
    RuleOpeningManagerConfig,
    build_opening_policy_inputs,
    create_opening_match,
)
from footballworld.policies import (  # noqa: E402
    RuleManagerConfig,
    RulePolicyConfig,
    TacticalPlan,
    make_rule_based_manager,
    make_rule_based_policy,
)
from examples.render_full_match import (  # noqa: E402
    DEFAULT_CANDIDATE_COUNT,
    FORMATION_CATALOG,
    FORMATION_NAMES,
    STARTING_FORMATION_PRIOR,
    _team_candidates,
)

TACTICS = tuple(p.value for p in TacticalPlan)


def opening(env: FootballWorld, seed: int, plans: tuple[str, str]):
    """seed로 로스터/능력을 샘플링하고 규칙 기반 오프닝 감독으로 경기를 만든다."""
    key = jax.random.key(seed)
    n = DEFAULT_CANDIDATE_COUNT
    inputs = build_opening_policy_inputs(
        env,
        key=key,
        team_0_candidates=_team_candidates(0, n),
        team_1_candidates=_team_candidates(1, n),
        team_0_formation_layouts=FORMATION_CATALOG,
        team_1_formation_layouts=FORMATION_CATALOG,
        max_registered_players=(n, n),
        formation_probabilities=STARTING_FORMATION_PRIOR,
    )
    tp = tuple(TacticalPlan(p) for p in plans)
    op = RuleBasedOpeningManagerPolicy(RuleOpeningManagerConfig(team_tactical_plans=tp))
    step = op.step(inputs.observation, key, op.initialize(inputs.observation))
    created = create_opening_match(env, inputs.observation, step.decision, kickoff_team=0)
    roster = env.roster_metadata_si(created.reset.rollout, created.management.state)
    return created, roster, key


def rule_policies(env: FootballWorld, plans: tuple[str, str]):
    tp = tuple(TacticalPlan(p) for p in plans)
    player = make_rule_based_policy(env, config=RulePolicyConfig(team_tactical_plans=tp))
    manager = make_rule_based_manager(env, RuleManagerConfig(team_tactical_plans=tp))
    return player, manager


def stack(trees):
    return jax.tree.map(lambda *xs: jnp.stack(xs), *trees)
