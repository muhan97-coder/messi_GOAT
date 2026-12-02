"""Position-specific authored ability allocations with matched team budgets.

These are DESIGN PRIORS, not real-player ratings or fitted Gaussian means.
Each variant redistributes speed/control/endurance between positions without
increasing any XI trait total. The fixed balanced opponent and equal benches
provide a controlled comparison. Physical laws and ability semantics are intact.
"""

from __future__ import annotations

import math
from dataclasses import asdict, replace

from footballworld.config.roster import Player, PlayerProfile
from footballworld.policies.leverkusen import leverkusen_team
from footballworld.policies.leverkusen_tactics import TACTIC_ROLES

ROLE_ALLOCATION_VERSION = "leverkusen-role-allocation/1"
ALLOCATIONS = ("balanced", "wingbacks", "central")
TRAITS = (
    "max_speed_mps",
    "height_m",
    "max_reach_height_m",
    "ball_control",
    "endurance_factor",
)
# Speed m/s, standing height m, maximum reach m, relative control coordinate,
# endurance multiplier. Control is contest-selection ability, not kick power
# or an invented independent pass-accuracy probability.
_PROFILES = (
    (6.80, 1.90, 2.92, 0.48, 0.98),  # goalkeeper
    (7.50, 1.87, 2.78, 0.50, 1.00),  # LCB
    (7.30, 1.91, 2.85, 0.48, 0.98),  # CB
    (7.60, 1.86, 2.77, 0.52, 1.00),  # RCB
    (8.30, 1.77, 2.60, 0.59, 1.12),  # LWB
    (7.30, 1.83, 2.69, 0.67, 1.08),  # LP
    (7.60, 1.79, 2.64, 0.64, 1.10),  # RP
    (8.60, 1.76, 2.59, 0.57, 1.14),  # RWB
    (8.00, 1.77, 2.57, 0.72, 1.05),  # L10
    (7.90, 1.80, 2.63, 0.68, 1.04),  # R10
    (8.10, 1.88, 2.82, 0.63, 1.02),  # striker
)
_BENCH_ROLES = (0, 1, 3, 4, 7, 5, 6, 8, 10)
_FOUR_BACK_PROFILES = (
    _PROFILES[0],
    (7.5, 1.87, 2.78, 0.50, 1.00),
    (7.6, 1.87, 2.78, 0.52, 1.00),
    (8.2, 1.78, 2.61, 0.60, 1.12),
    (8.3, 1.78, 2.61, 0.58, 1.12),
    (7.3, 1.85, 2.73, 0.65, 1.08),
    (7.6, 1.80, 2.66, 0.67, 1.10),
    (8.5, 1.77, 2.60, 0.64, 1.06),
    (7.7, 1.80, 2.65, 0.72, 1.08),
    (8.5, 1.77, 2.60, 0.65, 1.06),
    _PROFILES[10],
)
_FOUR_BACK_CODES = (0, 1, 1, 2, 2, 3, 3, 6, 3, 6, 5)
_FOUR_BACK_BENCH = (0, 1, 2, 3, 4, 5, 6, 7, 10)


def _profiles(tactic):
    if tactic not in TACTIC_ROLES:
        raise ValueError("unknown tactical profile")
    if tactic == "alonso_3421":
        return _PROFILES
    # Keep GK fixed and normalize each separate outfield trait budget. No
    # mixed-unit total and no superior players secretly granted to a tactic.
    correction = [
        (sum(row[i] for row in _PROFILES) - sum(row[i] for row in _FOUR_BACK_PROFILES))
        / 10
        for i in range(len(TRAITS))
    ]
    return (_PROFILES[0],) + tuple(
        tuple(value + correction[i] for i, value in enumerate(row))
        for row in _FOUR_BACK_PROFILES[1:]
    )


def _allocation_values(allocation, tactic="alonso_3421"):
    if allocation not in ALLOCATIONS:
        raise ValueError(f"allocation must be one of {ALLOCATIONS}")
    values = [list(row) for row in _profiles(tactic)]
    three_back = tactic == "alonso_3421"
    wings = (4, 7) if three_back else (3, 4)
    donors = (1, 3, 5, 6) if three_back else (1, 2, 5, 6)
    central = (5, 6, 8, 9) if three_back else (5, 6, 8)
    forward_donors = (4, 7, 10) if three_back else (3, 4, 10)
    control_donors = (1, 2, 3, 4, 7) if three_back else (1, 2, 3, 4, 10)

    def adjust(slots, trait, delta):
        for slot in slots:
            values[slot][trait] += delta

    if allocation == "wingbacks":
        adjust(wings, 0, 0.30)
        adjust(donors, 0, -0.15)
        adjust(wings, 3, 0.02)
        adjust((8, 10), 3, -0.02)
        adjust(wings, 4, 0.05)
        adjust(donors, 4, -0.025)
    elif allocation == "central":
        adjust(central, 0, 0.60 / len(central))
        adjust(forward_donors, 0, -0.20)
        adjust(central, 3, 0.10 / len(central))
        adjust(control_donors, 3, -0.02)
        adjust(central, 4, 0.12 / len(central))
        adjust(forward_donors, 4, -0.04)
    for index in range(len(TRAITS)):
        if not math.isclose(
            sum(row[index] for row in values),
            sum(row[index] for row in _PROFILES),
            abs_tol=1e-10,
        ):
            raise ValueError("allocation inflated the team trait budget")
    return values


def _team(identity_base, allocation, tactic="alonso_3421"):
    players = leverkusen_team(identity_base)
    if tactic != "alonso_3421":
        positions = [
            (-50.0, 0.0),
            (-33.0, -10.0),
            (-33.0, 10.0),
            (-27.0, -27.0),
            (-27.0, 27.0),
            (-20.0, -7.0),
            (-20.0, 7.0),
            (-7.0, -25.0),
            (-8.0, 0.0),
            (-7.0, 25.0),
            (-1.0, 0.0),
        ]
        if tactic == "positional_433":
            positions[5], positions[6], positions[8] = (
                (-24.0, 0.0),
                (-14.0, 10.0),
                (-14.0, -10.0),
            )
        players = tuple(
            Player(replace(p.profile, preferred_roles=(role,)), position)
            for p, role, position in zip(
                players, _FOUR_BACK_CODES, positions, strict=True
            )
        )
    return tuple(
        Player(
            replace(player.profile, **dict(zip(TRAITS, values, strict=True))),
            player.initial_position,
        )
        for player, values in zip(
            players, _allocation_values(allocation, tactic), strict=True
        )
    )


def _validate_team(controlled_team):
    if type(controlled_team) is not int or controlled_team not in (0, 1):
        raise ValueError("controlled_team must be integer 0 or 1")


def make_role_balanced_rosters(
    allocation="balanced",
    *,
    controlled_team=0,
    opponent_allocation="balanced",
    tactic="alonso_3421",
) -> tuple[tuple[Player, ...], tuple[Player, ...]]:
    """Heterogeneous XIs, equal per-trait team totals, original starting layout."""
    _validate_team(controlled_team)
    selected = [opponent_allocation, opponent_allocation]
    selected[controlled_team] = allocation
    return _team(1000, selected[0], tactic), _team(2000, selected[1], tactic)


def make_role_balanced_benches(
    allocation="balanced",
    *,
    controlled_team=0,
    opponent_allocation="balanced",
    tactic="alonso_3421",
) -> tuple[tuple[PlayerProfile, ...], tuple[PlayerProfile, ...]]:
    """Nine equal-budget reserves per side; held fixed across XI allocations.

    Includes GK, two CBs, two WBs, two pivots, a 10 and a striker. Identity and
    role compatibility are real manager inputs, not decorative bench labels.
    """
    _validate_team(controlled_team)
    _allocation_values(allocation, tactic)
    _allocation_values(opponent_allocation, tactic)
    bench_roles = _BENCH_ROLES if tactic == "alonso_3421" else _FOUR_BACK_BENCH
    sides = []
    for identity_base in (1100, 2100):
        templates = _team(identity_base + 20, "balanced", tactic)
        reserves = tuple(
            replace(
                templates[role].profile,
                player_id=identity_base + slot,
                max_speed_mps=templates[role].profile.max_speed_mps - 0.10,
                ball_control=templates[role].profile.ball_control - 0.02,
            )
            for slot, role in enumerate(bench_roles)
        )
        if tactic != "alonso_3421":
            reference = _team(3000, "balanced", "alonso_3421")
            targets = {
                name: sum(
                    getattr(reference[role].profile, name) for role in _BENCH_ROLES
                )
                - (
                    0.9
                    if name == "max_speed_mps"
                    else 0.18
                    if name == "ball_control"
                    else 0.0
                )
                for name in TRAITS
            }
            corrections = {
                name: (targets[name] - sum(getattr(p, name) for p in reserves)) / 8
                for name in TRAITS
            }
            reserves = (reserves[0],) + tuple(
                replace(
                    p, **{name: getattr(p, name) + corrections[name] for name in TRAITS}
                )
                for p in reserves[1:]
            )
        sides.append(reserves)
    return tuple(sides)


def allocation_receipt(
    allocation="balanced",
    *,
    controlled_team=0,
    opponent_allocation="balanced",
    tactic="alonso_3421",
):
    teams = make_role_balanced_rosters(
        allocation,
        controlled_team=controlled_team,
        opponent_allocation=opponent_allocation,
        tactic=tactic,
    )
    benches = make_role_balanced_benches(
        allocation,
        controlled_team=controlled_team,
        opponent_allocation=opponent_allocation,
        tactic=tactic,
    )
    budgets = [
        {name: sum(getattr(p.profile, name) for p in team) for name in TRAITS}
        for team in teams
    ]
    bench_budgets = [
        {name: sum(getattr(p, name) for p in bench) for name in TRAITS}
        for bench in benches
    ]
    return {
        "schema": ROLE_ALLOCATION_VERSION,
        "provenance": "authored positional priors, not measured real-player ratings",
        "sampling": "exact profiles; Gaussian variance not enabled",
        "allocation": allocation,
        "controlled_team": controlled_team,
        "opponent_allocation": opponent_allocation,
        "tactic": tactic,
        "roles": list(TACTIC_ROLES[tactic]),
        "starting_xi": [[asdict(player) for player in team] for team in teams],
        "benches": [[asdict(player) for player in bench] for bench in benches],
        "xi_trait_totals": budgets,
        "bench_trait_totals": bench_budgets,
        "budget_contract": "equal per-trait sums; no mixed-unit scalar sum",
        "comparable_budget": all(
            math.isclose(budgets[0][name], budgets[1][name], abs_tol=1e-10)
            and math.isclose(
                bench_budgets[0][name], bench_budgets[1][name], abs_tol=1e-10
            )
            for name in TRAITS
        ),
    }
