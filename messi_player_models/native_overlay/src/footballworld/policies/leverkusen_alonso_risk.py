"""Opt-in risk-v8: earlier WB runs, covered width and conditional 3-4-3.

All distances/times are authored experiment priors, not historical estimates.
The singleton lease uses verified common public inputs; geometry below is
observer-local. Native emergency ownership wins, and authored defence never
receives credit in the old five-action defence learner. Physics, opponents,
contact selection, goalkeeper and twenty learned arrays remain unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.core.action_mapping import linf_radial_encode
from footballworld.core.constants import RK_NONE
from footballworld.core.contact import INTENT_MOVE
from footballworld.policies.leverkusen_movement import own_support_phase
from footballworld.policies.rule_based.context import build_rule_policy_context

# Literal host-readable contract: no import of policy/JAX is needed to bind it.
RISK_CONTRACT = {
    "schema": "footballworld.alonso-risk/1",
    "runner_lease": "public-consensus-singleton/1",
    "native_ownership": "final-native-move/1",
    "defense_learning": "authored-owner-excluded/1",
    "commit_seconds": 1.5,
    "side_confirm_seconds": 0.5,
    "side_deadband_m": 4.0,
    "expiry_seconds": 2.5,
}
RISK_ARMS = ("A0", "A1", "B", "C")
NATIVE, ATTACK_PREP, ATTACK_RUN, LOSS_COVER, PRESS_343 = range(5)


class RiskPlan(NamedTuple):
    attack_target: jax.Array
    attack_owned: jax.Array
    suppress_support: jax.Array
    defense_target: jax.Array
    defense_owned: jax.Array
    native_protected: jax.Array
    runner_allowed: jax.Array
    phase: jax.Array


def alonso_risk_plan(
    observations,
    roster,
    native_state,
    native_action,
    ownership,
    lease,
    base_plan,
    *,
    controlled_team,
    half_length,
    half_width,
    arm,
    continuing_run=None,
):
    """Pre-sampling ownership and targets, not evidence of executed movement.

    An outside stopper may widen only with actual visible inside cover, not
    merely an intended replacement target. Protected native cover is retained
    and loss of that geometric support disables the coordinated branch.
    """
    if arm not in RISK_ARMS:
        raise ValueError("unknown Alonso risk arm")
    ctx = build_rule_policy_context(observations, roster)
    rows = jnp.arange(observations.valid.shape[0])
    own = roster.team_id == controlled_team
    ordinal = jnp.cumsum(own.astype(jnp.int32)) - 1
    role = ordinal[ctx.self_index]
    xy = ctx.player_position[:, :, :2]
    ball = ctx.ball_position[:, :2]
    own_active = ctx.participating & ctx.player_visible & own[None, :]
    slot = jnp.argmax(
        own[None, :] & (ordinal[None, :] == jnp.arange(11)[:, None]), axis=1
    )
    positions = xy[:, slot]
    finite = (
        jnp.all(jnp.isfinite(observations.ball.relative_state), axis=-1)
        & jnp.all(~ctx.participating | jnp.all(jnp.isfinite(xy), axis=-1), axis=-1)
        & jnp.all(jnp.isfinite(native_action.move), axis=-1)
        & jnp.isfinite(observations.players.stamina_long[rows, ctx.self_index])
        & jnp.isfinite(observations.players.stamina_short[rows, ctx.self_index])
    )
    full_xi = (jnp.sum(own) == 11) & (jnp.sum(own_active, axis=-1) == 11)
    full_xi &= jnp.all(~own | (roster.is_goalkeeper == (ordinal == 0)))
    committed = (native_state.planned_receiver == ctx.self_index) | (
        native_state.loose_chaser == ctx.self_index
    )
    protected = (
        ~ownership.known
        | ownership.pressure_owner
        | ownership.box_marker
        | ownership.open_field_marker
        | ownership.aerial_owner
        | ownership.urgent_recovery
    )
    protected |= committed | (
        jnp.linalg.norm(observations.ball.relative_state[:, :2], axis=-1) <= 3.5
    )
    ready = jnp.ones_like(observations.valid)
    for name in (
        "challenge_recovery_substeps",
        "contact_lock_substeps",
        "aerial_recovery_substeps",
        "possession_loss_lock_substeps",
    ):
        ready &= getattr(observations.players, name)[rows, ctx.self_index] == 0
    common = (
        observations.valid
        & (ctx.self_team == controlled_team)
        & ctx.self_active
        & ~ctx.self_goalkeeper
        & full_xi
        & finite
        & lease.public_valid
        & observations.ball.live
        & (observations.restart.kind == RK_NONE)
        & ~(
            observations.restart_release.active & observations.restart_release.untouched
        )
        & (native_action.intent == INTENT_MOVE)
        & (jnp.max(jnp.abs(native_action.move), axis=-1) <= 1.0)
        & ready
        & ~protected
    )
    own_support = own_support_phase(observations, roster, native_state, controlled_team)
    attack = common & own_support & base_plan.attacking
    side = jnp.where(lease.side != 0, lease.side, jnp.sign(ball[:, 1])).astype(
        jnp.float32
    )
    wb = (role == 4) | (role == 7)
    wb_side = jnp.where(role == 4, -1.0, 1.0)
    runner = wb & (ctx.self_index == lease.runner_slot)
    # Visibility of a forward teammate is a route opportunity, not a pass
    # completion oracle. Only the current observer's geometry is inspected.
    link = own_active & ~observations.players.possessor & ~roster.is_goalkeeper[None, :]
    link &= jnp.arange(xy.shape[1])[None, :] != ctx.self_index[:, None]
    link &= (xy[:, :, 0] > ball[:, 0, None] + 1.0) & (
        xy[:, :, 0] <= ball[:, 0, None] + 28.0
    )
    link &= jnp.abs(xy[:, :, 1] - ball[:, 1, None]) <= 24.0
    forward = jnp.any(link, axis=-1)
    prepare = attack & (ball[:, 0] >= 0) & forward & (lease.runner_slot >= 0)
    # First reach an inner pre-box lane, then attack the goal corridor. This
    # removes v7's late advanced-wide trigger without raising movement power.
    if continuing_run is None:
        continuing_run = jnp.zeros_like(common)
    run = attack & runner & ((prepare & (ball[:, 0] >= 10.0)) | continuing_run)
    arrived = (ctx.self_position[:, 0] >= half_length - 20.0) & (
        jnp.abs(ctx.self_position[:, 1]) <= 22.0
    )
    prep_x = jnp.minimum(jnp.maximum(ball[:, 0] + 10.0, 18.0), half_length - 18.0)
    run_x = jnp.where(arrived, half_length - 7.0, half_length - 12.0)
    run_y = wb_side * jnp.where(arrived, 6.0, 12.0)
    inner = jnp.stack(
        (jnp.where(run, run_x, prep_x), jnp.where(run, run_y, wb_side * 15.0)), axis=-1
    )
    wide = jnp.stack(
        (
            jnp.clip(ball[:, 0] + 8.0, 12.0, half_length - 7.0),
            wb_side * 0.86 * half_width,
        ),
        axis=-1,
    )
    wb_target = jnp.where(((prepare & runner) | run)[:, None], inner, wide)
    # Both WBs are assigned together: an old v7 far-post proposal must not
    # survive on the non-owner when a committed lease spans a side switch.
    wb_owned = attack & wb & ((ball[:, 0] >= 0) | continuing_run)
    target = jnp.where(wb_owned[:, None], wb_target, base_plan.target)
    attack_owned = wb_owned

    # Fresh ball-side responsibility for defence (never extend an attack lease
    # into opponent possession). Central ball uses the last confirmed side.
    defensive_side = jnp.broadcast_to(lease.defensive_side, side.shape).astype(
        jnp.float32
    )
    near_cb = jnp.where(defensive_side < 0, 1, 3)
    far_cb = jnp.where(defensive_side < 0, 3, 1)
    near_dm = jnp.where(defensive_side < 0, 5, 6)
    far_dm = jnp.where(defensive_side < 0, 6, 5)
    cover_role = (role >= 1) & (role <= 3) | (role == 5) | (role == 6)
    central = positions[:, 2]
    far = positions[rows, far_cb]
    # Two distinct, active physical cover bodies must already be goal-side.
    inside_ready = (
        (central[:, 0] <= ball[:, 0] - 3.0)
        & (jnp.abs(central[:, 1]) <= 18.0)
        & (far[:, 0] <= ball[:, 0] - 1.0)
        & (jnp.abs(far[:, 1]) <= 25.0)
        & (jnp.linalg.norm(central - far, axis=-1) >= 3.0)
    )
    depth = jnp.clip(ball[:, 0] - 12.0, -half_length + 10.0, 5.0)
    cover_x = jnp.where(role == 2, depth - 4.0, depth)
    cover_x = jnp.where((role == near_dm) | (role == far_dm), depth + 7.0, cover_x)
    cover_y = jnp.where(
        role == near_cb,
        defensive_side * jnp.clip(jnp.abs(ball[:, 1]) - 3.0, 14.0, 0.8 * half_width),
        jnp.where(role == 2, defensive_side * 4.0, -defensive_side * 9.0),
    )
    cover_y = jnp.where(role == near_dm, defensive_side * 11.0, cover_y)
    cover_y = jnp.where(role == far_dm, -defensive_side * 4.0, cover_y)
    cover_target = jnp.stack((cover_x, cover_y), axis=-1)
    cover_attack = attack & cover_role & inside_ready & (defensive_side != 0)
    if arm in ("B", "C"):
        target = jnp.where(cover_attack[:, None], cover_target, target)
        attack_owned |= cover_attack

    possession = observations.players.possessor & ctx.participating
    opponent_control = (jnp.sum(possession, axis=-1) == 1) & jnp.any(
        possession & ctx.opponent, axis=-1
    )
    dangerous_runner = jnp.any(
        ctx.opponent
        & ~roster.is_goalkeeper[None, :]
        & (xy[:, :, 0] < -half_length + 20.0)
        & (jnp.abs(xy[:, :, 1]) < 21.0),
        axis=-1,
    )
    defense = (
        common
        & opponent_control
        & inside_ready
        & (defensive_side != 0)
        & (ball[:, 0] > -half_length + 25.0)
        & ~dangerous_runner
        & (observations.ball.relative_state[:, 2] >= 0.0)
        & (observations.ball.relative_state[:, 2] <= 0.19)
    )
    defense_owned = (
        defense & cover_role if arm in ("B", "C") else jnp.zeros_like(common)
    )
    defense_target = cover_target
    press = jnp.zeros_like(common)
    if arm == "C":
        # Native ball pressure stays owned by native. The authored front three
        # screen separate exits; the near WB closes one DIFFERENT wide outlet.
        organized = (
            (ball[:, 0] >= 8.0)
            & (positions[:, 5, 0] < ball[:, 0])
            & (positions[:, 6, 0] < ball[:, 0])
        )
        press = defense & organized
        front = role >= 8
        front_y = jnp.where(role == 8, -12.0, jnp.where(role == 9, 12.0, 0.0))
        front_x = ball[:, 0] - jnp.where(role == 10, 4.0, 7.0)
        press_target = jnp.stack((front_x, front_y), axis=-1)
        midfield_y = jnp.where(wb, wb_side * 22.0, jnp.where(role == 5, -8.0, 8.0))
        midfield_x = ball[:, 0] - jnp.where(wb, 9.0, 14.0)
        press_target = jnp.where(
            ((role >= 4) & (role <= 7))[:, None],
            jnp.stack((midfield_x, midfield_y), axis=-1),
            press_target,
        )
        outlet = ctx.opponent & ~possession & ~roster.is_goalkeeper[None, :]
        outlet &= (defensive_side[:, None] * xy[:, :, 1] > 14.0) & (
            xy[:, :, 0] >= ball[:, 0, None] - 12.0
        )
        outlet_dist = jnp.sum((xy - ctx.self_position[:, None, :]) ** 2, axis=-1)
        chosen_outlet = jnp.argmin(jnp.where(outlet, outlet_dist, jnp.inf), axis=-1)
        outlet_xy = xy[rows, chosen_outlet]
        near_wb = jnp.where(defensive_side < 0, 4, 7)
        another_at_outlet = jnp.any(
            own_active
            & (jnp.arange(own.size)[None, :] != ctx.self_index[:, None])
            & (jnp.sum((xy - outlet_xy[:, None, :]) ** 2, axis=-1) < 25.0),
            axis=-1,
        )
        close_exit = (
            (role == near_wb)
            & jnp.any(outlet, axis=-1)
            & (outlet_dist[rows, chosen_outlet] <= 400.0)
            & ~another_at_outlet
        )
        press_target = jnp.where(
            close_exit[:, None], outlet_xy + jnp.asarray((-2.0, 0.0)), press_target
        )
        defense_target = jnp.where(
            (press & (front | (role >= 4)))[:, None], press_target, defense_target
        )
        defense_owned |= press & (role >= 4)

    scale = jnp.asarray((half_length, half_width), jnp.float32)
    # Retain existing offside and CB/pivot depth constraints in attack. The
    # residual layer applies them again after its own unchanged action draw.
    opponent_x = jnp.where(ctx.opponent, xy[:, :, 0], -half_length)
    limit = jnp.maximum(
        0.0, jnp.maximum(ball[:, 0], jnp.sort(opponent_x, axis=-1)[:, -2]) - 1.0
    )
    gap = jnp.where((role >= 1) & (role <= 3), 10.0, 5.0)
    limit = jnp.where(cover_role, jnp.minimum(limit, ball[:, 0] - gap), limit)
    target = target.at[:, 0].set(
        jnp.where(attack_owned, jnp.minimum(target[:, 0], limit), target[:, 0])
    )
    target = jnp.clip(target, -0.96 * scale, 0.96 * scale)
    defense_target = jnp.clip(defense_target, -0.96 * scale, 0.96 * scale)
    allowed_run = run & attack_owned
    phase = jnp.where(
        attack_owned, jnp.where(allowed_run, ATTACK_RUN, ATTACK_PREP), NATIVE
    )
    phase = jnp.where(defense_owned, jnp.where(press, PRESS_343, LOSS_COVER), phase)
    suppress = (ctx.self_team == controlled_team) & (
        protected | ~lease.public_valid | ~finite
    )
    if arm == "A0":
        attack_owned = jnp.zeros_like(common)
        defense_owned = jnp.zeros_like(common)
        suppress = jnp.zeros_like(common)
        allowed_run = jnp.zeros_like(common)
        phase = jnp.zeros_like(role)
    return RiskPlan(
        target,
        attack_owned,
        suppress,
        defense_target,
        defense_owned,
        protected,
        allowed_run,
        phase.astype(jnp.int32),
    )


def risk_defense_move(plan, observations, *, power=0.72, arrival_radius=6.0):
    """Bounded authored MOVE only; no kick/facing/contact fields changed."""
    delta = plan.defense_target - observations.self_state.position
    rows = jnp.arange(observations.valid.size)
    index = observations.self_state.player_index
    stamina = jnp.minimum(
        observations.players.stamina_long[rows, index],
        observations.players.stamina_short[rows, index],
    )
    stamina_scale = jnp.clip((stamina - 0.40) / 0.35, 0.0, 1.0)
    capped = 0.42 + (power - 0.42) * stamina_scale
    return linf_radial_encode(
        delta,
        capped * jnp.minimum(jnp.linalg.norm(delta, axis=-1) / arrival_radius, 1.0),
    )


# Imports are below the pure plan so the ordinary setpiece factory can opt in
# lazily; legacy policy objects and checkpoints retain their exact tree types.
from footballworld.policies.leverkusen_alonso_risk_lease import (
    advance_risk_lease,
    initial_risk_lease,
)
from footballworld.policies.leverkusen_coach import CoachedLeverkusenRLPolicy
from footballworld.policies.leverkusen_setpiece import (
    SetPieceLeverkusenPolicy,
    SetPieceState,
    SetPieceTrace,
)
from footballworld.policies.player import PlayerPolicyStep

_RISK_FIELDS = [
    ("risk_phase", jax.Array),
    ("risk_runner_allowed", jax.Array),
    ("risk_attack_owned", jax.Array),
    ("risk_defense_owned", jax.Array),
    ("risk_native_protected", jax.Array),
    ("risk_target", jax.Array),
    ("risk_run_until", jax.Array),
]
RiskState = NamedTuple(
    "RiskState",
    list(SetPieceState.__annotations__.items())
    + [("risk_lease", object)]
    + _RISK_FIELDS,
)
RiskTrace = NamedTuple(
    "RiskTrace",
    list(SetPieceTrace.__annotations__.items())
    + _RISK_FIELDS
    + [
        ("risk_runner_slot", jax.Array),
        ("risk_lease_epoch", jax.Array),
        ("risk_public_valid", jax.Array),
    ],
)


@dataclass(frozen=True, slots=True)
class RiskSetPiecePolicy(SetPieceLeverkusenPolicy):
    risk_arm: str

    def initialize(self, observations, roster):
        state = SetPieceLeverkusenPolicy.initialize(self, observations, roster)
        n = observations.valid.size
        return RiskState(
            *state,
            initial_risk_lease(),
            jnp.zeros(n, jnp.int32),
            *[jnp.zeros(n, bool) for _ in range(4)],
            jnp.zeros((n, 2), jnp.float32),
            jnp.full(n, -1, jnp.int32),
        )

    def step(self, observations, roster, state, match_key):
        lease = advance_risk_lease(
            observations,
            roster,
            state.risk_lease,
            controlled_team=self.base.controlled_team,
            control_fps=self.base.control_fps,
        )
        same_runner = (lease.lease_epoch == state.risk_lease.lease_epoch) & (
            lease.runner_slot == state.risk_lease.runner_slot
        )
        continuing = (
            state.risk_runner_allowed
            & same_runner
            & (observations.match.control_tick < state.risk_run_until)
        )
        old = SetPieceState(*(getattr(state, name) for name in SetPieceState._fields))
        result, risk = SetPieceLeverkusenPolicy.step(
            self,
            observations,
            roster,
            old,
            match_key,
            risk_context=(lease, self.risk_arm, continuing),
        )
        target = jnp.where(
            risk.defense_owned[:, None], risk.defense_target, risk.attack_target
        )
        running = risk.runner_allowed & result.state.eligible
        entered = running & ~(state.risk_runner_allowed & same_runner)
        until = jnp.where(
            running,
            jnp.where(
                entered,
                observations.match.control_tick
                + math.ceil(1.5 * self.base.control_fps),
                state.risk_run_until,
            ),
            -1,
        ).astype(jnp.int32)
        return PlayerPolicyStep(
            result.action,
            RiskState(
                *result.state,
                lease,
                risk.phase,
                running,
                risk.attack_owned & result.state.eligible,
                risk.defense_owned,
                risk.native_protected,
                target,
                until,
            ),
        )

    def extend_trace(self, trace, state, *, padding=False):
        old = SetPieceLeverkusenPolicy.extend_trace(self, trace, state, padding=padding)
        values = tuple(getattr(state, name) for name, _ in _RISK_FIELDS) + (
            state.risk_lease.runner_slot,
            state.risk_lease.lease_epoch,
            state.risk_lease.public_valid,
        )
        if padding:
            values = tuple(jnp.zeros_like(x) for x in values)
        return RiskTrace(*old, *values)

    def refresh_roster_state(self, env, rollout, previous_roster, roster, state):
        old = CoachedLeverkusenRLPolicy.refresh_roster_state(
            self, env, rollout, previous_roster, roster, state
        )
        return old._replace(risk_lease=initial_risk_lease())

    def apply_management_tactics(self, env, rollout, management, roster, state):
        old = CoachedLeverkusenRLPolicy.apply_management_tactics(
            self, env, rollout, management, roster, state
        )
        return old._replace(risk_lease=initial_risk_lease())
