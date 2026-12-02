"""Bounded, observation-only set-piece choices with native execution physics.

Candidate zero is the exact native action. Other candidates are authored
design priors, not measured football coefficients: two goal lanes, one short
receiver and two box receivers. Only an already executable native restart or
native aerial CONTROL in the attacking zone opens a choice. In particular,
preparation MOVE frames are not learning opportunities. Header SHOT fixes the
engine's HEAD+CONTROL miscontrol contract without changing contact physics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from footballworld.core.action import IntentAction
from footballworld.core.action_mapping import linf_radial_encode
from footballworld.core.constants import (
    NO_PLAYER,
    RK_CORNER,
    RK_FREEKICK,
    RK_NONE,
    RK_PENALTY,
)
from footballworld.core.contact import INTENT_CONTROL, INTENT_PASS, INTENT_SHOT
from footballworld.environment.action_availability import intent_availability_hint
from footballworld.policies.rule_based.aerial_model import (
    aerial_kick_controls,
    aerial_kick_lookup,
)
from footballworld.policies.rule_based.config import RulePolicyConfig
from footballworld.policies.rule_based.context import build_rule_policy_context
from footballworld.policies.rule_based.pass_model import ground_pass_lookup
from footballworld.policies.rule_based.tactics import (
    ground_pass_controls,
    prospective_offside,
)

SETPIECE_ACTION_NAMES = (
    "native",
    "goal_left",
    "goal_right",
    "short_ground",
    "loft_near",
    "loft_far",
)
SETPIECE_FEATURE_NAMES = (
    "bias",
    "self_x",
    "self_y",
    "ball_x",
    "ball_y",
    "ball_z",
    "ball_vx",
    "ball_vy",
    "ball_vz",
    "goal_dx",
    "goal_dy",
    "nearest_opponent",
    "keeper_y",
    "short_receiver_fraction",
    "stamina",
    "score_delta",
    "regulation_progress",
    "head_height",
    "corner",
    "free_kick",
    "penalty",
    "indirect",
    "ball_distance",
    "ball_speed",
)


class SetPieceChoices(NamedTuple):
    """Fixed [player, six candidates] actions and coherent receiver plans.

    ``event_kind`` is -1 for a header, a native positive RK_* for a restart,
    and zero when ineligible. Targets are attack-local SI metres. Features
    have no sampled-action dependency, so they also support a critic baseline.
    """

    actions: IntentAction
    legal: jax.Array
    features: jax.Array
    eligible: jax.Array
    event_kind: jax.Array
    receiver: jax.Array
    target: jax.Array
    eta_ticks: jax.Array


def _norm(value):
    return jnp.sqrt(jnp.sum(value * value, axis=-1) + 1.0e-8)


@dataclass(frozen=True, slots=True)
class SetPieceChoiceBuilder:
    env: object
    controlled_team: int
    config: RulePolicyConfig
    pass_lookup: object
    cross_lookup: object

    def _features(self, observations, roster, ctx):
        env = self.env
        row = jnp.arange(ctx.self_index.shape[0])
        ball = ctx.ball_position
        velocity = ctx.ball_velocity
        distance = _norm(ctx.player_position - ball[:, None, :2])
        nearest = jnp.min(jnp.where(ctx.opponent, distance, 100.0), axis=-1)
        keeper = ctx.opponent & roster.is_goalkeeper[None, :]
        keeper_y = jnp.sum(jnp.where(keeper, ctx.player_position[..., 1], 0.0), axis=-1)
        short = ctx.teammate & ~roster.is_goalkeeper[None, :] & (distance <= 22.0)
        clock = observations.match.clock
        progress = clock.match_regulation_elapsed_ticks / jnp.maximum(
            2 * clock.period_duration_ticks, 1
        )
        own = ctx.self_team
        score = observations.match.score
        data = (
            jnp.ones_like(nearest),
            ctx.self_position[:, 0] / env.stadium.half_length,
            ctx.self_position[:, 1] / env.stadium.half_width,
            ball[:, 0] / env.stadium.half_length,
            ball[:, 1] / env.stadium.half_width,
            ball[:, 2] / 5.0,
            velocity[:, 0] / 35.0,
            velocity[:, 1] / 35.0,
            velocity[:, 2] / 35.0,
            (env.stadium.half_length - ball[:, 0]) / (2 * env.stadium.half_length),
            -ball[:, 1] / env.stadium.half_width,
            nearest / 30.0,
            keeper_y / env.stadium.half_width,
            jnp.sum(short, axis=-1) / 10.0,
            observations.players.stamina_long[row, ctx.self_index],
            (score[row, own] - score[row, 1 - own]) / 5.0,
            progress,
            ball[:, 2]
            > env.body.torso_top_height(roster.height[ctx.self_index])
            + env.ball.radius,
            observations.restart.kind == RK_CORNER,
            observations.restart.kind == RK_FREEKICK,
            observations.restart.kind == RK_PENALTY,
            observations.restart.indirect,
            _norm(ball[:, :2] - ctx.self_position) / 30.0,
            _norm(velocity) / 35.0,
        )
        value = jnp.clip(jnp.nan_to_num(jnp.stack(data, axis=-1)), -2.0, 2.0)
        return jnp.where(observations.valid[:, None], value, 0.0).astype(jnp.float32)

    def features(self, observations, roster):
        return self._features(
            observations, roster, build_rule_policy_context(observations, roster)
        )

    def __call__(self, observations, roster, native_action, native_state):
        env, config = self.env, self.config
        ctx = build_rule_policy_context(observations, roster)
        n = ctx.self_index.shape[0]
        row = jnp.arange(n, dtype=jnp.int32)
        ball = ctx.ball_position
        ball_xy = ball[:, :2]
        finite = (
            jnp.all(jnp.isfinite(ball), axis=-1)
            & jnp.all(jnp.isfinite(ctx.ball_velocity), axis=-1)
            & jnp.all(jnp.isfinite(ctx.self_position), axis=-1)
        )
        active = observations.valid & ctx.self_active & ~ctx.self_goalkeeper & finite
        active &= ctx.self_team == self.controlled_team
        available = intent_availability_hint(
            observations,
            roster,
            ball=env.ball,
            stadium=env.stadium,
            reach=env.reach,
            scale=env.action_scale,
            body=env.body,
        )
        goal_distance = _norm(ball_xy - jnp.array([env.stadium.half_length, 0.0]))
        # The lower boundary matches actual mechanism selection, not the more
        # permissive ordinary reach hint. Engine stochastic contact stays final.
        header = (
            active
            & observations.ball.live
            & (observations.restart.kind == RK_NONE)
            & (native_action.intent == INTENT_CONTROL)
            & available[:, INTENT_SHOT]
            & (
                ball[:, 2]
                > env.body.torso_top_height(roster.height[ctx.self_index])
                + env.ball.radius
            )
            & (ball[:, 2] <= roster.reach_height[ctx.self_index] + env.ball.radius)
            & (goal_distance <= 22.0)
            & (ball[:, 0] > 0.0)
        )
        kind = observations.restart.kind
        restart = (
            active
            & (observations.restart.team == self.controlled_team)
            & ((kind == RK_CORNER) | (kind == RK_FREEKICK) | (kind == RK_PENALTY))
            & observations.players.restart_taker[row, ctx.self_index]
            & (jnp.sum(observations.players.restart_taker, axis=-1) == 1)
            & (
                (native_action.intent == INTENT_PASS)
                | (native_action.intent == INTENT_SHOT)
            )
            & available[row, native_action.intent]
        )
        # Exactly one restart taker. Inconsistent duplicated observer flags fail closed.
        restart &= jnp.sum(restart) == 1
        actions = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x[:, None, ...], (n, 6) + x.shape[1:]),
            native_action,
        )
        legal = jnp.zeros((n, 6), dtype=jnp.bool_).at[:, 0].set(True)
        receiver = (
            jnp.full((n, 6), NO_PLAYER, dtype=jnp.int32)
            .at[:, 0]
            .set(native_state.planned_receiver)
        )
        target = (
            jnp.zeros((n, 6, 2), dtype=jnp.float32)
            .at[:, 0]
            .set(native_state.planned_arrival)
        )
        eta = (
            jnp.zeros((n, 6), dtype=jnp.int32)
            .at[:, 0]
            .set(native_state.planned_eta_ticks)
        )
        shot_restart = (
            restart
            & available[:, INTENT_SHOT]
            & (
                (kind == RK_PENALTY)
                | (
                    (kind == RK_FREEKICK)
                    & ~observations.restart.indirect
                    & (goal_distance <= 35.0)
                )
            )
        )
        # Goal lanes are the same native 0.3*goal-width prior, not fitted accuracy.
        for candidate, sign in ((1, -1.0), (2, 1.0)):
            aim = jnp.broadcast_to(
                jnp.array(
                    [env.stadium.half_length, sign * 0.3 * env.stadium.goal_width]
                ),
                (n, 2),
            )
            direction = aim - ball_xy
            # Invert the public height-dependent launch encoding for a headed
            # aim at 1.2m. This redirects retained incoming energy; no new force.
            angle = jnp.arctan2(1.2 - ball[:, 2], _norm(direction))
            scale = env.action_scale
            fraction = jnp.clip(
                (ball[:, 2] - env.ball.radius)
                / (scale.ground_launch_down_reference_height_m - env.ball.radius),
                0.0,
                1.0,
            )
            floor = -(
                scale.ground_launch_down_max_radians
                + (scale.launch_max_radians - scale.ground_launch_down_max_radians)
                * fraction
            )
            header_launch = jnp.clip(
                2 * (angle - floor) / (scale.launch_max_radians - floor) - 1, -1.0, 1.0
            )
            actions = actions._replace(
                intent=actions.intent.at[:, candidate].set(INTENT_SHOT),
                force_to_ball=actions.force_to_ball.at[:, candidate].set(
                    linf_radial_encode(direction, jnp.full(n, config.shoot_power))
                ),
                launch=actions.launch.at[:, candidate].set(
                    jnp.where(header, header_launch, config.shoot_launch)
                ),
                spin=actions.spin.at[:, candidate].set(0.0),
            )
            escape = jnp.sum(direction * (ball_xy - ctx.self_position), axis=-1) >= 0.0
            legal = legal.at[:, candidate].set(header | (shot_restart & escape))
            target = target.at[:, candidate].set(aim)

        def restart_candidates(carry):
            actions, legal, receiver, target, eta = carry
            r = jnp.argmax(restart)
            position, velocity = ctx.player_position[r], ctx.player_velocity[r]
            source = ball_xy[r]
            offside = prospective_offside(
                position,
                velocity,
                ctx.teammate[r],
                position,
                velocity,
                ctx.opponent[r],
                source,
                ctx.ball_velocity[r, :2],
            )
            candidates = (
                ctx.teammate[r]
                & ~roster.is_goalkeeper
                & jnp.all(jnp.isfinite(position), axis=-1)
                & ((kind[r] == RK_CORNER) | ~offside)
                & (jnp.abs(position[:, 0]) < env.stadium.half_length)
                & (jnp.abs(position[:, 1]) < env.stadium.half_width)
            )
            distance = _norm(position - source)
            short = candidates & (distance >= 2.0) & (distance <= 22.0)
            side = jnp.where(source[1] >= 0.0, 1.0, -1.0)
            box = (
                candidates
                & (position[:, 0] > 0.45 * env.stadium.half_length)
                & (jnp.abs(position[:, 1]) < 0.5 * env.stadium.half_width)
                & (distance >= 6.0)
            )
            near_aim = jnp.array(
                [env.stadium.half_length - 9.0, side * env.stadium.goal_width]
            )
            far_aim = near_aim.at[1].multiply(-1.0)
            selected = (
                jnp.argmin(jnp.where(short, distance, jnp.inf)),
                jnp.argmin(jnp.where(box, _norm(position - near_aim), jnp.inf)),
                jnp.argmin(jnp.where(box, _norm(position - far_aim), jnp.inf)),
            )
            exists = (jnp.any(short), jnp.any(box), jnp.any(box))
            for candidate, index, exists_here in zip(
                (3, 4, 5), selected, exists, strict=True
            ):
                aim = position[index]
                if candidate == 3:
                    controls = ground_pass_controls(
                        source,
                        aim,
                        ctx.ball_velocity[r],
                        ball_height_m=ball[r, 2],
                        kick_speed_max_mps=env.action_scale.kick_speed_max_mps,
                        ball_radius_m=env.ball.radius,
                        launch_max_radians=env.action_scale.launch_max_radians,
                        ground_launch_down_max_radians=env.action_scale.ground_launch_down_max_radians,
                        ground_launch_down_reference_height_m=env.action_scale.ground_launch_down_reference_height_m,
                        roll_speed_knots_mps=env.ball_physics.roll_v_knots,
                        roll_deceleration_knots_mps2=env.ball_physics.roll_d_knots,
                        distance_lookup_m=self.pass_lookup.distance_m,
                        launch_speed_lookup_mps=self.pass_lookup.launch_speed_mps,
                        travel_time_lookup_s=self.pass_lookup.travel_time_s,
                    )
                    travel_time = controls.arrival_time_s
                    spin = jnp.zeros(2, dtype=jnp.float32)
                else:
                    spin = jnp.array(
                        [-side * config.cross_side_spin, config.cross_back_spin]
                    )
                    controls = aerial_kick_controls(
                        source,
                        aim,
                        ctx.ball_velocity[r],
                        ball[r, 2],
                        env.ball.radius,
                        spin[0],
                        self.cross_lookup,
                        env.action_scale,
                    )
                    travel_time = controls.travel_time_s
                escape = (
                    jnp.dot(controls.direction, source - ctx.self_position[r]) >= 0.0
                )
                inward = (controls.direction[0] * source[0] < 0.0) & (
                    controls.direction[1] * source[1] < 0.0
                )
                valid = (
                    exists_here
                    & controls.reachable
                    & available[r, INTENT_PASS]
                    & (kind[r] != RK_PENALTY)
                    & escape
                )
                valid &= (kind[r] != RK_CORNER) | inward
                valid &= jnp.isfinite(travel_time) & (travel_time > 0.0)
                if candidate == 5:
                    valid &= index != selected[1]
                actions = actions._replace(
                    intent=actions.intent.at[r, candidate].set(INTENT_PASS),
                    force_to_ball=actions.force_to_ball.at[r, candidate].set(
                        linf_radial_encode(controls.direction, controls.power)
                    ),
                    launch=actions.launch.at[r, candidate].set(controls.launch),
                    spin=actions.spin.at[r, candidate].set(spin),
                )
                legal = legal.at[r, candidate].set(valid)
                receiver = receiver.at[r, candidate].set(
                    jnp.where(valid, index, NO_PLAYER)
                )
                target = target.at[r, candidate].set(aim)
                eta = eta.at[r, candidate].set(
                    jnp.where(
                        valid,
                        jnp.maximum(
                            jnp.ceil(travel_time * env.timebase.control_fps).astype(
                                jnp.int32
                            ),
                            1,
                        ),
                        0,
                    )
                )
            return actions, legal, receiver, target, eta

        actions, legal, receiver, target, eta = jax.lax.cond(
            jnp.any(restart),
            restart_candidates,
            lambda carry: carry,
            (actions, legal, receiver, target, eta),
        )
        # Invalid public geometry must not leak NaNs even through unselected
        # candidates. Preserve native column zero byte-for-byte.
        actions = jax.tree_util.tree_map(
            lambda x: x.at[:, 1:].set(jnp.nan_to_num(x[:, 1:])), actions
        )
        target = target.at[:, 1:].set(jnp.nan_to_num(target[:, 1:]))
        eligible = jnp.any(legal[:, 1:], axis=-1)
        event = jnp.where(eligible, jnp.where(header, -1, kind), 0).astype(jnp.int32)
        return SetPieceChoices(
            actions,
            legal,
            self._features(observations, roster, ctx),
            eligible,
            event,
            receiver,
            target,
            eta,
        )


def make_setpiece_choice_builder(
    env, *, controlled_team=0, baseline_config=RulePolicyConfig()
):
    if isinstance(controlled_team, bool) or controlled_team not in (0, 1):
        raise ValueError("controlled_team must be 0 or 1")
    if not isinstance(baseline_config, RulePolicyConfig):
        raise TypeError("baseline_config must be RulePolicyConfig")
    return SetPieceChoiceBuilder(
        env,
        controlled_team,
        baseline_config,
        ground_pass_lookup(
            float(env.timebase.dt_phys),
            float(env.ball.radius),
            float(env.action_scale.kick_speed_max_mps),
            7.0,
            env.ball_physics,
        ),
        aerial_kick_lookup(
            float(env.timebase.dt_phys),
            float(env.ball.radius),
            env.action_scale,
            baseline_config.cross_launch,
            baseline_config.cross_side_spin,
            baseline_config.cross_back_spin,
            env.ball_physics,
        ),
    )


def apply_setpiece_choice(
    choices, chosen, observations, roster, native_action, native_state
):
    """Select legal actions and atomically repair their team's receiver memory.

    The action change is a request, not evidence that contact succeeded. This
    mirrors native pre-contact receiver intent; the next actual observation
    still decides whether the pass plan survives. Native choice zero is exact.
    """
    n = native_action.intent.shape[0]
    if chosen.shape != (n,) or not jnp.issubdtype(chosen.dtype, jnp.integer):
        raise ValueError("chosen must have one integer per observer")
    row = jnp.arange(n, dtype=jnp.int32)
    safe = jnp.clip(chosen, 0, len(SETPIECE_ACTION_NAMES) - 1)
    changed = (
        choices.eligible
        & (chosen > 0)
        & (chosen < len(SETPIECE_ACTION_NAMES))
        & choices.legal[row, safe]
    )
    selected = jax.tree_util.tree_map(lambda x: x[row, safe], choices.actions)
    action = jax.tree_util.tree_map(
        lambda old, new: jnp.where(
            changed.reshape((n,) + (1,) * (old.ndim - 1)), new, old
        ),
        native_action,
        selected,
    )
    emitter = jnp.argmax(changed)
    self_team = roster.team_id[observations.self_state.player_index]
    team_mask = (
        observations.valid & (self_team == self_team[emitter]) & jnp.any(changed)
    )
    receiver = choices.receiver[emitter, safe[emitter]]
    passing = (action.intent[emitter] == INTENT_PASS) & (receiver >= 0) & (receiver < n)
    receiver = jnp.where(passing, receiver, NO_PLAYER)
    receiver_id = jnp.where(
        passing, roster.player_id[jnp.clip(receiver, 0, n - 1)], NO_PLAYER
    )
    state = native_state._replace(
        planned_receiver=jnp.where(team_mask, receiver, native_state.planned_receiver),
        planned_receiver_id=jnp.where(
            team_mask, receiver_id, native_state.planned_receiver_id
        ),
        planned_arrival=jnp.where(
            team_mask[:, None],
            jnp.where(passing, choices.target[emitter, safe[emitter]], 0.0),
            native_state.planned_arrival,
        ),
        planned_eta_ticks=jnp.where(
            team_mask,
            jnp.where(passing, choices.eta_ticks[emitter, safe[emitter]], 0),
            native_state.planned_eta_ticks,
        ),
        service_opportunity=jnp.where(
            team_mask, False, native_state.service_opportunity
        ),
        loose_chaser=jnp.where(team_mask, NO_PLAYER, native_state.loose_chaser),
    )
    return action, state
