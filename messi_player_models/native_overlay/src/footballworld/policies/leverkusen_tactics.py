"""Authored role priors with independent, tactic-bound residual A2C.

Retained: the original Alonso prior, legal rule-policy contacts, goalkeeper,
receiver/chaser and restart masks, and the same 26 observation/ordinal features.
Changed: three genuine four-back support geometries, explicit engine roles and
role-aware rest defence. All coordinates and pressing choices are DESIGN PRIORS,
not tracking measurements or evidence of historical fidelity. The 4-3-3 retains
the supplied JUEGO_DE_POSICION contact policy; it does not force passes or claim
that a high pass count proves tiki-taka. No physics or ability values change.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from footballworld.core.constants import RK_NONE
from footballworld.policies.leverkusen import (
    _DEFEND,
    _ENGINE_ROLES,
    LEVERKUSEN_ROLES,
    LeverkusenConfig,
    LeverkusenPolicy,
    LeverkusenTargets,
    _roles,
    make_leverkusen_policy,
)
from footballworld.policies.leverkusen_rl import (
    LeverkusenRLPolicy,
    ResidualA2CConfig,
    load_a2c_checkpoint,
    save_a2c_checkpoint,
)
from footballworld.policies.rule_based import RulePolicyConfig
from footballworld.policies.rule_based.context import build_rule_policy_context

TACTIC_NAMES = (
    "alonso_3421",
    "inverted_4231",
    "pivot_drop_4231",
    "positional_433",
    "pivot_central_4231",
)
TACTIC_ROLES = {
    "alonso_3421": LEVERKUSEN_ROLES,
    "inverted_4231": (
        "goalkeeper",
        "left_centre_back",
        "right_centre_back",
        "inverted_left_back",
        "right_back",
        "defensive_midfielder",
        "right_pivot",
        "left_winger",
        "attacking_midfielder",
        "right_winger",
        "striker",
    ),
    "pivot_drop_4231": (
        "goalkeeper",
        "left_centre_back",
        "right_centre_back",
        "left_back",
        "right_back",
        "dropping_pivot",
        "right_pivot",
        "left_winger",
        "attacking_midfielder",
        "right_winger",
        "striker",
    ),
    "positional_433": (
        "goalkeeper",
        "left_centre_back",
        "right_centre_back",
        "left_back",
        "right_back",
        "defensive_midfielder",
        "right_central_midfielder",
        "left_winger",
        "left_central_midfielder",
        "right_winger",
        "striker",
    ),
}
# A separate movement experiment, with deliberately identical physical slot
# semantics so its prior parameters can be explicitly copied from the baseline.
TACTIC_ROLES["pivot_central_4231"] = TACTIC_ROLES["pivot_drop_4231"]
FOUR_BACK_ENGINE_ROLES = (0, 1, 1, 2, 2, 3, 3, 6, 3, 6, 5)

# Attack-local fractions of pitch half-extents. Each tuple follows physical XI
# slots, never a transient player identity, so legal substitutions keep roles.
_ATTACK_TEMPLATES = {
    "inverted_4231": (
        (-0.94, 0),
        (-0.40, -0.43),
        (-0.40, 0.43),
        (-0.10, -0.24),
        (0.40, 0.86),
        (-0.18, 0.02),
        (-0.07, 0.26),
        (0.44, -0.86),
        (0.27, -0.35),
        (0.33, 0.35),
        (0.63, 0),
    ),
    "pivot_drop_4231": (
        (-0.94, 0),
        (-0.39, -0.47),
        (-0.39, 0.47),
        (0.41, -0.86),
        (0.45, 0.86),
        (-0.49, 0),
        (-0.07, 0.24),
        (0.29, -0.36),
        (-0.02, -0.24),
        (0.32, 0.36),
        (0.63, 0),
    ),
    "positional_433": (
        (-0.94, 0),
        (-0.43, -0.37),
        (-0.43, 0.37),
        (-0.06, -0.70),
        (-0.03, 0.70),
        (-0.19, 0),
        (0.13, 0.30),
        (0.44, -0.86),
        (0.17, -0.30),
        (0.46, 0.86),
        (0.65, 0),
    ),
}
_ATTACK_TEMPLATES["pivot_central_4231"] = _ATTACK_TEMPLATES["pivot_drop_4231"]
_DEFEND_4231 = (
    (-0.94, 0),
    (-0.57, -0.26),
    (-0.57, 0.26),
    (-0.54, -0.72),
    (-0.54, 0.72),
    (-0.33, -0.20),
    (-0.33, 0.20),
    (-0.12, -0.63),
    (-0.08, 0),
    (-0.12, 0.63),
    (0.15, 0),
)
_DEFEND_433 = (
    (-0.94, 0),
    (-0.57, -0.26),
    (-0.57, 0.26),
    (-0.54, -0.72),
    (-0.54, 0.72),
    (-0.35, 0),
    (-0.14, 0.25),
    (-0.13, -0.64),
    (-0.14, -0.25),
    (-0.13, 0.64),
    (0.15, 0),
)


def _require_tactic(tactic):
    if not isinstance(tactic, str) or tactic not in TACTIC_NAMES:
        raise ValueError("unsupported tactical prior")
    return tactic


def role_names(tactic):
    """Public replay/roster slot labels; no historical identity implication."""
    return TACTIC_ROLES[_require_tactic(tactic)]


@dataclass(frozen=True)
class TacticalLeverkusenPolicy(LeverkusenPolicy):
    tactic: str = "alonso_3421"
    inverted_rotation: bool = False
    positional_triangles: bool = False
    movement_repair: bool = False
    alonso_channels: bool = False
    halfspace_channels: bool = False

    def __post_init__(self):
        _require_tactic(self.tactic)
        if type(self.inverted_rotation) is not bool:
            raise TypeError("inverted_rotation must be bool")
        if type(self.positional_triangles) is not bool:
            raise TypeError("positional_triangles must be bool")
        if type(self.movement_repair) is not bool:
            raise TypeError("movement_repair must be bool")
        if type(self.alonso_channels) is not bool:
            raise TypeError("alonso_channels must be bool")
        if type(self.halfspace_channels) is not bool:
            raise TypeError("halfspace_channels must be bool")

    @property
    def channels_enabled(self):
        return self.alonso_channels and self.tactic == "alonso_3421"

    @property
    def halfspace_enabled(self):
        return self.halfspace_channels and self.tactic in (
            "inverted_4231",
            "positional_433",
            "pivot_central_4231",
        )

    @property
    def movement_enabled(self):
        return self.movement_repair and self.tactic in (
            "inverted_4231",
            "pivot_central_4231",
        )

    def support_phase(self, observations, roster, state):
        if self.movement_enabled or self.channels_enabled or self.halfspace_enabled:
            from footballworld.policies.leverkusen_movement import own_support_phase

            return own_support_phase(observations, roster, state, self.controlled_team)
        return super().support_phase(observations, roster, state)

    @property
    def rotation_enabled(self):
        return self.inverted_rotation and self.tactic == "inverted_4231"

    @property
    def triangles_enabled(self):
        return self.positional_triangles and self.tactic == "positional_433"

    @property
    def central_pivot_enabled(self):
        return self.tactic == "pivot_central_4231"

    def rotation_mode(self, observations, roster, state):
        from footballworld.policies.leverkusen_inverted_rotation import rotation_mode

        return rotation_mode(
            observations,
            roster,
            state,
            controlled_team=self.controlled_team,
            half_length=self.half_length,
            half_width=self.half_width,
            movement_repair=self.movement_enabled,
        )

    def cover_constraints(self, observations, roster, state, role_index):
        ball_x = (
            observations.self_state.position[:, 0]
            + observations.ball.relative_state[:, 0]
        )
        if self.rotation_enabled:
            from footballworld.policies.leverkusen_inverted_rotation import (
                cover_limit,
                cover_masks,
            )

            mode = self.rotation_mode(observations, roster, state)
            back, pivot = cover_masks(role_index, mode)
            gap = jnp.where(
                back, self.config.rest_defence_gap_m, self.config.pivot_safety_gap_m
            )
            limit = cover_limit(
                ball_x,
                pivot,
                gap,
                half_length=self.half_length,
                ball_shift_gain=self.config.ball_shift_gain,
            )
            return back, pivot, limit
        back, pivot = self.safety_masks(role_index)
        gap = jnp.where(
            back, self.config.rest_defence_gap_m, self.config.pivot_safety_gap_m
        )
        if self.central_pivot_enabled:
            from footballworld.policies.leverkusen_pivot_rotation import (
                pivot_cover_limit,
                pivot_cover_masks,
            )

            back, pivot = pivot_cover_masks(
                observations,
                roster,
                state,
                role_index,
                controlled_team=self.controlled_team,
                half_length=self.half_length,
                half_width=self.half_width,
                movement_repair=self.movement_enabled,
            )
            return (
                back,
                pivot,
                pivot_cover_limit(
                    observations,
                    roster,
                    state,
                    role_index,
                    ball_x - gap,
                    controlled_team=self.controlled_team,
                    half_length=self.half_length,
                    half_width=self.half_width,
                    movement_repair=self.movement_enabled,
                ),
            )
        if self.triangles_enabled:
            from footballworld.policies.leverkusen_inverted_rotation import cover_limit

            return (
                back,
                pivot,
                cover_limit(
                    ball_x,
                    pivot,
                    gap,
                    half_length=self.half_length,
                    ball_shift_gain=self.config.ball_shift_gain,
                ),
            )
        return back, pivot, ball_x - gap

    @property
    def defensive_template(self):
        if self.tactic == "alonso_3421":
            return _DEFEND
        return _DEFEND_433 if self.tactic == "positional_433" else _DEFEND_4231

    def safety_masks(self, role_index):
        """Static tactic-aware (depth-cover, pivot-cover) masks for base and RL."""
        if self.tactic == "alonso_3421":
            return (role_index >= 1) & (role_index <= 3), (
                (role_index == 5) | (role_index == 6)
            )
        centre_back = (role_index == 1) | (role_index == 2)
        if self.tactic in ("pivot_drop_4231", "pivot_central_4231"):
            return centre_back | (role_index == 5), (
                (role_index == 6) | (role_index == 8)
            )
        if self.tactic == "inverted_4231":
            return centre_back, (
                (role_index == 3) | (role_index == 5) | (role_index == 6)
            )
        return centre_back, role_index == 5

    def initialize(self, observations, roster):
        state = self.baseline.initialize(observations, roster)
        role, enabled, _ = _roles(
            roster, observations.self_state.player_index, self.controlled_team
        )
        codes = (
            _ENGINE_ROLES if self.tactic == "alonso_3421" else FOUR_BACK_ENGINE_ROLES
        )
        # Keep actual supplied starting anchors; never teleport or overwrite an
        # authored fixture. Root roster configuration owns 3-4-2-1/4-2-3-1/4-3-3.
        result = state._replace(
            role=jnp.where(enabled, jnp.asarray(codes, jnp.int32)[role], state.role)
        )
        if self.movement_enabled:
            # Kickoff placement is a restart layout, not a reliable role map.
            # Repair ONLY this selected team's native POLICY anchors; never
            # move physical players, rewrite fixtures or alter the opponent.
            scale = jnp.asarray((self.half_length, self.half_width), jnp.float32)
            anchors = jnp.asarray(self.defensive_template, jnp.float32)[role] * scale
            if self.central_pivot_enabled:
                anchors = anchors.at[:, 1].set(jnp.where(role == 5, 0.0, anchors[:, 1]))
            result = result._replace(
                formation_anchor=jnp.where(
                    (enabled & (role > 0))[:, None], anchors, state.formation_anchor
                )
            )
        return result

    def targets(self, observations, roster, state):
        if self.tactic == "alonso_3421":
            plan = super().targets(observations, roster, state)
            if not self.channels_enabled:
                return plan
            from footballworld.policies.leverkusen_alonso_channels import (
                alonso_channel_targets,
            )

            ctx = build_rule_policy_context(observations, roster)
            channels = alonso_channel_targets(
                observations,
                roster,
                state,
                ctx,
                plan.role_index,
                plan.target,
                controlled_team=self.controlled_team,
                half_length=self.half_length,
                half_width=self.half_width,
            )
            enabled = plan.enabled & plan.attacking & ~plan.pressing & channels.enabled
            # The new authored runs do not relax the old offside/rest-cover
            # envelope. Three CBs and two pivots retain their original targets.
            opponent_x = jnp.where(
                ctx.opponent, ctx.player_position[:, :, 0], -self.half_length
            )
            second_last = jnp.sort(opponent_x, axis=-1)[:, -2]
            limit = jnp.maximum(0.0, jnp.maximum(ctx.ball_position[:, 0], second_last))
            limit = jnp.maximum(0.0, limit - self.config.offside_margin_m)
            target = channels.target.at[:, 0].set(
                jnp.minimum(channels.target[:, 0], limit)
            )
            scale = jnp.asarray((self.half_length, self.half_width), jnp.float32)
            target = jnp.clip(target, -0.96 * scale, 0.96 * scale)
            return plan._replace(
                target=jnp.where(enabled[:, None], target, plan.target)
            )
        ctx = build_rule_policy_context(observations, roster)
        role, configured, ordinal = _roles(roster, ctx.self_index, self.controlled_team)
        ball = ctx.ball_position[:, :2]
        scale = jnp.asarray((self.half_length, self.half_width), jnp.float32)
        attack = jnp.asarray(_ATTACK_TEMPLATES[self.tactic], jnp.float32)[role] * scale
        if self.rotation_enabled:
            from footballworld.policies.leverkusen_inverted_rotation import (
                ATTACK_TEMPLATES,
            )

            mode = self.rotation_mode(observations, roster, state)
            attack = jnp.asarray(ATTACK_TEMPLATES, jnp.float32)[mode, role] * scale
        defend = jnp.asarray(self.defensive_template, jnp.float32)[role] * scale
        shift = jnp.clip(
            self.config.ball_shift_gain * ball[:, 0],
            -0.28 * self.half_length,
            0.28 * self.half_length,
        )
        lateral = jnp.clip(
            self.config.lateral_shift_gain * ball[:, 1],
            -0.15 * self.half_width,
            0.15 * self.half_width,
        )
        attack = attack.at[:, 0].add(shift)
        defend = defend.at[:, 0].add(0.55 * shift)
        # The attacking touchline occupants differ by structure: inverted LB
        # vacates the left lane, dropping-DM fullbacks supply both widths, and
        # the 4-3-3 keeps both wingers wide for FB/CM/WF passing triangles.
        wide_slots = {
            "inverted_4231": (4, 7),
            "pivot_drop_4231": (3, 4),
            "pivot_central_4231": (3, 4),
            "positional_433": (7, 9),
        }[self.tactic]
        wide = (role == wide_slots[0]) | (role == wide_slots[1])
        if self.rotation_enabled:
            wide = (
                (role == 7) | ((role == 4) & (mode == 2)) | ((role == 9) & (mode != 2))
            )
        attack = attack.at[:, 1].add(jnp.where(wide, 0.0, lateral))
        defend = defend.at[:, 1].add(lateral)
        if self.central_pivot_enabled:
            from footballworld.policies.leverkusen_pivot_rotation import pivot_support

            attack = pivot_support(
                observations,
                roster,
                state,
                ctx,
                role,
                attack,
                controlled_team=self.controlled_team,
                half_length=self.half_length,
                half_width=self.half_width,
                movement_repair=self.movement_enabled,
            )
        if self.triangles_enabled:
            from footballworld.policies.leverkusen_positional_triangles import (
                triangle_support,
            )

            attack = triangle_support(
                observations,
                roster,
                state,
                ctx,
                role,
                attack,
                controlled_team=self.controlled_team,
                half_length=self.half_length,
                half_width=self.half_width,
            )
        centre_back, pivot, cover_x = self.cover_constraints(
            observations, roster, state, role
        )
        if self.halfspace_enabled:
            from footballworld.policies.leverkusen_halfspace_channels import (
                four_back_channel_targets,
            )

            # Keep each tactic's established width, triangles and covering
            # players. This overlay offers only its released attacking roles
            # an observed channel; the existing cover/offside clamps remain
            # the final authority and no possession action is forced.
            attack = four_back_channel_targets(
                observations,
                roster,
                state,
                ctx,
                role,
                attack,
                tactic=self.tactic,
                controlled_team=self.controlled_team,
                half_length=self.half_length,
                half_width=self.half_width,
                back_mask=centre_back,
                pivot_mask=pivot,
                rotation_mode=mode if self.rotation_enabled else None,
            ).target
        attack = attack.at[:, 0].set(
            jnp.where(
                centre_back | pivot,
                jnp.minimum(attack[:, 0], cover_x),
                attack[:, 0],
            )
        )
        opponent_x = jnp.where(
            ctx.opponent, ctx.player_position[:, :, 0], -self.half_length
        )
        second_last = jnp.sort(opponent_x, axis=-1)[:, -2]
        offside_limit = jnp.maximum(0.0, jnp.maximum(ball[:, 0], second_last))
        offside_limit = jnp.maximum(0.0, offside_limit - self.config.offside_margin_m)
        attack = attack.at[:, 0].set(jnp.minimum(attack[:, 0], offside_limit))
        possessing = observations.players.possessor & ctx.participating
        unique = jnp.sum(possessing, axis=-1) == 1
        own_control = unique & jnp.any(possessing & ctx.same_team, axis=-1)
        opponent_control = unique & ~own_control
        attacking = (state.possession_team == ctx.self_team) & (
            state.possession_age >= 0
        )
        target = jnp.where(attacking[:, None], attack, defend)
        distance2 = jnp.sum(
            (ctx.player_position[:, :, :2] - ball[:, None, :]) ** 2, axis=-1
        )
        own_outfield = (
            ctx.same_team & ctx.participating & ~roster.is_goalkeeper[None, :]
        )
        nearby = own_outfield & (distance2 <= self.config.cover_radius_m**2)
        opposition_nearby = ctx.opponent & (distance2 <= self.config.cover_radius_m**2)
        cover = (jnp.sum(nearby, axis=-1) >= 2) & (
            jnp.sum(nearby, axis=-1) >= jnp.sum(opposition_nearby, axis=-1)
        )
        recent_loss = (state.counterpress_age >= 0) & (
            state.counterpress_age < self.config.counterpress_seconds * self.control_fps
        )
        # Only the nearest covered front player jumps. All authored rest-cover
        # roles remain in shape, including the 4-3-3 single DM and dropped DM.
        back_columns, pivot_columns = self.safety_masks(ordinal[None, :])
        if self.rotation_enabled:
            from footballworld.policies.leverkusen_inverted_rotation import cover_masks

            back_columns, pivot_columns = cover_masks(ordinal[None, :], mode[:, None])
        front = ~(back_columns | pivot_columns) & (ordinal[None, :] > 0)
        wing_columns = (ordinal[None, :] == 7) | (ordinal[None, :] == 9)
        side = jnp.where(ordinal[None, :] == 7, -1.0, 1.0)
        wide_trigger = (
            jnp.abs(ball[:, 1]) >= self.config.wide_trigger_fraction * self.half_width
        ) & (ball[:, 0] > -0.65 * self.half_length)
        permitted = jnp.where(
            recent_loss[:, None], front, wing_columns & (side * ball[:, 1, None] > 0.0)
        )
        candidates = (
            own_outfield & permitted & (distance2 <= self.config.press_radius_m**2)
        )
        presser = jnp.argmin(jnp.where(candidates, distance2, jnp.inf), axis=-1)
        pressing = (
            opponent_control
            & cover
            & (recent_loss | wide_trigger)
            & (jnp.any(candidates, axis=-1) & (ctx.self_index == presser))
        )
        target = jnp.where(pressing[:, None], ball, target)
        target = jnp.clip(target, -0.96 * scale, 0.96 * scale).astype(jnp.float32)
        enabled = (
            configured
            & observations.valid
            & ctx.self_active
            & ~ctx.self_goalkeeper
            & (observations.ball.live & (observations.restart.kind == RK_NONE))
        )
        return LeverkusenTargets(
            target,
            enabled,
            pressing & enabled,
            attacking & enabled,
            role.astype(jnp.int32),
        )


def make_tactical_rl_policy(
    env,
    tactic="alonso_3421",
    *,
    config=ResidualA2CConfig(),
    controlled_team=0,
    baseline_config=RulePolicyConfig(),
    tactical_config=LeverkusenConfig(),
    inverted_rotation=False,
    positional_triangles=False,
    movement_repair=False,
    alonso_channels=False,
    halfspace_channels=False,
):
    """New independent parameter state; never share a trained actor across priors."""
    _require_tactic(tactic)
    if not isinstance(config, ResidualA2CConfig):
        raise TypeError("config must be ResidualA2CConfig")
    base = make_leverkusen_policy(
        env,
        controlled_team=controlled_team,
        config=tactical_config,
        baseline_config=baseline_config,
    )
    tactical = TacticalLeverkusenPolicy(
        base.baseline,
        base.config,
        base.controlled_team,
        base.half_length,
        base.half_width,
        base.control_fps,
        tactic,
        inverted_rotation,
        positional_triangles,
        movement_repair,
        alonso_channels,
        halfspace_channels,
    )
    return LeverkusenRLPolicy(tactical, config)


def tactic_checkpoint_metadata(tactic):
    """Bind ordinal one-hot semantics, not just the unchanged feature count."""
    return {
        "tactic": _require_tactic(tactic),
        "tactic_schema": "footballworld.tactic-role-prior/1",
        "tactic_roles": list(role_names(tactic)),
        "feature_role_semantics": "team-local-xi-ordinal/1",
    }


def validate_tactic_checkpoint_metadata(metadata, tactic):
    expected = tactic_checkpoint_metadata(tactic)
    if not isinstance(metadata, dict) or any(
        metadata.get(k) != v for k, v in expected.items()
    ):
        raise ValueError("checkpoint tactic/role semantics mismatch")


def save_tactical_a2c_checkpoint(path, params, *, tactic, config, metadata=None):
    receipt = dict(metadata or {})
    for key, value in tactic_checkpoint_metadata(tactic).items():
        if key in receipt and receipt[key] != value:
            raise ValueError("conflicting checkpoint tactic metadata")
        receipt[key] = value
    save_a2c_checkpoint(path, params, config=config, metadata=receipt)


def load_tactical_a2c_checkpoint(path, *, tactic):
    params, config, metadata = load_a2c_checkpoint(path)
    validate_tactic_checkpoint_metadata(metadata, tactic)
    return params, config, metadata


__all__ = [
    "FOUR_BACK_ENGINE_ROLES",
    "TACTIC_NAMES",
    "TACTIC_ROLES",
    "TacticalLeverkusenPolicy",
    "load_tactical_a2c_checkpoint",
    "make_tactical_rl_policy",
    "role_names",
    "save_tactical_a2c_checkpoint",
    "tactic_checkpoint_metadata",
    "validate_tactic_checkpoint_metadata",
]
