"""Host-managed A2C with legal substitutions and fixed Leverkusen slot roles.

Retained: official manager transactions, restart permission, limits, identity
refresh, match termination and the existing A2C loss. Changed: a small authored
coach adds fatigue-triggered substitutions and observable score/time posture.
All thresholds are design priors, not measured Leverkusen coefficients.

The segment scan stops before every unseen manager boundary. The host joins
only real transition rows into a full learning chunk; manager padding NEVER
enters discounted returns. Benches/manager tensors remain outside that scan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from footballworld.core.constants import RK_GK_HOLD, RK_KICKOFF, RK_NONE
from footballworld.core.contact import INTENT_MOVE
from footballworld.environment.management import ManagerFormationCommand
from footballworld.managed import make_managed_runner
from footballworld.policies.leverkusen import _DEFEND, LeverkusenPolicy
from footballworld.policies.leverkusen_rl import (
    A2CChunk,
    A2CTrace,
    LeverkusenRLPolicy,
    ResidualA2CConfig,
    _potential,
    actor_critic,
)
from footballworld.policies.manager import (
    NO_POLICY_PARAMETERS,
    ManagedManagerState,
)
from footballworld.policies.player import validate_player_policy_step
from footballworld.policies.rule_based import RulePolicyConfig
from footballworld.policies.rule_based.manager import (
    RuleManagerConfig,
    _prefer_declared_role_candidates,
    make_rule_based_manager,
)
from footballworld.rollout import (
    _management_boundary,
    _step_assuming_live,
    _terminal_status,
    _transition_key,
    _validate_factory_inputs,
    _validate_scalar_inputs,
    apply_management_tactics,
    refresh_policy_state,
)


@dataclass(frozen=True, slots=True)
class CoachConfig:
    """Symmetric bench decisions; selected-team support retains its chosen shape."""

    substitution_stamina: float = 0.55
    press_stamina: float = 0.65
    late_progress: float = 2.0 / 3.0
    posture_metres: float = 3.0

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a finite real number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.substitution_stamina < self.press_stamina <= 1:
            raise ValueError("stamina thresholds must be ordered within (0, 1]")
        if self.late_progress > 1 or self.posture_metres > 5:
            raise ValueError("coach posture must be bounded")


@dataclass(frozen=True, slots=True)
class CoachedLeverkusenPolicy(LeverkusenPolicy):
    fulltime_tick: int
    coach_config: CoachConfig
    tactical_policy: object
    tactic: str

    def initialize(self, observations, roster):
        return self.tactical_policy.initialize(observations, roster)

    def support_phase(self, observations, roster, state):
        return self.tactical_policy.support_phase(observations, roster, state)

    def safety_masks(self, role_index):
        if hasattr(self.tactical_policy, "safety_masks"):
            return self.tactical_policy.safety_masks(role_index)
        return (role_index >= 1) & (role_index <= 3), (role_index == 5) | (
            role_index == 6
        )

    def cover_constraints(self, observations, roster, state, role_index):
        if hasattr(self.tactical_policy, "cover_constraints"):
            return self.tactical_policy.cover_constraints(
                observations, roster, state, role_index
            )
        back, pivot = self.safety_masks(role_index)
        ball_x = (
            observations.self_state.position[:, 0]
            + observations.ball.relative_state[:, 0]
        )
        gap = jnp.where(
            back, self.config.rest_defence_gap_m, self.config.pivot_safety_gap_m
        )
        return back, pivot, ball_x - gap

    def targets(self, observations, roster, state):
        plan = self.tactical_policy.targets(observations, roster, state)
        rows = jnp.arange(observations.valid.shape[0])
        index = observations.self_state.player_index
        team = roster.team_id[index]
        own_score = observations.match.score[rows, team]
        other_score = observations.match.score[rows, 1 - team]
        elapsed = observations.match.clock.match_regulation_elapsed_ticks
        late = elapsed >= self.fulltime_tick * self.coach_config.late_progress
        stamina = observations.players.stamina_long[rows, index]
        exhausted = stamina < self.coach_config.press_stamina
        # Keep the formation, but withdraw tired pressers to their existing
        # defensive slot. Merely clearing `pressing` would leave them at the ball.
        ball = (
            observations.ball.relative_state[:, :2] + observations.self_state.position
        )
        scale = jnp.asarray((self.half_length, self.half_width), jnp.float32)
        defensive_template = getattr(
            self.tactical_policy, "defensive_template", _DEFEND
        )
        defensive = (
            jnp.asarray(defensive_template, jnp.float32)[plan.role_index] * scale
        )
        defensive = defensive.at[:, 0].add(
            0.55
            * jnp.clip(
                self.config.ball_shift_gain * ball[:, 0],
                -0.28 * self.half_length,
                0.28 * self.half_length,
            )
        )
        defensive = defensive.at[:, 1].add(
            jnp.clip(
                self.config.lateral_shift_gain * ball[:, 1],
                -0.15 * self.half_width,
                0.15 * self.half_width,
            )
        )
        withdraw = plan.pressing & exhausted
        target = jnp.where(withdraw[:, None], defensive, plan.target)
        # Do not push the back three/pivots through their retained cover bounds;
        # advancing applies only to higher support roles and is re-clamped below.
        centre_back, pivot, _ = self.cover_constraints(
            observations, roster, state, plan.role_index
        )
        higher = ~(centre_back | pivot) & (plan.role_index > 0)
        shift = self.coach_config.posture_metres * jnp.where(
            (own_score < other_score) & ~exhausted,
            1.0,
            jnp.where(own_score > other_score, -1.0, 0.0),
        )
        shift = jnp.where(plan.enabled & late & higher & ~plan.pressing, shift, 0.0)
        target = target.at[:, 0].add(shift)
        # Preserve the original conservative offside envelope after posture.
        player_x = (
            observations.players.relative_position[:, :, 0]
            + observations.self_state.position[:, 0, None]
        )
        participating = observations.players.on_pitch & ~observations.players.sent_off
        opposite = roster.team_id[None, :] != team[:, None]
        opponent_x = jnp.where(opposite & participating, player_x, -self.half_length)
        limit = jnp.maximum(
            0.0, jnp.maximum(ball[:, 0], jnp.sort(opponent_x, axis=-1)[:, -2])
        )
        limit = jnp.maximum(0.0, limit - self.config.offside_margin_m)
        target = target.at[:, 0].set(
            jnp.where(plan.attacking, jnp.minimum(target[:, 0], limit), target[:, 0])
        )
        return plan._replace(
            target=jnp.clip(target, -0.96 * scale, 0.96 * scale),
            pressing=plan.pressing & ~exhausted,
        )


@dataclass(frozen=True, slots=True)
class CoachedLeverkusenRLPolicy(LeverkusenRLPolicy):
    """Generic managed-runner hooks preserve learned weights and physical roles."""

    def refresh_roster_state(self, env, rollout, previous_roster, roster, state):
        refreshed = refresh_policy_state(
            env, self.base.baseline, rollout, previous_roster, roster, state.base_state
        )
        # Features/samples belong to the previous decision and are overwritten
        # before collection; parameters and the train/eval flag are untouched.
        return state._replace(base_state=refreshed)

    def apply_management_tactics(self, env, rollout, management, roster, state):
        refreshed = apply_management_tactics(
            env, self.base.baseline, rollout, management, roster, state.base_state
        )
        # No inert formation commands: coach deliberately holds the initial XI
        # shape for BOTH teams. Legal taker/goalkeeper command fields still apply.
        return state._replace(
            base_state=refreshed._replace(
                role=state.base_state.role,
                formation_anchor=state.base_state.formation_anchor,
            )
        )


def make_coached_leverkusen_rl_policy(
    env,
    *,
    controlled_team=0,
    config=ResidualA2CConfig(),
    baseline_config=RulePolicyConfig(),
    coach_config=CoachConfig(),
    tactic="alonso_3421",
    inverted_rotation=False,
    positional_triangles=False,
    movement_repair=False,
    alonso_channels=False,
    halfspace_channels=False,
):
    from footballworld.policies.leverkusen_tactics import make_tactical_rl_policy

    base = make_tactical_rl_policy(
        env,
        tactic,
        controlled_team=controlled_team,
        config=config,
        baseline_config=baseline_config,
        inverted_rotation=inverted_rotation,
        positional_triangles=positional_triangles,
        movement_repair=movement_repair,
        alonso_channels=alonso_channels,
        halfspace_channels=halfspace_channels,
    ).base
    coached = CoachedLeverkusenPolicy(
        base.baseline,
        base.config,
        base.controlled_team,
        base.half_length,
        base.half_width,
        base.control_fps,
        env.match.clock_ticks(env.timebase)[0],
        coach_config,
        base,
        tactic,
    )
    return CoachedLeverkusenRLPolicy(coached, config)


@dataclass(frozen=True, slots=True)
class LeverkusenCoach:
    """Reference emergency/timing/card choices plus a true fatigue trigger.

    The identical decision rule runs for both teams with comparable benches.
    Engine transactions, not this proposal, decide substitution legality.
    """

    reference: object
    config: CoachConfig

    def initialize(self, observations, parameters=NO_POLICY_PARAMETERS):
        return self.reference.initialize(observations, parameters)

    def step(self, observations, match_key, state, parameters=NO_POLICY_PARAMETERS):
        proposal = self.reference.step(observations, match_key, state, parameters)
        command = proposal.command
        substitutions = command.substitutions
        takers = command.set_piece_takers
        bench = observations.bench
        # A no-bench episode is legal; do not compile zero-width argmin.
        if bench.valid.shape[1] == 0:
            return proposal._replace(
                command=command._replace(formations=ManagerFormationCommand.empty())
            )
        for team in (0, 1):
            field = (
                observations.on_field.active[team]
                & ~observations.on_field.is_goalkeeper[team]
            )
            tired = field & (
                observations.on_field.stamina_long[team]
                < self.config.substitution_stamina
            )
            urgency = (1.0 - observations.on_field.stamina_long[team]) + 0.25 * (
                observations.on_field.yellow_cards[team] > 0
            )
            outgoing = jnp.argmax(jnp.where(tired, urgency, -jnp.inf)).astype(jnp.int32)
            candidates = (
                bench.valid[team] & bench.available[team] & ~bench.is_goalkeeper[team]
            )
            candidates = _prefer_declared_role_candidates(
                candidates,
                bench.preferred_role_known[team],
                bench.preferred_role_mask[team],
                jnp.clip(observations.formation_role[team, outgoing], 0, 6),
            )
            incoming = jnp.argmax(
                jnp.where(candidates, bench.endurance_factor[team], -jnp.inf)
            ).astype(jnp.int32)
            halftime = (
                (observations.restart_kind[team] == RK_KICKOFF)
                & (observations.clock.period[team] == 2)
                & (observations.clock.match_regulation_progress[team] <= 0.5001)
            )
            request = (
                observations.valid[team]
                & (observations.restart_kind[team] > RK_NONE)
                & (observations.restart_kind[team] != RK_GK_HOLD)
                & (observations.substitutions_remaining[team] > 0)
                & (
                    (observations.windows_remaining[team] > 0)
                    | observations.current_substitution_window_open[team]
                    | halftime
                )
                & jnp.any(tired)
                & jnp.any(candidates)
                & ~jnp.any(substitutions.requested[team])
            )
            substitutions = substitutions._replace(
                requested=substitutions.requested.at[team, 0].set(
                    substitutions.requested[team, 0] | request
                ),
                outgoing_index=substitutions.outgoing_index.at[team, 0].set(
                    jnp.where(request, outgoing, substitutions.outgoing_index[team, 0])
                ),
                incoming_bench_index=substitutions.incoming_bench_index.at[team, 0].set(
                    jnp.where(
                        request, incoming, substitutions.incoming_bench_index[team, 0]
                    )
                ),
            )
            # Reference taker selection projected its own substitution proposal.
            # Suppress that team's optional taker update for our different pair.
            takers = takers._replace(
                requested=takers.requested.at[team].set(
                    takers.requested[team] & ~request
                )
            )
        return proposal._replace(
            command=command._replace(
                substitutions=substitutions,
                set_piece_takers=takers,
                formations=ManagerFormationCommand.empty(),
            )
        )


class _Segment(NamedTuple):
    chunk: A2CChunk
    steps: object
    boundary: object
    terminal: object


class ManagedA2CResult(NamedTuple):
    chunk: A2CChunk
    state: object
    events: list


def _make_segment(env, policy, num_steps):
    _validate_factory_inputs(env, policy, num_steps)
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
        raise ValueError("num_steps must be a positive integer")
    fulltime, _ = env.match.clock_ticks(env.timebase)
    learning = policy.config

    def boundary(rollout, memory):
        return _management_boundary(
            rollout,
            memory,
            fulltime_tick=fulltime,
            minimum_team_players=env.match.minimum_team_players,
        )

    def segment(current, setup, roster, state, key, memory, budget):
        _validate_scalar_inputs(current, setup, roster, state, key)
        terminated, truncated = _terminal_status(env, current)

        def scan(carry, _):
            rollout, recurrent, done, blocked, count = carry

            def pause(_):
                n = roster.team_id.shape[0]
                row = A2CTrace(
                    jnp.zeros_like(recurrent.features),
                    jnp.zeros_like(recurrent.sampled_action),
                    jnp.zeros_like(recurrent.log_prob),
                    jnp.zeros_like(recurrent.value),
                    jnp.zeros_like(recurrent.eligible),
                    jnp.float32(0),
                    jnp.float32(0),
                    jnp.float32(0),
                    jnp.bool_(True),
                    jnp.bool_(False),
                    rollout.state.control_tick,
                    rollout.state.score,
                    rollout.state.ball.position,
                    rollout.state.players.position,
                    jnp.full((n,), INTENT_MOVE, jnp.int32),
                )
                if hasattr(policy, "extend_trace"):
                    row = policy.extend_trace(row, recurrent, padding=True)
                return carry, row

            def advance(_):
                decision = policy.step(
                    env.observe_all_si(rollout), roster, recurrent, key
                )
                validate_player_policy_step(decision, recurrent)
                step = _step_assuming_live(
                    env, rollout, setup, decision.action, _transition_key(key, rollout)
                )
                before = _potential(
                    rollout,
                    policy.base.controlled_team,
                    policy.base.half_length,
                    learning,
                )
                after = _potential(
                    step.rollout,
                    policy.base.controlled_team,
                    policy.base.half_length,
                    learning,
                )
                shaping = learning.gamma * jnp.where(step.done, 0.0, after) - before
                goal = step.reward[policy.base.controlled_team]
                next_state = decision.state
                row = A2CTrace(
                    next_state.features,
                    next_state.sampled_action,
                    next_state.log_prob,
                    next_state.value,
                    next_state.eligible,
                    goal + shaping,
                    goal,
                    shaping,
                    step.done,
                    jnp.bool_(True),
                    step.rollout.state.control_tick,
                    step.rollout.state.score,
                    step.rollout.state.ball.position,
                    step.rollout.state.players.position,
                    decision.action.intent,
                )
                if hasattr(policy, "extend_trace"):
                    row = policy.extend_trace(row, next_state)
                return (
                    step.rollout,
                    next_state,
                    step.done,
                    boundary(step.rollout, memory),
                    count + 1,
                ), row

            return jax.lax.cond(
                done | blocked.required | (count >= budget), pause, advance, None
            )

        (final, final_state, done, stopped, count), trace = jax.lax.scan(
            scan,
            (
                current,
                state,
                terminated | truncated,
                boundary(current, memory),
                jnp.int32(0),
            ),
            None,
            length=num_steps,
        )
        # Final value is recomputed after any boundary transaction by the host.
        return _Segment(
            A2CChunk(final, final_state, trace, jnp.zeros_like(state.value)),
            count,
            stopped,
            done,
        )

    return segment


def _join_traces(pieces, template, num_steps):
    """Discard manager padding, retaining real terminal padding only."""
    arrays = []
    for field in type(template)._fields:
        reference = np.asarray(getattr(template, field))
        rows = [
            np.asarray(getattr(trace, field))[:count]
            for trace, count in pieces
            if count
        ]
        joined = np.concatenate(rows, axis=0) if rows else reference[:0]
        if joined.shape[0] > num_steps:
            raise RuntimeError("managed A2C exceeded its transition budget")
        missing = num_steps - joined.shape[0]
        padding = np.zeros((missing, *reference.shape[1:]), dtype=reference.dtype)
        if field == "done":
            padding[...] = True
        arrays.append(jnp.asarray(np.concatenate((joined, padding), axis=0)))
    return type(template)(*arrays)


class ManagedA2CCollector:
    """Fixed learning chunks joined across actual low-frequency manager calls."""

    def __init__(self, env, policy, num_steps):
        if not isinstance(policy, CoachedLeverkusenRLPolicy):
            raise TypeError("managed A2C requires make_coached_leverkusen_rl_policy")
        self.env, self.policy, self.num_steps = env, policy, num_steps
        reference = make_rule_based_manager(
            env,
            RuleManagerConfig(
                fatigue_weight=1.5,
                booking_weight=0.35,
                team_tactical_plans=policy.base.baseline.config.team_tactical_plans,
            ),
        )
        self.coach = (
            policy.make_coach(reference, policy.base.coach_config)
            if hasattr(policy, "make_coach")
            else LeverkusenCoach(reference, policy.base.coach_config)
        )
        self.runner = make_managed_runner(
            env, policy, num_steps, manager_policy=self.coach
        )
        self._segment = jax.jit(_make_segment(env, policy, num_steps))

        def bootstrap(rollout, roster, state):
            observations = env.observe_all_si(rollout)
            if hasattr(policy, "bootstrap_value"):
                value = policy.bootstrap_value(observations, roster, state)
            else:
                features = policy.features(observations, roster, state.base_state)
                _, value = actor_critic(state.params, features)
            terminal = jnp.any(jnp.asarray(_terminal_status(env, rollout)))
            return jnp.where(terminal, jnp.zeros_like(value), value)

        self._bootstrap = jax.jit(bootstrap)

    def initialize(self, reset, bench_pair, key, params, *, training=True):
        if type(training) is not bool:
            raise TypeError("training must be a bool")
        if len(bench_pair) != 2:
            raise ValueError("two comparable benches are required")
        registration = self.env.initialize_management(
            reset.rollout, *bench_pair, key=key
        )
        roster = self.env.roster_metadata_si(reset.rollout, registration.state)
        state = self.policy.initialize(
            self.env.observe_all_si(reset.rollout), roster
        )._replace(params=params, training=jnp.bool_(training))
        # Geometry classification alone can label a staggered CB as a CM, or
        # an advanced FB as a winger. The authored XI explicitly declares slot
        # roles for BOTH sides. Manager bench matching and player behavior must
        # agree on those roles; this changes metadata, never physical position.
        from footballworld.policies.leverkusen import _ENGINE_ROLES
        from footballworld.policies.leverkusen_tactics import FOUR_BACK_ENGINE_ROLES

        codes = (
            _ENGINE_ROLES
            if self.policy.base.tactic == "alonso_3421"
            else FOUR_BACK_ENGINE_ROLES
        )
        roles = state.base_state.role
        teams = np.asarray(jax.device_get(roster.team_id))
        for team in (0, 1):
            slots = np.flatnonzero(teams == team)
            if len(slots) != len(codes):
                raise ValueError(
                    "authored managed tactics require 11 registered slots per team"
                )
            roles = roles.at[jnp.asarray(slots)].set(jnp.asarray(codes, jnp.int32))
        state = state._replace(base_state=state.base_state._replace(role=roles))
        registration = registration._replace(
            squad=registration.squad._replace(
                formation_roles=registration.squad.formation_roles.at[0].set(roles)
            ),
            state=registration.state._replace(formation_role=roles),
        )
        managed = self.runner.initialize(
            reset.rollout,
            reset.setup,
            registration.squad,
            registration.state,
            roster,
            state,
        )
        # Explicit authored kickoff positions are retained, not re-selected.
        return managed._replace(opening_formation_checked=True), registration.squad

    def compile(self, managed, squad, key):
        del squad
        self._segment.lower(
            managed.rollout,
            managed.setup,
            managed.roster,
            managed.player_policy_state,
            key,
            managed.manager.boundary,
            jnp.int32(self.num_steps),
        ).compile()

    def collect(self, managed, squad, key):
        current = managed
        pieces, events = [], []
        executed, zero_boundaries = 0, 0
        template = None
        while executed < self.num_steps:
            segment = jax.block_until_ready(
                self._segment(
                    current.rollout,
                    current.setup,
                    current.roster,
                    current.player_policy_state,
                    key,
                    current.manager.boundary,
                    jnp.int32(self.num_steps - executed),
                )
            )
            count, terminal, required = jax.device_get(
                (segment.steps, segment.terminal, segment.boundary.required)
            )
            count = int(count)
            if not 0 <= count <= self.num_steps - executed:
                raise RuntimeError("invalid managed A2C transition count")
            host_trace = jax.device_get(segment.chunk.trace)
            template = host_trace
            # Copy only live prefixes. Keeping whole fixed-size traces at every
            # stoppage could otherwise make host memory quadratic in chunk size.
            if count:
                prefix = type(host_trace)(
                    *(np.asarray(value)[:count].copy() for value in host_trace)
                )
                pieces.append((prefix, count))
            executed += count
            current = current._replace(
                rollout=segment.chunk.final_rollout,
                player_policy_state=segment.chunk.final_policy_state,
            )
            if bool(terminal):
                break
            if bool(required):
                old_roster = current.roster
                old_stamina = np.asarray(
                    jax.device_get(current.rollout.state.players.stamina_long)
                )
                decision = self.runner._manager_decide(
                    current.rollout,
                    squad,
                    current.management,
                    current.manager.boundary,
                    segment.boundary.team_mask,
                    current.manager.policy,
                    NO_POLICY_PARAMETERS,
                    key,
                )
                current = current._replace(
                    rollout=decision.rollout,
                    management=decision.management,
                    manager=ManagedManagerState(
                        decision.boundary_state, decision.policy_state
                    ),
                )
                if bool(jax.device_get(decision.roster_metadata_changed)):
                    refreshed = self.runner._refresh_roster(
                        current.rollout,
                        current.management,
                        old_roster,
                        current.player_policy_state,
                    )
                    current = current._replace(
                        roster=refreshed.roster,
                        player_policy_state=refreshed.player_policy_state,
                    )
                current = current._replace(
                    player_policy_state=self.runner._apply_tactics(
                        current.rollout,
                        current.management,
                        current.roster,
                        current.player_policy_state,
                    )
                )
                previous_ids, new_ids, teams = jax.device_get(
                    (
                        old_roster.player_id,
                        current.roster.player_id,
                        current.roster.team_id,
                    )
                )
                changed = np.flatnonzero(
                    np.asarray(previous_ids) != np.asarray(new_ids)
                )
                events.append(
                    {
                        "control_tick": int(
                            jax.device_get(current.rollout.state.control_tick)
                        ),
                        "substitutions": [
                            {
                                "team": int(teams[i]),
                                "slot": int(i),
                                "outgoing_id": int(previous_ids[i]),
                                "incoming_id": int(new_ids[i]),
                                "stamina_before": float(old_stamina[i]),
                            }
                            for i in changed
                        ],
                        "formation_policy": "fixed_" + self.policy.base.tactic,
                    }
                )
                zero_boundaries = zero_boundaries + 1 if count == 0 else 0
                if zero_boundaries > 2:
                    raise RuntimeError(
                        "managed A2C repeated a boundary without progress"
                    )
            elif count == 0:
                raise RuntimeError("managed A2C made no progress without termination")
            else:
                zero_boundaries = 0
        trace = _join_traces(pieces, template, self.num_steps)
        bootstrap = self._bootstrap(
            current.rollout, current.roster, current.player_policy_state
        )
        chunk = A2CChunk(current.rollout, current.player_policy_state, trace, bootstrap)
        return ManagedA2CResult(chunk, current, events)
