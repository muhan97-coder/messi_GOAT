"""Prepare public manager observations from native MESSI observation/roster objects."""

import math

import numpy as np

FEATURE_NAMES = (
    "bias",
    "score_delta",
    "own_score",
    "opponent_score",
    "regulation_progress",
    "own_control",
    "opponent_control",
    "loose_ball",
    "ball_x",
    "ball_y",
    "ball_vx",
    "ball_vy",
    "ball_height",
    "ball_live",
    "own_mean_x",
    "own_mean_y",
    "own_width",
    "own_mean_vx",
    "own_mean_vy",
    "opponent_mean_x",
    "opponent_mean_y",
    "opponent_width",
    "opponent_mean_vx",
    "opponent_mean_vy",
    "own_stamina",
    "opponent_stamina",
    "own_active",
    "opponent_active",
    "history_own_depth",
    "history_opponent_depth",
    "history_opponent_width",
    "history_ball_x",
)


def observe(observations, roster, team, history=None, elapsed_seconds=0.0):
    """Return (32 input features, four EMA values to retain for the next decision)."""
    if type(team) is not int or team not in (0, 1):
        raise ValueError("team must be the controlled native slot, 0 or 1")
    if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
        raise ValueError("elapsed_seconds must be a finite nonnegative interval")
    team_ids = np.asarray(roster.team_id)
    observer = observations.self_state
    rows = np.clip(np.asarray(observer.player_index), 0, len(team_ids) - 1)
    visible = np.flatnonzero(
        np.asarray(observations.valid, bool) & (team_ids[rows] == team)
    )
    if visible.size == 0:
        raise ValueError("No valid observer on the controlled team")
    i = visible[0]
    players = observations.players
    active = np.asarray(players.on_pitch[i], bool) & ~np.asarray(
        players.sent_off[i], bool
    )
    outfield = active & ~np.asarray(roster.is_goalkeeper, bool)
    own = outfield & (team_ids == team)
    opp = outfield & (team_ids != team)
    if not own.any() or not opp.any():
        raise ValueError("Both sides need an active outfield player")

    origin = np.asarray(observer.position[i], np.float64)
    speed = np.asarray(observer.velocity[i], np.float64)
    pos = np.asarray(players.relative_position[i], np.float64) + origin
    vel = np.asarray(players.relative_velocity[i], np.float64) + speed
    stamina = np.asarray(players.stamina_long[i], np.float64)
    ball = np.asarray(observations.ball.relative_state[i], np.float64).copy()
    ball[:2] += origin
    ball[3:5] += speed
    holders = np.asarray(players.possessor[i], bool) & active
    unique = holders.sum() == 1
    own_ball = unique and (holders & (team_ids == team)).any()
    score = np.asarray(observations.match.score[i], dtype=np.float64)
    clock = observations.match.clock.match_regulation_elapsed_ticks[i]

    def team_features(mask):
        xy = pos[mask].mean(axis=0)
        vx, vy = vel[mask].mean(axis=0)
        return (xy[0] / 52.5, xy[1] / 34, np.std(pos[mask, 1]) / 34, vx / 10, vy / 10)

    own_shape, opp_shape = team_features(own), team_features(opp)
    current = np.array([own_shape[0], opp_shape[0], opp_shape[2], ball[0] / 52.5])
    if history is None:
        memory = current
    else:
        prior = np.asarray(history, dtype=np.float64)
        if prior.shape != (4,) or not np.isfinite(prior).all():
            raise ValueError("Expected four finite history values")
        memory = prior + (-math.expm1(-elapsed_seconds / 10)) * (current - prior)
    features = np.asarray(
        [
            1,
            (score[team] - score[1 - team]) / 5,
            score[team] / 10,
            score[1 - team] / 10,
            float(clock) / 54_000,
            own_ball,
            unique and not own_ball,
            not unique,
            ball[0] / 52.5,
            ball[1] / 34,
            ball[3] / 20,
            ball[4] / 20,
            ball[2] / 5,
            observations.ball.live[i],
            *own_shape,
            *opp_shape,
            stamina[own].mean(),
            stamina[opp].mean(),
            own.sum() / 11,
            opp.sum() / 11,
            *memory,
        ],
        dtype=np.float64,
    )
    if not np.isfinite(features).all():
        raise ValueError("Observation contains non-finite model inputs")
    return np.clip(features, -2, 2), memory
