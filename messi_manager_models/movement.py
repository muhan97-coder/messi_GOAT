"""Apply the spatial goal correction to one team's decoded movement commands."""

import numpy as np


def adjust_moves(
    goals, baseline, positions, anchors, ball_positions, eligible, forwards
):
    """Update eligible outfield MOVE vectors in attack-local coordinates.

    Each (N, 2) geometry is in metres, except baseline (decoded unit-disk
    movement). The caller supplies simulator-specific ownership/intent masks.
    Eligibility and forward flags must be boolean (N,) arrays.
    """
    goals = np.asarray(goals, dtype=np.float32)
    if goals.shape != (4,) or not np.isfinite(goals).all() or (np.abs(goals) > 1).any():
        raise ValueError("Expected four bounded finite manager goals")
    base, pos, ref, ball = (
        np.asarray(v, dtype=np.float32)
        for v in (baseline, positions, anchors, ball_positions)
    )
    if base.ndim != 2 or base.shape[-1] != 2:
        raise ValueError("Movement must have shape (N, 2)")
    if any(
        v.shape != base.shape or not np.isfinite(v).all()
        for v in (base, pos, ref, ball)
    ):
        raise ValueError("Geometry must consist of equally shaped finite arrays")
    valid, front = np.asarray(eligible), np.asarray(forwards)
    for mask in (valid, front):
        if mask.shape != base.shape[:1] or mask.dtype != np.bool_:
            raise ValueError("Expected one boolean flag per player")
    if not np.any(goals):
        return base.copy()

    dx = np.full(len(base), 8.0 * goals[0], dtype=np.float32)
    dy = 6.0 * goals[1] * np.sign(ref[:, 1])
    direction = ball - ref
    direction /= np.maximum(1, np.linalg.norm(direction, axis=1, keepdims=True))
    offset = np.column_stack((dx, dy)) + 6.0 * goals[2] * direction
    offset[front, 0] -= 16.0 * goals[3]
    offset[front, 1] -= 0.25 * max(goals[3], 0) * ref[front, 1]
    target = np.clip(ref + offset, np.float32([-51.5, -33]), np.float32([51.5, 33]))
    correction = 0.2 * (np.tanh((target - pos) / 10) - np.tanh((ref - pos) / 10))
    correction /= np.maximum(1, np.linalg.norm(correction, axis=1, keepdims=True) / 0.2)
    adjusted = base + correction
    adjusted /= np.maximum(1, np.linalg.norm(adjusted, axis=1, keepdims=True))
    return np.where(valid[:, None], adjusted, base)
