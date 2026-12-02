"""Fixed-shape learned selection seam; native contact execution remains intact.

Features are normalized observation-derived policy descriptors, not measured
football constants. No-hook policy calls construct none of these extra arrays.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

SELECTOR_FEATURE_COUNT = 16
SERVICE_FEATURE_NAMES = (
    "bias",
    "source_x",
    "source_y",
    "target_x",
    "target_y",
    "delta_x",
    "delta_y",
    "distance",
    "completion",
    "selection_value",
    "macro_value",
    "receiver_vx",
    "receiver_vy",
    "pressure_completion",
    "pressure_progress",
    "is_cross",
)
MACRO_FEATURE_NAMES = tuple(
    f"{block}_{kind}"
    for block in ("kind", "pressure", "source_progress", "value")
    for kind in ("shot", "pass", "dribble", "clear")
)


class PossessionSelectorTrace(NamedTuple):
    carrier_slot: jax.Array
    service_features: jax.Array
    service_mask: jax.Array
    service_prior_logits: jax.Array
    service_action: jax.Array
    macro_features: jax.Array
    macro_mask: jax.Array
    macro_prior_logits: jax.Array
    macro_action: jax.Array
    macro_eligible: jax.Array
    service_eligible: jax.Array
    macro_executed: jax.Array
    service_executed: jax.Array


def empty_selector_trace(player_count):
    """Numerically safe padding; the artificial masks never imply eligibility."""
    services = 2 * player_count
    return PossessionSelectorTrace(
        jnp.int32(-1),
        jnp.zeros((services, SELECTOR_FEATURE_COUNT), jnp.float32),
        jnp.arange(services) == 0,
        jnp.zeros(services, jnp.float32),
        jnp.int32(0),
        jnp.zeros((4, SELECTOR_FEATURE_COUNT), jnp.float32),
        jnp.arange(4) == 2,
        jnp.zeros(4, jnp.float32),
        jnp.int32(2),
        jnp.bool_(False),
        jnp.bool_(False),
        jnp.bool_(False),
        jnp.bool_(False),
    )


def service_features(
    source,
    targets,
    velocities,
    completion,
    selection,
    macro,
    pressure,
    cross,
    half_length,
    half_width,
):
    scale = jnp.asarray((half_length, half_width), jnp.float32)
    delta = (targets - source) / (2.0 * scale)
    count = targets.shape[0]
    result = jnp.concatenate(
        (
            jnp.ones((count, 1), jnp.float32),
            jnp.broadcast_to(source / scale, (count, 2)),
            targets / scale,
            delta,
            (jnp.linalg.norm(targets - source, axis=-1) / (2.0 * half_length))[:, None],
            completion[:, None],
            selection[:, None],
            macro[:, None],
            velocities / 10.0,
            (pressure * completion)[:, None],
            (pressure * delta[:, 0])[:, None],
            cross.astype(jnp.float32)[:, None],
        ),
        axis=-1,
    )
    return jnp.clip(result, -2.0, 2.0).astype(jnp.float32)


def macro_features(values, pressure, source_progress):
    identity = jnp.eye(4, dtype=jnp.float32)
    return jnp.concatenate(
        (
            identity,
            identity * jnp.clip(pressure, 0.0, 1.0),
            identity * jnp.clip(source_progress, -1.0, 1.0),
            identity * jnp.clip(values, 0.0, 1.0)[:, None],
        ),
        axis=-1,
    )


def select_candidate(
    selector,
    kind,
    features,
    mask,
    values,
    temperature,
    parameters,
    key,
    training,
    enabled,
    fallback,
):
    """Reject illegal selector outputs and retain the native fallback action."""
    if features.shape != (mask.shape[0], SELECTOR_FEATURE_COUNT):
        raise ValueError("selector candidate feature schema mismatch")
    mask = mask & jnp.isfinite(values) & jnp.all(jnp.isfinite(features), axis=-1)
    available = jnp.any(mask)
    safe_mask = jnp.where(available, mask, jnp.arange(mask.shape[0]) == 0)
    prior = jnp.log(jnp.maximum(values, jnp.float32(1e-4))) / temperature
    prior = jnp.where(jnp.isfinite(prior), prior, jnp.zeros_like(prior))
    prior = jnp.where(available, prior, jnp.zeros_like(prior))
    selection = jnp.asarray(
        selector(
            kind,
            jnp.where(jnp.isfinite(features), features, jnp.zeros_like(features)),
            safe_mask,
            prior,
            parameters,
            jax.random.PRNGKey(0) if key is None else key,
            training,
        )
    )
    if selection.shape != () or not jnp.issubdtype(selection.dtype, jnp.integer):
        raise ValueError("selector must return a scalar integer candidate")
    in_bounds = (selection >= 0) & (selection < mask.shape[0])
    safe_selection = jnp.clip(selection, 0, mask.shape[0] - 1).astype(jnp.int32)
    accepted = enabled & available & in_bounds & mask[safe_selection]
    chosen = jnp.where(accepted, safe_selection, fallback).astype(jnp.int32)
    return chosen, accepted, safe_mask, prior.astype(jnp.float32)
