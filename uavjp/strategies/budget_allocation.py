"""Per-block budget allocation: uniform (one value for every block) or geometric."""

import math
from collections.abc import Sequence


def resolve_block_r_values(r_value, depth: int) -> list[float]:
    if depth <= 0:
        raise ValueError(f"depth must be positive, got {depth}")

    if isinstance(r_value, Sequence) and not isinstance(r_value, (str, bytes)):
        block_r_values = [float(value) for value in r_value]
    else:
        block_r_values = [float(r_value) for _ in range(depth)]

    if len(block_r_values) != depth:
        raise ValueError(
            f"Expected {depth} block r values, got {len(block_r_values)}: {block_r_values}"
        )
    return block_r_values


def geometric_fixed_r_budget(alpha: float, depth: int) -> float:
    if depth <= 0:
        raise ValueError(f"depth must be positive, got {depth}")
    if abs(alpha) < 1e-15:
        return float(depth)

    decay = 1.0 - alpha
    return (1.0 - decay**depth) / alpha


def minimum_geometric_r_value(depth: int) -> float:
    if depth <= 0:
        raise ValueError(f"depth must be positive, got {depth}")
    return 1.0 / float(depth)


def solve_geometric_fixed_r_alpha(
    r_value: float,
    depth: int,
    *,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> float:
    if not 0 < r_value <= 1:
        raise ValueError(f"r_value must satisfy 0 < r_value <= 1, got {r_value}")
    if depth <= 0:
        raise ValueError(f"depth must be positive, got {depth}")

    target_budget = float(depth) * float(r_value)
    min_average_r = minimum_geometric_r_value(depth)
    if target_budget < 1.0 - tol:
        raise ValueError(
            "Geometric fixed-r schedule requires r_value >= 1 / depth "
            f"(got r_value={r_value}, depth={depth}, minimum={min_average_r:.6g})."
        )
    if math.isclose(target_budget, float(depth), rel_tol=0.0, abs_tol=tol):
        return 0.0

    low = 0.0
    high = 1.0 - tol
    if target_budget <= geometric_fixed_r_budget(high, depth):
        return high

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        mid_budget = geometric_fixed_r_budget(mid, depth)
        if mid_budget > target_budget:
            low = mid
        else:
            high = mid

    return 0.5 * (low + high)


def make_geometric_fixed_r_values(
    r_value: float,
    depth: int,
    *,
    tol: float = 1e-12,
    max_iter: int = 200,
) -> tuple[list[float], float]:
    alpha = solve_geometric_fixed_r_alpha(
        r_value,
        depth,
        tol=tol,
        max_iter=max_iter,
    )
    decay = 1.0 - alpha
    block_r_values = [decay ** (depth - 1 - block_idx) for block_idx in range(depth)]
    return block_r_values, alpha




def geometric_allocation(depth: int):
    """Return ``r -> [r_1, ..., r_D]``, the geometric profile whose mean is ``r``."""
    def allocate(r_value: float) -> list[float]:
        return make_geometric_fixed_r_values(r_value, depth)[0]

    return allocate
