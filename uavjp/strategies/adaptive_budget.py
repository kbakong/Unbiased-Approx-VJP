"""Adaptive budget selection (Algorithms 1 and 2 of the paper).

At selected epochs, the global budget ``r`` is chosen as the smallest value
whose approximate-VJP variance ``V(r)`` stays below ``alpha * sigma^2``, where
``sigma^2`` is the intrinsic stochastic-gradient variance:

1. ``compute_stochastic_variance`` estimates ``sigma^2`` from fresh minibatches
   with every approximate VJP turned off (``r = 1``).
2. ``compute_approx_vjp_variance`` estimates ``V(r)`` on one fixed minibatch,
   by repeating the backward pass with the sketches turned on.
3. ``best_r_bisection`` searches ``r`` by bisection in the coordinate
   ``1 / r^2``, assuming ``V`` decreases when the budget grows.

Every layer exposing an ``r`` attribute (all sketching layers of
:mod:`uavjp.sketching`) is controlled by these helpers. A per-layer
allocation (e.g. geometric, see :mod:`uavjp.strategies.budget_allocation`)
can be applied to each candidate global budget through ``allocation_fn``.

Typical use, once per budget-update epoch::

    r, V, sigma2 = best_r_bisection(model, train_loader, criterion, device,
                                    num_samples=20, r_min=0.01, r_max=0.99)
    set_all_r(model, r)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Budget accessors
# ---------------------------------------------------------------------------

def sketch_modules(model: nn.Module) -> list[nn.Module]:
    """Layers whose budget can be changed (they expose an ``r`` attribute)."""
    return [module for module in model.modules() if hasattr(module, "r")]


def _expand_r_values(modules, values):
    values = [None if value is None else float(value) for value in values]
    if len(values) == len(modules):
        return values
    if not values or len(modules) % len(values) != 0:
        raise ValueError(f"Expected {len(modules)} sketch r values, got {len(values)}.")
    # One value per block: repeat it for every sketching layer of the block.
    repeat = len(modules) // len(values)
    return [value for value in values for _ in range(repeat)]


def set_all_r(model: nn.Module, r) -> None:
    """Set a scalar budget for every sketching layer, or one value per layer/block."""
    modules = sketch_modules(model)
    if isinstance(r, Sequence) and not isinstance(r, (str, bytes)):
        for module, value in zip(modules, _expand_r_values(modules, r)):
            module.r = value
    else:
        for module in modules:
            module.r = r


def get_all_r(model: nn.Module) -> list:
    return [module.r for module in sketch_modules(model)]


def restore_all_r(model: nn.Module, values) -> None:
    modules = sketch_modules(model)
    for module, value in zip(modules, _expand_r_values(modules, values)):
        module.r = value


# ---------------------------------------------------------------------------
# Variance estimators
# ---------------------------------------------------------------------------

def _snapshot_batchnorm(model):
    return [
        (module, {key: value.detach().clone() for key, value in module.state_dict().items()})
        for module in model.modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
    ]


def _restore_batchnorm(snapshot):
    for module, state in snapshot:
        module.load_state_dict(state)


class _EstimatorContext:
    """Save and restore budgets, train/eval mode and BatchNorm statistics."""

    def __init__(self, model, mode):
        if mode not in {"eval", "train"}:
            raise ValueError("mode must be 'eval' or 'train'.")
        self.model, self.mode = model, mode

    def __enter__(self):
        self.previous_r = get_all_r(self.model)
        self.previous_training = self.model.training
        self.bn_state = _snapshot_batchnorm(self.model)
        self.model.train(self.mode == "train")
        return self

    def __exit__(self, *exc):
        self.model.zero_grad(set_to_none=True)
        restore_all_r(self.model, self.previous_r)
        _restore_batchnorm(self.bn_state)
        self.model.train(self.previous_training)
        return False


def _infinite_batches(data_loader):
    while True:
        yield from data_loader


def _backward(model, batches, criterion, device):
    """Accumulate the mean-loss gradient over ``batches`` (gradient accumulation)."""
    model.zero_grad(set_to_none=True)
    for x, y in batches:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        (criterion(model(x), y) / len(batches)).backward()


def _grads(model):
    for param in model.parameters():
        if param.requires_grad:
            yield torch.zeros_like(param) if param.grad is None else param.grad.detach()


def compute_stochastic_variance(
    model: nn.Module,
    data_loader,
    criterion,
    device,
    num_samples: int,
    *,
    accumulation_steps: int = 1,
    mode: str = "eval",
) -> torch.Tensor:
    """Intrinsic SGD variance ``sigma^2 = E||g_B - E g_B||^2`` with exact VJPs.

    Each Monte Carlo sample draws ``accumulation_steps`` fresh minibatches.
    ``mode="train"`` keeps dropout/BatchNorm in training mode (BatchNorm
    running statistics are restored afterwards); this is what the paper uses
    for BagNet. ViTs use ``mode="eval"``.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")
    batches = _infinite_batches(data_loader)
    with _EstimatorContext(model, mode):
        set_all_r(model, 1.0)
        mean, m2 = None, 0.0
        for n in range(1, num_samples + 1):
            _backward(model, [next(batches) for _ in range(accumulation_steps)], criterion, device)
            if mean is None:
                mean = [grad.float().clone() for grad in _grads(model)]
                continue
            for mean_grad, grad in zip(mean, _grads(model)):  # Welford update
                grad = grad.float()
                delta = grad - mean_grad
                mean_grad.add_(delta, alpha=1.0 / n)
                m2 += torch.sum(delta * (grad - mean_grad)).item()
    return torch.tensor(m2 / num_samples, device=device)


def compute_approx_vjp_variance(
    model: nn.Module,
    data_loader,
    criterion,
    device,
    num_samples: int,
    *,
    accumulation_steps: int = 1,
    mode: str = "eval",
) -> torch.Tensor:
    """Additional variance ``V = E||g~_B - g_B||^2`` caused by the approximate VJPs.

    The minibatch is drawn once and reused: only the sketching randomness
    varies across the ``num_samples`` backward passes, which use the budgets
    currently set on the model.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be positive.")
    batches = _infinite_batches(data_loader)
    fixed_batches = [next(batches) for _ in range(accumulation_steps)]
    with _EstimatorContext(model, mode) as context:
        set_all_r(model, 1.0)
        _backward(model, fixed_batches, criterion, device)
        exact = [grad.float().clone() for grad in _grads(model)]

        restore_all_r(model, context.previous_r)
        total = 0.0
        for _ in range(num_samples):
            _backward(model, fixed_batches, criterion, device)
            total += sum(
                torch.sum((grad.float() - ref) ** 2).item()
                for grad, ref in zip(_grads(model), exact)
            )
    return torch.tensor(total / num_samples, device=device)


# ---------------------------------------------------------------------------
# Bisection search
# ---------------------------------------------------------------------------

def best_r_bisection(
    model: nn.Module,
    data_loader,
    criterion,
    device,
    num_samples: int,
    r_min: float = 0.01,
    r_max: float = 0.99,
    tol: float = 1e-2,
    alpha: float = 1.0,
    *,
    tol_mode: str = "absolute",
    allocation_fn: Callable | None = None,
    accumulation_steps: int = 1,
    mode: str = "eval",
    verbose: bool = False,
):
    """Smallest global budget ``r`` in ``[r_min, r_max]`` with ``V(r) < alpha * sigma^2``.

    The search bisects the coordinate ``1 / r^2``. ``allocation_fn`` maps a
    candidate global budget to the value passed to :func:`set_all_r` (e.g. a
    geometric per-block profile); the returned ``r`` is the global budget.
    ``tol_mode="relative_to_width"`` scales ``tol`` by ``r_max - r_min``.
    If no candidate meets the target, the candidate with the smallest
    estimated variance is returned.

    Returns ``(r, V(r), sigma^2)``. The model's budgets are left at the last
    tested candidate: call ``set_all_r`` with the result before training.
    """
    if not 0 < r_min < r_max:
        raise ValueError("Require 0 < r_min < r_max.")
    if tol_mode == "absolute":
        tol_r = tol
    elif tol_mode == "relative_to_width":
        tol_r = tol * (r_max - r_min)
    else:
        raise ValueError(f"Unknown tol_mode: {tol_mode}")

    estimator_kwargs = {"accumulation_steps": accumulation_steps, "mode": mode}
    sigma2 = compute_stochastic_variance(
        model, data_loader, criterion, device, num_samples, **estimator_kwargs
    )
    target = alpha * sigma2.item()
    if verbose:
        print(f"sigma^2 = {sigma2.item():.4g}, target alpha * sigma^2 = {target:.4g}")

    best = None      # (r, V) with V < target and smallest r
    fallback = None  # (r, V) with smallest V

    def test(inv_r2):
        nonlocal best, fallback
        r = inv_r2 ** -0.5
        set_all_r(model, allocation_fn(r) if allocation_fn is not None else r)
        v = compute_approx_vjp_variance(
            model, data_loader, criterion, device, num_samples, **estimator_kwargs
        )
        if fallback is None or v.item() < fallback[1].item():
            fallback = (r, v)
        if v.item() < target and (best is None or r < best[0]):
            best = (r, v)
        if verbose:
            print(f"  r = {r:.4f} (1/r^2 = {inv_r2:.4f}): V = {v.item():.4g}")
        return v.item()

    lo, hi = 1.0 / r_max ** 2, 1.0 / r_min ** 2  # bounds on 1 / r^2
    if lo ** -0.5 - hi ** -0.5 <= tol_r:
        test((lo + hi) / 2)
    while lo ** -0.5 - hi ** -0.5 > tol_r:
        mid = (lo + hi) / 2
        if test(mid) < target:
            lo = mid   # budget r(mid) suffices: try smaller budgets
        else:
            hi = mid

    r, v = best if best is not None else fallback
    return r, v, sigma2


def local_r_bounds(center_r: float, ratio: float, r_min: float, r_max: float):
    """Search window around the previous budget, used after the first search.

    The window is ``[center / sqrt(ratio), center * sqrt(ratio)]`` in ``r``
    (i.e. a factor ``ratio`` on ``1 / r^2``), clipped to ``[r_min, r_max]``.
    """
    if center_r <= 0 or ratio <= 1 or not 0 < r_min < r_max:
        raise ValueError("Require center_r > 0, ratio > 1 and 0 < r_min < r_max.")
    inv_r2 = 1.0 / center_r ** 2
    return max(r_min, (inv_r2 * ratio) ** -0.5), min(r_max, (inv_r2 / ratio) ** -0.5)
