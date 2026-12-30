"""Shared numerical primitives for approximate linear layers."""

import math

import torch


_spectral_fallbacks = 0


def spectral_fallback_count() -> int:
    """Count completed slow spectral fallbacks in this training process."""
    return _spectral_fallbacks


def note_spectral_fallback() -> None:
    global _spectral_fallbacks
    _spectral_fallbacks += 1


def resolve_rank(r, out_dim: int) -> int:
    """Resolve an integer or fractional sketch budget to a valid rank."""
    if not isinstance(r, int):
        r = math.ceil(float(r) * out_dim)
    return max(1, min(r, out_dim))


def linear_forward(input, weight, bias):
    """Compute the exact linear forward pass used by custom autograd layers."""
    output = input.mm(weight.t())
    if bias is not None:
        output = output + bias.unsqueeze(0).expand_as(output)
    return output


def linear_backward(input, weight, bias, grad_output, needs_input_grad):
    """Compute exact input, weight, and bias gradients for a linear layer."""
    grad_input = grad_weight = grad_bias = None

    if needs_input_grad[0]:
        grad_input = grad_output.mm(weight)
    if needs_input_grad[1]:
        grad_weight = grad_output.t().mm(input)
    if bias is not None and needs_input_grad[2]:
        grad_bias = grad_output.sum(0)

    return grad_input, grad_weight, grad_bias


def importance_scores(grad_output, score_type: str):
    """Compute per-output-coordinate importance scores."""
    if score_type == "l1":
        return grad_output.abs().sum(dim=0)
    if score_type == "l1_squared":
        return grad_output.abs().sum(dim=0).square()
    if score_type == "l2":
        return grad_output.square().sum(dim=0).sqrt()
    if score_type == "l2_squared":
        return grad_output.square().sum(dim=0)
    if score_type == "var":
        return torch.var(grad_output, dim=0, unbiased=False)
    if score_type == "var_squared":
        return torch.var(grad_output, dim=0, unbiased=False).square()

    raise ValueError(
        "Unsupported score type. Choose from 'l1', 'l2', 'var' or their "
        "'squared' counterparts."
    )


def sample_scaling(p, r: int, correlated: bool):
    """Sample a dense inverse-probability scaling vector."""
    if correlated:
        idx = correlated_exact_r_sample(p, r)
        scaling = torch.zeros_like(p)
        scaling[idx] = 1.0 / p[idx]
        return scaling

    return torch.bernoulli(p) / p


def sample_indices_and_scales(p, r: int, correlated: bool):
    """Sample sparse coordinate indices and their inverse-probability scales."""
    if correlated:
        idx = correlated_exact_r_sample(p, r)
    else:
        idx = torch.nonzero(torch.rand_like(p) < p, as_tuple=False).flatten()

    if idx.numel() == 0:
        return idx, p.new_empty(0)
    return idx, 1.0 / p.index_select(0, idx)


def safe_eigh(matrix, eps: float = 1e-6):
    """Eigendecompose a symmetrized matrix, with a CPU fallback."""
    matrix = 0.5 * (matrix + matrix.t())
    if eps:
        identity = torch.eye(
            matrix.size(-1), device=matrix.device, dtype=matrix.dtype
        )
        matrix = matrix + eps * identity

    try:
        return torch.linalg.eigh(matrix)
    except RuntimeError as error:
        import warnings
        warnings.warn(
            f"Eigendecomposition failed on {matrix.device} for {tuple(matrix.shape)}; using CPU float64 fallback: {error}",
            RuntimeWarning, stacklevel=2,
        )
        matrix_cpu = matrix.double().cpu()
        values_cpu, vectors_cpu = torch.linalg.eigh(matrix_cpu)
        note_spectral_fallback()
        return (
            values_cpu.to(matrix.device, dtype=matrix.dtype),
            vectors_cpu.to(matrix.device, dtype=matrix.dtype),
        )


def right_eig_op(matrix, eigenvectors, diagonal):
    """Apply ``V diag(d) V.T`` to the right without materializing it."""
    return (matrix.mm(eigenvectors) * diagonal.unsqueeze(0)).mm(eigenvectors.t())


def left_eig_op(matrix, eigenvectors, diagonal):
    """Apply ``V diag(d) V.T`` to the left without materializing it."""
    return eigenvectors.mm(diagonal.unsqueeze(1) * eigenvectors.t().mm(matrix))


def p_star_from_scores(
    a: torch.Tensor, r: int, eps: float = 1e-12
) -> torch.Tensor:
    """
    Solve: min sum_i a_i / p_i  s.t. sum_i p_i <= r, 0 < p_i <= 1

    Input a can be:
      - a = sigma^2  (Prop 4.1)
      - a = "a"      (Cor 4.3)

    Returns p in (0,1] with sum(p) == min(r, n) up to tiny numerical tolerance.
    """
    if a.dim() != 1:
        raise ValueError("a must be 1D")
    n = a.numel()
    r = int(r)
    r = max(1, min(r, n))

    a = a.clamp(min=0.0)

    if r == n:
        return torch.ones_like(a)

    t = torch.sqrt(a + eps)  # t_i = sqrt(a_i)
    t_sorted, idx = torch.sort(t, descending=True)

    # suffix_sum[k] = sum_{i=k}^{n-1} t_sorted[i]
    suffix_sum = torch.cumsum(t_sorted.flip(0), dim=0).flip(0)

    k = torch.arange(n, device=a.device)
    rem = (r - k).clamp_min(1).to(dtype=a.dtype)
    threshold = suffix_sum / (rem + eps)  # sqrt(lambda_k)

    prev = torch.empty_like(t_sorted)
    prev[0] = torch.inf
    prev[1:] = t_sorted[:-1]

    valid = k < r
    # KKT consistency: saturated i<k have t>=threshold; the rest have t<=it.
    ok = valid & (t_sorted <= threshold + 1e-12) & (prev >= threshold - 1e-12)

    if ok.any():
        k_star = torch.nonzero(ok, as_tuple=False)[0, 0]
        lam_sqrt = threshold[k_star]
    else:
        # fallback: assume no saturation
        k_star = torch.zeros((), device=a.device, dtype=torch.long)
        lam_sqrt = t.sum() / (r + eps)

    # Construct p in sorted order: first k are 1, rest are t/lam_sqrt
    p_sorted = t_sorted / (lam_sqrt + eps)
    p_sorted = torch.where(k < k_star, torch.ones_like(p_sorted), p_sorted)

    # Unsort back
    p = torch.empty_like(p_sorted)
    p[idx] = p_sorted

    return torch.clamp(p, min=eps, max=1.0)


@torch.no_grad()
def correlated_exact_r_sample(p: torch.Tensor, r: int) -> torch.Tensor:
    """
    Corollary 4.2 exact-r correlated sampling.

    Args:
        p : 1D tensor, shape (n,)
            Probabilities p_i in (0,1] with sum(p) = r
        r : int

    Returns:
        idx : LongTensor of shape (r,)
              exactly r distinct selected indices
    """
    device, dtype = p.device, p.dtype
    p = p.clamp(min=0.0, max=1.0)
    if not torch.isfinite(p).all():
        raise RuntimeError("p has NaN/Inf")

    # cumulative sums P_j in [0, r]
    P = torch.cumsum(p, dim=0)
    P[-1] = float(r)  # numerical safety

    # u ~ Uniform(0,1]
    u = torch.rand((), device=device, dtype=dtype)
    if u == 0:
        u = torch.nextafter(u, torch.tensor(1.0, device=device, dtype=dtype))

    # correlated points t_l = u + l
    t = u + torch.arange(r, device=device, dtype=dtype)

    # find j s.t. P_{j-1} < t <= P_j
    idx = torch.searchsorted(P, t, right=True)
    idx = idx.clamp(max=p.numel() - 1)
    return idx.long()
