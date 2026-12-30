import torch
import torch.nn as nn

from .sampling import (
    left_eig_op,
    linear_backward,
    linear_forward,
    p_star_from_scores,
    resolve_rank,
    right_eig_op,
    safe_eigh,
    sample_scaling,
)


_EIGH_EPS = 1e-6
_INV_SQRT_EPS = 1e-12
_GRAD_CLAMP = 1e12


def _second_moment_factors(grad_output):
    batch_size = grad_output.shape[0]
    second_moments_mat = grad_output.t().mm(grad_output) / batch_size
    eigvals, eigvecs = safe_eigh(second_moments_mat, eps=_EIGH_EPS)
    eigvals = eigvals.clamp(min=0.0)
    sqrt_eigvals = eigvals.sqrt()
    inv_sqrt_eigvals = (eigvals + _INV_SQRT_EPS).rsqrt()
    return eigvals, eigvecs, sqrt_eigvals, inv_sqrt_eigvals


def _sketched_second_moment_grad_outputs(
    grad_output,
    weight,
    r,
    correlated,
    need_activation_sketch,
    need_weight_sketch,
):
    out_dim = grad_output.shape[1]
    r = resolve_rank(r, out_dim)

    eigvals, eigvecs, sqrt_eigvals, inv_sqrt_eigvals = _second_moment_factors(
        grad_output
    )
    sketched_grad_output_wrt_a = None
    sketched_grad_output_wrt_w = None

    if need_activation_sketch:
        # Energy = Gamma^{1/2} W W.T Gamma^{1/2}; compute via
        # (Gamma^{1/2} W)(Gamma^{1/2} W).T to avoid materializing W W.T.
        gamma_sqrt_weight = left_eig_op(weight, eigvecs, sqrt_eigvals)
        energy_mat = gamma_sqrt_weight.mm(gamma_sqrt_weight.t())

        scores, basis = safe_eigh(energy_mat, eps=_EIGH_EPS)
        scores, idx = torch.sort(scores, descending=True)
        basis = basis[:, idx]

        p_star_wrt_a = p_star_from_scores(scores, r)
        scaling_wrt_a = sample_scaling(p_star_wrt_a, r, correlated)

        g_inv_sqrt = right_eig_op(grad_output, eigvecs, inv_sqrt_eigvals)
        sketched = (g_inv_sqrt.mm(basis) * scaling_wrt_a.unsqueeze(0)).mm(
            basis.t()
        )
        sketched_grad_output_wrt_a = right_eig_op(
            sketched, eigvecs, sqrt_eigvals
        )

    if need_weight_sketch:
        # For the weight/bias path the sampling basis is the Gamma eigenspace, so
        # Gamma^{1/2} and Gamma^{-1/2} collapse to one diagonal rescaling.
        p_star_wrt_w = p_star_from_scores(eigvals, r)
        scaling_wrt_w = sample_scaling(p_star_wrt_w, r, correlated)
        gamma_scaling = scaling_wrt_w * sqrt_eigvals * inv_sqrt_eigvals
        sketched_grad_output_wrt_w = right_eig_op(
            grad_output, eigvecs, gamma_scaling
        )

    return sketched_grad_output_wrt_a, sketched_grad_output_wrt_w


def _optimal_sketching_sec_mom_backward(ctx, grad_output, correlated):
    input, weight, bias = ctx.saved_tensors
    grad_output = grad_output.clamp(min=-_GRAD_CLAMP, max=_GRAD_CLAMP)

    if ctx.r is None:
        return (
            *linear_backward(input, weight, bias, grad_output, ctx.needs_input_grad),
            None,
        )

    need_activation_sketch = ctx.needs_input_grad[0]
    need_weight_sketch = ctx.needs_input_grad[1] or (
        bias is not None and ctx.needs_input_grad[2]
    )
    sketched_wrt_a, sketched_wrt_w = _sketched_second_moment_grad_outputs(
        grad_output,
        weight,
        ctx.r,
        correlated,
        need_activation_sketch,
        need_weight_sketch,
    )

    grad_input = grad_weight = grad_bias = None
    if need_activation_sketch:
        grad_input = sketched_wrt_a.mm(weight)
    if ctx.needs_input_grad[1]:
        grad_weight = sketched_wrt_w.t().mm(input)
    if bias is not None and ctx.needs_input_grad[2]:
        grad_bias = sketched_wrt_w.sum(0)

    return grad_input, grad_weight, grad_bias, None


class OptimalSketchingGradSecMomFunction(torch.autograd.Function):
    @staticmethod
    def forward(input, weight, bias, r):
        return linear_forward(input, weight, bias)

    @staticmethod
    def setup_context(ctx, inputs, output):
        input, weight, bias, r = inputs
        ctx.r = r
        ctx.save_for_backward(input, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        return _optimal_sketching_sec_mom_backward(
            ctx, grad_output, correlated=False
        )


class OptimalSketchingSecMomLinear(nn.Linear):
    """
    Linear layer with "optimally" sketched VJP in the backward pass.

    r: either
       - int: rank budget, or
       - float in (0,1]: fraction of out_features.
    """
    def __init__(self, in_features, out_features, bias=True, *, r=None):
        super().__init__(in_features, out_features, bias=bias)
        self.r = r

    def forward(self, input):
        return OptimalSketchingGradSecMomFunction.apply(
            input, self.weight, self.bias, self.r
        )

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, r={self.r}"
        )


class CorrOptimalSketchingGradSecMomFunction(torch.autograd.Function):
    @staticmethod
    def forward(input, weight, bias, r):
        return linear_forward(input, weight, bias)

    @staticmethod
    def setup_context(ctx, inputs, output):
        input, weight, bias, r = inputs
        ctx.r = r
        ctx.save_for_backward(input, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        return _optimal_sketching_sec_mom_backward(
            ctx, grad_output, correlated=True
        )


class CorrOptimalSketchingSecMomLinear(nn.Linear):
    """
    Correlated linear layer with "optimally" sketched VJP in the backward pass.

    r: either
       - int: rank budget, or
       - float in (0,1]: fraction of out_features.
    """
    def __init__(self, in_features, out_features, bias=True, *, r=None):
        super().__init__(in_features, out_features, bias=bias)
        self.r = r

    def forward(self, input):
        return CorrOptimalSketchingGradSecMomFunction.apply(
            input, self.weight, self.bias, self.r
        )

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, r={self.r}"
        )
