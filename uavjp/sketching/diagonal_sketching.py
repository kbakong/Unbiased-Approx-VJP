import torch
import torch.nn as nn

from .sampling import (
    linear_forward,
    p_star_from_scores,
    resolve_rank,
    sample_indices_and_scales,
)


_GRAD_CLAMP = 1e12


def _linear_backward(input, weight, bias, grad_output, needs_input_grad, module_name=None):
    grad_input = grad_weight = grad_bias = None

    if needs_input_grad[0]:
        grad_output_for_input = grad_output
        if grad_output_for_input.dtype != input.dtype:
            grad_output_for_input = grad_output_for_input.to(dtype=input.dtype)
        weight_for_input = weight
        if weight_for_input.dtype != input.dtype:
            weight_for_input = weight_for_input.to(dtype=input.dtype)
        grad_input = grad_output_for_input.mm(weight_for_input)

    if needs_input_grad[1]:
        grad_output_for_weight = grad_output
        if grad_output_for_weight.dtype != weight.dtype:
            grad_output_for_weight = grad_output_for_weight.to(dtype=weight.dtype)
        input_for_weight = input
        if input_for_weight.dtype != weight.dtype:
            input_for_weight = input_for_weight.to(dtype=weight.dtype)
        grad_weight = grad_output_for_weight.t().mm(input_for_weight)

    if bias is not None and needs_input_grad[2]:
        grad_output_for_bias = grad_output
        if grad_output_for_bias.dtype != bias.dtype:
            grad_output_for_bias = grad_output_for_bias.to(dtype=bias.dtype)
        grad_bias = grad_output_for_bias.sum(0)

    return grad_input, grad_weight, grad_bias, None, None


def _covariance_diag(grad_output):
    batch_size = grad_output.shape[0]
    centered = grad_output - grad_output.mean(dim=0, keepdim=True)
    if batch_size > 1:
        return centered.pow(2).sum(dim=0) / (batch_size - 1)
    return centered.pow(2).sum(dim=0)


def _second_moment_diag(grad_output, normalize):
    second_moments_diag = grad_output.pow(2).sum(dim=0)
    if normalize:
        second_moments_diag = second_moments_diag / grad_output.shape[0]
    return second_moments_diag


def _indexed_sketched_backward(
    input,
    weight,
    bias,
    grad_output,
    idx,
    scales,
    needs_input_grad,
    module_name=None,
):
    grad_input = grad_weight = grad_bias = None

    if idx.numel() == 0:
        if needs_input_grad[0]:
            grad_input = torch.zeros_like(input)
        if needs_input_grad[1]:
            grad_weight = torch.zeros_like(weight)
        if bias is not None and needs_input_grad[2]:
            grad_bias = torch.zeros_like(bias)
        return grad_input, grad_weight, grad_bias

    selected_grad_output = grad_output.index_select(1, idx)
    selected_grad_output = selected_grad_output * scales.unsqueeze(0)

    if needs_input_grad[0]:
        grad_output_for_input = selected_grad_output
        if grad_output_for_input.dtype != input.dtype:
            grad_output_for_input = grad_output_for_input.to(dtype=input.dtype)
        selected_weight = weight.index_select(0, idx)
        if selected_weight.dtype != input.dtype:
            selected_weight = selected_weight.to(dtype=input.dtype)
        grad_input = grad_output_for_input.mm(selected_weight)

    if needs_input_grad[1]:
        grad_output_for_weight = selected_grad_output
        if grad_output_for_weight.dtype != weight.dtype:
            grad_output_for_weight = grad_output_for_weight.to(dtype=weight.dtype)
        input_for_weight = input
        if input_for_weight.dtype != weight.dtype:
            input_for_weight = input_for_weight.to(dtype=weight.dtype)
        selected_grad_weight = grad_output_for_weight.t().mm(input_for_weight)
        grad_weight = torch.zeros_like(weight)
        grad_weight.index_copy_(0, idx, selected_grad_weight)

    if bias is not None and needs_input_grad[2]:
        grad_output_for_bias = selected_grad_output
        if grad_output_for_bias.dtype != bias.dtype:
            grad_output_for_bias = grad_output_for_bias.to(dtype=bias.dtype)
        selected_grad_bias = grad_output_for_bias.sum(0)
        grad_bias = torch.zeros_like(bias)
        grad_bias.index_copy_(0, idx, selected_grad_bias)

    return grad_input, grad_weight, grad_bias


def _diagonal_backward(ctx, grad_output, correlated, use_second_moment):
    input, weight, bias = ctx.saved_tensors

    if use_second_moment:
        grad_output = grad_output.clamp(min=-_GRAD_CLAMP, max=_GRAD_CLAMP)

    if ctx.r is None:
        return _linear_backward(
            input,
            weight,
            bias,
            grad_output,
            ctx.needs_input_grad,
            module_name=ctx.module_name,
        )

    out_dim = grad_output.shape[1]
    r = resolve_rank(ctx.r, out_dim)
    if r == out_dim:
        return _linear_backward(
            input,
            weight,
            bias,
            grad_output,
            ctx.needs_input_grad,
            module_name=ctx.module_name,
        )

    if use_second_moment:
        diag = _second_moment_diag(grad_output, normalize=correlated)
    else:
        diag = _covariance_diag(grad_output)

    grad_input = grad_weight = grad_bias = None

    # Compute unified probabilities based on diagonal scores
    # Use the same probabilities for both grad_input and grad_weight to avoid double sorting
    scores = diag
    p_star = p_star_from_scores(scores, r)
    idx, scales = sample_indices_and_scales(p_star, r, correlated)

    if ctx.needs_input_grad[0]:
        grad_input, _, _ = _indexed_sketched_backward(
            input,
            weight,
            None,
            grad_output,
            idx,
            scales,
            (True, False, False),
            module_name=ctx.module_name,
        )

    if ctx.needs_input_grad[1] or (bias is not None and ctx.needs_input_grad[2]):
        _, grad_weight, grad_bias = _indexed_sketched_backward(
            input,
            weight,
            bias,
            grad_output,
            idx,
            scales,
            (False, ctx.needs_input_grad[1], ctx.needs_input_grad[2]),
            module_name=ctx.module_name,
        )

    return grad_input, grad_weight, grad_bias, None, None


class OptimalDiagonalSketchingSecMomFunction(torch.autograd.Function):
    @staticmethod
    def forward(input, weight, bias, r, module_name):
        return linear_forward(input, weight, bias)

    @staticmethod
    def setup_context(ctx, inputs, output):
        input, weight, bias, r, module_name = inputs
        ctx.r = r
        ctx.module_name = module_name
        ctx.save_for_backward(input, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        return _diagonal_backward(
            ctx, grad_output, correlated=False, use_second_moment=True
        )


class CorrOptimalDiagonalSketchingSecMomFunction(torch.autograd.Function):
    @staticmethod
    def forward(input, weight, bias, r, module_name):
        return linear_forward(input, weight, bias)

    @staticmethod
    def setup_context(ctx, inputs, output):
        input, weight, bias, r, module_name = inputs
        ctx.r = r
        ctx.module_name = module_name
        ctx.save_for_backward(input, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        return _diagonal_backward(
            ctx, grad_output, correlated=True, use_second_moment=True
        )


class OptimalDiagonalSketchingSecMomLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, *, r=None):
        super().__init__(in_features, out_features, bias=bias)
        self.r = r

    def forward(self, input):
        if (
            self.r is None
            or resolve_rank(self.r, self.out_features) == self.out_features
        ):
            return nn.functional.linear(input, self.weight, self.bias)
        return OptimalDiagonalSketchingSecMomFunction.apply(
            input,
            self.weight,
            self.bias,
            self.r,
            getattr(self, "_fa_linear_module_name", self.__class__.__name__),
        )

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, r={self.r}"
        )


class CorrOptimalDiagonalSketchingSecMomLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, *, r=None):
        super().__init__(in_features, out_features, bias=bias)
        self.r = r

    def forward(self, input):
        if (
            self.r is None
            or resolve_rank(self.r, self.out_features) == self.out_features
        ):
            return nn.functional.linear(input, self.weight, self.bias)
        return CorrOptimalDiagonalSketchingSecMomFunction.apply(
            input,
            self.weight,
            self.bias,
            self.r,
            getattr(self, "_fa_linear_module_name", self.__class__.__name__),
        )

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, r={self.r}"
        )
