import torch
import torch.nn as nn

from .sampling import (
    importance_scores,
    linear_forward,
    p_star_from_scores,
    resolve_rank,
    sample_indices_and_scales,
)


_GRAD_CLAMP = 1e12


def _linear_backward(input, weight, bias, grad_output, needs_input_grad, module_name=None):
    grad_input = grad_weight = grad_bias = None

    if needs_input_grad[0]:
        grad_input = grad_output.mm(weight)
    if needs_input_grad[1]:
        grad_weight = grad_output.t().mm(input)
    if bias is not None and needs_input_grad[2]:
        grad_bias = grad_output.sum(0)

    return grad_input, grad_weight, grad_bias, None, None, None


def _indexed_top_r_backward(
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
        selected_weight = weight.index_select(0, idx)
        grad_input = selected_grad_output.mm(selected_weight)

    if needs_input_grad[1]:
        selected_grad_weight = selected_grad_output.t().mm(input)
        grad_weight = torch.zeros_like(weight)
        grad_weight.index_copy_(0, idx, selected_grad_weight)

    if bias is not None and needs_input_grad[2]:
        selected_grad_bias = selected_grad_output.sum(0)
        grad_bias = torch.zeros_like(bias)
        grad_bias.index_copy_(0, idx, selected_grad_bias)

    return grad_input, grad_weight, grad_bias


def _top_r_backward(ctx, grad_output, correlated):
    input, weight, bias = ctx.saved_tensors
    r = ctx.r

    if r is None:
        return _linear_backward(
            input,
            weight,
            bias,
            grad_output,
            ctx.needs_input_grad,
            module_name=ctx.module_name,
        )

    if correlated:
        grad_output = grad_output.clamp(min=-_GRAD_CLAMP, max=_GRAD_CLAMP)

    out_dim = grad_output.shape[1]
    r = resolve_rank(r, out_dim)
    if r == out_dim:
        return _linear_backward(
            input,
            weight,
            bias,
            grad_output,
            ctx.needs_input_grad,
            module_name=ctx.module_name,
        )

    scores = importance_scores(grad_output, ctx.score_type)
    p_star = p_star_from_scores(scores, r)
    idx, scales = sample_indices_and_scales(p_star, r, correlated)

    grad_input, grad_weight, grad_bias = _indexed_top_r_backward(
        input,
        weight,
        bias,
        grad_output,
        idx,
        scales,
        ctx.needs_input_grad,
        module_name=ctx.module_name,
    )

    return grad_input, grad_weight, grad_bias, None, None, None


class IndepTopRLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(input, weight, bias, r, score_type, module_name):
        return linear_forward(input, weight, bias)

    @staticmethod
    def setup_context(ctx, inputs, output):
        input, weight, bias, r, score_type, module_name = inputs
        ctx.r = r
        ctx.score_type = score_type
        ctx.module_name = module_name
        ctx.save_for_backward(input, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        return _top_r_backward(ctx, grad_output, correlated=False)


class IndepTopRLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, *, r, score_type):
        super().__init__(in_features, out_features, bias)
        self.r = r
        self.score_type = score_type

    def forward(self, input):
        return IndepTopRLinearFunction.apply(
            input,
            self.weight,
            self.bias,
            self.r,
            self.score_type,
            getattr(self, "_fa_linear_module_name", self.__class__.__name__),
        )

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, r={self.r}, score_type={self.score_type}"
        )


class CorrTopRLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(input, weight, bias, r, score_type, module_name):
        return linear_forward(input, weight, bias)

    @staticmethod
    def setup_context(ctx, inputs, output):
        input, weight, bias, r, score_type, module_name = inputs
        ctx.r = r
        ctx.score_type = score_type
        ctx.module_name = module_name
        ctx.save_for_backward(input, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        return _top_r_backward(ctx, grad_output, correlated=True)


class CorrTopRLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, *, r, score_type):
        super().__init__(in_features, out_features, bias)
        self.r = r
        self.score_type = score_type

    def forward(self, input):
        return CorrTopRLinearFunction.apply(
            input,
            self.weight,
            self.bias,
            self.r,
            self.score_type,
            getattr(self, "_fa_linear_module_name", self.__class__.__name__),
        )

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, r={self.r}, score_type={self.score_type}"
        )
