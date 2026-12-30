import torch
import torch.nn as nn


class EWSparseJacLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(input, weight, bias, p):
        # Standard linear forward
        output = input.mm(weight.t())
        if bias is not None:
            output = output + bias.unsqueeze(0).expand_as(output)
        return output

    @staticmethod
    def setup_context(ctx, inputs, output):
        input, weight, bias, p = inputs
        ctx.p = p
        ctx.save_for_backward(input, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        input, weight, bias = ctx.saved_tensors
        p = ctx.p

        grad_input = grad_weight = grad_bias = None

        # ----------------------------------------------------------
        # No sparsification → normal backward
        # ----------------------------------------------------------
        if p is None or p == 1.0:
            if ctx.needs_input_grad[0]:
                grad_input = grad_output.mm(weight)
            if ctx.needs_input_grad[1]:
                grad_weight = grad_output.t().mm(input)
            if bias is not None and ctx.needs_input_grad[2]:
                grad_bias = grad_output.sum(0)
            return grad_input, grad_weight, grad_bias, None

        # ----------------------------------------------------------
        # Element-wise Bernoulli(p) sparsification
        # on both W (for grad_input) and X (for grad_weight)
        # ----------------------------------------------------------
        eps = 1e-8

        # ---- Sparsify J_x using mask on weight ----
        if ctx.needs_input_grad[0]:
            weight_mask = torch.empty_like(weight).bernoulli_(p)
            sparse_weight = weight * weight_mask
            grad_input = grad_output.mm(sparse_weight) * (1.0 / (p + eps))

        # ---- Sparsify J_w using mask on input ----
        if ctx.needs_input_grad[1]:
            input_mask = torch.empty_like(input).bernoulli_(p)
            sparse_input = input * input_mask
            grad_weight = grad_output.t().mm(sparse_input) * (1.0 / (p + eps))

        # ---- Bias term is unaffected ----
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = grad_output.sum(0)

        return grad_input, grad_weight, grad_bias, None


class EWSparseJacLinear(nn.Linear):
    """
    Element-wise sparsification of the Jacobians:

    - J_x   (gradient w.r.t input)   → Bernoulli(p) mask on W
    - J_w   (gradient w.r.t weights) → Bernoulli(p) mask on X

    p in (0,1]: keep probability for every element in Jacobians.
    """
    def __init__(self, in_features, out_features, p, bias=True):
        super().__init__(in_features, out_features, bias)
        self.p = p

    def forward(self, input):
        return EWSparseJacLinearFunction.apply(
            input, self.weight, self.bias, self.p
        )

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, p={self.p}")
