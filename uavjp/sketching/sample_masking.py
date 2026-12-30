import torch
import torch.nn as nn


class PartialParticipationLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(input, weight, bias, p):
        # Standard linear forward; sparsification is only in backward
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
        # No sparsification: normal backward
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
        # Row-wise sparsification (partial participation)
        # ----------------------------------------------------------
        n, _ = grad_output.size()

        # One Bernoulli draw per sample (row)
        # mask_rows shape: (n,)
        mask_rows = grad_output.new_empty(n).bernoulli_(p)

        # Unbiased scaling: divide by p when kept
        sparse_grad_output = grad_output * mask_rows.view(n, 1) * (1.0 / p)

        if ctx.needs_input_grad[0]:
            grad_input = sparse_grad_output.mm(weight)
        if ctx.needs_input_grad[1]:
            grad_weight = sparse_grad_output.t().mm(input)
        if bias is not None and ctx.needs_input_grad[2]:
            grad_bias = sparse_grad_output.sum(0)

        return grad_input, grad_weight, grad_bias, None


class PartialParticipationLinear(nn.Linear):
    """
    Row-wise sparsification of grad_output during backpropagation.
    (This is equivalent to dropping certain samples in the batch
     with probability 1 - p, and rescaling the kept ones by 1/p.)
    """
    def __init__(self, in_features, out_features, p, bias=True):
        super().__init__(in_features, out_features, bias)
        self.p = p

    def forward(self, input):
        return PartialParticipationLinearFunction.apply(
            input, self.weight, self.bias, self.p
        )

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, p={self.p}")
