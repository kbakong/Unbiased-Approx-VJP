import torch
import torch.nn as nn

class UniformIndependentSketchingLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(input, weight, bias, p):
        output = input.mm(weight.t())
        if bias is not None:
            output += bias.unsqueeze(0).expand_as(output)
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

        if p is None or p == 1.0:
            if ctx.needs_input_grad[0]:
                grad_input = grad_output.mm(weight)
            if ctx.needs_input_grad[1]:
                grad_weight = grad_output.t().mm(input)
            if bias is not None and ctx.needs_input_grad[2]:
                grad_bias = grad_output.sum(0)

            return grad_input, grad_weight, grad_bias, None

        else:
            _, m = grad_output.size()
            scaling = grad_output.new_empty(m).bernoulli_(p).mul_(1.0 / p)
            sparse_grad_output = grad_output * scaling.unsqueeze(0)

            if ctx.needs_input_grad[0]:
                grad_input = sparse_grad_output.mm(weight)
            if ctx.needs_input_grad[1]:
                grad_weight = sparse_grad_output.t().mm(input)
            if bias is not None and ctx.needs_input_grad[2]:
                grad_bias = sparse_grad_output.sum(0)

            return grad_input, grad_weight, grad_bias, None

class UniformIndependentSketchingLinear(nn.Linear):
    """
    Column-wise sparsification of grad_output (i.e. certain features are dropped) during backpropagation.
    """
    def __init__(self, in_features, out_features, p, bias=True):
        super().__init__(in_features, out_features, bias)
        self.p = p

    def forward(self, input):
        return UniformIndependentSketchingLinearFunction.apply(
            input, self.weight, self.bias, self.p
        )

    def extra_repr(self):
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, p={self.p}'


# Compatibility aliases for checkpoints or external code using the old typo.
UniformIndependantSketchingLinearFunction = UniformIndependentSketchingLinearFunction
UniformIndependantSketchingLinear = UniformIndependentSketchingLinear
