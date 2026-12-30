import torch
import torch.nn as nn
from uavjp.sketching.weight_proxies import IndepTopRLinear, CorrTopRLinear
from uavjp.sketching.elementwise_masking import EWSparseJacLinear
from uavjp.sketching.sample_masking import PartialParticipationLinear
from uavjp.sketching.column_masking import UniformIndependentSketchingLinear
from uavjp.sketching.rank_constraint_sketching import OptimalSketchingSecMomLinear, CorrOptimalSketchingSecMomLinear
from uavjp.sketching.diagonal_sketching import OptimalDiagonalSketchingSecMomLinear, CorrOptimalDiagonalSketchingSecMomLinear


class GenericMLP(nn.Module):
    """
    Generic MLP with sketching/sparsification layers.

    Args:
        layer_class: linear layer class
        r_list: list of per-layer parameters (always passed as r_list)
        layer_kwargs: extra arguments for the layer_class
        hidden_dims: list of hidden layer widths
        input_dim: input size
        output_dim: output size
    """

    def __init__(
        self,
        layer_class,
        r_list,
        layer_kwargs=None,
        hidden_dims=None,
        input_dim=784,
        output_dim=10,
    ):
        super().__init__()

        if layer_kwargs is None:
            layer_kwargs = {}
        if hidden_dims is None:
            hidden_dims = [64, 64, 64]

        self.flatten = nn.Flatten()

        dims = [input_dim] + hidden_dims + [output_dim]
        layers = []

        for i in range(len(dims) - 1):
            layer_args = {
                "in_features": dims[i],
                "out_features": dims[i + 1],
                **layer_kwargs,
            }

            # Inject r_value if available
            if i < len(r_list):
                layer_args.update(self._get_layer_param(layer_class, r_list[i]))

            layers.append(layer_class(**layer_args))

        self.layers = nn.ModuleList(layers)

    def _get_layer_param(self, layer_class, r_value):
        """
        Map r_value → correct keyword argument for this layer type.
        """

        # ------------------------------------------
        # Layers that expect a probability p
        # ------------------------------------------
        if layer_class is EWSparseJacLinear:
            return {"p": r_value}

        if layer_class is PartialParticipationLinear:
            return {"p": r_value}

        if layer_class is UniformIndependentSketchingLinear:
            return {"p": r_value}

        # ------------------------------------------
        # Layers that expect a rank r
        # ------------------------------------------
        if layer_class is IndepTopRLinear:
            return {"r": r_value}

        if layer_class is CorrTopRLinear:
            return {"r": r_value}

        if layer_class is OptimalSketchingSecMomLinear:
            return {"r": r_value}

        if layer_class is CorrOptimalSketchingSecMomLinear:
            return {"r": r_value}

        if layer_class is OptimalDiagonalSketchingSecMomLinear:
            return {"r": r_value}

        if layer_class is CorrOptimalDiagonalSketchingSecMomLinear:
            return {"r": r_value}

        return {}

    def forward(self, x):
        x = self.flatten(x)
        for layer in self.layers[:-1]:
            x = torch.relu(layer(x))
        return self.layers[-1](x)


# ---------------------------------------------------------------------
# Convenience MLP wrappers
# ---------------------------------------------------------------------

class EWSparseJacMLP(GenericMLP):
    """Element-wise Jacobian sparsification (p passed as r_list)."""
    def __init__(self, r_list, **kwargs):
        super().__init__(EWSparseJacLinear, r_list, layer_kwargs=None, **kwargs)


class PartialParticipationMLP(GenericMLP):
    """Row-wise sample dropping (p passed as r_list)."""
    def __init__(self, r_list, **kwargs):
        super().__init__(PartialParticipationLinear, r_list, layer_kwargs=None, **kwargs)


class UniformIndepSketchMLP(GenericMLP):
    """Uniform independent Bernoulli(p) sketch (p passed as r_list)."""
    def __init__(self, r_list, **kwargs):
        super().__init__(UniformIndependentSketchingLinear, r_list, layer_kwargs=None, **kwargs)


class IndepTopRMLP(GenericMLP):
    """Independent Bernoulli top-r."""
    def __init__(self, r_list, score_type, **kwargs):
        super().__init__(IndepTopRLinear, r_list, layer_kwargs={"score_type": score_type}, **kwargs)


class CorrTopRMLP(GenericMLP):
    """Correlated/systematic top-r."""
    def __init__(self, r_list, score_type, **kwargs):
        super().__init__(CorrTopRLinear, r_list, layer_kwargs={"score_type": score_type}, **kwargs)


class OptimalSketchingSecMomMLP(GenericMLP):
    """Optimal sketch using second moments."""
    def __init__(self, r_list, **kwargs):
        super().__init__(OptimalSketchingSecMomLinear, r_list, layer_kwargs=None, **kwargs)


class CorrOptimalSketchingSecMomMLP(GenericMLP):
    """Correlated optimal sketch using second moments."""
    def __init__(self, r_list, **kwargs):
        super().__init__(CorrOptimalSketchingSecMomLinear, r_list, layer_kwargs=None, **kwargs)


class OptimalDiagonalSketchingSecMomMLP(GenericMLP):
    """Diagonal OSMS using second moments (Corollary 3)."""
    def __init__(self, r_list, **kwargs):
        super().__init__(OptimalDiagonalSketchingSecMomLinear, r_list, layer_kwargs=None, **kwargs)


class CorrOptimalDiagonalSketchingSecMomMLP(GenericMLP):
    """Correlated Diagonal OSMS using second moments (Corollary 4.4)."""
    def __init__(self, r_list, **kwargs):
        super().__init__(CorrOptimalDiagonalSketchingSecMomLinear, r_list, layer_kwargs=None, **kwargs)
