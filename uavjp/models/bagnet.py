import math
import torch
import torch.nn as nn
from torch.utils import model_zoo

# Approximate-VJP linear layers used by the generic BagNet implementation.
from uavjp.sketching.weight_proxies import IndepTopRLinear, CorrTopRLinear
from uavjp.sketching.elementwise_masking import EWSparseJacLinear
from uavjp.sketching.sample_masking import PartialParticipationLinear
from uavjp.sketching.column_masking import UniformIndependentSketchingLinear
from uavjp.sketching.rank_constraint_sketching import OptimalSketchingSecMomLinear, CorrOptimalSketchingSecMomLinear
from uavjp.sketching.diagonal_sketching import OptimalDiagonalSketchingSecMomLinear, CorrOptimalDiagonalSketchingSecMomLinear


# -----------------------------------------------------------------------------
# Pretrained BagNet weights (Brendel & Bethge)
# -----------------------------------------------------------------------------

model_urls = {
    "bagnet9": "https://bitbucket.org/wielandbrendel/bag-of-feature-pretrained-models/raw/249e8fa82c0913623a807d9d35eeab9da7dcc2a8/bagnet8-34f4ccd2.pth.tar",
    "bagnet17": "https://bitbucket.org/wielandbrendel/bag-of-feature-pretrained-models/raw/249e8fa82c0913623a807d9d35eeab9da7dcc2a8/bagnet16-105524de.pth.tar",
    "bagnet33": "https://bitbucket.org/wielandbrendel/bag-of-feature-pretrained-models/raw/249e8fa82c0913623a807d9d35eeab9da7dcc2a8/bagnet32-2ddd53ed.pth.tar",
}


# =============================================================================
# 1) PURE-CONV BASELINE BAGNET (unchanged)
# =============================================================================

class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, kernel_size=1):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=kernel_size, stride=stride, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            residual = self.downsample(x)

        # BagNet crops residual when shapes mismatch (due to valid padding)
        if residual.size(-1) != out.size(-1):
            diff = out.size(-1) - residual.size(-1)
            residual = residual[:, :, :-diff, :-diff]

        out += residual
        out = self.relu(out)
        return out


class BagNet(nn.Module):
    def __init__(
        self,
        block,
        layers,
        strides=(1, 2, 2, 2),
        kernel3=(0, 0, 0, 0),
        num_classes=1000,
        avg_pool=True,
    ):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(64, momentum=0.001)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(block, 64, layers[0], stride=strides[0], kernel3=kernel3[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=strides[1], kernel3=kernel3[1])
        self.layer3 = self._make_layer(block, 256, layers[2], stride=strides[2], kernel3=kernel3[2])
        self.layer4 = self._make_layer(block, 512, layers[3], stride=strides[3], kernel3=kernel3[3])
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        self.avg_pool = avg_pool

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1, kernel3=0):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        kernel = 1 if kernel3 == 0 else 3
        layers.append(block(self.inplanes, planes, stride, downsample, kernel_size=kernel))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            kernel = 1 if kernel3 <= i else 3
            layers.append(block(self.inplanes, planes, kernel_size=kernel))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv2(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        if self.avg_pool:
            x = nn.AvgPool2d(x.size()[2], stride=1)(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
        else:
            x = x.permute(0, 2, 3, 1)
            x = self.fc(x)
        return x


# =============================================================================
# 2) LINEARIZED 1x1 VIA ADAPTER(S)
# =============================================================================

class Linear1x1Adapter(nn.Module):
    """
    Adapter that applies any Linear-like layer across spatial positions.

    Expects:
      layer_class(in_features, out_features, bias=..., **layer_kwargs)
    """
    def __init__(self, in_channels, out_channels, stride=1, bias=False, *, layer_class, layer_kwargs=None):
        super().__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.layer_kwargs = {} if layer_kwargs is None else dict(layer_kwargs)
        self.linear = layer_class(in_channels, out_channels, bias=bias, **self.layer_kwargs)

    def forward(self, x):
        n, c_in, h, w = x.shape
        if self.stride != 1:
            x = x[:, :, :: self.stride, :: self.stride]
            n, c_in, h, w = x.shape

        x_flat = x.permute(0, 2, 3, 1).reshape(-1, c_in)
        y_flat = self.linear(x_flat)
        y = y_flat.view(n, h, w, -1).permute(0, 3, 1, 2)
        return y


class GenericBottleneck(nn.Module):
    """
    Bottleneck that uses Linear1x1Adapter for 1x1 convs and nn.Conv2d for 3x3.
    `make_1x1(in_c, out_c, stride, bias, override_kwargs)` should return a module.
    """
    expansion = 4

    def __init__(self, inplanes, planes, stride=1, downsample=None, kernel_size=1, *, make_1x1):
        super().__init__()
        self.conv1 = make_1x1(inplanes, planes, 1, False, {})
        self.bn1 = nn.BatchNorm2d(planes)

        if kernel_size == 1:
            self.conv2 = make_1x1(planes, planes, stride, False, {})
        else:
            self.conv2 = nn.Conv2d(planes, planes, kernel_size=kernel_size, stride=stride, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.conv3 = make_1x1(planes, planes * self.expansion, 1, False, {})
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            residual = self.downsample(x)

        if residual.size(-1) != out.size(-1):
            diff = out.size(-1) - residual.size(-1)
            residual = residual[:, :, :-diff, :-diff]

        out += residual
        out = self.relu(out)
        return out


# =============================================================================
# 3) GENERIC FACTORIZED BAGNET
# =============================================================================

class GenericBagNet(nn.Module):
    """
    Generic BagNet with 1x1 positions replaced by a Linear-like `layer_class`.

    Args:
        layer_class: the Linear-like layer used in 1x1 positions + final FC
        r_list: list of per-stage parameters, aligned with:
               [stem_conv1(1x1), layer1_1x1, layer2_1x1, layer3_1x1, layer4_1x1, fc]
               (named r_list consistently with the MLP model)
        layer_kwargs: extra arguments for the layer_class (common across stages)
        layers/strides/kernel3/num_classes/avg_pool: same as BagNet
    """
    def __init__(
        self,
        layer_class,
        r_list,
        layer_kwargs=None,
        *,
        layers=(3, 4, 6, 3),
        strides=(1, 2, 2, 2),
        kernel3=(0, 0, 0, 0),
        num_classes=1000,
        avg_pool=True,
    ):
        super().__init__()
        self.inplanes = 64
        self.layer_class = layer_class
        self.layer_kwargs = {} if layer_kwargs is None else dict(layer_kwargs)

        # Backward compat: allow r_list=None
        if r_list is None:
            r_list = [None] * 6
        self.r_list = list(r_list)
        if len(self.r_list) != 6:
            raise ValueError(f"r_list must have length 6, got {len(self.r_list)}")

        def get_param(r_value):
            """
            Map r_value -> correct keyword argument for this layer type.
            Mirrors the MLP model's per-layer parameter selection.
            """
            # Layers that expect a probability p
            if layer_class is EWSparseJacLinear:
                return {"p": r_value}
            if layer_class is PartialParticipationLinear:
                return {"p": r_value}
            if layer_class is UniformIndependentSketchingLinear:
                return {"p": r_value}

            # Layers that expect a rank r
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

        def make_1x1_factory(stage_index: int):
            stage_param = get_param(self.r_list[stage_index])
            base_kwargs = dict(self.layer_kwargs)

            def make_1x1(in_c, out_c, stride, bias, override_kwargs):
                merged = dict(base_kwargs)
                merged.update(stage_param)
                if override_kwargs:
                    merged.update(override_kwargs)
                return Linear1x1Adapter(
                    in_c, out_c,
                    stride=stride,
                    bias=bias,
                    layer_class=self.layer_class,
                    layer_kwargs=merged,
                )

            return make_1x1

        # Stem: 1x1 via adapter, then fixed 3x3 conv
        self.conv1 = Linear1x1Adapter(
            3, 64,
            stride=1,
            bias=False,
            layer_class=self.layer_class,
            layer_kwargs={**self.layer_kwargs, **get_param(self.r_list[0])},
        )
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(64, momentum=0.001)
        self.relu = nn.ReLU(inplace=True)

        # Residual stages
        self.layer1 = self._make_layer(
            GenericBottleneck, 64, layers[0], stride=strides[0], kernel3=kernel3[0],
            make_1x1=make_1x1_factory(1),
        )
        self.layer2 = self._make_layer(
            GenericBottleneck, 128, layers[1], stride=strides[1], kernel3=kernel3[1],
            make_1x1=make_1x1_factory(2),
        )
        self.layer3 = self._make_layer(
            GenericBottleneck, 256, layers[2], stride=strides[2], kernel3=kernel3[2],
            make_1x1=make_1x1_factory(3),
        )
        self.layer4 = self._make_layer(
            GenericBottleneck, 512, layers[3], stride=strides[3], kernel3=kernel3[3],
            make_1x1=make_1x1_factory(4),
        )

        # FC: also uses layer_class
        self.fc = layer_class(
            512 * GenericBottleneck.expansion,
            num_classes,
            bias=True,
            **self.layer_kwargs,
            **get_param(self.r_list[5]),
        )
        self.avg_pool = avg_pool

        # Init
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, Linear1x1Adapter):
                # initialize underlying Linear-like weight if it exists
                if hasattr(m.linear, "weight"):
                    n = 1 * 1 * m.out_channels
                    m.linear.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1, kernel3=0, *, make_1x1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                make_1x1(self.inplanes, planes * block.expansion, stride, False, {}),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        kernel = 1 if kernel3 == 0 else 3
        layers.append(block(self.inplanes, planes, stride, downsample, kernel_size=kernel, make_1x1=make_1x1))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            kernel = 1 if kernel3 <= i else 3
            layers.append(block(self.inplanes, planes, kernel_size=kernel, make_1x1=make_1x1))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv2(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        if self.avg_pool:
            x = nn.AvgPool2d(x.size()[2], stride=1)(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
        else:
            x = x.permute(0, 2, 3, 1)
            x = self.fc(x)
        return x


# =============================================================================
# 4) Convenience wrappers
# =============================================================================

class LinearBagNet(GenericBagNet):
    """Uses plain nn.Linear for 1x1 positions."""
    def __init__(self, r_list=None, **kwargs):
        super().__init__(nn.Linear, r_list, {}, **kwargs)


class EWSparseJacBagNet(GenericBagNet):
    """Element-wise Jacobian sparsification (p passed as r_list)."""
    def __init__(self, r_list, **kwargs):
        super().__init__(EWSparseJacLinear, r_list, layer_kwargs=None, **kwargs)


class PartialParticipationBagNet(GenericBagNet):
    """Row-wise sample dropping (p passed as r_list)."""
    def __init__(self, r_list, **kwargs):
        super().__init__(PartialParticipationLinear, r_list, layer_kwargs=None, **kwargs)


class UniformIndepSketchBagNet(GenericBagNet):
    """Uniform independent Bernoulli(p) sketch (p passed as r_list)."""
    def __init__(self, r_list, **kwargs):
        super().__init__(UniformIndependentSketchingLinear, r_list, layer_kwargs=None, **kwargs)


class IndepTopRBagNet(GenericBagNet):
    """Independent Bernoulli top-r."""
    def __init__(self, r_list, score_type, **kwargs):
        super().__init__(IndepTopRLinear, r_list, layer_kwargs={"score_type": score_type}, **kwargs)


class CorrTopRBagNet(GenericBagNet):
    """Correlated/systematic top-r."""
    def __init__(self, r_list, score_type, **kwargs):
        super().__init__(CorrTopRLinear, r_list, layer_kwargs={"score_type": score_type}, **kwargs)


class OptimalSketchingSecMomBagNet(GenericBagNet):
    """OSMS with second-moment-based optimal sketch."""
    def __init__(self, r_list, **kwargs):
        super().__init__(OptimalSketchingSecMomLinear, r_list, layer_kwargs=None, **kwargs)


class CorrOptimalSketchingSecMomBagNet(GenericBagNet):
    """Correlated/systematic OSMS with second-moment-based optimal sketch."""
    def __init__(self, r_list, **kwargs):
        super().__init__(CorrOptimalSketchingSecMomLinear, r_list, layer_kwargs=None, **kwargs)


class OptimalDiagonalSketchingSecMomBagNet(GenericBagNet):
    """Diagonal OSMS with second-moment-based optimal sketch."""
    def __init__(self, r_list, **kwargs):
        super().__init__(OptimalDiagonalSketchingSecMomLinear, r_list, layer_kwargs=None, **kwargs)


class CorrOptimalDiagonalSketchingSecMomBagNet(GenericBagNet):
    """Correlated/systematic Diagonal OSMS with second-moment-based optimal sketch."""
    def __init__(self, r_list, **kwargs):
        super().__init__(CorrOptimalDiagonalSketchingSecMomLinear, r_list, layer_kwargs=None, **kwargs)


# =============================================================================
# 5) PRETRAINED WEIGHT TRANSFER (conv -> generic linear)
# =============================================================================

def convert_conv1x1_to_linear(conv_weight: torch.Tensor) -> torch.Tensor:
    """
    Convert Conv2d 1x1 weights (out_c, in_c, 1, 1) to Linear weights (out_c, in_c).
    """
    return conv_weight.squeeze(-1).squeeze(-1)


def _copy_bn(bn_src: nn.BatchNorm2d, bn_dst: nn.BatchNorm2d) -> None:
    bn_dst.weight.data.copy_(bn_src.weight.data)
    bn_dst.bias.data.copy_(bn_src.bias.data)
    bn_dst.running_mean.copy_(bn_src.running_mean)
    bn_dst.running_var.copy_(bn_src.running_var)


def _copy_linear_weight(dst_linear_like: nn.Module, weight_2d: torch.Tensor) -> None:
    """
    Try to copy into a Linear-like module. We assume a `.weight` parameter exists.
    """
    if not hasattr(dst_linear_like, "weight"):
        raise AttributeError(f"Target layer {type(dst_linear_like)} has no attribute 'weight'")
    dst_linear_like.weight.data.copy_(weight_2d)


def _copy_block_weights_conv_to_generic(src_block: Bottleneck, dst_block: GenericBottleneck) -> None:
    # conv1
    _copy_linear_weight(dst_block.conv1.linear, convert_conv1x1_to_linear(src_block.conv1.weight.data))
    _copy_bn(src_block.bn1, dst_block.bn1)

    # conv2
    if isinstance(dst_block.conv2, Linear1x1Adapter):
        _copy_linear_weight(dst_block.conv2.linear, convert_conv1x1_to_linear(src_block.conv2.weight.data))
    else:
        dst_block.conv2.weight.data.copy_(src_block.conv2.weight.data)
    _copy_bn(src_block.bn2, dst_block.bn2)

    # conv3
    _copy_linear_weight(dst_block.conv3.linear, convert_conv1x1_to_linear(src_block.conv3.weight.data))
    _copy_bn(src_block.bn3, dst_block.bn3)

    # downsample
    if src_block.downsample is not None and dst_block.downsample is not None:
        conv_ds_src = src_block.downsample[0]
        conv_ds_dst = dst_block.downsample[0]
        if isinstance(conv_ds_dst, Linear1x1Adapter):
            _copy_linear_weight(conv_ds_dst.linear, convert_conv1x1_to_linear(conv_ds_src.weight.data))
        else:
            conv_ds_dst.weight.data.copy_(conv_ds_src.weight.data)
        _copy_bn(src_block.downsample[1], dst_block.downsample[1])


def transfer_weights(pretrained_model: BagNet, linear_model: GenericBagNet) -> None:
    # stem
    _copy_linear_weight(linear_model.conv1.linear, convert_conv1x1_to_linear(pretrained_model.conv1.weight.data))
    linear_model.conv2.weight.data.copy_(pretrained_model.conv2.weight.data)
    _copy_bn(pretrained_model.bn1, linear_model.bn1)

    # residual layers
    for layer_name in ["layer1", "layer2", "layer3", "layer4"]:
        src_seq = getattr(pretrained_model, layer_name)
        dst_seq = getattr(linear_model, layer_name)
        for block_src, block_dst in zip(src_seq, dst_seq):
            _copy_block_weights_conv_to_generic(block_src, block_dst)

    # fc
    if hasattr(linear_model.fc, "weight"):
        linear_model.fc.weight.data.copy_(pretrained_model.fc.weight.data)
    if hasattr(linear_model.fc, "bias") and linear_model.fc.bias is not None:
        linear_model.fc.bias.data.copy_(pretrained_model.fc.bias.data)


# =============================================================================
# 6) FACTORY FUNCTIONS (BagNet-17 + linearized variants)
# =============================================================================

def bagnet17(pretrained: bool = False, strides=(2, 2, 2, 1), **kwargs) -> BagNet:
    """Constructs a BagNet-17 model (pure conv)."""
    model = BagNet(
        Bottleneck,
        [3, 4, 6, 3],
        strides=strides,
        kernel3=(1, 1, 1, 0),
        **kwargs,
    )
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls["bagnet17"]))
    return model


def _make_linear_bagnet17(
    model_type,
    *,
    pretrained,
    strides,
    r_list,
    variant_kwargs=None,
    **kwargs,
):
    """Build a linearized BagNet-17 variant and optionally transfer weights."""
    model = model_type(
        r_list=[None] * 6 if r_list is None else r_list,
        layers=(3, 4, 6, 3),
        strides=strides,
        kernel3=(1, 1, 1, 0),
        **(variant_kwargs or {}),
        **kwargs,
    )
    if pretrained:
        pretrained_model = bagnet17(pretrained=True, strides=strides, **kwargs)
        transfer_weights(pretrained_model, model)
    return model


def linear_bagnet17(
    pretrained: bool = False,
    strides=(2, 2, 2, 1),
    r_list=None,
    **kwargs,
) -> LinearBagNet:
    """BagNet-17 with Linear-based 1x1 positions (no sparsification)."""
    return _make_linear_bagnet17(
        LinearBagNet,
        pretrained=pretrained,
        strides=strides,
        r_list=r_list,
        **kwargs,
    )


def ew_sparse_jac_linear_bagnet17(
    pretrained: bool = False,
    strides=(2, 2, 2, 1),
    r_list=None,
    **kwargs,
) -> EWSparseJacBagNet:
    """BagNet-17 with element-wise Jacobian sparsification in 1x1 layers."""
    return _make_linear_bagnet17(
        EWSparseJacBagNet,
        pretrained=pretrained,
        strides=strides,
        r_list=r_list,
        **kwargs,
    )


def partial_participation_linear_bagnet17(
    pretrained: bool = False,
    strides=(2, 2, 2, 1),
    r_list=None,
    **kwargs,
) -> PartialParticipationBagNet:
    """BagNet-17 with PartialParticipationLinear in 1x1 (p passed in r_list)."""
    return _make_linear_bagnet17(
        PartialParticipationBagNet,
        pretrained=pretrained,
        strides=strides,
        r_list=r_list,
        **kwargs,
    )


def uniform_indep_sketch_linear_bagnet17(
    pretrained: bool = False,
    strides=(2, 2, 2, 1),
    r_list=None,
    **kwargs,
) -> UniformIndepSketchBagNet:
    """BagNet-17 with UniformIndependentSketchingLinear in 1x1 (p passed in r_list)."""
    return _make_linear_bagnet17(
        UniformIndepSketchBagNet,
        pretrained=pretrained,
        strides=strides,
        r_list=r_list,
        **kwargs,
    )


def indep_top_r_linear_bagnet17(
    pretrained: bool = False,
    strides=(2, 2, 2, 1),
    r_list=None,
    *,
    score_type,
    **kwargs,
) -> IndepTopRBagNet:
    """BagNet-17 with IndepTopRLinear in 1x1 (r passed in r_list)."""
    return _make_linear_bagnet17(
        IndepTopRBagNet,
        pretrained=pretrained,
        strides=strides,
        r_list=r_list,
        variant_kwargs={"score_type": score_type},
        **kwargs,
    )


def corr_top_r_linear_bagnet17(
    pretrained: bool = False,
    strides=(2, 2, 2, 1),
    r_list=None,
    *,
    score_type,
    **kwargs,
) -> CorrTopRBagNet:
    """BagNet-17 with CorrTopRLinear in 1x1 (r passed in r_list)."""
    return _make_linear_bagnet17(
        CorrTopRBagNet,
        pretrained=pretrained,
        strides=strides,
        r_list=r_list,
        variant_kwargs={"score_type": score_type},
        **kwargs,
    )


def optimal_sketching_sec_mom_linear_bagnet17(
    pretrained: bool = False,
    strides=(2, 2, 2, 1),
    r_list=None,
    **kwargs,
) -> OptimalSketchingSecMomBagNet:
    """BagNet-17 with OptimalSketchingSecMomLinear in 1x1 (r passed in r_list)."""
    return _make_linear_bagnet17(
        OptimalSketchingSecMomBagNet,
        pretrained=pretrained,
        strides=strides,
        r_list=r_list,
        **kwargs,
    )


def corr_optimal_sketching_sec_mom_linear_bagnet17(
    pretrained: bool = False,
    strides=(2, 2, 2, 1),
    r_list=None,
    **kwargs,
) -> CorrOptimalSketchingSecMomBagNet:
    """BagNet-17 with CorrOptimalSketchingSecMomLinear in 1x1 (r passed in r_list)."""
    return _make_linear_bagnet17(
        CorrOptimalSketchingSecMomBagNet,
        pretrained=pretrained,
        strides=strides,
        r_list=r_list,
        **kwargs,
    )


def optimal_diagonal_sketching_sec_mom_linear_bagnet17(
    pretrained: bool = False,
    strides=(2, 2, 2, 1),
    r_list=None,
    **kwargs,
) -> OptimalDiagonalSketchingSecMomBagNet:
    """BagNet-17 with second-moment diagonal sketching in 1x1 layers."""
    return _make_linear_bagnet17(
        OptimalDiagonalSketchingSecMomBagNet,
        pretrained=pretrained,
        strides=strides,
        r_list=r_list,
        **kwargs,
    )


def corr_optimal_diagonal_sketching_sec_mom_linear_bagnet17(
    pretrained: bool = False,
    strides=(2, 2, 2, 1),
    r_list=None,
    **kwargs,
) -> CorrOptimalDiagonalSketchingSecMomBagNet:
    """BagNet-17 with correlated second-moment diagonal sketching."""
    return _make_linear_bagnet17(
        CorrOptimalDiagonalSketchingSecMomBagNet,
        pretrained=pretrained,
        strides=strides,
        r_list=r_list,
        **kwargs,
    )
