import torch
import torch.nn as nn
from uavjp.strategies.budget_allocation import resolve_block_r_values

from uavjp.sketching.weight_proxies import IndepTopRLinear, CorrTopRLinear
from uavjp.sketching.elementwise_masking import EWSparseJacLinear
from uavjp.sketching.sample_masking import PartialParticipationLinear

# Extended methods provided by the sketching package.
from uavjp.sketching.column_masking import UniformIndependentSketchingLinear

from uavjp.sketching.rank_constraint_sketching import OptimalSketchingSecMomLinear, CorrOptimalSketchingSecMomLinear
from uavjp.sketching.diagonal_sketching import OptimalDiagonalSketchingSecMomLinear, CorrOptimalDiagonalSketchingSecMomLinear


def mark_fa_linear_module(module, method, r_value):
    module._fa_linear = True
    module._fa_linear_method = method
    module._fa_linear_r_value = r_value
    return module


# ==========================================================
# Patch embedding for CIFAR-10 (32x32)
# ==========================================================
class PatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=256):
        super().__init__()
        assert img_size % patch_size == 0, "Image dimensions must be divisible by patch size."
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x):
        # x: [B, C, H, W]
        x = self.proj(x)      # [B, D, H', W']
        x = x.flatten(2)      # [B, D, N]
        x = x.transpose(1, 2) # [B, N, D]
        return x


# ==========================================================
# Helper: build a linear layer with the right FA type
# (mimics _get_layer_param logic from GenericMLP)
# ==========================================================
def build_fa_linear(
    method: str,
    in_features: int,
    out_features: int,
    r_value: float,
    score_type: str = "l2",
    *,
    # Backward compatibility with the previous `norm_type` argument.
    norm_type: str | None = None,
    bias: bool = True,
):
    """
    method:
        - "dense"
        - "ew_sparse_jac"
        - "partial_participation"
        - "uniform_indep"
        - "indep_top_r"
        - "corr_top_r"
        - "optimal_sketching_sec_mom"
        - "corr_optimal_sketching_sec_mom"
        - "optimal_diagonal_sketching_sec_mom"
        - "corr_optimal_diagonal_sketching_sec_mom"

    r_value is interpreted as:
        * p for probability-based layers (EWSparseJac, PartialParticipation, UniformIndep)
        * r for rank-based layers (TopR, Optimal, OptimalDiagonal, and *_sec_mom variants)
        * ignored for "dense".
    """
    # Backward-compat: prefer explicit score_type; fall back to norm_type if provided.
    if norm_type is not None and score_type == "l2":
        score_type = norm_type

    base_kwargs = {
        "in_features": in_features,
        "out_features": out_features,
        "bias": bias,
    }

    def finalize(module):
        return mark_fa_linear_module(module, method=method, r_value=r_value)

    if method == "dense":
        return finalize(nn.Linear(**base_kwargs))

    # Probability-based layers: expect p
    if method == "ew_sparse_jac":
        return finalize(EWSparseJacLinear(**base_kwargs, p=r_value))

    if method == "partial_participation":
        return finalize(PartialParticipationLinear(**base_kwargs, p=r_value))

    if method == "uniform_indep":
        return finalize(UniformIndependentSketchingLinear(**base_kwargs, p=r_value))

    # Rank-based layers: expect r
    if method == "indep_top_r":
        return finalize(
            IndepTopRLinear(**base_kwargs, r=r_value, score_type=score_type)
        )

    if method == "corr_top_r":
        return finalize(
            CorrTopRLinear(**base_kwargs, r=r_value, score_type=score_type)
        )

    if method == "optimal_sketching_sec_mom":
        return finalize(OptimalSketchingSecMomLinear(**base_kwargs, r=r_value))

    if method == "corr_optimal_sketching_sec_mom":
        return finalize(CorrOptimalSketchingSecMomLinear(**base_kwargs, r=r_value))

    if method == "optimal_diagonal_sketching_sec_mom":
        return finalize(
            OptimalDiagonalSketchingSecMomLinear(**base_kwargs, r=r_value)
        )

    if method == "corr_optimal_diagonal_sketching_sec_mom":
        return finalize(
            CorrOptimalDiagonalSketchingSecMomLinear(**base_kwargs, r=r_value)
        )

    raise ValueError(f"Unknown method: {method}")


# ==========================================================
# MLP block inside Transformer, using the FA linear builder
# ==========================================================
class FAMLP(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float,
        method: str,
        r_value: float,
        score_type: str = "l2",
        *,
        # Backward-compat
        norm_type: str | None = None,
    ):
        super().__init__()
        self.method = method
        self.r_value = r_value
        self.score_type = score_type if norm_type is None else norm_type

        self.fc1 = build_fa_linear(
            method,
            in_features=dim,
            out_features=hidden_dim,
            r_value=r_value,
            score_type=score_type,
            norm_type=norm_type,
            bias=True,
        )
        self.fc2 = build_fa_linear(
            method,
            in_features=hidden_dim,
            out_features=dim,
            r_value=r_value,
            score_type=score_type,
            norm_type=norm_type,
            bias=True,
        )

        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: [B, N, D] (from the Transformer block)
        All FA linear layers expect [batch, dim], so we reshape.
        """
        if x.dim() == 3:
            B, N, D = x.shape
            x = x.reshape(B * N, D)          # -> [B*N, D]

            x = self.fc1(x)
            x = self.act(x)
            x = self.dropout(x)
            x = self.fc2(x)
            x = self.dropout(x)

            x = x.reshape(B, N, -1)          # -> [B, N, D]
            return x

        # Fallback for 2D inputs if ever used outside ViT
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


# ==========================================================
# Transformer block with FA-MLP
# ==========================================================
class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_hidden_dim: int,
        dropout: float,
        method: str,
        r_value: float,
        score_type: str = "l2",
        attention_dropout: float | None = None,
        drop_mlp_residual: bool = True,
        *,
        # Backward-compat
        norm_type: str | None = None,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        if attention_dropout is None:
            attention_dropout = dropout
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=attention_dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = FAMLP(
            dim=dim,
            hidden_dim=mlp_hidden_dim,
            dropout=dropout,
            method=method,
            r_value=r_value,
            score_type=score_type,
            norm_type=norm_type,
        )
        self.attn_output_dropout = nn.Dropout(dropout)
        self.drop_mlp_residual = drop_mlp_residual
        self.mlp_residual_dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Self-attention block
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(
            x_norm,
            x_norm,
            x_norm,
            need_weights=False,
        )
        x = x + self.attn_output_dropout(attn_out)

        # MLP block
        x_norm = self.norm2(x)
        mlp_out = self.mlp(x_norm)
        if self.drop_mlp_residual:
            mlp_out = self.mlp_residual_dropout(mlp_out)
        x = x + mlp_out

        return x


# ==========================================================
# ViT backbone with FA MLP blocks
# ==========================================================
class SimpleVIT_FA(nn.Module):
    def __init__(
        self,
        img_size=32,
        patch_size=4,
        in_channels=3,
        num_classes=10,
        embed_dim=256,
        depth=8,
        num_heads=4,
        mlp_dim=1024,
        dropout=0.1,
        method="dense",
        r_value=0.5,
        score_type="l2",
        attention_dropout: float | None = None,
        positional_dropout: float | None = None,
        drop_mlp_residual: bool = True,
        *,
        # Backward-compat
        norm_type: str | None = None,
    ):
        super().__init__()
        block_r_values = resolve_block_r_values(r_value, depth)

        self.patch_embed = PatchEmbedding(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        if positional_dropout is None:
            positional_dropout = dropout
        self.pos_drop = nn.Dropout(positional_dropout)
        self.r_value = r_value
        self.block_r_values = block_r_values

        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_hidden_dim=mlp_dim,
                dropout=dropout,
                method=method,
                r_value=block_r_values[block_index],
                score_type=score_type,
                attention_dropout=attention_dropout,
                drop_mlp_residual=drop_mlp_residual,
                norm_type=norm_type,
            )
            for block_index in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.head.weight)
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    def forward(self, x):
        B = x.size(0)
        x = self.patch_embed(x)  # [B, N, D]

        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, D]
        x = torch.cat((cls_tokens, x), dim=1)          # [B, 1+N, D]
        x = x + self.pos_embed[:, : x.size(1), :]
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x[:, 0])  # CLS token
        logits = self.head(x)
        return logits


def vit_b32_imagenet(method="dense", r_value=1.0, *, score_type="l1", num_classes=1000, img_size=224, dropout=0.1):
    """ViT-B/32 used for the ImageNet experiments (trained from scratch)."""
    model = SimpleVIT_FA(
        img_size=img_size, patch_size=32, in_channels=3, num_classes=num_classes,
        embed_dim=768, depth=12, num_heads=12, mlp_dim=3072,
        dropout=dropout, attention_dropout=0.0, positional_dropout=dropout,
        drop_mlp_residual=False, method=method, r_value=r_value, score_type=score_type,
    )
    model.head = nn.Sequential(nn.Linear(768, 768), nn.Tanh(), nn.Linear(768, num_classes))
    return model
