#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# PyTorch → MLX weight conversion for SpatialDinov2.
#
# Strategy:
#   1. Read the wrapper config (dino_layer_idxs, dino_use_cls/registers, learnable
#      sub-config, dino_normalize_concat_tokens, ...) directly from the torch
#      SpatialDinov2 instance.
#   2. Read the inner DINOv2 backbone architecture (embed_dim, num_blocks, ...)
#      from torch_model.dinov2_model.model.
#   3. Construct an MLXSpatialDinov2 for the target patch grid.
#   4. Reuse convert_dino._convert_state_dict for the inner backbone, prefixed
#      with ``dinov2_model.model.`` so the keys land in the right place. Then
#      append the wrapper-level keys (learnable_model Conv2d transpose,
#      layernorms, learnable_paddings).
#
# The patch-center ray branch (append_patch_center_plucker / _pinhole) is
# parameter-free, so it adds no state-dict keys — but it does widen
# ``learnable_paddings``, so the flags must be forwarded to the MLX constructor.

import typing as T

import mlx.core as mx

import torch

from lito.mlx.convert_dino import _convert_state_dict as _convert_dino_backbone_state_dict, torch_to_mx
from lito.mlx.models.spatial_dino import MLXSpatialDinov2
from lito.models.dino import SpatialDinov2


def _input_types_to_in_channels(input_types: T.Sequence[str]) -> int:
    """Compute Conv2d in_channels from the list of learnable input types.

    Args:
        input_types: Sequence of ``"rgb"`` (3) / ``"alpha"`` (1) /
            ``"xyz_w"`` (3) / ``"plucker"`` (6).

    Returns:
        Sum of channels over the listed types.
    """
    total = 0
    for it in input_types:
        if it == "rgb":
            total += 3
        elif it == "alpha":
            total += 1
        elif it == "xyz_w":
            total += 3
        elif it == "plucker":
            total += 6
        else:
            raise NotImplementedError(it)
    return total


def _convert_spatial_dino_state_dict(
    torch_model: SpatialDinov2,
    target_ph: int,
    target_pw: int,
) -> T.List[T.Tuple[str, mx.array]]:
    """Translate a torch SpatialDinov2 state_dict to MLX (name, array) pairs.

    Reuses ``convert_dino._convert_state_dict`` for the backbone (prefixing
    each key with ``dinov2_model.model.``) and appends the wrapper-level
    parameters: ``learnable_model`` (Conv2d, NCHW→NHWC transpose),
    ``learnable_linear_layernorm``, ``learnable_paddings``, and
    ``learnable_joint_layernorm``.

    Args:
        torch_model: A torch ``SpatialDinov2``.
        target_ph: Patch grid height for the prebaked pos_embed.
        target_pw: Patch grid width for the prebaked pos_embed.

    Returns:
        List of ``(name, mx.array)`` weight pairs.
    """
    pairs: T.List[T.Tuple[str, mx.array]] = []

    # ---- Inner DINOv2 backbone ----
    backbone_pairs = _convert_dino_backbone_state_dict(
        torch_model.dinov2_model.model,
        target_ph=target_ph,
        target_pw=target_pw,
    )
    for name, arr in backbone_pairs:
        pairs.append((f"dinov2_model.model.{name}", arr))

    # ---- Wrapper-level: learnable Conv2d + optional layernorms + paddings ----
    sd = torch_model.state_dict()

    if torch_model.learnable_model is not None:
        # Conv2d kernel NCHW (out, in, kh, kw) → NHWC (out, kh, kw, in).
        lm_w = sd["learnable_model.weight"].permute(0, 2, 3, 1).contiguous()
        pairs.append(("learnable_model.weight", torch_to_mx(lm_w)))
        if "learnable_model.bias" in sd:
            pairs.append(("learnable_model.bias", torch_to_mx(sd["learnable_model.bias"])))

    if "learnable_linear_layernorm.weight" in sd:
        pairs.append(("learnable_linear_layernorm.weight", torch_to_mx(sd["learnable_linear_layernorm.weight"])))
        pairs.append(("learnable_linear_layernorm.bias", torch_to_mx(sd["learnable_linear_layernorm.bias"])))

    if "learnable_paddings" in sd:
        # Width is d_learn + ray channels (3 pinhole and/or 6 plucker). The MLX side
        # recomputes it from the same flags, so a mismatch here means the two
        # dim_out_feature accountings drifted apart — load_weights is strict and will say so.
        pairs.append(("learnable_paddings", torch_to_mx(sd["learnable_paddings"])))

    if "learnable_joint_layernorm.weight" in sd:
        pairs.append(("learnable_joint_layernorm.weight", torch_to_mx(sd["learnable_joint_layernorm.weight"])))
        pairs.append(("learnable_joint_layernorm.bias", torch_to_mx(sd["learnable_joint_layernorm.bias"])))

    # Sanity check: every wrapper-level key (everything outside dinov2_model.model.*)
    # must be remapped. The backbone is checked inside _convert_dino_backbone_state_dict.
    consumed_wrapper: T.Set[str] = set()
    for k in sd:
        if k.startswith("dinov2_model.model."):
            continue  # backbone — already validated in the inner converter
        if k.startswith("dinov2_model."):
            # Anything else under dinov2_model.* should be a no-param attribute (layer_idxs etc.) and not in state_dict.
            raise ValueError(f"unexpected dinov2_model wrapper key: {k}")
        consumed_wrapper.add(k)

    expected_wrapper = {
        "learnable_model.weight",
        "learnable_model.bias",
        "learnable_linear_layernorm.weight",
        "learnable_linear_layernorm.bias",
        "learnable_paddings",
        "learnable_joint_layernorm.weight",
        "learnable_joint_layernorm.bias",
    }
    leftover = consumed_wrapper - expected_wrapper
    if leftover:
        raise ValueError(f"SpatialDinov2 has unhandled wrapper keys (port may be incomplete): {sorted(leftover)}")

    return pairs


def build_mlx_spatial_dino(
    torch_model: SpatialDinov2,
    target_ph: int,
    target_pw: int,
) -> MLXSpatialDinov2:
    """Build an MLXSpatialDinov2 from a torch ``SpatialDinov2``.

    Reads architecture / config from the torch wrapper (and its inner DINOv2
    backbone), constructs the MLX equivalent, and loads converted weights.
    The positional embedding is prebaked for ``(target_ph, target_pw)`` —
    rebuild if the demo image size changes.

    Args:
        torch_model: A torch ``lito.models.dino.SpatialDinov2``.
        target_ph: Target patch grid height (= image_h / patch_size).
        target_pw: Target patch grid width (= image_w / patch_size).

    Returns:
        An ``MLXSpatialDinov2`` with all weights loaded.
    """
    # ---- Inner backbone architecture ----
    backbone = torch_model.dinov2_model.model
    embed_dim = backbone.embed_dim
    patch_size = backbone.patch_size
    num_heads = backbone.num_heads
    num_blocks = len(backbone.blocks)
    num_register_tokens = getattr(backbone, "num_register_tokens", 0)

    # mlp_ratio detected from fc1 (DINOv2 = 4.0).
    mlp_hidden = backbone.blocks[0].mlp.fc1.weight.shape[0]
    mlp_ratio = mlp_hidden / embed_dim

    # ---- Wrapper config ----
    dino_layer_idxs = torch_model.dinov2_model.layer_idxs
    dino_normalize_tokens = torch_model.dinov2_model.normalize
    dino_normalize_concat_tokens = torch_model.dino_normalize_concat_tokens
    dino_use_cls = torch_model.dino_use_cls
    dino_use_registers = torch_model.dino_use_registers

    learnable_model_type = torch_model.learnable_model_type
    learnable_model_first_transforms_rgb = torch_model.learnable_model_first_transforms_rgb
    learnable_add_joint_layernorm = torch_model.learnable_joint_layernorm is not None

    if learnable_model_type == "linear":
        input_types = list(torch_model.learnable_model_params["input_types"])
        learnable_in_channels = _input_types_to_in_channels(input_types)
        learnable_out_channels = torch_model.learnable_model.out_channels
        learnable_add_layer_norm = torch_model.learnable_linear_layernorm is not None
    elif learnable_model_type == "none":
        input_types = []
        learnable_in_channels = 0
        learnable_out_channels = 0
        learnable_add_layer_norm = False
    else:
        raise NotImplementedError(learnable_model_type)

    mlx_model = MLXSpatialDinov2(
        embed_dim=embed_dim,
        patch_size=patch_size,
        num_heads=num_heads,
        num_blocks=num_blocks,
        num_register_tokens=num_register_tokens,
        target_ph=target_ph,
        target_pw=target_pw,
        dino_layer_idxs=dino_layer_idxs,
        dino_normalize_tokens=dino_normalize_tokens,
        dino_normalize_concat_tokens=dino_normalize_concat_tokens,
        dino_use_cls=dino_use_cls,
        dino_use_registers=dino_use_registers,
        learnable_model_type=learnable_model_type,
        learnable_in_channels=learnable_in_channels,
        learnable_out_channels=learnable_out_channels,
        learnable_input_types=input_types,
        learnable_add_layer_norm=learnable_add_layer_norm,
        learnable_model_first_transforms_rgb=learnable_model_first_transforms_rgb,
        learnable_add_joint_layernorm=learnable_add_joint_layernorm,
        append_patch_center_plucker=torch_model.append_patch_center_plucker,
        append_patch_center_pinhole=torch_model.append_patch_center_pinhole,
        mlp_ratio=mlp_ratio,
    )

    pairs = _convert_spatial_dino_state_dict(torch_model, target_ph=target_ph, target_pw=target_pw)
    mlx_model.load_weights(pairs)
    mx.eval(mlx_model.parameters())
    return mlx_model
