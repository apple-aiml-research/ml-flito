#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# PyTorch → MLX weight conversion for DINOv2 ViT (with optional register tokens).
#
# Strategy:
#   1. Read architecture (embed_dim, patch_size, num_heads, num_blocks,
#      num_register_tokens, interpolate_offset/antialias) from the torch model.
#   2. Construct an MLX MLXDinoViT for the *target* image grid (target_ph, target_pw).
#   3. Prebake pos_embed via torch's bicubic interpolation, frozen at that grid.
#      Verified byte-equivalent to upstream interpolate_pos_encoding.
#      *** If image size changes, rebuild the MLX model — the prebake is bound
#      to the (target_ph, target_pw) passed in here. ***
#   4. Translate state-dict keys and copy weights (with conv-kernel transpose).

import typing as T

import mlx.core as mx

import torch
import torch.nn.functional as F

from lito.mlx.models.dino import MLXDinoViT


def torch_to_mx(tensor: torch.Tensor) -> mx.array:
    """Convert a PyTorch tensor to an MLX array (fp32, on CPU memory).

    Args:
        tensor: PyTorch tensor (any device/dtype).

    Returns:
        MLX array in float32.
    """
    return mx.array(tensor.detach().cpu().float().numpy())


def prebake_pos_embed(
    pos_embed: torch.Tensor,
    target_ph: int,
    target_pw: int,
    interpolate_offset: float,
    interpolate_antialias: bool,
) -> torch.Tensor:
    """Bicubic-interpolate DINOv2's positional embedding for one (ph, pw).

    Replicates ``DinoVisionTransformer.interpolate_pos_encoding`` exactly. We
    verified byte-equivalence in the recon notebook (max abs diff = 0.000e+00)
    for the demo grid 37×37.

    *** This bake is bound to (target_ph, target_pw). If the demo image size
    changes, rebuild the MLX model so this is recomputed. ***

    Args:
        pos_embed: Torch ``pos_embed`` parameter. (1, 1 + N_native, d), where
            N_native = sqrt_n^2 (e.g. 37x37 = 1369 for the L/14+reg checkpoint).
            Note: pos_embed only covers ``[CLS, patches]`` — register slots get
            no positional embedding upstream.
        target_ph: Target patch grid height (image_h / patch_size).
        target_pw: Target patch grid width (image_w / patch_size).
        interpolate_offset: ``model.interpolate_offset``. When >0, scale_factor
            mode is used (with the historical kludge); when 0, size mode.
        interpolate_antialias: ``model.interpolate_antialias`` — passed straight
            through to ``F.interpolate``.

    Returns:
        Interpolated pos_embed. (1, 1 + target_ph * target_pw, d)
    """
    n_pe = pos_embed.shape[1]
    d = pos_embed.shape[2]
    n_patches_src = n_pe - 1  # CLS + patches; pos_embed has no register slots
    sqrt_n = int(round(n_patches_src**0.5))
    assert sqrt_n * sqrt_n == n_patches_src, (n_pe, n_patches_src)

    cls_pe = pos_embed[:, :1]  # (1, 1, d)
    patch_pe = pos_embed[:, 1:].reshape(1, sqrt_n, sqrt_n, d).permute(0, 3, 1, 2)  # (1, d, sqrt_n, sqrt_n)

    kwargs: T.Dict[str, T.Any] = {}
    if interpolate_offset:
        sx = float(target_pw + interpolate_offset) / sqrt_n
        sy = float(target_ph + interpolate_offset) / sqrt_n
        kwargs["scale_factor"] = (sx, sy)
    else:
        kwargs["size"] = (target_ph, target_pw)

    patch_pe = F.interpolate(
        patch_pe.float(),
        mode="bicubic",
        antialias=interpolate_antialias,
        **kwargs,
    ).to(pos_embed.dtype)
    assert patch_pe.shape[-2:] == (target_ph, target_pw), (patch_pe.shape, target_ph, target_pw)
    patch_pe = patch_pe.permute(0, 2, 3, 1).reshape(1, target_ph * target_pw, d)
    return torch.cat([cls_pe, patch_pe], dim=1)  # (1, 1 + ph*pw, d)


def _convert_state_dict(
    torch_model: torch.nn.Module,
    target_ph: int,
    target_pw: int,
) -> T.List[T.Tuple[str, mx.array]]:
    """Translate torch DINOv2 state_dict to MLX (name, array) pairs.

    Key remap rules:

    * ``patch_embed.proj.weight`` → ``patch_embed.proj.weight`` with NCHW→NHWC
      kernel transpose ``(out, in, kh, kw)`` → ``(out, kh, kw, in)``.
    * ``patch_embed.proj.bias`` → unchanged.
    * ``cls_token``, ``register_tokens`` → unchanged.
    * ``pos_embed`` → **prebaked** to (1, 1 + target_ph*target_pw, d).
    * ``norm.{weight,bias}`` → unchanged.
    * ``blocks.{i}.norm{1,2}.{weight,bias}`` → unchanged.
    * ``blocks.{i}.attn.qkv.{weight,bias}`` → ``blocks.{i}.attn.linear_qkv.{weight,bias}``.
    * ``blocks.{i}.attn.proj.{weight,bias}`` → ``blocks.{i}.attn.linear_out.{weight,bias}``.
    * ``blocks.{i}.ls{1,2}.gamma`` → unchanged.
    * ``blocks.{i}.mlp.fc{1,2}.{weight,bias}`` → unchanged.
    * ``mask_token`` → dropped (training-only).
    """
    sd = torch_model.state_dict()

    # Prebake pos_embed up front.
    pos_embed_baked = prebake_pos_embed(
        sd["pos_embed"],
        target_ph=target_ph,
        target_pw=target_pw,
        interpolate_offset=torch_model.interpolate_offset,
        interpolate_antialias=torch_model.interpolate_antialias,
    )  # (1, 1 + ph*pw, d)

    # Conv2d kernel: (out, in, kh, kw) → (out, kh, kw, in) for MLX NHWC.
    pe_w = sd["patch_embed.proj.weight"].permute(0, 2, 3, 1).contiguous()

    pairs: T.List[T.Tuple[str, mx.array]] = [
        ("cls_token", torch_to_mx(sd["cls_token"])),
        ("pos_embed", torch_to_mx(pos_embed_baked)),
        ("patch_embed.proj.weight", torch_to_mx(pe_w)),
        ("patch_embed.proj.bias", torch_to_mx(sd["patch_embed.proj.bias"])),
        ("norm.weight", torch_to_mx(sd["norm.weight"])),
        ("norm.bias", torch_to_mx(sd["norm.bias"])),
    ]

    if "register_tokens" in sd:
        pairs.append(("register_tokens", torch_to_mx(sd["register_tokens"])))

    num_blocks = len(torch_model.blocks)
    for i in range(num_blocks):
        prefix = f"blocks.{i}."
        pairs += [
            (prefix + "norm1.weight", torch_to_mx(sd[prefix + "norm1.weight"])),
            (prefix + "norm1.bias", torch_to_mx(sd[prefix + "norm1.bias"])),
            (prefix + "attn.linear_qkv.weight", torch_to_mx(sd[prefix + "attn.qkv.weight"])),
            (prefix + "attn.linear_qkv.bias", torch_to_mx(sd[prefix + "attn.qkv.bias"])),
            (prefix + "attn.linear_out.weight", torch_to_mx(sd[prefix + "attn.proj.weight"])),
            (prefix + "attn.linear_out.bias", torch_to_mx(sd[prefix + "attn.proj.bias"])),
            (prefix + "ls1.gamma", torch_to_mx(sd[prefix + "ls1.gamma"])),
            (prefix + "norm2.weight", torch_to_mx(sd[prefix + "norm2.weight"])),
            (prefix + "norm2.bias", torch_to_mx(sd[prefix + "norm2.bias"])),
            (prefix + "mlp.fc1.weight", torch_to_mx(sd[prefix + "mlp.fc1.weight"])),
            (prefix + "mlp.fc1.bias", torch_to_mx(sd[prefix + "mlp.fc1.bias"])),
            (prefix + "mlp.fc2.weight", torch_to_mx(sd[prefix + "mlp.fc2.weight"])),
            (prefix + "mlp.fc2.bias", torch_to_mx(sd[prefix + "mlp.fc2.bias"])),
            (prefix + "ls2.gamma", torch_to_mx(sd[prefix + "ls2.gamma"])),
        ]

    # Sanity check: every torch key must either be remapped or explicitly skipped.
    # If upstream adds a key, this trips loudly so we don't silently miss it.
    consumed = {"pos_embed"}
    for pt_key in [
        "cls_token",
        "register_tokens",
        "patch_embed.proj.weight",
        "patch_embed.proj.bias",
        "norm.weight",
        "norm.bias",
    ]:
        if pt_key in sd:
            consumed.add(pt_key)
    for i in range(num_blocks):
        prefix = f"blocks.{i}."
        for sub in (
            "norm1.weight",
            "norm1.bias",
            "attn.qkv.weight",
            "attn.qkv.bias",
            "attn.proj.weight",
            "attn.proj.bias",
            "ls1.gamma",
            "norm2.weight",
            "norm2.bias",
            "mlp.fc1.weight",
            "mlp.fc1.bias",
            "mlp.fc2.weight",
            "mlp.fc2.bias",
            "ls2.gamma",
        ):
            consumed.add(prefix + sub)

    expected_skip = {"mask_token"}  # training-only
    leftover = set(sd) - consumed - expected_skip
    if leftover:
        raise ValueError(f"DINOv2 state_dict has unhandled keys (port may be incomplete): {sorted(leftover)}")

    return pairs


def build_mlx_dino(
    torch_model: torch.nn.Module,
    target_ph: int,
    target_pw: int,
) -> MLXDinoViT:
    """Build an MLX DINOv2 ViT from a torch DINOv2 ``DinoVisionTransformer``.

    The returned model is bound to one specific patch grid ``(target_ph, target_pw)``
    via the prebaked positional embedding. To run at a different image size, call
    this builder again with the new ``(ph, pw)``.

    Args:
        torch_model: A torch.hub-loaded ``DinoVisionTransformer`` (e.g.
            ``dinov2_vitl14_reg``). Will be moved to CPU during conversion;
            caller is responsible for restoring its original device afterwards.
        target_ph: Patch grid height for the prebaked pos_embed.
        target_pw: Patch grid width for the prebaked pos_embed.

    Returns:
        An ``MLXDinoViT`` with all weights loaded.
    """
    embed_dim = torch_model.embed_dim
    patch_size = torch_model.patch_size
    num_heads = torch_model.num_heads
    num_blocks = len(torch_model.blocks)
    num_register_tokens = getattr(torch_model, "num_register_tokens", 0)

    # Detect mlp_ratio from fc1 (DINOv2 uses 4.0; this guards future variants).
    mlp_hidden = torch_model.blocks[0].mlp.fc1.weight.shape[0]
    mlp_ratio = mlp_hidden / embed_dim

    mlx_model = MLXDinoViT(
        embed_dim=embed_dim,
        patch_size=patch_size,
        num_heads=num_heads,
        num_blocks=num_blocks,
        num_register_tokens=num_register_tokens,
        target_ph=target_ph,
        target_pw=target_pw,
        mlp_ratio=mlp_ratio,
    )

    pairs = _convert_state_dict(torch_model, target_ph=target_ph, target_pw=target_pw)
    mlx_model.load_weights(pairs)
    mx.eval(mlx_model.parameters())
    return mlx_model
