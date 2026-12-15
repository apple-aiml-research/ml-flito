#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Load TRELLIS.2-4B's SC-VAE decoders (this package's vendored subset) from their released checkpoints."""

import json
import os
import typing as T

import torch


def flex_gemm_installed() -> bool:
    """
    Whether `flex_gemm` imports: FlexGEMM (CUDA), or Metal FlexGEMM (pedronaugusto/mtlgemm, installed under the same name
    by env/scripts/setup_mtlgemm.sh). The decoders' sparse convolutions need it.

    Returns:
        True if it imports.
    """
    try:
        import flex_gemm  # noqa: F401
    except Exception:  # noqa: BLE001  (ImportError, or a GPU library failing to load)
        return False
    return True


def load_decoder(
    ckpt_dir: str,
    name: str,
    device: torch.device,
    fp32: bool,
) -> torch.nn.Module:
    """
    A TRELLIS.2 decoder from a released checkpoint, frozen, in eval mode. Built as `trellis2.models.from_pretrained`
    builds it, except that a missing weight is an error (from_pretrained loads with strict=False).

    Args:
        ckpt_dir: folder with {name}.json and {name}.safetensors.
        name: checkpoint name, e.g. "shape_dec_next_dc_f16c32_fp16".
        device: target device (CUDA, or MPS with Metal FlexGEMM).
        fp32: convert the released fp16 torso to fp32; False keeps it in fp16, as TRELLIS.2 runs it.

    Returns:
        the decoder, requires_grad False.

    Raises:
        RuntimeError: flex_gemm is not installed.
    """
    from safetensors.torch import load_file

    from .models.sc_vaes.fdg_vae import FlexiDualGridVaeDecoder
    from .models.sc_vaes.sparse_unet_vae import SparseUnetVaeDecoder
    from .modules.sparse import config as sparse_config

    if not flex_gemm_installed():
        raise RuntimeError(
            "TRELLIS.2's decoders need flex_gemm: FlexGEMM on CUDA (`pixi run setup_pbr_mesh`), or Metal FlexGEMM on a "
            "Mac (`pixi run setup_mtlgemm`)"
        )
    sparse_config.set_conv_backend("flex_gemm")
    classes: T.Dict[str, type] = dict(
        FlexiDualGridVaeDecoder=FlexiDualGridVaeDecoder,
        SparseUnetVaeDecoder=SparseUnetVaeDecoder,
    )
    with open(os.path.join(ckpt_dir, f"{name}.json")) as f:
        config = json.load(f)
    model = classes[config["name"]](**config["args"])
    result = model.load_state_dict(load_file(os.path.join(ckpt_dir, f"{name}.safetensors")), strict=False)
    assert len(result.missing_keys) == 0, f"{name}: missing weights {result.missing_keys[:8]}"
    if len(result.unexpected_keys) > 0:
        print(f"{name}: unused checkpoint keys {result.unexpected_keys[:8]}", flush=True)
    if fp32 and getattr(model, "use_fp16", False):
        model.convert_to_fp32()
        model.use_fp16 = False
        model.dtype = torch.float32
    model.requires_grad_(False)
    return model.to(device).eval()
