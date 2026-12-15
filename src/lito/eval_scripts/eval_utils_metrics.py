#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

import typing as T

import torch

try:
    import fused_ssim
except ImportError:
    fused_ssim = None


def fast_ssim(
    img1: torch.Tensor,  # (b, c, h, w)  [0, 1]
    img2: torch.Tensor,  # (b, c, h, w)  [0, 1]
    reduction: T.Union[str, None] = "mean",
    padding: str = "same",  # "same", "valid"
    train: bool = True,
):
    """
    Compute ssim using fused kernel.

    Args:
        img1:
            (b, c, h, w) [0, 1]
        img2:
            (b, c, h, w) [0, 1]
        reduction:
            "mean", "none", None
        padding:
            "same", "valid"
        train:
            is no_grad, set it to True will be faster.

    Returns:
        (,) or (b, h', w')
    """
    assert fused_ssim is not None, (
        "fused-ssim is not installed: pip install git+https://github.com/rahul-goel/fused-ssim"
    )
    assert padding in fused_ssim.allowed_padding, f"{padding=}"

    if reduction is None:
        reduction = "none"

    C1 = 0.01**2
    C2 = 0.03**2

    with torch.autocast(device_type=img1.device.type, enabled=False):
        out = fused_ssim.FusedSSIMMap.apply(
            C1,  # C1=C1,
            C2,  # C2=C2,
            img1.float().contiguous(),  # img1=img1.contiguous(),
            img2.float(),  # img2=img2,
            padding,  # padding=padding,
            train,  # train=train,
            2,  # spatial_dims=2,
        )  # (b, h', w') h', w' depends on the padding mode

        if reduction == "mean":
            return out.mean()
        elif reduction == "none":
            return out
        else:
            raise NotImplementedError(f"{reduction=}")
