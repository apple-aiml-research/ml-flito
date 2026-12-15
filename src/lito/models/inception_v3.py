#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# TF-compatible InceptionV3 used for FID / FD-Loss feature extraction.
#
# Direct port of the implementation in `FD-Loss/utils/perception_util.py`,
# which itself uses the canonical guided-diffusion / torch-fidelity weights
# (`weights-inception-2015-12-05-6726825d.pth`). Using these weights gives
# numerically identical features to the FD-Loss paper and to standard FID
# benchmarks, vs. torchvision's InceptionV3 which has minor numerical
# differences in BatchNorm + average-pool behavior.
#
# ``forward(x)`` takes ``(B, 3, H, W)`` float images in ``[0, 1]`` and returns
# a tuple ``(pool_2048, logits_unbiased)``:
#   - ``pool_2048``: (B, 2048) — the pre-classifier global-avg-pool feature
#     used by FID.
#   - ``logits_unbiased``: (B, 1008) — the (bias-removed) classifier logits,
#     used for Inception Score. Unbiased = ``pool @ fc.weight.T`` without
#     adding ``fc.bias``, matching the convention of the released weights.
#
# This module is private (``inception_v3``); callers should go through
# ``feature_encoders.build_feature_encoder("inception")``.

import typing as T

import torch
from torch import nn
import torch.nn.functional as F

INCEPTION_URL = (
    "https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth"
)


def _resize_tf(x: torch.Tensor, size=(299, 299)) -> torch.Tensor:
    """Bilinear resize matching TensorFlow 1.x behavior, used by TF Inception.

    Args:
        x: (B, C, H, W) float tensor.
        size: (H_out, W_out).

    Returns:
        (B, C, H_out, W_out).
    """
    oh, ow = size
    ih, iw = x.shape[2], x.shape[3]
    scale_y, scale_x = ih / oh, iw / ow

    gy = torch.arange(oh, dtype=x.dtype, device=x.device) * scale_y  # (oh,)
    gy_lo = gy.long()
    gy_hi = (gy_lo + 1).clamp_max(ih - 1)
    dy = gy - gy_lo.float()

    gx = torch.arange(ow, dtype=x.dtype, device=x.device) * scale_x  # (ow,)
    gx_lo = gx.long()
    gx_hi = (gx_lo + 1).clamp_max(iw - 1)
    dx = gx - gx_lo.float()

    in_00 = x[:, :, gy_lo, :][:, :, :, gx_lo]
    in_01 = x[:, :, gy_lo, :][:, :, :, gx_hi]
    in_10 = x[:, :, gy_hi, :][:, :, :, gx_lo]
    in_11 = x[:, :, gy_hi, :][:, :, :, gx_hi]

    in_0 = in_00 + (in_01 - in_00) * dx.view(1, 1, 1, ow)
    in_1 = in_10 + (in_11 - in_10) * dx.view(1, 1, 1, ow)
    return in_0 + (in_1 - in_0) * dy.view(1, 1, oh, 1)


class _BasicConv2d(nn.Module):
    def __init__(self, in_c: int, out_c: int, **kw):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, bias=False, **kw)
        self.bn = nn.BatchNorm2d(out_c, eps=0.001)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)), inplace=True)


class _InceptionA(nn.Module):
    def __init__(self, in_c: int, pool_features: int):
        super().__init__()
        self.branch1x1 = _BasicConv2d(in_c, 64, kernel_size=1)
        self.branch5x5_1 = _BasicConv2d(in_c, 48, kernel_size=1)
        self.branch5x5_2 = _BasicConv2d(48, 64, kernel_size=5, padding=2)
        self.branch3x3dbl_1 = _BasicConv2d(in_c, 64, kernel_size=1)
        self.branch3x3dbl_2 = _BasicConv2d(64, 96, kernel_size=3, padding=1)
        self.branch3x3dbl_3 = _BasicConv2d(96, 96, kernel_size=3, padding=1)
        self.branch_pool = _BasicConv2d(in_c, pool_features, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                self.branch1x1(x),
                self.branch5x5_2(self.branch5x5_1(x)),
                self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x))),
                self.branch_pool(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)),
            ],
            dim=1,
        )


class _InceptionB(nn.Module):
    def __init__(self, in_c: int):
        super().__init__()
        self.branch3x3 = _BasicConv2d(in_c, 384, kernel_size=3, stride=2)
        self.branch3x3dbl_1 = _BasicConv2d(in_c, 64, kernel_size=1)
        self.branch3x3dbl_2 = _BasicConv2d(64, 96, kernel_size=3, padding=1)
        self.branch3x3dbl_3 = _BasicConv2d(96, 96, kernel_size=3, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                self.branch3x3(x),
                self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x))),
                F.max_pool2d(x, 3, 2),
            ],
            dim=1,
        )


class _InceptionC(nn.Module):
    def __init__(self, in_c: int, c7: int):
        super().__init__()
        self.branch1x1 = _BasicConv2d(in_c, 192, kernel_size=1)
        self.branch7x7_1 = _BasicConv2d(in_c, c7, kernel_size=1)
        self.branch7x7_2 = _BasicConv2d(c7, c7, kernel_size=(1, 7), padding=(0, 3))
        self.branch7x7_3 = _BasicConv2d(c7, 192, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7dbl_1 = _BasicConv2d(in_c, c7, kernel_size=1)
        self.branch7x7dbl_2 = _BasicConv2d(c7, c7, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7dbl_3 = _BasicConv2d(c7, c7, kernel_size=(1, 7), padding=(0, 3))
        self.branch7x7dbl_4 = _BasicConv2d(c7, c7, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7dbl_5 = _BasicConv2d(c7, 192, kernel_size=(1, 7), padding=(0, 3))
        self.branch_pool = _BasicConv2d(in_c, 192, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b7 = self.branch7x7_3(self.branch7x7_2(self.branch7x7_1(x)))
        b7d = self.branch7x7dbl_5(self.branch7x7dbl_4(self.branch7x7dbl_3(self.branch7x7dbl_2(self.branch7x7dbl_1(x)))))
        return torch.cat(
            [
                self.branch1x1(x),
                b7,
                b7d,
                self.branch_pool(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)),
            ],
            dim=1,
        )


class _InceptionD(nn.Module):
    def __init__(self, in_c: int):
        super().__init__()
        self.branch3x3_1 = _BasicConv2d(in_c, 192, kernel_size=1)
        self.branch3x3_2 = _BasicConv2d(192, 320, kernel_size=3, stride=2)
        self.branch7x7x3_1 = _BasicConv2d(in_c, 192, kernel_size=1)
        self.branch7x7x3_2 = _BasicConv2d(192, 192, kernel_size=(1, 7), padding=(0, 3))
        self.branch7x7x3_3 = _BasicConv2d(192, 192, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7x3_4 = _BasicConv2d(192, 192, kernel_size=3, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b7 = self.branch7x7x3_4(self.branch7x7x3_3(self.branch7x7x3_2(self.branch7x7x3_1(x))))
        return torch.cat([self.branch3x3_2(self.branch3x3_1(x)), b7, F.max_pool2d(x, 3, 2)], dim=1)


class _InceptionE1(nn.Module):
    """First InceptionE block (uses avg_pool)."""

    def __init__(self, in_c: int):
        super().__init__()
        self.branch1x1 = _BasicConv2d(in_c, 320, kernel_size=1)
        self.branch3x3_1 = _BasicConv2d(in_c, 384, kernel_size=1)
        self.branch3x3_2a = _BasicConv2d(384, 384, kernel_size=(1, 3), padding=(0, 1))
        self.branch3x3_2b = _BasicConv2d(384, 384, kernel_size=(3, 1), padding=(1, 0))
        self.branch3x3dbl_1 = _BasicConv2d(in_c, 448, kernel_size=1)
        self.branch3x3dbl_2 = _BasicConv2d(448, 384, kernel_size=3, padding=1)
        self.branch3x3dbl_3a = _BasicConv2d(384, 384, kernel_size=(1, 3), padding=(0, 1))
        self.branch3x3dbl_3b = _BasicConv2d(384, 384, kernel_size=(3, 1), padding=(1, 0))
        self.branch_pool = _BasicConv2d(in_c, 192, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b3 = self.branch3x3_1(x)
        b3d = self.branch3x3dbl_2(self.branch3x3dbl_1(x))
        return torch.cat(
            [
                self.branch1x1(x),
                torch.cat([self.branch3x3_2a(b3), self.branch3x3_2b(b3)], dim=1),
                torch.cat([self.branch3x3dbl_3a(b3d), self.branch3x3dbl_3b(b3d)], dim=1),
                self.branch_pool(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)),
            ],
            dim=1,
        )


class _InceptionE2(nn.Module):
    """Second InceptionE block — uses ``max_pool`` to match the original TF bug."""

    def __init__(self, in_c: int):
        super().__init__()
        self.branch1x1 = _BasicConv2d(in_c, 320, kernel_size=1)
        self.branch3x3_1 = _BasicConv2d(in_c, 384, kernel_size=1)
        self.branch3x3_2a = _BasicConv2d(384, 384, kernel_size=(1, 3), padding=(0, 1))
        self.branch3x3_2b = _BasicConv2d(384, 384, kernel_size=(3, 1), padding=(1, 0))
        self.branch3x3dbl_1 = _BasicConv2d(in_c, 448, kernel_size=1)
        self.branch3x3dbl_2 = _BasicConv2d(448, 384, kernel_size=3, padding=1)
        self.branch3x3dbl_3a = _BasicConv2d(384, 384, kernel_size=(1, 3), padding=(0, 1))
        self.branch3x3dbl_3b = _BasicConv2d(384, 384, kernel_size=(3, 1), padding=(1, 0))
        self.branch_pool = _BasicConv2d(in_c, 192, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b3 = self.branch3x3_1(x)
        b3d = self.branch3x3dbl_2(self.branch3x3dbl_1(x))
        return torch.cat(
            [
                self.branch1x1(x),
                torch.cat([self.branch3x3_2a(b3), self.branch3x3_2b(b3)], dim=1),
                torch.cat([self.branch3x3dbl_3a(b3d), self.branch3x3dbl_3b(b3d)], dim=1),
                # tf uses max_pool here (bug in original tf inception)
                self.branch_pool(F.max_pool2d(x, 3, 1, 1)),
            ],
            dim=1,
        )


class InceptionV3(nn.Module):
    """TF-compatible InceptionV3.

    Returns ``(pool_2048, logits_unbiased)``:

    - ``pool_2048``: (B, 2048) — the pre-classifier feature used as the
      "Inception activation" in FID / FD-Loss.
    - ``logits_unbiased``: (B, 1008) — bias-removed classifier logits used for
      Inception Score.

    Args:
        normalize:
            If True, expects input ``x`` in ``[0, 255]`` (uint8 range, but as
            float). If False, expects ``[0, 1]`` (the LITO convention).
            Internally maps to ``[-1, 1]``.
    """

    def __init__(self, normalize: bool = False):
        super().__init__()
        self.Conv2d_1a_3x3 = _BasicConv2d(3, 32, kernel_size=3, stride=2)
        self.Conv2d_2a_3x3 = _BasicConv2d(32, 32, kernel_size=3)
        self.Conv2d_2b_3x3 = _BasicConv2d(32, 64, kernel_size=3, padding=1)
        self.MaxPool_1 = nn.MaxPool2d(3, 2)
        self.Conv2d_3b_1x1 = _BasicConv2d(64, 80, kernel_size=1)
        self.Conv2d_4a_3x3 = _BasicConv2d(80, 192, kernel_size=3)
        self.MaxPool_2 = nn.MaxPool2d(3, 2)
        self.Mixed_5b = _InceptionA(192, pool_features=32)
        self.Mixed_5c = _InceptionA(256, pool_features=64)
        self.Mixed_5d = _InceptionA(288, pool_features=64)
        self.Mixed_6a = _InceptionB(288)
        self.Mixed_6b = _InceptionC(768, c7=128)
        self.Mixed_6c = _InceptionC(768, c7=160)
        self.Mixed_6d = _InceptionC(768, c7=160)
        self.Mixed_6e = _InceptionC(768, c7=192)
        self.Mixed_7a = _InceptionD(768)
        self.Mixed_7b = _InceptionE1(1280)
        self.Mixed_7c = _InceptionE2(2048)
        self.AvgPool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2048, 1008)
        self.normalize = normalize

    def forward(self, x: torch.Tensor):
        # Internally always operates in [-1, 1].
        x = x.float()
        x = _resize_tf(x, (299, 299))  # (B, 3, 299, 299)
        if self.normalize:
            # Expecting uint8 range as float [0, 255]
            x = (x - 128) / 128
        else:
            # Expecting [0, 1]
            x = x * 2 - 1

        x = self.Conv2d_1a_3x3(x)
        x = self.Conv2d_2a_3x3(x)
        x = self.Conv2d_2b_3x3(x)
        x = self.MaxPool_1(x)
        x = self.Conv2d_3b_1x1(x)
        x = self.Conv2d_4a_3x3(x)
        x = self.MaxPool_2(x)
        x = self.Mixed_5b(x)
        x = self.Mixed_5c(x)
        x = self.Mixed_5d(x)
        x = self.Mixed_6a(x)
        x = self.Mixed_6b(x)
        x = self.Mixed_6c(x)
        x = self.Mixed_6d(x)
        x = self.Mixed_6e(x)
        x = self.Mixed_7a(x)
        x = self.Mixed_7b(x)
        x = self.Mixed_7c(x)
        x = self.AvgPool(x)
        pool = torch.flatten(x, 1).float()  # (B, 2048)
        # Unbiased: pool @ W^T (no fc.bias added). Matches the released-weights convention.
        logits_unbiased = pool.mm(self.fc.weight.T).float()  # (B, 1008)
        return pool, logits_unbiased


def load_inception(
    device: str = "cpu",
    normalize: bool = False,
    state_dict_path: T.Optional[str] = None,
) -> InceptionV3:
    """Load InceptionV3 with the canonical guided-diffusion / torch-fidelity weights.

    Default device is ``"cpu"`` — caller is expected to ``.to(device)`` later
    (matches nn.Module construction convention).

    Args:
        device: device to move the model to. Defaults to ``"cpu"``.
        normalize: see ``InceptionV3.__init__``.
        state_dict_path:
            Optional path to a local ``.pth`` file containing the InceptionV3
            state_dict. When provided, weights are loaded from this file via
            ``torch.load`` and the upstream URL is not contacted. When
            ``None`` (default), falls back to
            ``torch.hub.load_state_dict_from_url(INCEPTION_URL, ...)``.

    Returns:
        Frozen InceptionV3 in eval mode.
    """
    model = InceptionV3(normalize=normalize)
    if state_dict_path is not None:
        state = torch.load(state_dict_path, map_location="cpu")
    else:
        state = torch.hub.load_state_dict_from_url(INCEPTION_URL, progress=True)
    model.load_state_dict(state)
    model.to(device).eval().requires_grad_(False)
    return model
