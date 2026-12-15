#
# For licensing of Apple's modifications see the LICENSE file at the root of this repository.
# Modifications Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Modified from TRELLIS.2 https://github.com/microsoft/TRELLIS.2/blob/75fbf01/trellis2/modules/sparse/conv/conv.py
# Copyright (c) Microsoft Corporation. MIT License: see LICENSE in lito/integrations/trellis2.
# Changes: no SparseInverseConv3d; only the FlexGEMM backend module is vendored (conv_flex_gemm.py).
#
import importlib

import torch
import torch.nn as nn

from .. import SparseTensor, config

_backends = {}


class SparseConv3d(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size, stride=1, dilation=1, padding=None, bias=True, indice_key=None
    ):
        super(SparseConv3d, self).__init__()
        if config.CONV not in _backends:
            _backends[config.CONV] = importlib.import_module(f"..conv_{config.CONV}", __name__)
        _backends[config.CONV].sparse_conv3d_init(
            self, in_channels, out_channels, kernel_size, stride, dilation, padding, bias, indice_key
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        return _backends[config.CONV].sparse_conv3d_forward(self, x)
