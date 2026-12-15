#
# Copied from TRELLIS.2 https://github.com/microsoft/TRELLIS.2/blob/75fbf01/trellis2/modules/sparse/linear.py
# Copyright (c) Microsoft Corporation. MIT License: see LICENSE in lito/integrations/trellis2.
# The code is unchanged (formatted with ruff).
#
import torch
import torch.nn as nn

from . import VarLenTensor

__all__ = ["SparseLinear"]


class SparseLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super(SparseLinear, self).__init__(in_features, out_features, bias)

    def forward(self, input: VarLenTensor) -> VarLenTensor:
        return input.replace(super().forward(input.feats))
