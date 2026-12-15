#
# For licensing of Apple's modifications see the LICENSE file at the root of this repository.
# Modifications Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Modified from TRELLIS.2
# https://github.com/microsoft/TRELLIS.2/blob/75fbf01/trellis2/modules/sparse/spatial/spatial2channel.py
# Copyright (c) Microsoft Corporation. MIT License: see LICENSE in lito/integrations/trellis2.
# Changes: only SparseChannel2Spatial (the decoders' upsampling); no SparseSpatial2Channel.
#
from typing import *

import torch
import torch.nn as nn

from .. import SparseTensor


class SparseChannel2Spatial(nn.Module):
    """
    Upsample a sparse tensor by a factor of `factor`.
    Implemented as rearranging its features from channel to spatial.
    """

    def __init__(self, factor: int = 2):
        super(SparseChannel2Spatial, self).__init__()
        self.factor = factor

    def forward(self, x: SparseTensor, subdivision: Optional[SparseTensor] = None) -> SparseTensor:
        DIM = x.coords.shape[-1] - 1

        cache = x.get_spatial_cache(f"channel2spatial_{self.factor}")
        if cache is None:
            if subdivision is None:
                raise ValueError(
                    "Cache not found. Provide subdivision tensor or pair SparseChannel2Spatial with SparseSpatial2Channel."
                )
            else:
                sub = subdivision.feats  # [N, self.factor ** DIM]
                N_leaf = sub.sum(dim=-1)  # [N]
                subidx = sub.nonzero()[:, -1]
                new_coords = x.coords.clone().detach()
                new_coords[:, 1:] *= self.factor
                new_coords = torch.repeat_interleave(new_coords, N_leaf, dim=0, output_size=subidx.shape[0])
                for i in range(DIM):
                    new_coords[:, i + 1] += subidx // self.factor**i % self.factor
                idx = torch.repeat_interleave(
                    torch.arange(x.coords.shape[0], device=x.device), N_leaf, dim=0, output_size=subidx.shape[0]
                )
        else:
            new_coords, idx, subidx = cache

        x_feats = x.feats.reshape(x.feats.shape[0] * self.factor**DIM, -1)
        new_feats = x_feats[idx * self.factor**DIM + subidx]
        out = SparseTensor(
            new_feats,
            new_coords,
            None if x._shape is None else torch.Size([x._shape[0], x._shape[1] // self.factor**DIM]),
        )
        out._scale = tuple([s / self.factor for s in x._scale])
        if cache is not None:  # only keep cache when subdiv following it
            out._spatial_cache = x._spatial_cache
        return out
