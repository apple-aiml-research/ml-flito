#
# For licensing of Apple's modifications see the LICENSE file at the root of this repository.
# Modifications Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Modified from TRELLIS.2 https://github.com/microsoft/TRELLIS.2/blob/75fbf01/trellis2/models/sc_vaes/fdg_vae.py
# Copyright (c) Microsoft Corporation. MIT License: see LICENSE in lito/integrations/trellis2.
# Changes: only the decoder, `FlexiDualGridVaeDecoder`, for inference: `forward` returns the decoded voxels' dual-grid
# parameters (eval mode's dual vertices, edge flags and split weights) instead of meshes built by o_voxel's CUDA
# `flexible_dual_grid_to_mesh` (the caller builds the mesh: `lito.models.ovoxel_mesh.dual_grid_to_mesh`, which gives
# the same quads and splits), and computes the split weights' softplus accurately on MPS (`softplus`). No encoder.
#
from typing import *

import torch
import torch.nn.functional as F

from ...modules import sparse as sp
from .sparse_unet_vae import SparseUnetVaeDecoder


def softplus(input: torch.Tensor, beta: float = 1.0, threshold: float = 20.0) -> torch.Tensor:
    """
    `F.softplus`, accurate on every device: torch's MPS kernel computes log(1 + e^x) without log1p, so below x ~ -17 (e^x
    under half an ulp of 1) it returns 0 where CUDA and the CPU return e^x. Zeroed split weights turn the diagonal choice
    of saturated quads (s0 s2 > s1 s3) into ties, which pick the other diagonal than CUDA for ~0.8% of a typical
    object's quads. On CUDA and the CPU this is `F.softplus` itself.

    Args:
        input: any shape.
        beta, threshold: as `F.softplus`.

    Returns:
        log(1 + e^(beta x)) / beta, or x where beta x > threshold.
    """
    if input.device.type in ("cuda", "cpu"):
        return F.softplus(input, beta=beta, threshold=threshold)
    x = input * beta
    return torch.where(x > threshold, input, torch.log1p(torch.exp(x.clamp(max=threshold))) / beta)


class FlexiDualGridVaeDecoder(SparseUnetVaeDecoder):
    def __init__(
        self,
        resolution: int,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        up_block_type: List[str],
        block_args: List[Dict[str, Any]],
        voxel_margin: float = 0.5,
        use_fp16: bool = False,
    ):
        self.resolution = resolution
        self.voxel_margin = voxel_margin

        super().__init__(
            7,
            model_channels,
            latent_channels,
            num_blocks,
            block_type,
            up_block_type,
            block_args,
            use_fp16,
        )

    def set_resolution(self, resolution: int) -> None:
        self.resolution = resolution

    def forward(self, x: sp.SparseTensor, return_subs: bool = False) -> Dict[str, Any]:
        """
        Decode one batch of shape latents, in eval mode.

        Args:
            x: the latents at the occupied cells of the 64^3 grid: feats (n, 32), coords (n, 4) batch, i, j, k.
            return_subs: also return the predicted subdivisions (they guide the material decoder).

        Returns:
            coords: (m, 4) int batch, i, j, k of the decoded voxels (resolution^3);
            dual_vertices: (m, 3) float dual vertex of each voxel, in voxel units;
            intersected: (m, 3) bool flags of the voxel's edges along x, y, z;
            split_weight: (m, 1) float quad split weights;
            subs: the subdivision of each upsampling (a list of sparse tensors), or None.
        """
        assert not self.training, "this FlexiDualGridVaeDecoder decodes in eval mode only"
        decoded = super().forward(x, return_subs=return_subs)
        h, subs = decoded if return_subs else (decoded, None)
        return dict(
            coords=h.coords,
            dual_vertices=(1 + 2 * self.voxel_margin) * F.sigmoid(h.feats[..., 0:3]) - self.voxel_margin,
            intersected=h.feats[..., 3:6] > 0,
            split_weight=softplus(h.feats[..., 6:7]),
            subs=subs,
        )
