#
# For licensing of Apple's modifications see the LICENSE file at the root of this repository.
# Modifications Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Modified from FlexiCubes, as upstream TRELLIS vendors it:
# https://github.com/microsoft/TRELLIS/tree/main/trellis/representations/mesh/flexicubes/flexicubes.py
#
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FlexiCubes with `_identify_surf_edges`' row-wise `torch.unique(dim=0)` done by `cube2mesh_box.unique_rows`: the same
edges, order, inverse and counts, without unique_dim's row sort on the CPU (MPS has no kernel for it). The only change
is that one call.
"""

import functools

from trellis.representations.mesh.flexicubes.flexicubes import FlexiCubes

import torch

from lito.integrations.trellis.representations.mesh.cube2mesh_box import unique_rows


class FlexiCubesUniqueRows(FlexiCubes):
    @torch.no_grad()
    def _identify_surf_edges(self, scalar_field, cube_idx, surf_cubes):
        occ_n = scalar_field < 0
        all_edges = cube_idx[surf_cubes][:, self.cube_edges].reshape(-1, 2)
        unique_edges, _idx_map, counts = unique_rows(all_edges, return_counts=True)  # was torch.unique(dim=0)

        unique_edges = unique_edges.long()
        mask_edges = occ_n[unique_edges.reshape(-1)].reshape(-1, 2).sum(-1) == 1

        surf_edges_mask = mask_edges[_idx_map]
        counts = counts[_idx_map]

        mapping = torch.ones((unique_edges.shape[0]), dtype=torch.long, device=cube_idx.device) * -1
        mapping[mask_edges] = torch.arange(mask_edges.sum(), device=cube_idx.device)
        idx_map = mapping[_idx_map]
        surf_edges = unique_edges[mask_edges]
        return surf_edges, idx_map, counts, surf_edges_mask


@functools.lru_cache(maxsize=None)
def flexicubes_unique_rows(device: str) -> FlexiCubesUniqueRows:
    """One `FlexiCubesUniqueRows` per device (its tables live there)."""
    return FlexiCubesUniqueRows(device=device)
