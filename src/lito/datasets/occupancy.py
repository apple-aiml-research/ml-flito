#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Occupancy-grid helpers shared by the dataset loader and the tokenizer.
#
# A module of their own, depending on torch only, so the tokenizer's INFERENCE path (which builds
# occupancy grids for its decoders) does not import the dataset loader and, through it, webdataset.

import torch


@torch.no_grad()
def expand_occ_grid_for_mesh(
    *,
    occ_grid: torch.Tensor,
    num_to_add: int,
    occ_expand_type: str,
    dtype: torch.dtype,
    device: torch.device,
):
    """
    This function expands the given occupancy grid with one of the following option:
    - dilation
    - add some occupancy with the total number equals to num_to_add

    Args:
        occ_grid:
            (b, 1, res_z, res_y, res_x), bool
        num_to_add:
            number of new voxels to be added
        occ_expand_type:
            - dilation
            - total
        dtype:
            torch.Tensor's dtype to be used when expanding
        device:
            torch.device to be operated on
    """
    if occ_expand_type == "dilate":
        kernel_size = 2 * num_to_add + 1
        expanded_occ_grid = torch.nn.functional.conv3d(
            input=occ_grid.to(dtype=dtype, device=device),  # (b, 1, res_z, res_y, res_x)
            weight=torch.ones(
                1,
                1,
                kernel_size,
                kernel_size,
                kernel_size,
                dtype=dtype,
                device=device,
            ),
            padding="same",
        )  # (b, 1, res_z, res_y, res_x) float
        expanded_occ_grid = expanded_occ_grid > 0.5  # (b, 1, res_z, res_y, res_x) bool
    elif occ_expand_type == "total":
        expanded_occ_grid = torch.nn.functional.conv3d(
            input=occ_grid.to(dtype=dtype, device=device),  # (b, 1, res_z, res_y, res_x)
            weight=torch.ones(1, 1, 3, 3, 3, dtype=dtype, device=device),
            padding="same",
        )  # (b, 1, res_z, res_y, res_x) float
        _r = torch.rand_like(expanded_occ_grid)  # (b, 1, res_z, res_y, res_x)
        new_occ_grid = torch.logical_xor(
            occ_grid,
            expanded_occ_grid > 0.5,
        )  # (b, 1, res_z, res_y, res_x)
        num_new = new_occ_grid.reshape(new_occ_grid.size(0), -1).sum(dim=-1)  # (b,)
        th = num_to_add / num_new
        _r = _r < th.reshape(-1, 1, 1, 1, 1)  # (b, 1, res_z, res_y, res_x)  bool
        expanded_occ_grid = torch.logical_or(
            occ_grid,
            torch.logical_and(_r, new_occ_grid),
        )
        del new_occ_grid
        del _r
    else:
        raise ValueError(f"{occ_expand_type=}")

    return expanded_occ_grid


def compute_occupancy_grid(
    xyz_w: torch.Tensor,  # (n, 3xyz_w)
    grid_size: int = 64,
    min_xyz_w: float = -1,
    max_xyz_w: float = 1,
):
    """
    Compute the occupancy grid of each frame from points.
    The grid is edge to edge from -1 to 1, and of resolution 64.

    Args:
        xyz_w:
             (n, 3xyz_w)

    Returns:
        occ_grid:
            (res_z=64, res_y=64, res_x=64) bool
            True if a point is in the cell
    """

    n, _3xyz = xyz_w.shape
    cell_width = (max_xyz_w - min_xyz_w) / grid_size

    # compute ijk
    ijk = torch.floor((xyz_w - min_xyz_w) / cell_width).long()  # (n, 3)
    ijk = torch.clamp(ijk, min=0, max=grid_size - 1)  # (n, 3ijk)
    offset = torch.tensor([1, grid_size, grid_size * grid_size], dtype=torch.long)  # (3ijk,)  x moves fastest

    occ_grid = torch.zeros(grid_size * grid_size * grid_size, dtype=torch.bool, device=xyz_w.device)
    idx = ijk[:, 0] + ijk[:, 1] * offset[1] + ijk[:, 2] * offset[2]  # (n,)
    idx = torch.unique(idx)
    occ_grid[idx] = 1
    occ_grid = occ_grid.reshape(grid_size, grid_size, grid_size)
    return occ_grid
