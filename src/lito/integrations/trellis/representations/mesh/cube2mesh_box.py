#
# For licensing of Apple's modifications see the LICENSE file at the root of this repository.
# Modifications Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Modified from TRELLIS https://github.com/microsoft/TRELLIS/tree/main/trellis/representations/mesh/cube2mesh.py
# (`SparseFeatures2Mesh.__call__`) and utils_cube.py (`sparse_cube2verts`).
"""
`SparseFeatures2Mesh.__call__(training=False)` on the box around the occupied voxels instead of the dense res^3 grid,
with its row-wise uniques done as 1-D uniques of one key per row (`unique_rows`). The mesh is the dense extraction's,
bit for bit on the CPU, in a fraction of the time and memory (at 256^3 the dense tables alone take 4.7 GB):
  - outside the occupied voxels' corners the dense grid holds the default SDF (+1, outside) and zero weights, so only
    cubes within 1 of an occupied voxel can cross the surface, and FlexiCubes' ambiguity check looks 1 cube further:
    the box keeps both (margin 2), or ends where the dense grid ends;
  - cubes, vertices and the unique edges are ordered lexicographically in (i, j, k), which a shift keeps;
  - positions come from global integer coordinates, so every float op sees the dense path's operands.
On MPS and CUDA, `index_add_`'s float atomics move the vertices by about 1e-7 between runs, the dense extraction's too.
"""

import typing as T

import torch

from lito.integrations.trellis.representations.mesh import utils_cube

CROP_MARGIN = 2  # cubes around the occupied voxels' box: surface cubes reach 1 out, FlexiCubes' ambiguity check 1 more


def unique_rows(
    rows: torch.Tensor,
    return_counts: bool = False,
) -> T.Tuple[torch.Tensor, ...]:
    """
    `torch.unique(rows, dim=0, return_inverse=True, return_counts=...)` as a 1-D unique of one int64 key per row (the row
    read as digits in base max + 1, which orders keys as rows lexicographically): the same unique rows in the same
    order, the same inverse and counts, without unique_dim's row sort on the CPU. On MPS the unique runs on the CPU: torch
    2.9's MPS sort and unique round integers >= 2^24 through float32 (argsort is exact).

    Args:
        rows: (m, c) non-negative integers, (max + 1)^c < 2^63.
        return_counts: also return the counts.

    Returns:
        unique (u, c) in rows' dtype, inverse (m,) int64[, counts (u,) int64].
    """
    m, c = rows.shape
    base = int(rows.max()) + 1 if m > 0 else 1
    assert base**c < 2**63, f"rows too large for one int64 key: base {base}, {c} columns"
    r = rows.long()
    key = r[:, 0]  # (m,)
    for j in range(1, c):
        key = key * base + r[:, j]
    device = key.device
    if device.type == "mps":
        key = key.cpu()
    out = torch.unique(key, sorted=True, return_inverse=True, return_counts=return_counts)
    rest, digits = out[0], []
    for _ in range(c):
        digits.append(rest % base)
        rest = rest // base
    unique = torch.stack(digits[::-1], dim=1).to(rows.dtype)  # (u, c)
    return tuple(t.to(device) for t in (unique,) + tuple(out[1:]))


def sparse_cube2verts(
    coords: torch.Tensor,
    feats: torch.Tensor,
) -> T.Tuple[torch.Tensor, torch.Tensor]:
    """
    TRELLIS's `sparse_cube2verts(training=False)` with `unique_rows`: the occupied voxels' corners, and each corner's
    features averaged over the voxels sharing it.

    Args:
        coords: (n, 3) int voxels (i, j, k).
        feats: (n, 8, c) per-corner features (corner order `utils_cube.cube_corners`).

    Returns:
        corners (nv, 3) in coords' dtype, lexicographic; their features (nv, c).
    """
    verts = (utils_cube.cube_corners.unsqueeze(0).to(coords) + coords.unsqueeze(1)).reshape(-1, 3)  # (8 n, 3)
    verts_unique, inverse = unique_rows(verts)  # (nv, 3), (8 n,)
    cubes = inverse.reshape(-1, 8)  # (n, 8)
    return verts_unique, utils_cube.cubes_to_verts(verts_unique.shape[0], cubes, feats)


@torch.no_grad()
def extract_mesh_cropped(
    extractor: T.Any,
    coords: torch.Tensor,
    feats: torch.Tensor,
    margin: int = CROP_MARGIN,
) -> T.Dict[str, T.Optional[torch.Tensor]]:
    """
    `SparseFeatures2Mesh.__call__(training=False)` on the box around the occupied voxels (module docstring).

    Args:
        extractor: a `SparseFeatures2Mesh` (its layout, resolution, SDF bias and width; its dense tables are not used).
        coords: (n, 3) int32 occupied voxels (i, j, k) of the res^3 grid, unique.
        feats: (n, d=101) float32 FlexiCubes features (not modified, unlike `SparseFeatures2Mesh`).
        margin: cubes kept around the voxels' box (>= 2 for exactness).

    Returns:
        vertices: (v, 3) float32 in TRELLIS's frame times `full_width`; faces: (f, 3) int64; vertex_attrs: (v, 6)
        sigmoid colour + normal channels, or None.
    """
    from lito.integrations.trellis.representations.mesh.flexicubes_unique_rows import flexicubes_unique_rows

    res = int(extractor.res)
    device = feats.device
    sdf, deform, color, weights = [extractor.get_layout(feats, name) for name in ["sdf", "deform", "color", "weights"]]
    sdf = sdf + extractor.sdf_bias  # (n, 8, 1)
    v_attrs = [sdf, deform, color] if extractor.use_color else [sdf, deform]
    v_pos, v_attrs = sparse_cube2verts(coords=coords, feats=torch.cat(v_attrs, dim=-1))  # (nv, 3), (nv, c)

    # the box: cubes lo..hi per axis
    lo = (coords.min(dim=0).values.long() - margin).clamp(min=0)  # (3,)
    hi = (coords.max(dim=0).values.long() + margin).clamp(max=res - 1)  # (3,)
    cube_shape = (hi - lo + 1).tolist()  # cubes per axis
    vert_shape = [s + 1 for s in cube_shape]  # vertices per axis

    # dense box attributes, as `get_dense_attrs`
    c = v_attrs.shape[-1]
    v_attrs_d = torch.zeros(vert_shape + [c], device=device)  # (bi + 1, bj + 1, bk + 1, c)
    v_attrs_d[..., 0] = 1  # the default SDF: outside
    vl = v_pos.long() - lo.to(device)  # (nv, 3)
    v_attrs_d[vl[:, 0], vl[:, 1], vl[:, 2], :] = v_attrs
    v_attrs_d = v_attrs_d.reshape(-1, c)  # (nv_box, c)
    weights_d = torch.zeros(cube_shape + [weights.shape[-1]], device=device)  # (bi, bj, bk, 21)
    cl = coords.long() - lo.to(device)  # (n, 3)
    weights_d[cl[:, 0], cl[:, 1], cl[:, 2], :] = weights
    weights_d = weights_d.reshape(-1, weights.shape[-1])  # (nc_box, 21)

    # box vertices at their global integer coordinates (int64, as `construct_dense_grid`'s), and the cubes' corners
    axes = [torch.arange(s, device=device) for s in vert_shape]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3) + lo.to(device)  # (nv_box, 3)
    x_nx3 = utils_cube.get_defomed_verts(grid, v_attrs_d[:, 1:4], res, full_width=extractor.full_width)  # (nv_box, 3)
    vid = torch.arange(vert_shape[0] * vert_shape[1] * vert_shape[2], device=device).reshape(vert_shape)
    base = vid[: cube_shape[0], : cube_shape[1], : cube_shape[2]].reshape(-1)  # (nc_box,) corner 0 of each cube
    corners = utils_cube.cube_corners.to(device)  # (8, 3)
    corner_offset = (corners[:, 0] * vert_shape[1] + corners[:, 1]) * vert_shape[2] + corners[:, 2]  # (8,)
    cube_idx = base[:, None] + corner_offset[None]  # (nc_box, 8)

    vertices, faces, _, colors = flexicubes_unique_rows(str(device))(
        voxelgrid_vertices=x_nx3,
        scalar_field=v_attrs_d[:, 0],
        cube_idx=cube_idx,
        resolution=cube_shape,
        beta=weights_d[:, :12],
        alpha=weights_d[:, 12:20],
        gamma_f=weights_d[:, 20],
        voxelgrid_colors=v_attrs_d[:, 4:] if extractor.use_color else None,
        training=False,
    )  # (v, 3), (f, 3), _, (v, 6)
    return dict(vertices=vertices, faces=faces.long(), vertex_attrs=colors)
