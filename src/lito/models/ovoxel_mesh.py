#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""O-Voxel PBR meshes from LiTo tokens: the demo's "PBR mesh".

PBR mesh is work in progress. Specifically, at regions with complex geometry it usually produces triangle soups.
(The head's latents decode there into crumpled, overlapping flaps whose boundaries run through non-manifold edges,
which hole filling cannot close.)

LiTo tokens -> occupied 64^3 O-Voxel latent cells (a voxel decoder, `sdf_mesh.estimate_cells`) -> TRELLIS.2 latents at
those cells (an O-Voxel head, `OVoxelHead`) -> TRELLIS.2-4B's shape and material decoders (a 1024^3 O-Voxel) ->
dual-grid mesh -> hole filling and optional simplification -> per-vertex PBR -> GLB. `OVoxelMeshDecoder` runs the chain
for a server, one step per entry of `DECODE_STEPS`.

- TRELLIS.2's decoders run on one of two backends. "torch": the vendored decoders (`lito.integrations.trellis2`) with
  FlexGEMM's sparse convolutions, on CUDA, or under torch MPS with Metal FlexGEMM (pedronaugusto/mtlgemm, installed as
  `flex_gemm`). "mlx": `lito.mlx.models.trellis2_decoder`, on Apple Silicon without FlexGEMM. Both decode the same
  voxels; precision is fp32 on CUDA and fp16 (TRELLIS.2's released torso) on a Mac.
- The CUDA-only steps of TRELLIS.2 have numpy versions here, used on every device: the mesh (o_voxel's
  `flexible_dual_grid_to_mesh`) -> `dual_grid_to_mesh`; the attribute lookup where no flex_gemm is installed (FlexGEMM's
  `grid_sample_3d`) -> `sparse_trilinear`; the hole filling (CuMesh's `fill_holes`) -> `fill_small_holes`. They follow
  the CUDA code line by line and give the same quads, splits, weights and filled holes. Simplification is quadric
  decimation (`decimate_quadric`, fast-simplification).
- Frames: TRELLIS.2's meshes live in the grid frame [-0.5, 0.5]^3 and GLBs in the LiTo frame, xyz_w = 2 (grid / scale +
  centre); inferred cells use `INFERENCE_NORMALIZATION` (centre 0, scale 0.99999).
- Heads: a head whose `extra_latent_inputs` name the tokens' xyz (`head_requires_latent_coord`) decodes only generators
  that output token xyz; given zeros instead it silently degrades, so `OVoxelHead.estimate` refuses None. The released
  head (`lito_ovoxel_head.ckpt`) reads no token xyz, so it decodes every generator of its tokenizer.
"""

import contextlib
import copy
import hashlib
import json
import os
import struct
import time
import typing as T

import numpy as np

import torch

from lito.models import sdf_mesh
from plibs.ppoint import PackedPoint

RESOLUTION = 1024  # O-Voxel voxels per axis
LATENT_GRID = 64  # O-Voxel latent cells per axis
INFERENCE_NORMALIZATION = dict(centre=[0.0, 0.0, 0.0], scale=0.99999)  # grid frame of inferred cells
PBR_LAYOUT = dict(base_color=slice(0, 3), metallic=slice(3, 4), roughness=slice(4, 5), alpha=slice(5, 6))  # attrs
SHAPE_DECODER = "shape_dec_next_dc_f16c32_fp16"  # TRELLIS.2-4B's shape decoder
MATERIAL_DECODER = "tex_dec_next_dc_f16c32_fp16"  # its material (PBR) decoder
#: TRELLIS.2-4B on Hugging Face (MIT), pinned, and the sha256 of the decoders' weights at that revision.
TRELLIS2_REPO = "microsoft/TRELLIS.2-4B"
TRELLIS2_REVISION = "af44b45f2e35a493886929c6d786e563ec68364d"
TRELLIS2_SHA256 = {
    f"{SHAPE_DECODER}.safetensors": "e3b718d3e43e4f8780e9a24ac6fff231811a67e3b058e336e10fe654c911d581",
    f"{MATERIAL_DECODER}.safetensors": "97ea69addea2ecd9312910f5f548234665eef51c088386180b7cd5b258645e3c",
}
# o_voxel `flexible_dual_grid_to_mesh`: the 4 voxels around the edge of voxel (i, j, k) along x, y, z, in quad order
EDGE_NEIGHBOR_OFFSETS = np.array(
    [
        [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],  # x axis
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],  # y axis
        [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],  # z axis
    ],
    dtype=np.int64,
)  # (3, 4, 3)
QUAD_SPLIT_1 = np.array([0, 1, 2, 0, 2, 3])  # diagonal v0 v2
QUAD_SPLIT_2 = np.array([0, 1, 3, 3, 1, 2])  # diagonal v1 v3
# FlexGEMM `grid_sample_3d(mode="trilinear")`: offsets of the 8 neighbours of a query point, in its order
TRILINEAR_OFFSETS = np.array(
    [[a, b, c] for a in (-0.5, 0.5) for b in (-0.5, 0.5) for c in (-0.5, 0.5)],
    dtype=np.float32,
)  # (8, 3)
FILL_HOLES_MAX_PERIMETER = 3e-2  # grid frame: TRELLIS.2's hole filling (CuMesh `fill_holes`), about 31 voxels
QUADRIC_AGGRESSIVENESS = 4.0  # fast_simplification's `agg` in `decimate_quadric` (its default 7 lost 3x more surface)
#: The GLB simplifications of `OVoxelMeshDecoder.decode`: none (the full mesh) or quadric (`decimate_quadric`).
SIMPLIFY_OPTIONS = ("none", "quadric")
NEAREST_VOXEL_RADIUS = 8  # voxels: how far `VoxelIndex.nearest` looks for a voxel
#: The steps of `OVoxelMeshDecoder.decode`, in order (a server reports progress under these names).
DECODE_STEPS = ["cells", "head", "shape", "material", "mesh", "simplify", "glb"]


# ---- the head -------------------------------------------------------------------------------------------------------
def head_requires_latent_coord(ovoxel_decoder_params: T.Mapping[str, T.Any]) -> bool:
    """
    Whether an O-Voxel head reads its tokens' xyz: any of its `extra_latent_inputs` (`latent_xyz`, `latent_xyz_encoded`,
    the Fourier encoding of the same xyz) names them.

    Args:
        ovoxel_decoder_params: the `params` of the head's `ovoxel_decoder_config`.

    Returns:
        True for a head that needs `latent_coord`.
    """
    names = ovoxel_decoder_params.get("extra_latent_inputs") or []
    return any(str(name).startswith("latent_xyz") for name in names)


def estimate_ovoxel_latents(
    ovoxel_decoder: torch.nn.Module,
    fpoint_latent: torch.Tensor,
    ovoxel_xyz_w: PackedPoint,
    latent_coord: T.Optional[torch.Tensor] = None,
    attn_backend: str = "pytorch",
) -> T.Dict[str, T.Optional[torch.Tensor]]:
    """
    Normalized TRELLIS.2 latents at given O-Voxel latent cells (`OVoxelDecoder`), as the head was trained.

    Args:
        ovoxel_decoder:
            the head (`lito.models.ovoxel_decoder.OVoxelDecoder`).
        fpoint_latent:
            (b, nl, dl) LiTo tokens.
        ovoxel_xyz_w:
            (bm, 3) packed LiTo-frame centres of the occupied 64^3 cells, one query per cell (`cell_centres_xyz_w`);
            seq_lens: cells per sample, in the batch order of fpoint_latent.
        latent_coord:
            (b, nl, 3) xyz_w of the LiTo tokens, or None (zeros).
        attn_backend:
            "xformers", "flash" or "pytorch".

    Returns:
        shape:
            (bm, cs) normalized shape latent at each cell.
        material:
            (bm, cm) normalized material latent at each cell, or None without the material head.
    """
    b, num_latent, dim_latent = fpoint_latent.shape
    if latent_coord is None:
        coord = torch.zeros(b * num_latent, 3, dtype=fpoint_latent.dtype, device=fpoint_latent.device)  # (bl, 3)
    else:
        assert latent_coord.shape[:2] == (b, num_latent), f"{latent_coord.shape=}, {fpoint_latent.shape=}"
        coord = latent_coord.reshape(b * num_latent, latent_coord.shape[-1])  # (bl, 3)
    out = ovoxel_decoder(
        latent_coord=PackedPoint(coord=coord, seq_lens=[num_latent] * b),  # (bl, 3)
        latent=fpoint_latent.reshape(b * num_latent, dim_latent),  # (bl, dl)
        ovoxel_xyz_w=ovoxel_xyz_w,  # (bm, 3)
        attn_backend=attn_backend,
    )
    return dict(shape=out["shape"], material=out["material"])


_MPS_FALLBACK: T.Optional[bool] = None


def mps_fallback_active() -> bool:
    """
    Whether ops without an MPS kernel fall back to the CPU. torch reads PYTORCH_ENABLE_MPS_FALLBACK when it is first
    imported, so setting it later has no effect: probed once with `aten::unique_dim`, an op the head needs.

    Returns:
        True if `torch.unique(..., dim=0)` runs on an MPS tensor.
    """
    global _MPS_FALLBACK
    if _MPS_FALLBACK is None:
        try:
            torch.unique(torch.zeros(2, 2, device="mps"), dim=0)
            _MPS_FALLBACK = True
        except NotImplementedError:
            _MPS_FALLBACK = False
    return _MPS_FALLBACK


def cell_centres_xyz_w(
    ovoxel_ijk: torch.Tensor,
    normalization: T.Dict[str, T.Any],
) -> torch.Tensor:
    """
    LiTo world-frame centres of O-Voxel latent cells.

    Args:
        ovoxel_ijk: (n, 3) int index (i, j, k) along (x, y, z), in [0, 64).
        normalization: the grid frame: centre (3,) and scale (); grid xyz = (0.5 xyz_w - centre) scale.

    Returns:
        (n, 3) float32, inside (-1, 1)^3, on ovoxel_ijk's device.
    """
    grid = (ovoxel_ijk.cpu().double() + 0.5) / LATENT_GRID - 0.5  # (n, 3) grid frame; float64 on the CPU (not MPS)
    centre = torch.as_tensor(normalization["centre"], dtype=torch.float64)  # (3,)
    xyz_w = 2.0 * (grid / float(normalization["scale"]) + centre)  # (n, 3)
    return xyz_w.float().to(device=ovoxel_ijk.device)


class OVoxelHead(torch.nn.Module):
    """An O-Voxel head (`OVoxelDecoder`), the latent statistics it was trained with, and where it came from (`info`)."""

    def __init__(
        self,
        ovoxel_decoder_config: T.Mapping[str, T.Any],
        info: T.Optional[T.Dict[str, T.Any]] = None,
    ):
        """
        Args:
            ovoxel_decoder_config: target / params of the head, as a training config holds it.
            info: provenance and labels (`load_ovoxel_head`).
        """
        super().__init__()
        from lito.script_utils import config_utils

        self.ovoxel_decoder = config_utils.instantiate_from_config(dict(ovoxel_decoder_config))
        self.requires_latent_coord = head_requires_latent_coord(ovoxel_decoder_config["params"])
        for kind in ["shape", "material"]:
            dim = getattr(self.ovoxel_decoder, f"dim_{kind}")
            self.register_buffer(f"ovoxel_{kind}_mean", torch.zeros(dim))  # (dim,)
            self.register_buffer(f"ovoxel_{kind}_std", torch.ones(dim))  # (dim,)
        self.info = dict(info or {})

    def denormalize(
        self,
        latent: torch.Tensor,
        kind: str,
    ) -> torch.Tensor:
        """
        The head's normalized outputs -> raw TRELLIS.2 latents.

        Args:
            latent: (n, c) normalized latents.
            kind: "shape" or "material".

        Returns:
            (n, c) float32.
        """
        mean = getattr(self, f"ovoxel_{kind}_mean")  # (c,)
        std = getattr(self, f"ovoxel_{kind}_std")  # (c,)
        return latent.float() * std + mean

    @torch.no_grad()
    def estimate(
        self,
        fpoint_latent: torch.Tensor,
        ovoxel_ijk: torch.Tensor,
        latent_coord: T.Optional[torch.Tensor] = None,
        with_material: bool = True,
        attn_backend: str = "pytorch",
        autocast_dtype: T.Optional[torch.dtype] = torch.bfloat16,
    ) -> T.Dict[str, T.Optional[torch.Tensor]]:
        """
        Raw TRELLIS.2 latents at one object's cells: the head under autocast, de-normalized in fp32.

        Args:
            fpoint_latent:
                (1, nl, dl) LiTo tokens, on the head's device.
            ovoxel_ijk:
                (n, 3) int index of the occupied 64^3 cells, in [0, 64).
            latent_coord:
                (1, nl, 3) xyz_w of the tokens, or None. Read only by a head that `requires_latent_coord`.
            with_material:
                also the material latent.
            attn_backend:
                "xformers", "flash" or "pytorch" (CPU / MPS).
            autocast_dtype:
                dtype of the head's autocast (bfloat16: training's bf16-mixed), or None for fp32.

        Returns:
            shape: (n, 32) float32 raw shape latent.
            material: (n, 32) float32 raw material latent, or None.

        Raises:
            ValueError: a head that reads token xyz got None.
        """
        device = next(self.parameters()).device
        if device.type == "mps" and not mps_fallback_active():
            raise RuntimeError(
                "the O-Voxel head's voxel-windowed attention uses ops without an MPS kernel (aten::unique_dim): set "
                "PYTORCH_ENABLE_MPS_FALLBACK=1 before torch is imported, as the demo does"
            )
        if self.requires_latent_coord and latent_coord is None:
            raise ValueError(
                f"O-Voxel head {self.info.get('label')!r} reads the tokens' xyz, which this generator does not output"
            )
        xyz_w = cell_centres_xyz_w(ovoxel_ijk=ovoxel_ijk.to(device), normalization=INFERENCE_NORMALIZATION)  # (n, 3)
        with torch.autocast(
            device_type=device.type, dtype=autocast_dtype or torch.float32, enabled=autocast_dtype is not None
        ):
            est = estimate_ovoxel_latents(
                ovoxel_decoder=self.ovoxel_decoder,
                fpoint_latent=fpoint_latent.to(device),  # (1, nl, dl)
                ovoxel_xyz_w=PackedPoint(coord=xyz_w, seq_lens=[int(xyz_w.shape[0])]),  # (n, 3)
                latent_coord=latent_coord.to(device) if self.requires_latent_coord else None,
                attn_backend=attn_backend,
            )
        material = None
        if with_material and est["material"] is not None:
            material = self.denormalize(est["material"], kind="material")  # (n, 32)
        return dict(shape=self.denormalize(est["shape"], kind="shape"), material=material)


def load_ovoxel_head(checkpoint_path: str) -> OVoxelHead:
    """
    An O-Voxel head from its release file (`lito_ovoxel_head.ckpt`) or from a training checkpoint of
    `LightTokenizationTrainer`: built from the checkpoint's own `ovoxel_decoder_config`, loaded strictly, with its
    latent statistics. Whether it reads token xyz is read from that config (`head_requires_latent_coord`).

    Args:
        checkpoint_path: local path.

    Returns:
        the head on the CPU, in eval mode, without grad, with info: name, iteration, label, requires_latent_coord,
        encoder_digest (`sdf_mesh.tensor_digest` of the token encoder it was trained on, or None if unknown).

    Raises:
        RuntimeError: the checkpoint has no O-Voxel head, or its tensors do not fit the config.
    """
    ckpt = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    head_config = ckpt["config"]["plm_config"]["params"].get("ovoxel_decoder_config")
    if not head_config:
        raise RuntimeError(f"{checkpoint_path}: the checkpoint's config has no ovoxel_decoder_config")
    sd = ckpt["state_dict"]
    head = OVoxelHead(ovoxel_decoder_config=head_config)
    sdf_mesh.load_prefix_strict(head.ovoxel_decoder, sd, prefix="ovoxel_decoder.")
    for kind in ["shape", "material"]:
        for stat in ["mean", "std"]:
            name = f"ovoxel_{kind}_{stat}"
            if name not in sd:
                raise RuntimeError(f"{checkpoint_path}: no {name} buffer (the head's latent statistics)")
            getattr(head, name).copy_(sd[name].float())
    assert bool((head.ovoxel_shape_std > 0).all() and (head.ovoxel_material_std > 0).all()), "std must be positive"
    release = ckpt.get("release") or {}
    digest = release.get("encoder_digest")
    if digest is None and any(k.startswith("fpoint_encoder.") for k in sd):  # a training checkpoint
        digest = sdf_mesh.tensor_digest(sd, prefix="fpoint_encoder.")
    name = release.get("name") or ckpt["config"].get("name") or os.path.splitext(os.path.basename(checkpoint_path))[0]
    iteration = release.get("iteration", ckpt.get("global_step"))
    head.info = dict(
        name=name,
        iteration=iteration,
        label=f"{name} @{int(iteration) // 1000}K" if iteration else name,
        requires_latent_coord=head.requires_latent_coord,
        encoder_digest=digest,
    )
    del ckpt, sd
    return head.eval().requires_grad_(False)


# ---- mesh and attributes, numpy -------------------------------------------------------------------------------------
def voxel_keys(
    ijk: np.ndarray,
    resolution: int = RESOLUTION,
) -> np.ndarray:
    """
    Linear keys of voxels: (i res + j) res + k.

    Args:
        ijk: (..., 3) int voxel index in [0, res).
        resolution: voxels per axis.

    Returns:
        (...) int64.
    """
    ijk = np.asarray(ijk, dtype=np.int64)
    return (ijk[..., 0] * resolution + ijk[..., 1]) * resolution + ijk[..., 2]


def dual_grid_to_mesh(
    voxel_ijk: np.ndarray,
    dual_vertices: np.ndarray,
    intersected: np.ndarray,
    split_weight: T.Optional[np.ndarray],
    resolution: int = RESOLUTION,
) -> T.Dict[str, np.ndarray]:
    """
    o_voxel's `flexible_dual_grid_to_mesh(train=False)` with aabb [-0.5, 0.5]^3, in numpy (the original needs its CUDA
    hashmap): a quad per flagged edge whose 4 voxels exist (`EDGE_NEIGHBOR_OFFSETS`, out-of-grid neighbours missing),
    listed by voxel, then axis, as its boolean indexing lists them; each quad split along diagonal v0 v2 where
    s0 s2 > s1 s3, else v1 v3 (with split weights), or by the original's "min-angle" rule (without). float32 as the
    original, so the quads, splits and vertices are the same.

    Args:
        voxel_ijk: (m, 3) int voxel index in [0, res), unique.
        dual_vertices: (m, 3) float dual vertex in voxel units.
        intersected: (m, 3) bool edge flags along x, y, z.
        split_weight: (m,) or (m, 1) float split weights, or None (min-angle rule).
        resolution: voxels per axis.

    Returns:
        vertices: (m, 3) float32 grid frame, one per voxel (unreferenced ones included, as the original);
        faces: (2 l, 3) int64 rows of voxel_ijk.
    """
    ijk = np.ascontiguousarray(voxel_ijk, dtype=np.int64)  # (m, 3)
    m = ijk.shape[0]
    vertices = (ijk.astype(np.float32) + np.asarray(dual_vertices, dtype=np.float32)) * np.float32(1.0 / resolution)
    vertices = vertices + np.float32(-0.5)  # (m, 3), as (coords + dual) * voxel_size + aabb[0]
    if m == 0:
        return dict(vertices=vertices.reshape(0, 3), faces=np.zeros((0, 3), dtype=np.int64))
    keys = voxel_keys(ijk, resolution)  # (m,)
    order = np.argsort(keys, kind="stable")  # (m,)
    sorted_keys = keys[order]  # (m,)
    owner, axis = np.nonzero(np.asarray(intersected, dtype=bool))  # (q,), (q,): by voxel, then axis
    neighbours = ijk[owner][:, None, :] + EDGE_NEIGHBOR_OFFSETS[axis]  # (q, 4, 3)
    inside = np.all((neighbours >= 0) & (neighbours < resolution), axis=2)  # (q, 4)
    nb_keys = voxel_keys(neighbours, resolution)  # (q, 4)
    pos = np.minimum(np.searchsorted(sorted_keys, nb_keys), m - 1)  # (q, 4)
    found = inside & (sorted_keys[pos] == nb_keys)  # (q, 4)
    quads = order[pos[found.all(axis=1)]]  # (l, 4) rows of voxel_ijk
    if split_weight is not None:
        w = np.asarray(split_weight, dtype=np.float32).reshape(m)[quads]  # (l, 4)
        first = w[:, 0] * w[:, 2] > w[:, 1] * w[:, 3]  # (l,)
    else:

        def alignment(tris: np.ndarray) -> np.ndarray:
            """
            |n0 . n1| of a candidate split, with the original's index pattern.

            Args:
                tris: (l, 6) the split's two triangles.

            Returns:
                (l,) float32
            """
            v = vertices
            n0 = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])  # (l, 3)
            n1 = np.cross(v[tris[:, 2]] - v[tris[:, 1]], v[tris[:, 3]] - v[tris[:, 1]])  # (l, 3)
            return np.abs((n0 * n1).sum(axis=1))

        first = alignment(quads[:, QUAD_SPLIT_1]) > alignment(quads[:, QUAD_SPLIT_2])  # (l,)
    faces = np.where(first[:, None], quads[:, QUAD_SPLIT_1], quads[:, QUAD_SPLIT_2]).reshape(-1, 3)  # (2 l, 3)
    return dict(vertices=vertices, faces=faces.astype(np.int64))


def sparse_trilinear(
    voxel_ijk: np.ndarray,
    attrs: np.ndarray,
    xyz_voxel: np.ndarray,
    resolution: int = RESOLUTION,
    chunk: int = 1 << 20,
) -> np.ndarray:
    """
    FlexGEMM's `grid_sample_3d(mode="trilinear")` on a sparse voxel grid, in numpy (its torch reference,
    `GridSample3dTorch._trilinear`): voxel i's value sits at its centre i + 0.5; a query point q reads the 8 voxels
    trunc(q +- 0.5) (`TRILINEAR_OFFSETS`) with weights prod(1 - |n + 0.5 - q|); missing or out-of-grid voxels are
    dropped and the weights renormalized (all missing: 0).

    Args:
        voxel_ijk: (m, 3) int voxel index in [0, res), unique.
        attrs: (m, c) float values.
        xyz_voxel: (k, 3) query points in voxel units: (grid xyz - origin) / voxel size.
        resolution: voxels per axis.
        chunk: query points per batch (memory).

    Returns:
        (k, c) float32.
    """
    keys = voxel_keys(voxel_ijk, resolution)  # (m,)
    order = np.argsort(keys, kind="stable")  # (m,)
    sorted_keys = keys[order]  # (m,)
    values = np.asarray(attrs, dtype=np.float32)[order]  # (m, c) in key order
    m, c = values.shape
    q_all = np.asarray(xyz_voxel, dtype=np.float32)  # (k, 3)
    out = np.zeros((q_all.shape[0], c), dtype=np.float32)
    if m == 0:
        return out
    for start in range(0, q_all.shape[0], chunk):
        q = q_all[start : start + chunk]  # (s, 3)
        acc = np.zeros((q.shape[0], c), dtype=np.float32)
        wsum = np.zeros(q.shape[0], dtype=np.float32)
        for off in TRILINEAR_OFFSETS:
            n = np.trunc(q + off).astype(np.int64)  # (s, 3): `.int()` truncates toward zero
            inside = np.all((n >= 0) & (n < resolution), axis=1)  # (s,)
            nk = voxel_keys(n, resolution)  # (s,)
            pos = np.minimum(np.searchsorted(sorted_keys, nk), m - 1)  # (s,)
            found = inside & (sorted_keys[pos] == nk)  # (s,)
            w = np.prod(1.0 - np.abs(n.astype(np.float32) + np.float32(0.5) - q), axis=1, dtype=np.float32)  # (s,)
            w = np.where(found, w, np.float32(0.0))
            acc += w[:, None] * values[pos]
            wsum += w
        out[start : start + q.shape[0]] = acc / np.maximum(wsum, np.float32(1e-12))[:, None]
    return out


class VoxelIndex:
    """
    Lookups in a sparse voxel grid by voxel index (sorted linear keys): which row holds a voxel, which query points have
    a voxel among their trilinear neighbours, and a near voxel for those that have none.
    """

    def __init__(
        self,
        voxel_ijk: np.ndarray,
        resolution: int = RESOLUTION,
    ):
        """
        Args:
            voxel_ijk: (m, 3) int voxel index in [0, res), unique.
            resolution: voxels per axis.
        """
        keys = voxel_keys(voxel_ijk, resolution)  # (m,)
        self.order = np.argsort(keys, kind="stable")  # (m,)
        self.sorted_keys = keys[self.order]  # (m,)
        self.resolution = resolution

    def rows(
        self,
        ijk: np.ndarray,
    ) -> np.ndarray:
        """
        Args:
            ijk: (..., 3) int voxel index, any (out-of-grid ones have no voxel).

        Returns:
            (...) int64 row of each voxel in voxel_ijk, -1 where there is none.
        """
        ijk = np.asarray(ijk, dtype=np.int64)
        m = len(self.sorted_keys)
        if m == 0:
            return np.full(ijk.shape[:-1], -1, dtype=np.int64)
        inside = np.all((ijk >= 0) & (ijk < self.resolution), axis=-1)  # (...)
        nk = voxel_keys(ijk, self.resolution)  # (...)
        pos = np.minimum(np.searchsorted(self.sorted_keys, nk), m - 1)  # (...)
        return np.where(inside & (self.sorted_keys[pos] == nk), self.order[pos], -1)

    def has_trilinear_support(
        self,
        xyz_voxel: np.ndarray,
    ) -> np.ndarray:
        """
        Args:
            xyz_voxel: (k, 3) query points in voxel units, as `sparse_trilinear`'s.

        Returns:
            (k,) bool: some of the point's 8 trilinear neighbours (`TRILINEAR_OFFSETS`) exist. Without, the trilinear
            lookup (`sparse_trilinear`, FlexGEMM's) gives 0.
        """
        q = np.asarray(xyz_voxel, dtype=np.float32)  # (k, 3)
        n = np.trunc(q[:, None, :] + TRILINEAR_OFFSETS).astype(np.int64)  # (k, 8, 3), as `sparse_trilinear`
        return (self.rows(n) >= 0).any(axis=1)

    def nearest(
        self,
        xyz_voxel: np.ndarray,
        max_radius: int = NEAREST_VOXEL_RADIUS,
    ) -> np.ndarray:
        """
        A near voxel of each query point: the voxel whose centre is closest to the point among those of the first
        non-empty cube shell around the point's voxel (Chebyshev distance 0, 1, ..., max_radius), so at most sqrt(3)
        times farther than the nearest voxel.

        Args:
            xyz_voxel: (k, 3) query points in voxel units.
            max_radius: last shell searched.

        Returns:
            (k,) int64 rows of voxel_ijk, -1 where no voxel lies within max_radius.
        """
        q = np.asarray(xyz_voxel, dtype=np.float64)  # (k, 3)
        base = np.floor(q).astype(np.int64)  # (k, 3) the points' voxels
        out = np.full(len(q), -1, dtype=np.int64)
        todo = np.arange(len(q))  # points without a voxel yet
        for r in range(max_radius + 1):
            if len(todo) == 0:
                break
            g = np.arange(-r, r + 1)
            shell = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)  # ((2r + 1)^3, 3)
            shell = shell[np.abs(shell).max(axis=1) == r]  # (s, 3)
            cand = base[todo][:, None, :] + shell  # (t, s, 3)
            rows = self.rows(cand)  # (t, s)
            dist = np.linalg.norm(cand + 0.5 - q[todo][:, None, :], axis=2)  # (t, s) to the voxel centres
            dist = np.where(rows >= 0, dist, np.inf)
            best = dist.argmin(axis=1)  # (t,)
            found = np.isfinite(dist[np.arange(len(todo)), best])  # (t,)
            out[todo[found]] = rows[np.arange(len(todo)), best][found]
            todo = todo[~found]
        return out


def grid_to_lito(
    xyz: np.ndarray,
    normalization: T.Dict[str, T.Any],
) -> np.ndarray:
    """
    O-Voxel grid frame -> LiTo frame, xyz_w = 2 (grid / scale + centre).

    Args:
        xyz: (n, 3) grid-frame points.
        normalization: centre (3,) and scale ().

    Returns:
        (n, 3) float32.
    """
    centre = np.asarray(normalization["centre"], dtype=np.float32)  # (3,)
    return (2.0 * (np.asarray(xyz, dtype=np.float32) / np.float32(normalization["scale"]) + centre)).astype(np.float32)


def lito_to_grid(
    xyz: np.ndarray,
    normalization: T.Dict[str, T.Any],
) -> np.ndarray:
    """
    LiTo frame -> O-Voxel grid frame, the inverse of `grid_to_lito`: grid = (xyz_w / 2 - centre) scale.

    Args:
        xyz: (n, 3) LiTo-frame points.
        normalization: centre (3,) and scale ().

    Returns:
        (n, 3) float32.
    """
    centre = np.asarray(normalization["centre"], dtype=np.float32)  # (3,)
    return ((0.5 * np.asarray(xyz, dtype=np.float32) - centre) * np.float32(normalization["scale"])).astype(np.float32)


# ---- holes ----------------------------------------------------------------------------------------------------------
def boundary_loops(
    faces: np.ndarray,
    num_vertices: int,
) -> T.Dict[str, T.Any]:
    """
    A mesh's boundary loops as CuMesh finds them (`get_boundary_info` .. `get_boundary_loops`, connectivity.cu), in
    numpy. Boundary edges are the edges of one face. Two boundary edges join where they meet at a manifold vertex (at
    most 2 boundary edges, no edge of 3+ faces), so the boundary splits at non-manifold vertices; a component is a loop
    if each vertex of each of its edges has another of its edges. A loop through a non-manifold vertex is still found
    (it closes through its other vertices); a chain ending at one, like a fin's free edges, is not a loop.

    Args:
        faces: (f, 3) int vertex indices.
        num_vertices: v.

    Returns:
        edges: (b, 2) int64 boundary edges as their face lists them (a -> b), in CuMesh's order (by (min, max) vertex);
        loop: (b,) int64 loop of each edge in [0, num_loops), numbered by first edge as CuMesh, -1 off loops;
        num_loops: int.
    """
    import scipy.sparse
    import scipy.sparse.csgraph

    f = np.asarray(faces, dtype=np.int64)  # (f, 3)
    half = np.stack([f, np.roll(f, -1, axis=1)], axis=2).reshape(-1, 2)  # (3f, 2) edges 01, 12, 20 of each face
    key = (half.min(axis=1) << 32) | half.max(axis=1)  # (3f,) CuMesh's edge key
    order = np.argsort(key, kind="stable")  # (3f,)
    sorted_key = key[order]
    start = np.flatnonzero(np.r_[True, sorted_key[1:] != sorted_key[:-1]])  # (e,) first half-edge of each edge
    count = np.diff(np.r_[start, len(sorted_key)])  # (e,) faces of each edge
    edges = half[order[start[count == 1]]]  # (b, 2)
    num_b = len(edges)
    if num_b == 0:
        return dict(edges=edges, loop=np.zeros(0, dtype=np.int64), num_loops=0)
    nonmanifold = sorted_key[start[count > 2]]  # (n,) keys of edges with 3+ faces
    on_nonmanifold_edge = np.zeros(num_vertices, dtype=bool)  # (v,)
    on_nonmanifold_edge[nonmanifold >> 32] = True
    on_nonmanifold_edge[nonmanifold & 0xFFFFFFFF] = True
    inc_v = np.concatenate([edges[:, 0], edges[:, 1]])  # (2b,) vertex -> boundary edge incidences
    inc_b = np.concatenate([np.arange(num_b), np.arange(num_b)])  # (2b,)
    num_bound = np.bincount(inc_v, minlength=num_vertices)  # (v,)
    manifold = (num_bound <= 2) & ~on_nonmanifold_edge  # (v,) `get_vertex_is_manifold`
    # join the two boundary edges of each manifold boundary vertex (`get_manifold_boundary_adjacency`)
    by_v = np.argsort(inc_v, kind="stable")  # (2b,)
    sv, sb = inc_v[by_v], inc_b[by_v]
    first = np.flatnonzero(np.r_[True, sv[1:] != sv[:-1]])  # (u,) first incidence of each boundary vertex
    pair = first[(num_bound[sv[first]] == 2) & manifold[sv[first]]]  # (p,)
    graph = scipy.sparse.coo_matrix((np.ones(len(pair)), (sb[pair], sb[pair + 1])), shape=(num_b, num_b))
    _, comp = scipy.sparse.csgraph.connected_components(graph, directed=False)  # (b,) numbered by first edge
    comp = comp.astype(np.int64)
    # loops: each edge's vertices have another edge of its component (`is_bound_conn_comp_loop_kernel`)
    _, group, group_size = np.unique(inc_v * (comp.max() + 1) + comp[inc_b], return_inverse=True, return_counts=True)
    inc_ok = group_size[group] >= 2  # (2b,)
    is_loop = np.ones(comp.max() + 1, dtype=bool)  # (c,)
    is_loop[comp[~(inc_ok[:num_b] & inc_ok[num_b:])]] = False
    loop_id = np.cumsum(is_loop) - 1  # (c,)
    return dict(edges=edges, loop=np.where(is_loop[comp], loop_id[comp], -1), num_loops=int(is_loop.sum()))


def fill_small_holes(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_perimeter: float,
) -> T.Dict[str, T.Any]:
    """
    TRELLIS.2's hole filling, in numpy (CuMesh `fill_holes`, clean_up.cu, which TRELLIS.2 runs on every decoded mesh and
    in its GLB export): each `boundary_loops` loop shorter than max_perimeter gets a vertex at the mean of its edges'
    midpoints and a fan of faces from its edges to it. CuMesh writes a fan face as (max, min, new) and leaves
    orientation to a later pass; here each runs against its edge's face, (b, a, new), so a filled hole is oriented as
    its rim. One pass, as CuMesh's: a fill can make vertices manifold, so another pass finds a few more loops.

    Args:
        vertices: (v, 3) float.
        faces: (f, 3) int.
        max_perimeter: in the vertices' units (`FILL_HOLES_MAX_PERIMETER` in the grid frame).

    Returns:
        vertices: (v + h, 3) float32, the h new vertices last; faces: (f + e, 3) int64, the fan faces last;
        num_holes: h, the holes filled; num_loops: the boundary loops before.
    """
    v = np.asarray(vertices, dtype=np.float32)  # (v, 3)
    f = np.asarray(faces, dtype=np.int64)  # (f, 3)
    found = boundary_loops(faces=f, num_vertices=len(v))
    on_loop = found["loop"] >= 0
    edges, loop = found["edges"][on_loop], found["loop"][on_loop]  # (e, 2), (e,)
    length = np.linalg.norm(v[edges[:, 1]] - v[edges[:, 0]], axis=1)  # (e,)
    small = np.bincount(loop, weights=length, minlength=found["num_loops"]) < max_perimeter  # (l,)
    keep = np.flatnonzero(small[loop])  # (e',)
    keep = keep[np.argsort(loop[keep], kind="stable")]  # by hole, then edge, as CuMesh lists them
    edges, hole = edges[keep], (np.cumsum(small) - 1)[loop[keep]]  # (e', 2), (e',) hole of each edge
    num_holes = int(small.sum())
    if num_holes == 0:
        return dict(vertices=v, faces=f, num_holes=0, num_loops=found["num_loops"])
    midpoint = 0.5 * (v[edges[:, 0]].astype(np.float64) + v[edges[:, 1]])  # (e', 3)
    centre = np.stack([np.bincount(hole, weights=midpoint[:, k], minlength=num_holes) for k in range(3)], axis=1)
    centre /= np.maximum(np.bincount(hole, minlength=num_holes), 1)[:, None]  # (h, 3)
    fan = np.stack([edges[:, 1], edges[:, 0], len(v) + hole], axis=1)  # (e', 3) b, a, the hole's vertex
    return dict(
        vertices=np.concatenate([v, centre.astype(np.float32)]),
        faces=np.concatenate([f, fan]),
        num_holes=num_holes,
        num_loops=found["num_loops"],
    )


# ---- simplification for GLBs ----------------------------------------------------------------------------------------
def decimate_quadric(
    vertices: np.ndarray,
    faces: np.ndarray,
    num_faces: int,
) -> T.Dict[str, np.ndarray]:
    """
    Quadric decimation (Garland-Heckbert) on the CPU: fast_simplification (pyvista's fast-simplification, Fast Quadric
    Mesh Simplification; `pixi run setup_pbr_mesh`) at `QUADRIC_AGGRESSIVENESS`, else open3d's, 10-30x slower. Vertices
    no face uses are dropped first (a dual grid keeps one per voxel). On two decodes to 200K faces (2.6M / 6.2M faces,
    filled before and after) it took 0.7 / 1.6 s on an M-series Mac and lost 0.05 voxel of surface at the 99th
    percentile; CuMesh's simplification let 3-6x more of the surface be seen through.

    At this aggressiveness fast_simplification can stop short of num_faces: its error threshold stops growing after 100
    passes, and it never collapses an edge between a boundary vertex and an interior one, which the head's triangle
    soups have many of. One 5.3M-face decode (130K boundary edges) came out at 276K faces for 200K, in 6.8 s.

    Args:
        vertices: (v, 3)
        faces: (f, 3)
        num_faces: target triangle count (see above: met on closed surfaces, not always on the head's meshes).

    Returns:
        vertices (v', 3) float32, faces (f', 3) int64.
    """
    f = np.asarray(faces, dtype=np.int64)  # (f, 3)
    used = np.unique(f)  # (v',)
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    v, f = np.asarray(vertices, dtype=np.float64)[used], remap[f]  # (v', 3), (f, 3)
    if len(f) <= num_faces:
        return dict(vertices=v.astype(np.float32), faces=f)
    try:
        import fast_simplification
    except ImportError:
        import open3d as o3d

        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(f.astype(np.int32)))
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=int(num_faces), boundary_weight=1.0)
        mesh.remove_degenerate_triangles()
        mesh.remove_unreferenced_vertices()
        return dict(vertices=np.asarray(mesh.vertices, dtype=np.float32), faces=np.asarray(mesh.triangles, np.int64))
    out_v, out_f = fast_simplification.simplify(
        v, f.astype(np.int32), target_count=int(num_faces), agg=QUADRIC_AGGRESSIVENESS
    )
    return dict(vertices=out_v.astype(np.float32), faces=out_f.astype(np.int64))


def simplify_for_glb(
    vertices: np.ndarray,
    faces: np.ndarray,
    num_faces: int,
    normalization: T.Dict[str, T.Any],
    fill_holes: bool = False,
    timing: T.Optional[T.Dict[str, float]] = None,
    check: T.Optional[T.Dict[str, T.Any]] = None,
) -> T.Dict[str, np.ndarray]:
    """
    A decoded mesh for its GLB: holes kept or filled, simplified or not. With fill_holes, the holes whose perimeter is
    below `FILL_HOLES_MAX_PERIMETER` (about 31 voxels) are filled before the simplification and after, as TRELLIS.2's
    GLB export; on two decodes this cut the full meshes' see-through pixels 5x and 2x. The fill adds about 1% faces, so
    a filled GLB can exceed num_faces slightly, as TRELLIS.2's; `decimate_quadric` can also stop short of num_faces.

    Args:
        vertices: (v, 3) grid frame.
        faces: (f, 3)
        num_faces: target triangle count of `decimate_quadric`; 0 keeps the full mesh, as does a mesh within the count.
        normalization: the grid frame.
        fill_holes: fill small holes (above).
        timing: gets the seconds of `fill` (`fill_small_holes`).
        check: gets the method ("none" or "quadric") and, with fill_holes, the holes filled as filled_holes.

    Returns:
        vertices: (v', 3) float32 grid frame; vertices_lito: (v', 3) float32; faces: (f', 3) int64.
    """
    timing = {} if timing is None else timing
    check = {} if check is None else check
    v_grid = np.asarray(vertices, dtype=np.float32)  # (v, 3)
    f = np.asarray(faces, dtype=np.int64)  # (f, 3)
    simplify = 0 < num_faces < int(f.shape[0])
    check["method"] = "quadric" if simplify else "none"
    lito_perimeter = FILL_HOLES_MAX_PERIMETER * 2.0 / float(normalization["scale"])  # grid -> LiTo lengths

    def fill(v: np.ndarray, faces_: np.ndarray, max_perimeter: float) -> T.Tuple[np.ndarray, np.ndarray]:
        t0 = time.time()
        out = fill_small_holes(vertices=v, faces=faces_, max_perimeter=max_perimeter)
        timing["fill"] = round(timing.get("fill", 0.0) + time.time() - t0, 2)
        check["filled_holes"] = check.get("filled_holes", 0) + out["num_holes"]
        return out["vertices"], out["faces"]

    if fill_holes:
        v_grid, f = fill(v_grid, f, FILL_HOLES_MAX_PERIMETER)
    v_lito = grid_to_lito(v_grid, normalization)  # (v, 3)
    if not simplify:
        return dict(vertices=v_grid, vertices_lito=v_lito, faces=f)
    redo = decimate_quadric(vertices=v_lito, faces=f, num_faces=num_faces)
    v_lito, f = redo["vertices"], redo["faces"]
    if fill_holes:
        v_lito, f = fill(v_lito, f, lito_perimeter)
    return dict(vertices=lito_to_grid(v_lito, normalization), vertices_lito=v_lito, faces=f)


# ---- GLB ------------------------------------------------------------------------------------------------------------
_FLOAT, _UNSIGNED_INT = 5126, 5125
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963
_GLTF_TYPES = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}


class GlbBuilder:
    """Accumulates glTF 2.0 objects and one binary buffer; `to_bytes` writes the .glb."""

    def __init__(self):
        self.bin = bytearray()
        self.gltf = dict(
            asset=dict(version="2.0", generator="lito ovoxel_mesh"),
            buffers=[],
            bufferViews=[],
            accessors=[],
            materials=[],
            meshes=[],
            nodes=[],
            scenes=[dict(nodes=[])],
            scene=0,
        )

    def buffer_view(self, data: bytes, target: int) -> int:
        """Append bytes (4-byte aligned) as a buffer view; returns its index."""
        while len(self.bin) % 4 != 0:
            self.bin.append(0)
        self.gltf["bufferViews"].append(dict(buffer=0, byteOffset=len(self.bin), byteLength=len(data), target=target))
        self.bin.extend(data)
        return len(self.gltf["bufferViews"]) - 1

    def accessor(
        self,
        array: np.ndarray,
        target: int,
        with_bounds: bool = False,
    ) -> int:
        """
        A tightly packed accessor of a (n,) or (n, k) array: float32, or uint32 for integer (index) arrays.

        Args:
            array: the data.
            target: `_ARRAY_BUFFER` (vertex attributes) or `_ELEMENT_ARRAY_BUFFER` (indices).
            with_bounds: write min / max (required for POSITION).

        Returns:
            the accessor's index.
        """
        if np.issubdtype(array.dtype, np.integer):
            data, component = np.ascontiguousarray(array, dtype=np.uint32), _UNSIGNED_INT
        else:
            data, component = np.ascontiguousarray(array, dtype=np.float32), _FLOAT
        k = 1 if data.ndim == 1 else data.shape[1]
        acc = dict(
            bufferView=self.buffer_view(data.tobytes(), target=target),
            componentType=component,
            count=int(data.shape[0]),
            type=_GLTF_TYPES[k],
        )
        if with_bounds:
            flat = data.reshape(data.shape[0], k)
            acc["min"] = flat.min(axis=0).tolist()
            acc["max"] = flat.max(axis=0).tolist()
        self.gltf["accessors"].append(acc)
        return len(self.gltf["accessors"]) - 1

    def mesh(self, attributes: T.Dict[str, int], indices: int, material: T.Dict[str, T.Any]) -> None:
        """One mesh of one triangle primitive, with its material and its node in the scene."""
        self.gltf["materials"].append(material)
        primitive = dict(attributes=attributes, indices=indices, material=len(self.gltf["materials"]) - 1, mode=4)
        self.gltf["meshes"].append(dict(name="mesh", primitives=[primitive]))
        self.gltf["nodes"].append(dict(mesh=len(self.gltf["meshes"]) - 1, name="mesh"))
        self.gltf["scenes"][0]["nodes"].append(len(self.gltf["nodes"]) - 1)

    def to_bytes(self) -> bytes:
        """The .glb: 12-byte header, JSON chunk (space-padded), BIN chunk (zero-padded)."""
        gltf = {k: v for k, v in self.gltf.items() if not (isinstance(v, list) and len(v) == 0)}
        while len(self.bin) % 4 != 0:
            self.bin.append(0)
        gltf["buffers"] = [dict(byteLength=len(self.bin))]
        js = json.dumps(gltf, separators=(",", ":")).encode()
        js += b" " * ((4 - len(js) % 4) % 4)
        total = 12 + 8 + len(js) + 8 + len(self.bin)
        out = bytearray(struct.pack("<III", 0x46546C67, 2, total))
        out += struct.pack("<II", len(js), 0x4E4F534A) + js
        out += struct.pack("<II", len(self.bin), 0x004E4942) + bytes(self.bin)
        return bytes(out)


def glb_bytes(
    vertices_lito: np.ndarray,
    faces: np.ndarray,
    attrs: T.Optional[np.ndarray],
) -> bytes:
    """
    The GLB of a decoded mesh (binary glTF 2.0, LiTo frame, Z up), one double-sided material: with attributes, PBR per
    vertex, COLOR_0 = base colour (sRGB -> linear, so a viewer shows the decoded values) + alpha, and the custom
    attributes _METALLIC / _ROUGHNESS (three.js names them _metallic / _roughness); without, geometry with a neutral
    grey. No normals: viewers shade flat, as dual-grid meshes have no consistent orientation.

    Args:
        vertices_lito: (v, 3) LiTo frame.
        faces: (f, 3)
        attrs: (v, 6) per-vertex PBR in [0, 1] (`PBR_LAYOUT`), or None.

    Returns:
        the .glb bytes.
    """
    b = GlbBuilder()
    v = int(vertices_lito.shape[0])
    attributes = dict(POSITION=b.accessor(np.asarray(vertices_lito), target=_ARRAY_BUFFER, with_bounds=True))
    if attrs is None:
        grey = [*sdf_mesh.srgb_to_linear(np.full(3, 0.72)).tolist(), 1.0]
        material = dict(
            name="neutral",
            pbrMetallicRoughness=dict(baseColorFactor=grey, metallicFactor=0.0, roughnessFactor=0.8),
            doubleSided=True,
        )
    else:
        rgba = np.concatenate(
            [
                sdf_mesh.srgb_to_linear(attrs[:, PBR_LAYOUT["base_color"]]),  # (v, 3) linear
                attrs[:, PBR_LAYOUT["alpha"]],  # (v, 1)
            ],
            axis=1,
        )  # (v, 4)
        attributes["COLOR_0"] = b.accessor(rgba, target=_ARRAY_BUFFER)
        attributes["_METALLIC"] = b.accessor(attrs[:, PBR_LAYOUT["metallic"]].reshape(v), target=_ARRAY_BUFFER)
        attributes["_ROUGHNESS"] = b.accessor(attrs[:, PBR_LAYOUT["roughness"]].reshape(v), target=_ARRAY_BUFFER)
        material = dict(
            name="vertex_pbr",
            pbrMetallicRoughness=dict(baseColorFactor=[1.0, 1.0, 1.0, 1.0], metallicFactor=0.0, roughnessFactor=0.8),
            doubleSided=True,
        )
    indices = b.accessor(np.asarray(faces).reshape(-1), target=_ELEMENT_ARRAY_BUFFER)
    b.mesh(attributes=attributes, indices=indices, material=material)
    return b.to_bytes()


# ---- TRELLIS.2's decoders -------------------------------------------------------------------------------------------
def trellis2_decoder_dir(cache_dir: str) -> str:
    """
    A local folder with TRELLIS.2-4B's shape and material decoders ({name}.json / .safetensors): downloaded once from
    Hugging Face at `TRELLIS2_REVISION` (1.9 GB), each weight file checked against `TRELLIS2_SHA256` before a completion
    sentinel is written. Later calls need no network.

    Args:
        cache_dir: where to keep them.

    Returns:
        the folder holding the files.
    """
    ckpt_dir = os.path.join(cache_dir, "ckpts")
    sentinel = os.path.join(cache_dir, ".complete")
    if os.path.exists(sentinel):
        return ckpt_dir
    from huggingface_hub import hf_hub_download

    print(
        f"Downloading TRELLIS.2-4B's shape and material decoders (1.9 GB, once) from huggingface.co/{TRELLIS2_REPO} "
        f"to {cache_dir}",
        flush=True,
    )
    os.makedirs(cache_dir, exist_ok=True)
    for name in [SHAPE_DECODER, MATERIAL_DECODER]:
        for ext in ["json", "safetensors"]:
            path = hf_hub_download(
                TRELLIS2_REPO, f"ckpts/{name}.{ext}", revision=TRELLIS2_REVISION, local_dir=cache_dir
            )
            expected = TRELLIS2_SHA256.get(os.path.basename(path))
            if expected is not None:
                h = hashlib.sha256()
                with open(path, "rb") as f:
                    for block in iter(lambda: f.read(64 << 20), b""):
                        h.update(block)
                if h.hexdigest() != expected:
                    os.remove(path)
                    raise RuntimeError(f"{path}: sha256 {h.hexdigest()}, expected {expected}")
    open(sentinel, "w").close()
    return ckpt_dir


def resolve_backend(
    requested: str,
    device: torch.device,
) -> str:
    """
    The backend of TRELLIS.2's decoders.

    Args:
        requested: "auto", "torch" or "mlx".
        device: the decode device.

    Returns:
        "torch" or "mlx". auto: torch on CUDA; on Apple Silicon torch under MPS when Metal FlexGEMM is installed as
        flex_gemm, else MLX.

    Raises:
        RuntimeError: the requested backend cannot run here.
    """
    from lito.integrations.trellis2 import trellis2_utils

    device = torch.device(device)
    on_mps_with_flex_gemm = device.type == "mps" and trellis2_utils.flex_gemm_installed()
    if requested == "auto":
        if device.type == "cuda":
            return "torch"
        return "torch" if on_mps_with_flex_gemm else "mlx"
    if requested == "torch" and device.type != "cuda" and not on_mps_with_flex_gemm:
        raise RuntimeError(
            f"the torch backend needs CUDA, or MPS with Metal FlexGEMM (`pixi run setup_mtlgemm`); device {device}"
        )
    if requested == "mlx":
        try:
            import mlx.core  # noqa: F401
        except ImportError as e:
            raise RuntimeError("the mlx backend needs mlx (Apple Silicon)") from e
    assert requested in ("torch", "mlx"), f"unknown backend {requested!r}"
    return requested


def _sync(device: torch.device) -> None:
    """Wait for the device's queued work (timings)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


# TF32 state for IEEE fp32 (`ieee_fp32`): torch's matmul precision through the legacy API, cuDNN's conv / rnn through
# the per-op API, FlexGEMM's Triton convolutions through their own flag
IEEE_FP32_STATE = dict(matmul="highest", cudnn_conv="ieee", cudnn_rnn="ieee", flex_gemm=False)


def _flex_gemm_spconv_config() -> T.Any:
    """FlexGEMM's Triton spconv config (`allow_tf32`, read at every launch, True by default on CUDA), or None (none
    installed, or Metal FlexGEMM, which has no TF32)."""
    try:
        import importlib

        return importlib.import_module("flex_gemm.kernels.triton.spconv.config")
    except ImportError:
        return None


def get_tf32_state() -> T.Dict[str, T.Any]:
    """
    Returns:
        the process's fp32 matmul / convolution precision, as `IEEE_FP32_STATE`'s keys.
    """
    config = _flex_gemm_spconv_config()
    if hasattr(torch.backends.cudnn, "conv"):  # torch >= 2.9 per-op API
        cudnn = dict(
            cudnn_conv=torch.backends.cudnn.conv.fp32_precision, cudnn_rnn=torch.backends.cudnn.rnn.fp32_precision
        )
    else:
        cudnn = dict(cudnn_conv=torch.backends.cudnn.allow_tf32, cudnn_rnn=None)
    return dict(matmul=torch.get_float32_matmul_precision(), flex_gemm=getattr(config, "allow_tf32", None), **cudnn)


def set_tf32_state(state: T.Dict[str, T.Any]) -> None:
    """
    Set the process's fp32 matmul / convolution precision. The matmul precision goes through the legacy
    `set_float32_matmul_precision` (it also sets the per-backend API) and cuDNN through the per-op API: torch 2.9 raises
    on reading a TF32 state the two APIs disagree on, so each is set through the API that already owns it.

    Args:
        state: `get_tf32_state` output, or `IEEE_FP32_STATE`.
    """
    torch.set_float32_matmul_precision(state["matmul"])
    if hasattr(torch.backends.cudnn, "conv"):
        torch.backends.cudnn.conv.fp32_precision = state["cudnn_conv"]
        torch.backends.cudnn.rnn.fp32_precision = state["cudnn_rnn"]
    elif state["cudnn_conv"] in (True, False):
        torch.backends.cudnn.allow_tf32 = state["cudnn_conv"]
    else:
        torch.backends.cudnn.allow_tf32 = state["cudnn_conv"] == "tf32"
    config = _flex_gemm_spconv_config()
    if config is not None and state["flex_gemm"] is not None:
        config.allow_tf32 = state["flex_gemm"]


@contextlib.contextmanager
def ieee_fp32(device_type: str = "cuda"):
    """
    IEEE fp32 (no TF32) and no autocast inside the block, the previous precision restored after: TRELLIS.2's fp32
    decode as its evaluation runs it.

    Args:
        device_type: autocast device type.
    """
    saved = get_tf32_state()
    set_tf32_state(IEEE_FP32_STATE)
    try:
        with torch.autocast(device_type=device_type, enabled=False):
            yield
    finally:
        set_tf32_state(saved)


class Trellis2Decoders:
    """
    TRELLIS.2-4B's shape and material decoders for inference on one device and backend, decoding one object at a time
    (predicted subdivisions and flags), in timed steps.
    """

    def __init__(
        self,
        ckpt_dir: str,
        device: torch.device,
        backend: str = "torch",
        dtype: str = "float32",
        mlx_cache_limit_gib: float = 4.0,
    ):
        """
        Args:
            ckpt_dir: folder with the decoders' {name}.json / .safetensors (`trellis2_decoder_dir`).
            device: decode device ("torch": cuda / mps; "mlx": where the outputs' tensors go).
            backend: "torch" or "mlx" (`resolve_backend`).
            dtype: "float32" (the evaluation's precision) or "float16" (the released torso, as TRELLIS.2 ran it).
            mlx_cache_limit_gib: "mlx": cap of MLX's buffer cache (its footprint otherwise grows to 2-3x the live peak).
        """
        assert dtype in ("float32", "float16"), dtype
        self.device = torch.device(device)
        self.backend = backend
        self.dtype = dtype
        if backend == "torch":
            from lito.integrations.trellis2 import trellis2_utils

            fp32 = dtype == "float32"
            kw = dict(ckpt_dir=ckpt_dir, device=self.device, fp32=fp32)
            self.shape_decoder = trellis2_utils.load_decoder(name=SHAPE_DECODER, **kw)
            self.shape_decoder.set_resolution(RESOLUTION)
            self.material_decoder = trellis2_utils.load_decoder(name=MATERIAL_DECODER, **kw)
        else:
            import mlx.core as mx

            from lito.mlx.models import trellis2_decoder

            if mlx_cache_limit_gib is not None:
                mx.set_cache_limit(int(mlx_cache_limit_gib * 2**30))
            self.mlx = trellis2_decoder
            self.shape_decoder = trellis2_decoder.load_decoder(ckpt_dir=ckpt_dir, name=SHAPE_DECODER, dtype=dtype)
            self.material_decoder = trellis2_decoder.load_decoder(ckpt_dir=ckpt_dir, name=MATERIAL_DECODER, dtype=dtype)

    @property
    def label(self) -> str:
        """e.g. "metal fp16", for the UI."""
        precision = "fp16" if self.dtype == "float16" else "fp32"
        if self.backend == "mlx":
            return f"mlx {precision}"
        return f"{'metal' if self.device.type == 'mps' else self.device.type} {precision}"

    def decode(
        self,
        ovoxel_ijk: torch.Tensor,
        shape_latent: torch.Tensor,
        material_latent: T.Optional[torch.Tensor],
        run: T.Callable[[str, T.Callable[[], T.Any]], T.Any],
    ) -> T.Dict[str, T.Any]:
        """
        Decode one object: the shape decoder, the material decoder guided by its subdivisions, then the mesh.

        Args:
            ovoxel_ijk: (n, 3) int latent cells in [0, 64).
            shape_latent: (n, 32) raw shape latent at those cells.
            material_latent: (n, 32) raw material latent, or None (geometry only).
            run: runs one named step (`DECODE_STEPS`: "shape", "material", "mesh") and returns its result.

        Returns:
            voxel_ijk: (m, 3) int64 numpy, the decoded voxels; vertices: (m, 3) float32 grid frame and faces: (f, 3)
            int64 of the full mesh (numpy); attrs: (m, 6) PBR in about [0, 1], unclamped, or None (a device tensor from
            the torch backend, else numpy); attrs_coords / attrs_shape: the material's sparse voxels, for FlexGEMM's
            attribute lookup (torch backend), else None.
        """
        if self.backend == "mlx":
            return self._decode_mlx(ovoxel_ijk, shape_latent, material_latent, run)
        return self._decode_torch(ovoxel_ijk, shape_latent, material_latent, run)

    def _decode_torch(
        self,
        ovoxel_ijk: torch.Tensor,
        shape_latent: torch.Tensor,
        material_latent: T.Optional[torch.Tensor],
        run: T.Callable[[str, T.Callable[[], T.Any]], T.Any],
    ) -> T.Dict[str, T.Any]:
        """`decode` with the vendored TRELLIS.2 modules."""
        from lito.integrations.trellis2.modules import sparse as sp

        dev = self.device
        bijk = torch.cat([torch.zeros_like(ovoxel_ijk[:, :1]), ovoxel_ijk], dim=-1).int().to(dev)  # (n, 4) batch, ijk
        out = dict(attrs=None, attrs_coords=None, attrs_shape=None)
        with torch.no_grad(), ieee_fp32(device_type=dev.type):

            def shape() -> T.Dict[str, T.Any]:
                res = self.shape_decoder(sp.SparseTensor(shape_latent.float().to(dev), bijk), return_subs=True)
                _sync(dev)
                return res

            s = run("shape", shape)
            coords = s["coords"]  # (m, 4) batch, ijk
            out["voxel_ijk"] = coords[:, 1:].long().cpu().numpy()  # (m, 3)
            if material_latent is not None:

                def material() -> T.Any:
                    z = sp.SparseTensor(material_latent.float().to(dev), bijk)
                    v = self.material_decoder(z, guide_subs=s["subs"]) * 0.5 + 0.5  # (m, 6) in about [0, 1]
                    assert torch.equal(v.coords, coords), "the material decoder left the shape's voxels"
                    _sync(dev)
                    return v

                v = run("material", material)
                out.update(
                    attrs=v.feats, attrs_coords=v.coords[:, 1:], attrs_shape=torch.Size([*v.shape, *v.spatial_shape])
                )

            def mesh() -> T.Tuple[np.ndarray, np.ndarray]:
                m = dual_grid_to_mesh(
                    voxel_ijk=out["voxel_ijk"],
                    dual_vertices=s["dual_vertices"].float().cpu().numpy(),
                    intersected=s["intersected"].cpu().numpy(),
                    split_weight=s["split_weight"].float().cpu().numpy(),
                )
                return m["vertices"], m["faces"]

            out["vertices"], out["faces"] = run("mesh", mesh)
        return out

    def _decode_mlx(
        self,
        ovoxel_ijk: torch.Tensor,
        shape_latent: torch.Tensor,
        material_latent: T.Optional[torch.Tensor],
        run: T.Callable[[str, T.Callable[[], T.Any]], T.Any],
    ) -> T.Dict[str, T.Any]:
        """`decode` with `lito.mlx.models.trellis2_decoder`."""
        dec = self.mlx
        ijk = ovoxel_ijk.cpu().numpy()  # (n, 3)
        s = run(
            "shape",
            lambda: dec.decode_shape(
                decoder=self.shape_decoder, ovoxel_ijk=ijk, latent=shape_latent.float().cpu().numpy()
            ),
        )
        out = dict(voxel_ijk=s["voxel_ijk"].astype(np.int64), attrs=None, attrs_coords=None, attrs_shape=None)
        if material_latent is not None:
            out["attrs"] = run(
                "material",
                lambda: dec.decode_material(
                    decoder=self.material_decoder,
                    ovoxel_ijk=ijk,
                    latent=material_latent.float().cpu().numpy(),
                    shape=s,
                ),
            )
        m = run(
            "mesh",
            lambda: dual_grid_to_mesh(
                voxel_ijk=out["voxel_ijk"],
                dual_vertices=s["dual_vertices"],
                intersected=s["intersected"],
                split_weight=s["split_weight"],
            ),
        )
        out["vertices"], out["faces"] = m["vertices"], m["faces"]
        return out

    def sample_attrs(
        self,
        decoded: T.Dict[str, T.Any],
        vertices_grid: np.ndarray,
        nearest_fallback: bool = False,
    ) -> np.ndarray:
        """
        Per-vertex PBR of a decoded O-Voxel, clamped to [0, 1]: FlexGEMM's trilinear `grid_sample_3d` on the device
        after the torch backend (the call of TRELLIS.2's `MeshWithVoxel.query_attrs`), else `sparse_trilinear` (the same
        weights).

        A vertex with none of its 8 trilinear neighbours decoded gets 0 from the lookup: black and transparent. Filled
        holes' centres and vertices that simplification moved off the voxels can be such. With nearest_fallback they
        take a near voxel's attributes instead (`VoxelIndex.nearest`).

        Args:
            decoded: `decode` output, with attrs (gets a cached `VoxelIndex` with nearest_fallback).
            vertices_grid: (v, 3) grid-frame vertices.
            nearest_fallback: give vertices without trilinear neighbours a near voxel's attributes.

        Returns:
            (v, 6) float32 numpy in [0, 1].
        """
        xyz = np.asarray(vertices_grid, dtype=np.float32)  # (v, 3)
        xyz_voxel = (xyz - np.float32(-0.5)) / np.float32(1.0 / RESOLUTION)  # (v, 3)
        if decoded["attrs_coords"] is not None:
            from flex_gemm.ops.grid_sample import grid_sample_3d

            dev = decoded["attrs"].device
            origin = torch.tensor([-0.5, -0.5, -0.5], dtype=torch.float32, device=dev)  # (3,)
            coords = decoded["attrs_coords"]  # (m, 3)
            with torch.no_grad():
                grid = ((torch.from_numpy(xyz).to(dev) - origin) / (1 / RESOLUTION)).reshape(1, -1, 3)  # (1, v, 3)
                attrs = grid_sample_3d(
                    decoded["attrs"],
                    torch.cat([torch.zeros_like(coords[..., :1]), coords], dim=-1),
                    decoded["attrs_shape"],
                    grid,
                    mode="trilinear",
                )[0].clamp(0, 1)  # (v, 6)
            attrs = attrs.float().cpu().numpy()
        else:
            voxel_attrs = decoded["attrs"]
            voxel_attrs = voxel_attrs.float().cpu().numpy() if torch.is_tensor(voxel_attrs) else voxel_attrs  # (m, 6)
            attrs = np.clip(
                sparse_trilinear(voxel_ijk=decoded["voxel_ijk"], attrs=voxel_attrs, xyz_voxel=xyz_voxel), 0, 1
            )
        if not nearest_fallback:
            return attrs
        if "voxel_index" not in decoded:
            decoded["voxel_index"] = VoxelIndex(decoded["voxel_ijk"])
        index = decoded["voxel_index"]
        missing = np.flatnonzero(~index.has_trilinear_support(xyz_voxel))  # (k,)
        rows = index.nearest(xyz_voxel[missing])  # (k,)
        fix, rows = missing[rows >= 0], rows[rows >= 0]
        if len(fix):
            voxel_attrs = decoded["attrs"]
            if torch.is_tensor(voxel_attrs):
                near = voxel_attrs[torch.from_numpy(rows).to(voxel_attrs.device)].float().cpu().numpy()  # (k', 6)
            else:
                near = np.asarray(voxel_attrs)[rows]  # (k', 6)
            attrs[fix] = np.clip(near, 0, 1)
        return attrs

    def release_memory(self) -> None:
        """Return the device allocator's cached buffers after a decode, so its cache does not stack with others'."""
        if self.backend == "mlx":
            import mlx.core as mx

            mx.clear_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()


# ---- the whole chain ------------------------------------------------------------------------------------------------
class OVoxelMeshDecoder:
    """
    LiTo tokens -> O-Voxel PBR GLB on one decode device, for a server: the O-Voxel head, the fine-tuned voxel decoder,
    TRELLIS.2's decoders, and a cache of the last full decodes (so other post-processing settings only redo the
    post-processing). Not thread-safe: a server runs one decode at a time.
    """

    def __init__(
        self,
        head: OVoxelHead,
        decoders: Trellis2Decoders,
        finetuned_voxel_decoder: T.Optional[torch.nn.Module] = None,
        attn_backend: str = "pytorch",
        autocast_dtype: T.Optional[torch.dtype] = torch.bfloat16,
        occ_threshold: float = 0.5,
        cache_size: int = 2,
    ):
        """
        Args:
            head: the O-Voxel head, on the decode device.
            decoders: TRELLIS.2's decoders.
            finetuned_voxel_decoder: the fine-tuned voxel decoder (cells "finetuned"), on any device (copied to each
                tokenizer's device on use), or None (only the tokenizer's own cells, "original").
            attn_backend: the head's attention backend.
            autocast_dtype: autocast of the voxel decoder and the head (bfloat16, as they were trained), or None.
            occ_threshold: occupancy threshold of the cells.
            cache_size: full decodes kept.
        """
        self.head = head
        self.decoders = decoders
        self.device = decoders.device
        self.finetuned_voxel_decoder = finetuned_voxel_decoder
        self._voxel_decoder_copies: T.Dict[str, torch.nn.Module] = {}
        self.attn_backend = attn_backend
        self.autocast_dtype = autocast_dtype
        self.occ_threshold = occ_threshold
        self.cache_size = cache_size
        self._cache: T.List[T.Tuple[T.Any, T.Dict[str, T.Any]]] = []  # (key, full decode), oldest first

    @property
    def cell_sources(self) -> T.List[str]:
        """Available cells: "finetuned" (with the fine-tuned voxel decoder) and "original"."""
        return (["finetuned"] if self.finetuned_voxel_decoder is not None else []) + ["original"]

    def _voxel_decoder_on(self, device: torch.device) -> torch.nn.Module:
        """The fine-tuned voxel decoder on `device` (one copy per device, made on first use)."""
        key = str(device)
        if key not in self._voxel_decoder_copies:
            module = self.finetuned_voxel_decoder
            if next(module.parameters()).device != torch.device(device):
                module = copy.deepcopy(module).to(device)
            self._voxel_decoder_copies[key] = module.eval()
        return self._voxel_decoder_copies[key]

    def _cached(self, key: T.Any) -> T.Optional[T.Dict[str, T.Any]]:
        for k, full in self._cache:
            if k == key:
                return full
        return None

    def _remember(self, key: T.Any, full: T.Dict[str, T.Any]) -> None:
        self._cache = [(k, f) for k, f in self._cache if k != key] + [(key, full)]
        self._cache = self._cache[-self.cache_size :] if self.cache_size > 0 else []

    def decode(
        self,
        st_model: torch.nn.Module,
        fpoint_latent: torch.Tensor,
        latent_coord: T.Optional[torch.Tensor],
        cells: str = "finetuned",
        num_faces: int = 200_000,
        with_material: bool = True,
        fill_holes: bool = True,
        simplify: str = "none",
        cache_key: T.Any = None,
        progress: T.Optional[T.Callable[..., None]] = None,
    ) -> T.Dict[str, T.Any]:
        """
        One object's GLB: cells, head, shape, material, mesh, simplify, glb (`DECODE_STEPS`).

        Args:
            st_model: the generator's tokenizer (`LightTokenizationTrainer`), whose voxel decoder pipeline gives cells.
            fpoint_latent: (1, nl, dl) LiTo tokens (on st_model's device).
            latent_coord: (1, nl, 3) xyz_w of the tokens, or None (the generator outputs none).
            cells: "finetuned" (the fine-tuned voxel decoder) or "original" (st_model's own, the Gaussians' cells).
            num_faces: GLB face budget of the simplification.
            with_material: decode the material latent (else a geometry-only GLB).
            fill_holes: fill holes below `FILL_HOLES_MAX_PERIMETER` before and after simplifying (`simplify_for_glb`).
                Either way, vertices without trilinear attributes take a near voxel's (`Trellis2Decoders.sample_attrs`).
            simplify: `SIMPLIFY_OPTIONS`: "none" (the full mesh, after the fill) or "quadric" (`decimate_quadric`).
            cache_key: identifies the tokens (e.g. a server's result id); with it, full decodes are cached.
            progress: called as progress(step, 0) when a step starts and progress(step, 100, seconds) when it ends
                (cached steps report 0 s).

        Returns:
            glb: the .glb bytes; stats: num_cells, num_voxels, num_faces_full, num_faces, cells, with_material,
            fill_holes, filled_holes (None without the fill), simplify, backend, cached (bool); timings: step -> s.

        Raises:
            ValueError: an unknown cell source or simplification, a head that reads token xyz without them, or no
                occupied cells.
        """
        if simplify not in SIMPLIFY_OPTIONS:
            raise ValueError(f"unknown simplification {simplify!r}; options: {SIMPLIFY_OPTIONS}")
        if cells not in self.cell_sources:
            raise ValueError(f"unknown cells {cells!r}; available: {self.cell_sources}")
        progress = progress or (lambda *args: None)
        timings: T.Dict[str, float] = {}

        def run(step: str, fn: T.Callable[[], T.Any], device: T.Optional[torch.device] = None) -> T.Any:
            progress(step, 0)
            t0 = time.time()
            # CUDA extensions (FlexGEMM, spconv) run on the current device: the step's, by default the decoders'
            with sdf_mesh.cuda_device(self.device if device is None else device):
                result = fn()
            timings[step] = round(time.time() - t0, 3)
            progress(step, 100, timings[step])
            return result

        key = None if cache_key is None else (cache_key, cells, bool(with_material))
        full = None if key is None else self._cached(key)
        cached = full is not None
        if cached:
            for step in ["cells", "head", "shape"] + (["material"] if with_material else []) + ["mesh"]:
                progress(step, 0)
                timings[step] = 0.0
                progress(step, 100, 0.0)
        else:
            if self.head.requires_latent_coord and latent_coord is None:
                raise ValueError("the O-Voxel head reads the tokens' xyz, which this generator does not output")
            voxel_decoder = self._voxel_decoder_on(fpoint_latent.device) if cells == "finetuned" else None
            ijk = run(
                "cells",
                lambda: sdf_mesh.estimate_cells(
                    st_model=st_model,
                    fpoint_latent=fpoint_latent,
                    voxel_decoder=voxel_decoder,
                    threshold=self.occ_threshold,
                    autocast_dtype=self.autocast_dtype,
                ),
                device=fpoint_latent.device,  # the slot's tokenizer and voxel decoder
            )  # (n, 3)
            if int(ijk.shape[0]) == 0:
                raise ValueError("the voxel decoder found no occupied cells")

            def head_step() -> T.Dict[str, T.Optional[torch.Tensor]]:
                res = self.head.estimate(
                    fpoint_latent=fpoint_latent.to(self.device),
                    ovoxel_ijk=ijk.to(self.device),
                    latent_coord=None if latent_coord is None else latent_coord.to(self.device),
                    with_material=with_material,
                    attn_backend=self.attn_backend,
                    autocast_dtype=self.autocast_dtype,
                )
                _sync(self.device)
                return res

            lat = run("head", head_step)
            if with_material and lat["material"] is None:
                raise ValueError("the O-Voxel head has no material output")
            try:
                decoded = self.decoders.decode(
                    ovoxel_ijk=ijk.cpu(),
                    shape_latent=lat["shape"],
                    material_latent=lat["material"] if with_material else None,
                    run=run,
                )
            finally:
                self.decoders.release_memory()
            full = dict(decoded=decoded, num_cells=int(ijk.shape[0]))
            if key is not None:
                self._remember(key, full)
        decoded = full["decoded"]
        check: T.Dict[str, T.Any] = {}
        simple = run(
            "simplify",
            lambda: simplify_for_glb(
                vertices=decoded["vertices"],
                faces=decoded["faces"],
                num_faces=0 if simplify == "none" else int(num_faces),
                normalization=INFERENCE_NORMALIZATION,
                fill_holes=bool(fill_holes),
                check=check,
            ),
        )

        def glb_step() -> bytes:
            attrs = None
            if decoded["attrs"] is not None:
                attrs = self.decoders.sample_attrs(
                    decoded=decoded, vertices_grid=simple["vertices"], nearest_fallback=True
                )  # (v', 6)
            return glb_bytes(vertices_lito=simple["vertices_lito"], faces=simple["faces"], attrs=attrs)

        glb = run("glb", glb_step)
        stats = dict(
            num_cells=full["num_cells"],
            num_voxels=int(decoded["voxel_ijk"].shape[0]),
            num_faces_full=int(decoded["faces"].shape[0]),
            num_faces=int(simple["faces"].shape[0]),
            cells=cells,
            with_material=decoded["attrs"] is not None,
            fill_holes=bool(fill_holes),
            filled_holes=check.get("filled_holes"),
            simplify=simplify,
            backend=self.decoders.label,
            cached=cached,
        )
        return dict(glb=glb, stats=stats, timings=timings)
