#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# MLX inference-only port of TRELLIS.2's SC-VAE decoders, for the demo's "PBR mesh" on Apple Silicon without Metal
# FlexGEMM (`lito.models.ovoxel_mesh.Trellis2Decoders` runs it with backend "mlx"). It decodes 64^3 shape / material
# latents to the 1024^3 O-Voxel with the released TRELLIS.2-4B weights. Mirrors TRELLIS.2's (MIT; the vendored copy is
# lito.integrations.trellis2):
#   - models/sc_vaes/sparse_unet_vae.py: SparseUnetVaeDecoder, SparseConvNeXtBlock3d, SparseResBlockC2S3d;
#   - models/sc_vaes/fdg_vae.py: FlexiDualGridVaeDecoder's eval-mode outputs;
#   - modules/sparse/spatial/spatial2channel.py: SparseChannel2Spatial (children ordered by parent, then k).
# Submanifold 3x3x3 convolutions follow FlexGEMM's neighbour order (flex_gemm/kernels/cuda/spconv/subm_neighbor_map.cu):
# kernel index v = (dx + 1) * 9 + (dy + 1) * 3 + (dz + 1), neighbour = voxel + (dx, dy, dz), weight (Co, 3, 3, 3, Ci).
# Neighbour maps use sorted keys and a binary search (`searchsorted_left`) instead of a dense res^3 table (4 GiB at
# 1024^3);
# pedronaugusto/trellis2-apple's mlx_backend (MIT) was the reference port. The mesh step is
# `lito.models.ovoxel_mesh.dual_grid_to_mesh` (numpy).
#
# Precision: "float32" runs every layer in fp32; "float16" runs the torso (blocks) in fp16 as the released checkpoints
# were trained (`use_fp16: true`), LayerNorms in fp32, the input and output layers in fp32, as upstream's
# `convert_to_fp16`. In fp32 the decoded voxels equal TRELLIS.2's torch modules'.

import json
import os
import typing as T

import mlx.core as mx
import numpy as np

LATENT_GRID = 64  # latent cells per axis
# FlexGEMM kernel offsets, in weight order
OFFSETS = np.array([(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)], dtype=np.int32)
MAX_GATHER_BYTES = 1 << 30  # gathered-tensor budget per convolution chunk
SOFTPLUS_THRESHOLD = 20.0  # torch.nn.functional.softplus: x above it is returned as is


def load_decoder(
    ckpt_dir: str,
    name: str,
    dtype: str = "float32",
) -> T.Dict[str, T.Any]:
    """
    A TRELLIS.2 decoder's config and weights, the convolution weights rearranged for gather + matmul.

    Args:
        ckpt_dir: folder with {name}.json and {name}.safetensors.
        name: checkpoint name (shape_dec_next_dc_f16c32_fp16 or tex_dec_next_dc_f16c32_fp16).
        dtype: "float32" or "float16", the torso's compute dtype.

    Returns:
        config (dict), params (name -> mx.array; conv weights as (27, Ci, Co)), torso_dtype, name.
    """
    with open(os.path.join(ckpt_dir, f"{name}.json")) as f:
        config = json.load(f)
    raw = mx.load(os.path.join(ckpt_dir, f"{name}.safetensors"))  # name -> fp16 array
    torso = mx.float16 if dtype == "float16" else mx.float32
    params = dict()
    for k, v in raw.items():
        target = torso if k.startswith("blocks.") else mx.float32  # upstream converts only the blocks to fp16
        if v.ndim == 5:  # SparseConv3d (Co, 3, 3, 3, Ci) -> (27, Ci, Co)
            co, ci = v.shape[0], v.shape[-1]
            v = v.reshape(co, 27, ci).transpose(1, 2, 0)
        params[k] = v.astype(target)
    mx.eval(list(params.values()))
    return dict(config=config, params=params, torso_dtype=torso, name=name)


def searchsorted_left(
    sorted_keys: mx.array,
    q: mx.array,
) -> mx.array:
    """
    np.searchsorted(sorted_keys, q, side="left"): `mx.searchsorted` where MLX has it, else a vectorized binary search
    (MLX 0.31, the release's pin, has none).

    Args:
        sorted_keys: (n,) int32, ascending.
        q: (k,) int32 queries.

    Returns:
        (k,) int32: the first i with sorted_keys[i] >= q, n where none.
    """
    if hasattr(mx, "searchsorted"):
        return mx.searchsorted(sorted_keys, q).astype(mx.int32)
    n = int(sorted_keys.shape[0])
    lo = mx.zeros(q.shape, dtype=mx.int32)  # (k,)
    hi = mx.full(q.shape, n, dtype=mx.int32)  # (k,)
    for _ in range(max(n, 1).bit_length()):  # ceil(log2(n + 1)) halvings close every [lo, hi)
        mid = mx.floor_divide(lo + hi, 2)  # (k,), < n while lo < hi
        below = sorted_keys[mx.minimum(mid, n - 1)] < q  # (k,)
        active = lo < hi  # (k,)
        lo = mx.where(mx.logical_and(active, below), mid + 1, lo)
        hi = mx.where(mx.logical_and(active, mx.logical_not(below)), mid, hi)
    return lo


def neighbor_map(
    ijk: mx.array,
    res: int,
) -> mx.array:
    """
    Submanifold 3x3x3 neighbour rows of a voxel set.

    Args:
        ijk: (n, 3) int32 voxel index in [0, res).
        res: voxels per axis (<= 1024: keys fit in int32).

    Returns:
        (27, n) int32: row of the voxel at ijk + OFFSETS[v], or n where there is none.
    """
    n = ijk.shape[0]
    keys = (ijk[:, 0] * res + ijk[:, 1]) * res + ijk[:, 2]  # (n,)
    order = mx.argsort(keys)  # (n,)
    sorted_keys = keys[order]  # (n,)
    rows = []
    for off in OFFSETS:
        s = ijk + mx.array(off)  # (n, 3)
        valid = mx.all((s >= 0) & (s < res), axis=1)  # (n,)
        q = (s[:, 0] * res + s[:, 1]) * res + s[:, 2]  # (n,)
        pos = mx.minimum(searchsorted_left(sorted_keys, q), n - 1)  # (n,)
        found = valid & (sorted_keys[pos] == q)  # (n,)
        rows.append(mx.where(found, order[pos].astype(mx.int32), n))
    out = mx.stack(rows, axis=0)  # (27, n)
    mx.eval(out)
    return out


def subm_conv(
    feats: mx.array,
    nmap: mx.array,
    weight: mx.array,
    bias: mx.array,
    max_bytes: T.Optional[int] = None,
) -> mx.array:
    """
    Submanifold 3x3x3 convolution by gather + matmul, offsets chunked to bound the gathered tensor.

    Args:
        feats: (n, ci) features.
        nmap: (27, n) neighbour rows (`neighbor_map`).
        weight: (27, ci, co).
        bias: (co,).
        max_bytes: gathered-tensor budget per chunk; None: MAX_GATHER_BYTES.

    Returns:
        (n, co), feats' dtype.
    """
    n, ci = feats.shape
    co = weight.shape[2]
    max_bytes = MAX_GATHER_BYTES if max_bytes is None else max_bytes
    padded = mx.concatenate([feats, mx.zeros((1, ci), dtype=feats.dtype)], axis=0)  # (n + 1, ci): row n is zero
    per_offset = n * max(ci, co) * feats.dtype.size * 2
    chunk = int(max(1, min(27, max_bytes // max(per_offset, 1))))
    out = None
    for s in range(0, 27, chunk):
        e = min(27, s + chunk)
        part = mx.sum(mx.matmul(padded[nmap[s:e]], weight[s:e]), axis=0)  # (n, co)
        out = part if out is None else out + part
        if chunk < 27:
            mx.eval(out)  # free the chunk's gather
    return out + bias


def layer_norm(
    x: mx.array,
    weight: T.Optional[mx.array],
    bias: T.Optional[mx.array],
    eps: float,
) -> mx.array:
    """
    Two-pass LayerNorm over the last axis in fp32 (TRELLIS.2's LayerNorm32), returned in x's dtype.

    Args:
        x: (n, c).
        weight, bias: (c,) or None (no affine).
        eps: epsilon.

    Returns:
        (n, c).
    """
    h = x.astype(mx.float32)
    mean = mx.mean(h, axis=-1, keepdims=True)
    centered = h - mean
    var = mx.mean(centered * centered, axis=-1, keepdims=True)
    h = centered * mx.rsqrt(var + eps)
    if weight is not None:
        h = h * weight.astype(mx.float32) + bias.astype(mx.float32)
    return h.astype(x.dtype)


def linear(
    x: mx.array,
    weight: mx.array,
    bias: mx.array,
) -> mx.array:
    """
    Args:
        x: (n, ci).
        weight: (co, ci).
        bias: (co,).

    Returns:
        (n, co).
    """
    return mx.matmul(x, weight.T) + bias


def silu(x: mx.array) -> mx.array:
    """x sigmoid(x)."""
    return x * mx.sigmoid(x)


def softplus(x: mx.array) -> mx.array:
    """torch's `F.softplus` (beta 1, threshold 20): log(1 + e^x), or x above the threshold."""
    return mx.where(x > SOFTPLUS_THRESHOLD, x, mx.log1p(mx.exp(mx.minimum(x, SOFTPLUS_THRESHOLD))))


class Level:
    """The voxels of one decoder level: ijk, resolution, and their neighbour map (built on first use)."""

    def __init__(self, ijk: mx.array, res: int):
        """
        Args:
            ijk: (n, 3) int32 voxel index in [0, res).
            res: voxels per axis.
        """
        self.ijk = ijk
        self.res = res
        self._nmap = None

    @property
    def nmap(self) -> mx.array:
        """(27, n) neighbour rows."""
        if self._nmap is None:
            self._nmap = neighbor_map(ijk=self.ijk, res=self.res)
        return self._nmap


def convnext_block(
    h: mx.array,
    level: Level,
    p: T.Dict[str, mx.array],
    prefix: str,
) -> mx.array:
    """
    SparseConvNeXtBlock3d: conv -> LayerNorm (affine) -> Linear, SiLU, Linear -> + input.

    Args:
        h: (n, c) features.
        level: their voxels.
        p: parameters.
        prefix: e.g. "blocks.1.3.".

    Returns:
        (n, c).
    """
    x = subm_conv(feats=h, nmap=level.nmap, weight=p[prefix + "conv.weight"], bias=p[prefix + "conv.bias"])
    x = layer_norm(x, p[prefix + "norm.weight"], p[prefix + "norm.bias"], eps=1e-6)
    x = linear(x, p[prefix + "mlp.0.weight"], p[prefix + "mlp.0.bias"])
    x = linear(silu(x), p[prefix + "mlp.2.weight"], p[prefix + "mlp.2.bias"])
    return x + h


def c2s_block(
    h: mx.array,
    level: Level,
    p: T.Dict[str, mx.array],
    prefix: str,
    channels: int,
    out_channels: int,
    guide_subdiv: T.Optional[np.ndarray] = None,
) -> T.Dict[str, T.Any]:
    """
    SparseResBlockC2S3d: each voxel splits into the children its subdivision mask keeps (channel to spatial).

    The subdivision is predicted here (`to_subdiv`, the shape decoder) or given (`guide_subdiv`, the material decoder,
    which follows the shape decoder's structure). Children are ordered by parent, then child index k, and child k sits
    at 2 ijk + (bit 0, bit 1, bit 2 of k), as upstream's SparseChannel2Spatial.

    Args:
        h: (n, channels) features.
        level: their voxels.
        p: parameters.
        prefix: e.g. "blocks.0.4.".
        channels, out_channels: input / output channels.
        guide_subdiv: (n, 8) bool mask from the shape decoder, or None to predict it.

    Returns:
        h: (m, out_channels); level: the children's Level; subdiv: (n, 8) bool mask used.
    """
    if guide_subdiv is None:
        logits = linear(h, p[prefix + "to_subdiv.weight"], p[prefix + "to_subdiv.bias"])  # (n, 8)
        subdiv = np.array(logits > 0)  # (n, 8) bool (a host sync)
    else:
        subdiv = guide_subdiv
    x = silu(layer_norm(h, p[prefix + "norm1.weight"], p[prefix + "norm1.bias"], eps=1e-6))
    x = subm_conv(
        feats=x, nmap=level.nmap, weight=p[prefix + "conv1.weight"], bias=p[prefix + "conv1.bias"]
    )  # (n, 8 out)
    parent, k = np.nonzero(subdiv)  # (m,), (m,) row-major: by parent, then k
    bits = np.stack([(k >> i) & 1 for i in range(3)], axis=1).astype(np.int32)  # (m, 3)
    child_ijk = np.array(level.ijk)[parent] * 2 + bits  # (m, 3)
    rows = mx.array((parent * 8 + k).astype(np.int32))  # (m,)
    n = h.shape[0]
    x = x.reshape(n * 8, out_channels)[rows]  # (m, out): child k reads channels [k out, (k + 1) out)
    skip = h.reshape(n * 8, channels // 8)[rows]  # (m, channels / 8)
    child = Level(ijk=mx.array(child_ijk), res=level.res * 2)
    x = silu(layer_norm(x, None, None, eps=1e-6))
    x = subm_conv(
        feats=x, nmap=child.nmap, weight=p[prefix + "conv2.weight"], bias=p[prefix + "conv2.bias"]
    )  # (m, out)
    skip = mx.repeat(skip, out_channels // (channels // 8), axis=1)  # (m, out): repeat_interleave
    return dict(h=x + skip, level=child, subdiv=subdiv)


def decode_torso(
    decoder: T.Dict[str, T.Any],
    ovoxel_ijk: np.ndarray,
    latent: np.ndarray,
    guide_subdivs: T.Optional[T.List[np.ndarray]] = None,
) -> T.Dict[str, T.Any]:
    """
    SparseUnetVaeDecoder.forward in eval mode: 64^3 latent cells -> 1024^3 voxels and the output layer's features.

    Args:
        decoder: `load_decoder` output.
        ovoxel_ijk: (n, 3) int latent cells in [0, 64).
        latent: (n, 32) raw TRELLIS.2 latents at those cells.
        guide_subdivs: the shape decoder's per-level (n_i, 8) bool masks (material decoder), or None (predict them).

    Returns:
        out: (m, out_channels) float32 mx.array, features at the 1024^3 voxels; voxel_ijk: (m, 3) int32 numpy;
        subdivs: per-level (n_i, 8) bool masks.
    """
    cfg = decoder["config"]["args"]
    p = decoder["params"]
    channels = cfg["model_channels"]
    num_blocks = cfg["num_blocks"]
    level = Level(ijk=mx.array(np.asarray(ovoxel_ijk, dtype=np.int32)), res=LATENT_GRID)
    h = linear(mx.array(np.asarray(latent, dtype=np.float32)), p["from_latent.weight"], p["from_latent.bias"])
    h = h.astype(decoder["torso_dtype"])
    subdivs = []
    for i in range(len(num_blocks)):
        for j in range(num_blocks[i]):
            h = convnext_block(h=h, level=level, p=p, prefix=f"blocks.{i}.{j}.")
        if i < len(num_blocks) - 1:
            out = c2s_block(
                h=h,
                level=level,
                p=p,
                prefix=f"blocks.{i}.{num_blocks[i]}.",
                channels=channels[i],
                out_channels=channels[i + 1],
                guide_subdiv=None if guide_subdivs is None else guide_subdivs[i],
            )
            h, level = out["h"], out["level"]
            subdivs.append(out["subdiv"])
        mx.eval(h)
    h = layer_norm(h.astype(mx.float32), None, None, eps=1e-5)
    out = linear(h, p["output_layer.weight"], p["output_layer.bias"])  # (m, out_channels)
    mx.eval(out)
    return dict(out=out, voxel_ijk=np.array(level.ijk), subdivs=subdivs)


def decode_shape(
    decoder: T.Dict[str, T.Any],
    ovoxel_ijk: np.ndarray,
    latent: np.ndarray,
) -> T.Dict[str, T.Any]:
    """
    The shape decoder (FlexiDualGridVaeDecoder in eval mode, without its mesh step): voxels, dual vertices, edge flags
    and split weights.

    Args:
        decoder: `load_decoder` output of the shape decoder.
        ovoxel_ijk: (n, 3) int latent cells in [0, 64).
        latent: (n, 32) raw shape latents.

    Returns:
        voxel_ijk: (m, 3) int32; dual_vertices: (m, 3) float32 in voxel units; intersected: (m, 3) bool; split_weight:
        (m,) float32; subdivs: per-level (n_i, 8) bool masks (`decode_material` follows them).
    """
    torso = decode_torso(decoder=decoder, ovoxel_ijk=ovoxel_ijk, latent=latent)
    h = torso["out"]  # (m, 7)
    margin = float(decoder["config"]["args"].get("voxel_margin", 0.5))
    dual = (1 + 2 * margin) * mx.sigmoid(h[:, 0:3]) - margin  # (m, 3)
    intersected = h[:, 3:6] > 0  # (m, 3)
    split = softplus(h[:, 6])  # (m,)
    mx.eval(dual, intersected, split)
    return dict(
        voxel_ijk=torso["voxel_ijk"],
        dual_vertices=np.array(dual),
        intersected=np.array(intersected),
        split_weight=np.array(split),
        subdivs=torso["subdivs"],
    )


def decode_material(
    decoder: T.Dict[str, T.Any],
    ovoxel_ijk: np.ndarray,
    latent: np.ndarray,
    shape: T.Dict[str, T.Any],
) -> np.ndarray:
    """
    The material decoder, guided by the shape decoder's subdivisions: PBR attributes at the shape's voxels.

    Args:
        decoder: `load_decoder` output of the material decoder.
        ovoxel_ijk: (n, 3) int latent cells in [0, 64), as given to `decode_shape`.
        latent: (n, 32) raw material latents.
        shape: `decode_shape` output.

    Returns:
        (m, 6) float32 attributes (output * 0.5 + 0.5, unclamped, as `Trellis2Runtime.decode`), rows of
        shape["voxel_ijk"]; layout `lito.models.ovoxel_mesh.PBR_LAYOUT`.
    """
    torso = decode_torso(decoder=decoder, ovoxel_ijk=ovoxel_ijk, latent=latent, guide_subdivs=shape["subdivs"])
    assert np.array_equal(torso["voxel_ijk"], shape["voxel_ijk"]), "the material decoder left the shape's voxels"
    return np.array(torso["out"] * 0.5 + 0.5).astype(np.float32)
