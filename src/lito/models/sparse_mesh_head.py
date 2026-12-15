#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
The sparse upsample head of LiTo's FlexiCubes mesh decoder without spconv: `point_decoder.MeshDecoder_v2` with
`sparse_impl="lito"`, for machines where TRELLIS v1's sparse modules cannot run (macOS has no spconv build).

`MeshDecoder_v2`'s default, `sparse_impl="trellis"`, runs TRELLIS v1's `SparseSubdivideBlock3d` and `SparseLinear` on
spconv, as in training. This module computes the same function with plain tensors. Its parameters carry TRELLIS v1's
names, so one checkpoint loads into either:
  - GroupNorm32: `nn.GroupNorm(32, c, eps=1e-5)` over each object's voxels, in fp32 (`SparseGroupNorm32`);
  - subdivide: each voxel -> its 8 children, coords * 2 + `nonzero(ones(2, 2, 2))`, the features repeated;
  - 3x3x3 submanifold conv: spconv's `SubMConv3d`, KRSC weights (co, kx, ky, kz, ci) applied as PyTorch's
    (cross-correlating) conv3d on the active voxels; by FlexGEMM when it is installed (on a Mac: Metal FlexGEMM,
    mtlgemm) or by a gather in PyTorch;
  - 1x1x1 conv: spconv's fast path, `features @ weight.view(ci, co)` on the (co, 1, 1, 1, ci) weight. That is a
    reshape of the weight's memory, not a transpose, and the decoder was trained with it.
Checked against spconv on real objects: the same faces within 0.8%, and the same distance to the ground truth.
"""

import sys
import typing as T

import torch
import torch.nn.functional as F

CHILD_OFFSETS = torch.nonzero(torch.ones(2, 2, 2, dtype=torch.int)).int()  # (8, 3) TRELLIS v1's `SparseSubdivide`
CONV_BACKENDS = ("auto", "flex_gemm", "torch")
FLEX_GEMM_ALGORITHM = "masked_implicit_gemm_splitk"  # TRELLIS.2's FLEX_GEMM_ALGO
FLEX_GEMM_HASHMAP_RATIO = 2.0  # TRELLIS.2's FLEX_GEMM_HASHMAP_RATIO


class LiteSparseTensor:
    """
    The members of TRELLIS v1's SparseTensor that `MeshDecoder_v2` and `SparseFeatures2Mesh` use: features at sparse
    voxels.

    Args:
        feats: (n, c)
        coords: (n, 4) int32, b x y z.
    """

    def __init__(self, feats: torch.Tensor, coords: torch.Tensor):
        self.feats = feats  # (n, c)
        self.coords = coords  # (n, 4)

    @property
    def dtype(self) -> torch.dtype:
        return self.feats.dtype

    @property
    def device(self) -> torch.device:
        return self.feats.device

    @property
    def shape(self) -> torch.Size:
        """(batch size, channels), as TRELLIS v1's."""
        batch = int(self.coords[:, 0].max()) + 1 if len(self.coords) else 0
        return torch.Size([batch, self.feats.shape[1]])

    def replace(self, feats: torch.Tensor) -> "LiteSparseTensor":
        """
        The same voxels with new features.

        Args:
            feats: (n, c')

        Returns:
            LiteSparseTensor
        """
        return LiteSparseTensor(feats=feats, coords=self.coords)

    def float(self) -> "LiteSparseTensor":
        return self.replace(self.feats.float())

    def to(self, dtype: T.Optional[torch.dtype] = None, device: T.Any = None) -> "LiteSparseTensor":
        return LiteSparseTensor(
            feats=self.feats.to(device=device, dtype=dtype),
            coords=self.coords if device is None else self.coords.to(device=device),
        )

    def __getitem__(self, i: int) -> "LiteSparseTensor":
        """One batch element (its coords keep the batch column)."""
        keep = self.coords[:, 0] == i  # (n,)
        return LiteSparseTensor(feats=self.feats[keep], coords=self.coords[keep])


def subdivide(x: LiteSparseTensor) -> LiteSparseTensor:
    """
    Each voxel -> its 8 children at twice the resolution, the parent's features repeated (TRELLIS v1's
    `SparseSubdivide`).

    Args:
        x: n voxels.

    Returns:
        8 n voxels, the children of voxel i at rows 8 i .. 8 i + 7.
    """
    offsets = torch.cat([torch.zeros(8, 1, dtype=torch.int), CHILD_OFFSETS], dim=1).to(x.coords)  # (8, 4)
    coords = x.coords.clone()
    coords[:, 1:] *= 2
    coords = (coords[:, None] + offsets[None]).reshape(-1, 4)  # (8 n, 4)
    feats = x.feats[:, None].expand(-1, 8, -1).reshape(-1, x.feats.shape[1])  # (8 n, c)
    return LiteSparseTensor(feats=feats, coords=coords)


def group_norm32(
    norm: torch.nn.GroupNorm,
    x: LiteSparseTensor,
) -> LiteSparseTensor:
    """
    TRELLIS v1's `SparseGroupNorm32`: GroupNorm over each batch element's voxels, in fp32.

    Args:
        norm: the layer, for its groups, affine parameters and eps.
        x: (n, c) features.

    Returns:
        (n, c) normalized, in x's dtype.
    """
    out = torch.empty_like(x.feats, dtype=torch.float32)  # (n, c)
    for b in range(x.shape[0]):
        rows = x.coords[:, 0] == b  # (n,)
        f = x.feats[rows].float().t()[None]  # (1, c, n_b)
        out[rows] = F.group_norm(f, norm.num_groups, norm.weight.float(), norm.bias.float(), norm.eps)[0].t()
    return x.replace(out.to(x.dtype))


def submanifold_conv3d_reference(
    feats: torch.Tensor,
    coords: torch.Tensor,
    weight: torch.Tensor,
    bias: T.Optional[torch.Tensor],
) -> torch.Tensor:
    """
    Submanifold conv by gathering: out[p] = bias + sum_k W[k] feats[p + k - r] over the active neighbours, k the kernel
    index along (x, y, z). This is PyTorch's (cross-correlating) conv3d restricted to the active voxels, as spconv's
    `SubMConv3d` with KRSC weights.

    Args:
        feats: (n, ci)
        coords: (n, 4) int, b x y z.
        weight: (co, k, k, k, ci)
        bias: (co,) or None.

    Returns:
        (n, co)
    """
    co, k = weight.shape[0], weight.shape[1]
    r = k // 2
    c = coords.long()  # (n, 4)
    span = int(c[:, 1:].max()) + 2 * r + 2
    shift = c[:, 1:] + r + 1  # (n, 3) > 0, so neighbours stay non-negative

    def key(b: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
        return ((b * span + xyz[:, 0]) * span + xyz[:, 1]) * span + xyz[:, 2]  # (n,)

    keys = key(c[:, 0], shift)
    order = torch.argsort(keys)
    sorted_keys = keys[order]
    out = torch.zeros(len(feats), co, dtype=feats.dtype, device=feats.device)  # (n, co)
    for kx in range(k):
        for ky in range(k):
            for kz in range(k):
                query = key(c[:, 0], shift + torch.tensor([kx - r, ky - r, kz - r], device=c.device))  # (n,)
                pos = torch.clamp(torch.searchsorted(sorted_keys, query), max=len(keys) - 1)
                found = sorted_keys[pos] == query  # (n,)
                out[found] += feats[order[pos[found]]] @ weight[:, kx, ky, kz, :].t()
    return out if bias is None else out + bias


def flex_gemm_available() -> bool:
    """Whether `flex_gemm` is an installed package (CUDA FlexGEMM or Metal mtlgemm), not `o_voxel_import`'s stub."""
    try:
        import flex_gemm
    except Exception:  # noqa: BLE001  (ImportError, or a GPU library failing to load)
        return False
    return getattr(sys.modules.get("flex_gemm"), "__file__", None) is not None and flex_gemm is not None


def resolve_conv_backend(backend: str, device: torch.device) -> str:
    """
    "auto" -> "flex_gemm" on a GPU with FlexGEMM installed, else "torch".

    Args:
        backend: one of `CONV_BACKENDS`.
        device: where the features are.

    Returns:
        "flex_gemm" or "torch".
    """
    assert backend in CONV_BACKENDS, f"unknown conv backend {backend!r}; options: {CONV_BACKENDS}"
    if backend != "auto":
        return backend
    return "flex_gemm" if device.type in ("mps", "cuda") and flex_gemm_available() else "torch"


class ConvParams(torch.nn.Module):
    """A sparse conv's weight (co, k, k, k, ci) and bias (co,), under spconv's parameter names (`<conv>.conv.weight`)."""

    def __init__(self, ci: int, co: int, k: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(co, k, k, k, ci))
        self.bias = torch.nn.Parameter(torch.empty(co))


class SubMConv3d(torch.nn.Module):
    """
    TRELLIS v1's `SparseConv3d` at stride 1, i.e. spconv's `SubMConv3d`, without spconv.

    Args:
        ci: input channels.
        co: output channels.
        k: kernel size (3, or 1 for a skip connection).
        backend: `CONV_BACKENDS` for k = 3; k = 1 is spconv's matrix product on any device.
    """

    def __init__(self, ci: int, co: int, k: int, backend: str = "auto"):
        super().__init__()
        assert backend in CONV_BACKENDS, f"unknown conv backend {backend!r}; options: {CONV_BACKENDS}"
        self.conv = ConvParams(ci, co, k)
        self.backend = backend

    def forward(self, x: LiteSparseTensor, resolution: int, cache: T.Dict[str, T.Any]) -> LiteSparseTensor:
        """
        Args:
            x: (n, ci) features at voxels of a resolution^3 grid.
            resolution: the grid's size.
            cache: shared by the convs of one voxel set (FlexGEMM's neighbour map).

        Returns:
            (n, co) at the same voxels.
        """
        w, b = self.conv.weight, self.conv.bias
        if w.shape[1] == 1:
            # spconv's conv1x1 path: `features @ weight.view(in, out)` on the (co, 1, 1, 1, ci) KRSC weight
            return x.replace(x.feats @ w.reshape(w.shape[-1], w.shape[0]) + b)
        if resolve_conv_backend(self.backend, x.device) == "torch":
            return x.replace(submanifold_conv3d_reference(x.feats, x.coords, w, b))
        from flex_gemm.ops import spconv as flex_spconv

        flex_spconv.set_algorithm(FLEX_GEMM_ALGORITHM)
        flex_spconv.set_hashmap_ratio(FLEX_GEMM_HASHMAP_RATIO)
        shape = torch.Size([x.shape[0], x.feats.shape[1], resolution, resolution, resolution])
        out, cache["neighbours"] = flex_spconv.sparse_submanifold_conv3d(
            x.feats.contiguous(),
            x.coords.int().contiguous(),
            shape,
            w.contiguous(),
            b,
            cache.get("neighbours"),
            (1, 1, 1),
        )
        return x.replace(out)


class SubdivideBlock3d(torch.nn.Module):
    """
    TRELLIS v1's `SparseSubdivideBlock3d` with its parameter names: GN32-SiLU, subdivide, conv-GN32-SiLU-conv, plus a
    1x1x1 skip connection when the channels change.

    Args:
        channels: input channels.
        resolution: the input grid's size; the output's is twice it.
        out_channels: output channels (default: channels).
        num_groups: GroupNorm groups.
        conv_backend: `CONV_BACKENDS`, of the 3x3x3 convs.
    """

    def __init__(
        self,
        channels: int,
        resolution: int,
        out_channels: T.Optional[int] = None,
        num_groups: int = 32,
        conv_backend: str = "auto",
    ):
        super().__init__()
        self.out_resolution = resolution * 2
        out_channels = out_channels or channels
        self.act_layers = torch.nn.Sequential(torch.nn.GroupNorm(num_groups, channels, eps=1e-5), torch.nn.SiLU())
        self.out_layers = torch.nn.Sequential(
            SubMConv3d(channels, out_channels, 3, conv_backend),
            torch.nn.GroupNorm(num_groups, out_channels, eps=1e-5),
            torch.nn.SiLU(),
            SubMConv3d(out_channels, out_channels, 3, conv_backend),
        )
        self.skip_connection = (
            torch.nn.Identity() if out_channels == channels else SubMConv3d(channels, out_channels, 1, conv_backend)
        )

    def forward(self, x: LiteSparseTensor) -> LiteSparseTensor:
        """
        Args:
            x: (n, channels) at a resolution^3 grid.

        Returns:
            (8 n, out_channels) at the (2 resolution)^3 grid.
        """
        h = group_norm32(self.act_layers[0], x)
        h = subdivide(h.replace(F.silu(h.feats)))
        x = subdivide(x)
        cache: T.Dict[str, T.Any] = {}  # one neighbour map for the block's convs (the same voxels)
        h = self.out_layers[0](h, self.out_resolution, cache)
        h = group_norm32(self.out_layers[1], h)
        h = self.out_layers[3](h.replace(F.silu(h.feats)), self.out_resolution, cache)
        if isinstance(self.skip_connection, torch.nn.Identity):
            return h.replace(h.feats + x.feats)
        return h.replace(h.feats + self.skip_connection(x, self.out_resolution, cache).feats)


class SparseLinear(torch.nn.Linear):
    """TRELLIS v1's `SparseLinear`: a linear layer on the features."""

    def forward(self, x: LiteSparseTensor) -> LiteSparseTensor:  # type: ignore[override]
        return x.replace(super().forward(x.feats))


def import_flexicubes_mesh_module() -> T.Any:
    """
    The vendored TRELLIS `representations.mesh` (`SparseFeatures2Mesh`; FlexiCubes from upstream TRELLIS). It imports on
    a Mac: it needs neither spconv nor the sparse attention that `models.structured_latent_vae` pulls in.

    Returns:
        the module.
    """
    import lito.integrations.trellis.representations.mesh as trellis_mesh

    return trellis_mesh
