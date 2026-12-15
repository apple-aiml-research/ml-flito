#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""LiTo's FlexiCubes ("SDF") meshes from LiTo tokens, for the demo's "SDF mesh" tab.

LiTo tokens -> occupied 64^3 cells (the tokenizer's voxel decoder, or a fine-tuned one) -> the tokenizer's mesh decoder
(`point_decoder.MeshDecoder_v2`: perceiver, sparse upsample to 256^3, FlexiCubes) -> vertex colours from the same tokens'
Gaussians -> GLB. `SdfMeshDecoder` runs the chain for a server; its steps are functions of their own.

- Without spconv (macOS) the decoder's sparse head runs as `sparse_impl="lito"` (`sparse_mesh_head`), with FlexGEMM when
  it is installed, else PyTorch; on CUDA with spconv it stays TRELLIS's (`sparse_impl="trellis"`), as in training.
- FlexiCubes runs on the box around the occupied voxels, with one-key uniques
  (`integrations.trellis.representations.mesh.cube2mesh_box`): the dense extraction's mesh, bit for bit on the CPU, in a
  fraction of the time and memory. It runs where the network does on CUDA, and on the CPU on a Mac
  (`default_flexicubes_device`: MPS's boolean-mask indexing is unreliable at FlexiCubes' sizes), unless told otherwise.
- Colours: the mesh decoder's colour channels never entered a training loss, so each vertex takes the opacity /
  distance weighted colour of its 8 nearest Gaussians (a KD-tree).
- Normals: the decoder's normal channels are sigmoid outputs (one octant) trained only up to sign, so the GLB carries
  the mesh's own area-weighted vertex normals; FlexiCubes winds its faces consistently outward.
- Frame: vertices come out in the LiTo frame [-1, 1] (`full_width` 2), as the Gaussians.
"""

import contextlib
import copy
import hashlib
import io
import json
import struct
import time
import typing as T

import numpy as np

import torch

SPARSE_IMPLS = ("auto", "trellis", "lito")
COLOUR_OPTIONS = ("gaussians", "none")
DECODE_STEPS = ["cells", "network", "flexicubes", "gaussians", "colours", "glb"]
NUM_COLOUR_NEIGHBOURS = 8  # Gaussians per vertex colour
MESH_DECODER_PREFIXES = ("pretrained_tokenizer.mesh_decoder.", "mesh_decoder.")  # generator / tokenizer checkpoints


# ---- loading --------------------------------------------------------------------------------------------------------
def tensor_digest(
    state_dict: T.Mapping[str, torch.Tensor],
    prefix: str = "",
) -> str:
    """
    SHA-256 of a module's tensors (keys under `prefix`, in sorted order, as float32), e.g. to tell weight sets apart.

    Args:
        state_dict: a state_dict (module or checkpoint).
        prefix: e.g. "mesh_decoder." for a checkpoint; "" for a module's own state_dict.

    Returns:
        hex digest; the digest of nothing if no key has the prefix.
    """
    h = hashlib.sha256()
    for key in sorted(k for k in state_dict if k.startswith(prefix)):
        value = state_dict[key].detach().to(device="cpu", dtype=torch.float32).contiguous()
        h.update(key[len(prefix) :].encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def load_prefix_strict(
    module: torch.nn.Module,
    state_dict: T.Mapping[str, torch.Tensor],
    prefix: str,
) -> int:
    """
    Load `module` from the `prefix`-ed entries of a checkpoint's state_dict; anything missing, unexpected or of another
    shape is an error (a decoder left at its random initialization still returns output).

    Args:
        module: the module.
        state_dict: checkpoint state_dict.
        prefix: e.g. "voxel_decoder." (with the dot).

    Returns:
        number of tensors loaded.

    Raises:
        RuntimeError: missing, unexpected or mis-shaped tensors.
    """
    sub = {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}
    if len(sub) == 0:
        raise RuntimeError(f"the checkpoint has no {prefix}* tensors")
    own = module.state_dict()
    missing = sorted(set(own) - set(sub))
    unexpected = sorted(set(sub) - set(own))
    mis_shaped = sorted(k for k in set(own) & set(sub) if tuple(own[k].shape) != tuple(sub[k].shape))
    if missing or unexpected or mis_shaped:
        raise RuntimeError(
            f"{prefix}: {len(missing)} missing {missing[:5]}, {len(unexpected)} unexpected {unexpected[:5]}, "
            f"{len(mis_shaped)} of another shape {mis_shaped[:5]}"
        )
    module.load_state_dict(sub, strict=True)
    return len(sub)


def mesh_decoder_prefix(
    keys: T.Iterable[str],
    multi_generator: T.Optional[str] = None,
) -> str:
    """
    Where a checkpoint keeps the mesh decoder's tensors: a tokenizer's `mesh_decoder.`, a generator's
    `pretrained_tokenizer.mesh_decoder.`, or under `generators.<multi_generator>.`.

    Args:
        keys: the checkpoint's state_dict keys.
        multi_generator: the generator a `LiToDiTMultiTrainer` checkpoint serves, or None.

    Returns:
        the prefix, with the trailing dot.

    Raises:
        KeyError: no mesh decoder tensors.
    """
    keys = list(keys)
    candidates = list(MESH_DECODER_PREFIXES)
    if multi_generator is not None:
        candidates.insert(0, f"generators.{multi_generator}.{MESH_DECODER_PREFIXES[0]}")
    for prefix in candidates:
        if any(k.startswith(prefix) for k in keys):
            return prefix
    raise KeyError(f"no mesh decoder tensors (tried {candidates})")


def mesh_decoder_digest(
    checkpoint_filename: str,
    multi_generator: T.Optional[str] = None,
) -> T.Dict[str, str]:
    """
    Which mesh decoder a checkpoint holds, without building it (servers build one decoder per weight set).

    Args:
        checkpoint_filename: local path of a generator or tokenizer checkpoint.
        multi_generator: the generator a `LiToDiTMultiTrainer` checkpoint serves, or None.

    Returns:
        prefix (`mesh_decoder_prefix`); digest: `tensor_digest` of its tensors.

    Raises:
        KeyError: no mesh decoder tensors.
    """
    # mmap: only the mesh decoder's tensors are read, not the whole multi-GB file
    state_dict = torch.load(checkpoint_filename, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
    prefix = mesh_decoder_prefix(keys=state_dict.keys(), multi_generator=multi_generator)
    return dict(prefix=prefix, digest=tensor_digest(state_dict, prefix=prefix))


def resolve_sparse_impl(
    requested: str,
    device: torch.device,
) -> str:
    """
    The sparse head's implementation for a device.

    Args:
        requested: `SPARSE_IMPLS`.
        device: the decode device.

    Returns:
        "trellis" or "lito". auto: "trellis" on CUDA with TRELLIS's sparse modules (spconv) imported, else "lito".

    Raises:
        RuntimeError: "trellis" without TRELLIS's sparse modules.
    """
    from lito.models import point_decoder

    assert requested in SPARSE_IMPLS, f"unknown sparse_impl {requested!r}; options: {SPARSE_IMPLS}"
    if requested == "auto":
        return "trellis" if torch.device(device).type == "cuda" and point_decoder.TRELLIS_IMPORTED else "lito"
    if requested == "trellis" and not point_decoder.TRELLIS_IMPORTED:
        raise RuntimeError(
            f"sparse_impl 'trellis' needs TRELLIS's sparse modules ({point_decoder.TRELLIS_IMPORT_ERROR}); use 'lito'"
        )
    return requested


def load_mesh_decoder(
    checkpoint_filename: str,
    mesh_decoder_config: T.Mapping[str, T.Any],
    device: T.Union[str, torch.device],
    multi_generator: T.Optional[str] = None,
    sparse_impl: str = "auto",
    conv_backend: str = "auto",
) -> T.Dict[str, T.Any]:
    """
    A tokenizer's mesh decoder from a checkpoint, loaded strictly (the trainer builds none on macOS).

    Args:
        checkpoint_filename: local path of a generator or tokenizer checkpoint.
        mesh_decoder_config: the tokenizer's `mesh_decoder_config` (target + params).
        device: where the decoder runs.
        multi_generator: the generator a `LiToDiTMultiTrainer` checkpoint serves, or None.
        sparse_impl: `SPARSE_IMPLS` (`resolve_sparse_impl`).
        conv_backend: `sparse_mesh_head.CONV_BACKENDS`, for sparse_impl "lito".

    Returns:
        module: `MeshDecoder_v2` on device, eval mode, no grad; digest: `tensor_digest` of its weights (servers build
        one decoder per weight set); prefix; sparse_impl.
    """
    from lito.script_utils import config_utils

    device = torch.device(device)
    impl = resolve_sparse_impl(requested=sparse_impl, device=device)
    config = copy.deepcopy(dict(mesh_decoder_config))
    config["params"] = dict(config.get("params", {}), sparse_impl=impl)
    if impl == "lito":
        config["params"]["conv_backend"] = conv_backend
    module = config_utils.instantiate_from_config(config)
    # mmap: only the mesh decoder's tensors are read, not the whole multi-GB file
    state_dict = torch.load(checkpoint_filename, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
    prefix = mesh_decoder_prefix(keys=state_dict.keys(), multi_generator=multi_generator)
    load_prefix_strict(module, state_dict, prefix=prefix)
    digest = tensor_digest(state_dict, prefix=prefix)
    del state_dict
    return dict(module=module.to(device).eval().requires_grad_(False), digest=digest, prefix=prefix, sparse_impl=impl)


def load_voxel_decoder(
    checkpoint_url: str,
    template: torch.nn.Module,
    download_dir_root: str = "artifacts/checkpoints",
) -> T.Dict[str, T.Any]:
    """
    A voxel decoder from a tokenizer checkpoint (e.g. the one with the fine-tuned voxel decoder), into a copy of a module
    of the same architecture (a generator's tokenizer's `voxel_decoder`), loaded strictly.

    Args:
        checkpoint_url: local path or http(s) URL (downloaded once, `st_model_utils.fetch_checkpoint`).
        template: a voxel decoder of the same architecture (copied, not changed).
        download_dir_root: download cache root.

    Returns:
        module: the loaded copy, on the template's device, eval mode, no grad; encoder_digest: `tensor_digest` of the
        checkpoint's fpoint_encoder (to check it was trained on the same tokens), or None.
    """
    from lito.eval_scripts import st_model_utils

    path = st_model_utils.fetch_checkpoint(checkpoint_url=checkpoint_url, download_dir_root=download_dir_root)
    state_dict = torch.load(path, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
    module = copy.deepcopy(template)
    load_prefix_strict(module, state_dict, prefix="voxel_decoder.")
    encoder = (
        tensor_digest(state_dict, prefix="fpoint_encoder.")
        if any(k.startswith("fpoint_encoder.") for k in state_dict)
        else None
    )
    del state_dict
    return dict(module=module.eval().requires_grad_(False), encoder_digest=encoder)


# ---- cells, network and FlexiCubes ----------------------------------------------------------------------------------
@torch.no_grad()
def estimate_cells(
    st_model: torch.nn.Module,
    fpoint_latent: torch.Tensor,
    voxel_decoder: T.Optional[torch.nn.Module] = None,
    threshold: float = 0.5,
    autocast_dtype: T.Optional[torch.dtype] = torch.bfloat16,
) -> torch.Tensor:
    """
    One object's occupied 64^3 cells: a voxel decoder and the tokenizer's sparse-structure decoder
    (`LightTokenizationTrainer.estimate_occ_grid`).

    Args:
        st_model: a `LightTokenizationTrainer` (a generator's tokenizer).
        fpoint_latent: (1, nl, dl) LiTo tokens, on st_model's device.
        voxel_decoder: a voxel decoder on st_model's device (e.g. a fine-tuned one), or None for st_model's own.
        threshold: occupancy probability threshold (0.5, as in training).
        autocast_dtype: dtype of the autocast (bfloat16: training's bf16-mixed), or None for fp32.

    Returns:
        (n, 3) int64 cells (i, j, k) along (x, y, z), lexicographic.
    """
    device = fpoint_latent.device
    with torch.autocast(
        device_type=device.type, dtype=autocast_dtype or torch.float32, enabled=autocast_dtype is not None
    ):
        out = st_model.estimate_occ_grid(latent_token=fpoint_latent, return_occ_grid=True, voxel_decoder=voxel_decoder)
    prob = out["est_occ_grid"][0, 0].float()  # (64, 64, 64) [z, y, x]
    return torch.nonzero((prob >= threshold).permute(2, 1, 0), as_tuple=False)  # (n, 3)


@torch.no_grad()
def network_features(
    mesh_decoder: torch.nn.Module,
    fpoint_latent: torch.Tensor,
    ijk: torch.Tensor,
    attn_backend: str = "pytorch",
    autocast_dtype: T.Optional[torch.dtype] = torch.bfloat16,
    grid_min_xyz_w: float = -1.0,
    grid_max_xyz_w: float = 1.0,
) -> T.Any:
    """
    The mesh decoder's network at one object's cells (`MeshDecoder_v2.forward_features`, bf16 autocast).

    Args:
        mesh_decoder: `MeshDecoder_v2`.
        fpoint_latent: (1, nl, dl) LiTo tokens.
        ijk: (n, 3) int occupied 64^3 cells.
        attn_backend: the perceiver's ("pytorch" off CUDA).
        autocast_dtype: autocast dtype (bfloat16: training's bf16-mixed), or None for fp32.
        grid_min_xyz_w, grid_max_xyz_w: the cells' grid in the LiTo frame (the tokenizer's `mesh_optim_config`).

    Returns:
        sparse tensor (64 n, d=101) float32: FlexiCubes features at the voxels (0, i, j, k) of the 256^3 grid, on the
        decoder's device.
    """
    device = next(mesh_decoder.parameters()).device
    ijk = ijk.to(device=device, dtype=torch.int32)
    occ_bijk = torch.cat([torch.zeros_like(ijk[:, :1]), ijk], dim=1)  # (n, 4) b, i, j, k
    with torch.autocast(
        device_type=device.type, dtype=autocast_dtype or torch.float32, enabled=autocast_dtype is not None
    ):
        feats = mesh_decoder.forward_features(
            latent_token=fpoint_latent.to(device),  # (1, nl, dl)
            occ_bijk=occ_bijk,  # (n, 4)
            grid_min_xyz_w=grid_min_xyz_w,
            grid_max_xyz_w=grid_max_xyz_w,
            attn_backend=attn_backend,
        )  # (64 n, 101)
    return feats.to(dtype=torch.float32)


@torch.no_grad()
def extract_mesh(
    mesh_decoder: torch.nn.Module,
    features: T.Any,
    crop: bool = True,
    device: T.Optional[T.Union[str, torch.device]] = None,
) -> T.Dict[str, T.Optional[torch.Tensor]]:
    """
    One object's FlexiCubes mesh from the network's features.

    Args:
        mesh_decoder: `MeshDecoder_v2` (for its `SparseFeatures2Mesh`).
        features: `network_features`' sparse tensor, one object.
        crop: on the occupied voxels' box (`cube2mesh_box.extract_mesh_cropped`, the same mesh), else TRELLIS's dense
            grid (on the features' device).
        device: where the box extraction runs (None: the features' device). The CPU's repeats bit for bit; on CUDA,
            float atomics move vertices by ~1e-7 from run to run. Not MPS for large boxes (`default_flexicubes_device`).

    Returns:
        vertices: (v, 3) float32 LiTo frame; faces: (f, 3) int64; vertex_attrs: (v, 6) or None.
    """
    from lito.integrations.trellis.representations.mesh import cube2mesh_box

    if not crop:
        with torch.autocast(device_type=features.device.type, enabled=False):
            if mesh_decoder.mesh_extractor.reg_c is None:  # `drop_dense_grid`
                mesh_decoder.create_mesh_extractor(device=str(features.device))
            mesh = mesh_decoder.to_representation(features)[0]
        return dict(vertices=mesh.vertices, faces=mesh.faces, vertex_attrs=mesh.vertex_attrs)
    device = features.device if device is None else torch.device(device)
    with torch.autocast(device_type=device.type, enabled=False):
        return cube2mesh_box.extract_mesh_cropped(
            extractor=mesh_decoder.mesh_extractor,
            coords=features.coords[:, 1:].to(device),
            feats=features.feats.to(device),
        )


def drop_dense_grid(
    mesh_decoder: torch.nn.Module,
) -> None:
    """
    Free the dense tables of the decoder's `SparseFeatures2Mesh`, which only the dense extraction reads: at 256^3, 4.7 GB
    (vertex coordinates, cube corners, and the edge list of every cube). `extract_mesh(crop=False)` rebuilds them.

    Args:
        mesh_decoder: `MeshDecoder_v2`.
    """
    extractor = mesh_decoder.mesh_extractor
    extractor.reg_v = extractor.reg_c = extractor.all_edges = None


# ---- colours, normals, GLB ------------------------------------------------------------------------------------------
def gaussian_colours(
    gs_dict: T.Mapping[str, torch.Tensor],
) -> T.Dict[str, np.ndarray]:
    """
    The Gaussians a vertex colour reads: centres, view-independent colours (the colour at SH degree 0, else SH2RGB of the
    DC term, clamped, as the splat renderer's base colour) and opacities.

    Args:
        gs_dict: a Gaussian decode's xyz_w (..., 3), rgb_sh (..., sh, 3), opacity (..., 1).

    Returns:
        xyz_w (n, 3), rgb (n, 3) [0, 1], opacity (n,); float32.
    """
    from plibs import sh_utils

    xyz = gs_dict["xyz_w"].reshape(-1, 3).float()  # (n, 3)
    n = xyz.shape[0]
    rgb_sh = gs_dict["rgb_sh"].reshape(n, -1, 3).float()  # (n, sh, 3)
    rgb = rgb_sh[:, 0] if rgb_sh.shape[1] == 1 else sh_utils.SH2RGB(rgb_sh[:, 0])  # (n, 3)
    return dict(
        xyz_w=xyz.cpu().numpy(),
        rgb=rgb.clamp(0, 1).cpu().numpy(),
        opacity=gs_dict["opacity"].reshape(n).float().cpu().numpy(),
    )


def bake_vertex_rgb(
    vertex_xyz_w: np.ndarray,
    gaussians: T.Mapping[str, np.ndarray],
    num_neighbors: int = NUM_COLOUR_NEIGHBOURS,
) -> np.ndarray:
    """
    Each vertex's colour: the mean of its nearest Gaussians' colours, weighted by opacity / (distance + 1e-3) (a
    KD-tree; Gaussians sit near the surface rather than on it, so thin parts can pick up colour from their far side).

    Args:
        vertex_xyz_w: (m, 3) LiTo frame.
        gaussians: `gaussian_colours`.
        num_neighbors: Gaussians per vertex.

    Returns:
        (m, 3) float32 [0, 1].
    """
    from scipy.spatial import cKDTree

    k = min(int(num_neighbors), len(gaussians["xyz_w"]))
    dist, idx = cKDTree(gaussians["xyz_w"]).query(np.asarray(vertex_xyz_w, dtype=np.float64), k=k, workers=-1)
    dist, idx = dist.reshape(len(vertex_xyz_w), k), idx.reshape(len(vertex_xyz_w), k)  # (m, k)
    weight = gaussians["opacity"][idx] / (dist + 1e-3)  # (m, k)
    rgb = (weight[..., None] * gaussians["rgb"][idx]).sum(axis=1)  # (m, 3)
    return (rgb / np.maximum(weight.sum(axis=1, keepdims=True), 1e-8)).astype(np.float32)


def vertex_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """
    Area-weighted vertex normals: the sum of the adjacent faces' (v1 - v0) x (v2 - v0), normalized.

    Args:
        vertices: (v, 3)
        faces: (f, 3)

    Returns:
        (v, 3) float32 unit vectors; (0, 0, 1) at vertices without area (glTF requires unit normals).
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    face_n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # (f, 3), length = 2 area
    n = np.zeros_like(v)  # (v, 3)
    for axis in range(3):
        for corner in range(3):
            n[:, axis] += np.bincount(f[:, corner], weights=face_n[:, axis], minlength=len(v))
    length = np.linalg.norm(n, axis=1, keepdims=True)  # (v, 1)
    out = np.where(length > 0, n / np.maximum(length, 1e-300), np.array([0.0, 0.0, 1.0]))
    return out.astype(np.float32)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """The sRGB transfer function's inverse (IEC 61966-2-1), elementwise on values in [0, 1]."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def glb_bytes(
    vertices_lito: np.ndarray,
    faces: np.ndarray,
    vertex_rgb: T.Optional[np.ndarray],
) -> bytes:
    """
    The GLB of an SDF mesh (binary glTF 2.0, LiTo frame, Z up): positions, unit vertex normals (smooth shading), and
    vertex colours (COLOR_0, linear: the display colours through sRGB -> linear) or a neutral grey; one double-sided
    material (metallic 0, roughness 0.8).

    Args:
        vertices_lito: (v, 3) LiTo frame.
        faces: (f, 3)
        vertex_rgb: (v, 3) [0, 1] display colours, or None.

    Returns:
        the .glb bytes.
    """
    vertices = np.ascontiguousarray(vertices_lito, dtype=np.float32)  # (v, 3)
    normals = vertex_normals(vertices=vertices, faces=faces)  # (v, 3)
    binary, views, accessors = io.BytesIO(), [], []

    def accessor(array: np.ndarray, target: int, bounds: bool = False) -> int:
        """Append a tightly packed accessor (float32, or uint32 for indices); returns its index."""
        is_int = np.issubdtype(array.dtype, np.integer)
        data = np.ascontiguousarray(array, dtype=np.uint32 if is_int else np.float32)
        while binary.tell() % 4:
            binary.write(b"\x00")
        views.append(dict(buffer=0, byteOffset=binary.tell(), byteLength=data.nbytes, target=target))
        binary.write(data.tobytes())
        k = 1 if data.ndim == 1 else data.shape[1]
        acc = dict(
            bufferView=len(views) - 1,
            componentType=5125 if is_int else 5126,
            count=int(data.shape[0]),
            type={1: "SCALAR", 3: "VEC3", 4: "VEC4"}[k],
        )
        if bounds:
            acc.update(min=data.min(axis=0).tolist(), max=data.max(axis=0).tolist())
        accessors.append(acc)
        return len(accessors) - 1

    attributes = dict(POSITION=accessor(vertices, 34962, bounds=True), NORMAL=accessor(normals, 34962))
    if vertex_rgb is not None:
        rgba = np.concatenate([srgb_to_linear(vertex_rgb), np.ones((len(vertices), 1))], axis=1)  # (v, 4)
        attributes["COLOR_0"] = accessor(rgba, 34962)
        base = [1.0, 1.0, 1.0, 1.0]
    else:
        base = [*srgb_to_linear(np.array([0.72, 0.72, 0.72])).tolist(), 1.0]
    indices = accessor(np.asarray(faces).reshape(-1), 34963)
    while binary.tell() % 4:
        binary.write(b"\x00")
    gltf = dict(
        asset=dict(version="2.0", generator="lito sdf_mesh"),
        buffers=[dict(byteLength=binary.tell())],
        bufferViews=views,
        accessors=accessors,
        materials=[
            dict(
                name="vertex_colour" if vertex_rgb is not None else "neutral",
                pbrMetallicRoughness=dict(baseColorFactor=base, metallicFactor=0.0, roughnessFactor=0.8),
                doubleSided=True,
            )
        ],
        meshes=[dict(name="sdf_mesh", primitives=[dict(attributes=attributes, indices=indices, material=0, mode=4)])],
        nodes=[dict(mesh=0, name="sdf_mesh")],
        scenes=[dict(nodes=[0])],
        scene=0,
    )
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    blob = binary.getvalue()
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob))
    out += struct.pack("<II", len(js), 0x4E4F534A) + js
    return out + struct.pack("<II", len(blob), 0x004E4942) + blob


def _sync(device: torch.device) -> None:
    """Wait for the device's queued work (timings)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def default_flexicubes_device(decoder_device: torch.device) -> torch.device:
    """
    Where FlexiCubes runs by default: on the mesh decoder's device, except the CPU for MPS. FlexiCubes' masks span the
    box (up to 16.7M cubes, 17M vertices), and torch 2.9's MPS `nonzero` and boolean-mask indexing return wrong rows at
    that size: now and then from ~8M elements, always beyond 2^24.

    Args:
        decoder_device: where the mesh decoder runs.

    Returns:
        the CPU for MPS, else decoder_device.
    """
    return torch.device("cpu") if torch.device(decoder_device).type == "mps" else torch.device(decoder_device)


def cuda_device(device: T.Union[str, torch.device]) -> T.ContextManager:
    """`torch.cuda.device(device)` for a CUDA device, else a no-op. CUDA extensions (spconv's convolutions, kaolin's
    FlexiCubes ops, FlexGEMM's Triton kernels) launch on the current device, not their tensors', and a new thread's
    current device is cuda:0: a decode on another GPU (the demo's second checkpoint) needs its own device current."""
    device = torch.device(device)
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


# ---- the whole chain ------------------------------------------------------------------------------------------------
class SdfMeshDecoder:
    """
    LiTo tokens -> FlexiCubes GLB, for a server: the tokenizers' mesh decoders (each runs where its weights are, e.g. a
    generator's own decoder on its slot's GPU), the fine-tuned voxel decoder, and a cache of the last meshes (so a new
    colour choice only redoes the end). Not thread-safe: a server runs one decode at a time.
    """

    def __init__(
        self,
        mesh_decoders: T.Dict[str, torch.nn.Module],
        finetuned_voxel_decoder: T.Optional[torch.nn.Module] = None,
        attn_backend: str = "pytorch",
        autocast_dtype: T.Optional[torch.dtype] = torch.bfloat16,
        occ_threshold: float = 0.5,
        crop: bool = True,
        flexicubes_device: T.Optional[T.Union[str, torch.device]] = None,
        cache_size: int = 8,
    ):
        """
        Args:
            mesh_decoders: decoder_id -> `MeshDecoder_v2` (`load_mesh_decoder`, or a tokenizer's own); each decodes
                on its own device. Several ids may share one module.
            finetuned_voxel_decoder: the fine-tuned voxel decoder (cells "finetuned"), on any device (copied to each
                tokenizer's device on use), or None (only the tokenizer's own cells, "original").
            attn_backend: the perceiver's attention backend.
            autocast_dtype: autocast of the voxel decoder and the network (bfloat16, as in training), or None.
            occ_threshold: occupancy threshold of the cells.
            crop: FlexiCubes on the occupied voxels' box (the decoders' dense tables are freed), else the dense grid.
            flexicubes_device: where the box extraction runs; None: `default_flexicubes_device` (the decoder's CUDA
                device, the CPU for an MPS decoder). The CPU repeats bit for bit.
            cache_size: meshes kept (about 25 MB each at 0.8M faces: the mesh and the Gaussians' colours).
        """
        self.mesh_decoders = mesh_decoders
        if crop:
            for mesh_decoder in mesh_decoders.values():
                drop_dense_grid(mesh_decoder)
        self.finetuned_voxel_decoder = finetuned_voxel_decoder
        self._voxel_decoder_copies: T.Dict[str, torch.nn.Module] = {}
        self.attn_backend = attn_backend
        self.autocast_dtype = autocast_dtype
        self.occ_threshold = occ_threshold
        self.crop = crop
        self.flexicubes_device = None if flexicubes_device is None else torch.device(flexicubes_device)
        self.cache_size = cache_size
        self._cache: T.List[T.Tuple[T.Any, T.Dict[str, T.Any]]] = []  # (key, mesh), oldest first

    @property
    def cell_sources(self) -> T.List[str]:
        """Available cells: "finetuned" (with the fine-tuned voxel decoder) and "original"."""
        return (["finetuned"] if self.finetuned_voxel_decoder is not None else []) + ["original"]

    def label(self, decoder_id: str) -> str:
        """The decoder's backend, as the page shows it."""
        dec = self.mesh_decoders[decoder_id]
        if dec.sparse_impl == "trellis":
            return "TRELLIS sparse head (spconv)"
        from lito.models import sparse_mesh_head

        device = next(dec.parameters()).device
        backend = sparse_mesh_head.resolve_conv_backend(dec.upsample[0].out_layers[0].backend, device)
        return f"LiTo sparse head ({'FlexGEMM' if backend == 'flex_gemm' else 'PyTorch'} convs)"

    def _voxel_decoder_on(self, device: torch.device) -> torch.nn.Module:
        """The fine-tuned voxel decoder on `device` (one copy per device, made on first use)."""
        key = str(device)
        if key not in self._voxel_decoder_copies:
            self._voxel_decoder_copies[key] = copy.deepcopy(self.finetuned_voxel_decoder).to(device).eval()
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
        decoder_id: str,
        cells: str = "finetuned",
        colour: str = "gaussians",
        gaussians_fn: T.Optional[T.Callable[[], T.Mapping[str, torch.Tensor]]] = None,
        cache_key: T.Any = None,
        progress: T.Optional[T.Callable[..., None]] = None,
    ) -> T.Dict[str, T.Any]:
        """
        One object's GLB: cells, network, flexicubes, gaussians, colours, glb (`DECODE_STEPS`).

        Args:
            st_model: the generator's tokenizer (`LightTokenizationTrainer`): its voxel decoder pipeline gives the cells,
                its `mesh_optim_config` the grid.
            fpoint_latent: (1, nl, dl) LiTo tokens (on st_model's device).
            decoder_id: key of `mesh_decoders` (the tokenizer's).
            cells: "finetuned" (the fine-tuned voxel decoder) or "original" (st_model's own, the Gaussians' cells).
            colour: `COLOUR_OPTIONS`: "gaussians" (`bake_vertex_rgb`) or "none" (geometry only).
            gaussians_fn: returns the tokens' Gaussian decode (xyz_w, rgb_sh, opacity), for colour "gaussians".
            cache_key: identifies the tokens (e.g. a server's result id); with it, meshes are cached.
            progress: called as progress(step, 0) when a step starts and progress(step, 100, seconds) when it ends
                (cached steps report 0 s).

        Returns:
            glb: the .glb bytes; stats: num_cells, num_voxels, num_faces, cells, colour, flexicubes ("box on <device>" or
            "dense"), backend, cached (bool); timings: step -> seconds.

        Raises:
            ValueError: an unknown decoder, cell source or colour, no Gaussians for colour, no occupied cells, or no
                surface.
        """
        if decoder_id not in self.mesh_decoders:
            raise ValueError(f"unknown mesh decoder {decoder_id!r}; loaded: {sorted(self.mesh_decoders)}")
        if cells not in self.cell_sources:
            raise ValueError(f"unknown cells {cells!r}; available: {self.cell_sources}")
        if colour not in COLOUR_OPTIONS:
            raise ValueError(f"unknown colour {colour!r}; options: {COLOUR_OPTIONS}")
        if colour == "gaussians" and gaussians_fn is None:
            raise ValueError("colour 'gaussians' needs the tokens' Gaussians (gaussians_fn)")
        mesh_decoder = self.mesh_decoders[decoder_id]
        progress = progress or (lambda *args: None)
        timings: T.Dict[str, float] = {}

        def run(step: str, fn: T.Callable[[], T.Any], device: T.Optional[torch.device] = None) -> T.Any:
            progress(step, 0)
            t0 = time.time()
            # CUDA extensions (spconv, kaolin) run on the current device: the step's, by default the mesh decoder's
            with cuda_device(decoder_device if device is None else device):
                result = fn()
            timings[step] = round(time.time() - t0, 3)
            progress(step, 100, timings[step])
            return result

        def skip(step: str) -> None:
            progress(step, 0)
            timings[step] = 0.0
            progress(step, 100, 0.0)

        key = None if cache_key is None else (cache_key, decoder_id, cells)
        full = None if key is None else self._cached(key)
        cached = full is not None
        decoder_device = next(mesh_decoder.parameters()).device
        flexicubes_device = self.flexicubes_device or default_flexicubes_device(decoder_device)
        if cached:
            for step in ["cells", "network", "flexicubes"]:
                skip(step)
        else:
            voxel_decoder = self._voxel_decoder_on(fpoint_latent.device) if cells == "finetuned" else None
            ijk = run(
                "cells",
                lambda: estimate_cells(
                    st_model=st_model,
                    fpoint_latent=fpoint_latent,
                    voxel_decoder=voxel_decoder,
                    threshold=self.occ_threshold,
                    autocast_dtype=self.autocast_dtype,
                ),
                device=fpoint_latent.device,  # st_model's tokenizer and voxel decoder
            )  # (n, 3)
            if int(ijk.shape[0]) == 0:
                raise ValueError("the voxel decoder found no occupied cells")
            mesh_optim_config = getattr(st_model, "mesh_optim_config", None) or {}

            def network_step() -> T.Any:
                feats = network_features(
                    mesh_decoder=mesh_decoder,
                    fpoint_latent=fpoint_latent,
                    ijk=ijk,
                    attn_backend=self.attn_backend,
                    autocast_dtype=self.autocast_dtype,
                    grid_min_xyz_w=mesh_optim_config.get("min_xyz_w", -1),
                    grid_max_xyz_w=mesh_optim_config.get("max_xyz_w", 1),
                )
                _sync(decoder_device)
                return feats

            features = run("network", network_step)

            def flexicubes_step() -> T.Dict[str, np.ndarray]:
                mesh = extract_mesh(
                    mesh_decoder=mesh_decoder, features=features, crop=self.crop, device=flexicubes_device
                )
                return dict(
                    vertices=mesh["vertices"].float().cpu().numpy(),  # (v, 3) LiTo frame
                    faces=mesh["faces"].cpu().numpy().astype(np.int64),  # (f, 3)
                )

            mesh = run("flexicubes", flexicubes_step)
            if len(mesh["faces"]) == 0:
                raise ValueError("FlexiCubes found no surface")
            full = dict(mesh, num_cells=int(ijk.shape[0]), num_voxels=int(features.feats.shape[0]), gaussians=None)
            del features
            if key is not None:
                self._remember(key, full)

        if colour == "gaussians" and full["gaussians"] is None:
            full["gaussians"] = run("gaussians", lambda: gaussian_colours(gaussians_fn()))
        else:
            skip("gaussians")
        if colour == "gaussians":
            vertex_rgb = run(
                "colours", lambda: bake_vertex_rgb(vertex_xyz_w=full["vertices"], gaussians=full["gaussians"])
            )
        else:
            vertex_rgb = None
            skip("colours")
        glb = run("glb", lambda: glb_bytes(vertices_lito=full["vertices"], faces=full["faces"], vertex_rgb=vertex_rgb))
        stats = dict(
            num_cells=full["num_cells"],
            num_voxels=full["num_voxels"],
            num_faces=int(len(full["faces"])),
            cells=cells,
            colour=colour,
            flexicubes=f"box on {flexicubes_device.type}" if self.crop else "dense",
            backend=self.label(decoder_id),
            cached=cached,
        )
        return dict(glb=glb, stats=stats, timings=timings)
