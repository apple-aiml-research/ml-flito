#!/usr/bin/env python
#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""
FastAPI demo for FLiTo / LiTo image-to-3D generation.

Usage (at the repo root):

    # In a terminal, a menu lists the released models (quality, speed, download size): pick one, or several to
    # compare side by side. On a Mac the generators sample with MLX on the Apple GPU.
    python demos/flito/fastapi_flito_demo.py

    # Skip the menu: FLiTo 4-step
    python demos/flito/fastapi_flito_demo.py --checkpoint_url flito_4step_dmdinit

    # Side by side, one slot per checkpoint (in order), optionally one GPU each:
    python demos/flito/fastapi_flito_demo.py --checkpoint_url flito_1step flito_4step_dmdinit --device cuda:0 cuda:1

    Then open http://localhost:7860 (see --port).

    --checkpoint_url takes the released models' short names (flito_teacher_fm, flito_1step, flito_4step_dmdinit,
    flito_4step_mfinit: `model_menu.RELEASED_MODELS`), local paths or http(s) URLs; the released models and other
    URLs are downloaded once into artifacts/checkpoints. Without it, the menu opens when the demo starts in a
    terminal; elsewhere (a pipe, a job's log) the demo serves flito_1step. Columns are labelled with the checkpoint's
    own config["name"] by default; --name overrides that per slot ('' keeps the default).

    A checkpoint trained with LiToDiTMultiTrainer (or a generator exported from one with
    scripts/export_generator_ckpt.py, which is what the released checkpoints are) records the
    sampler that produced its training FID -- engine, steps, solver, guidance and which generator it
    reads. --multi_sampler picks the recorded entry to serve, one entry per --checkpoint_url ('' for a
    slot that needs none); with a single recorded sampler it is used automatically. Run
    `python scripts/export_generator_ckpt.py --input <ckpt> --list` to see them:

    python demos/flito/fastapi_flito_demo.py --checkpoint_url <multi-trainer ckpt> --multi_sampler q

SDF mesh: a result can also be viewed as an "SDF mesh", the tokenizer's own FlexiCubes mesh of the same tokens
(`lito.models.sdf_mesh`): the 64^3 cells -> the tokenizer's mesh decoder (a 256^3 SDF) -> FlexiCubes -> vertex colours
from the result's Gaussians -> a GLB, decoded on request, on a Mac (MPS) as on CUDA. The cells come from the voxel
decoder fine-tuned on mesh occupancy (lito_new_ft_voxel.ckpt, --voxel_decoder_checkpoint_url; 'none': the tokenizer's
own, the Gaussians' cells). --sdf_mesh off turns it off.

PBR mesh (off unless --enable_pbr_mesh): a result can also be decoded into a mesh with PBR materials per vertex
(`lito.models.ovoxel_mesh`): the same cells -> TRELLIS.2 latents (an O-Voxel head, lito_ovoxel_head.ckpt) -> TRELLIS.2-4B's
shape and material decoders -> dual-grid mesh, hole filling, optional simplification -> a GLB, on CUDA or on a Mac.
PBR mesh is work in progress. Specifically, at regions with complex geometry it usually produces triangle soups.
Its decoders need FlexGEMM: `pixi run setup_pbr_mesh` (Linux), `pixi run setup_mtlgemm` (a Mac; without it, MLX).

Background removal: rembg's bria-rmbg (BRIA RMBG-2.0, licensed for non-commercial use only). On a Mac it runs BRIA's
PyTorch model on the GPU once this machine may download it from Hugging Face (accept BRIA's terms at
https://huggingface.co/briaai/RMBG-2.0 once, then `hf auth login`), and until then on the CPU, with the same masks.
See --rembg_device and --rembg_threads.
"""

import argparse
import base64
import collections
import dataclasses
from datetime import datetime
import io
import json
import math
import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path
import queue
import re
import sys
import threading
import time
import traceback
import types
import typing as T
from urllib.parse import urlparse
import uuid
import warnings

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image, ImageOps
import psutil
from pymatting.foreground.estimate_foreground_ml import estimate_foreground_ml
import uvicorn

# isort: off
import torch
import rembg
import onnxruntime as ort

# isort: on

#: Background-removal model (a `rembg` model name), set from --rembg_model. The default, BRIA RMBG-2.0,
#: gives the cleanest masks we found but its weights are licensed for NON-COMMERCIAL use only (CC BY-NC 4.0);
#: they are downloaded on first use. Pick e.g. "u2net" for a permissive model.
rembg_model_name = "bria-rmbg"
#: Where it runs, set from --rembg_device: "auto", "mps" or "cpu" (see `new_rembg_session`).
rembg_device = "auto"
#: onnxruntime's intra-op threads for it on the CPU, set from --rembg_threads; 0: onnxruntime's default, one per
#: physical core.
rembg_threads = 0
_rembg_session = None
#: The 3DGS file a generation writes and the page shows first, set from --first_splat_format: "ply" (the result shows
#: about 1 s sooner; "3DGS SPZ" compresses it on demand, `/compress-spz`) or "spz" (compressed first, as SPZ is about
#: 11x smaller to download over a slow link).
first_splat_format = "ply"


# The demo writes no video. PyAV (the `vis` extra) and OpenCV each bundle FFmpeg, and with both loaded macOS warns
# about duplicate Objective-C classes. torchvision imports PyAV whenever it is installed: keep it out of this process.
sys.modules.setdefault("av", None)

# The start-up model menu and the released models' short names live next to this file (model_menu.py). Running the
# demo as a script puts this folder on the path; loading it by file path (importlib, runpy) does not.
DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
if DEMO_DIR not in sys.path:
    sys.path.insert(0, DEMO_DIR)
import model_menu  # noqa: E402

from lito.eval_scripts import st_paper_utils
from lito.eval_scripts.st_model_utils import load_model
from lito.models import sdf_mesh, sparse_mesh_head
from lito.trainers import lito_dit_trainer, lito_trainer
from lito.trainers.multi import export as multi_export
from plibs import gs_utils, sh_utils

# ============================================================================
# Configuration
# ============================================================================
repo_root = os.path.normpath(os.path.join(__file__, "../../.."))
RESULTS_DIR = os.path.join(repo_root, "results", "tempdir")
ASSETS_DIR = os.path.join(repo_root, "results", "viewer_assets")


@dataclasses.dataclass
class ModelSlot:
    """One loaded generative model + tokenizer, pinned to its own device.

    One slot per --checkpoint_url value ("a", "b", "c", ...) lets the demo run an input
    image through any number of checkpoints for side-by-side comparison, optionally on
    separate GPUs.
    """

    model_id: str
    checkpoint_url: str
    device: torch.device
    gs_decoder_backend: str  # "mlx" or "torch"; resolved from --gs_decoder_backend
    dino_backend: str  # "mlx" or "torch"; resolved from --dino_backend
    display_name: str  # label shown in the UI; see `resolve_display_name`
    iteration: T.Optional[int] = None  # training iteration, shown next to the task id; see `resolve_iteration`
    model: lito_dit_trainer.LiToDiTTrainer = None  # possibly torch.compile-wrapped
    st_model: lito_trainer.LightTokenizationTrainer = None
    default_inference_mode: str = "flow_matching"  # this checkpoint's correct sampling mode
    default_sampling_steps: int = 20  # this checkpoint's correct step count
    default_ode_sampling_method: str = "heun"  # this checkpoint's correct ODE solver ("euler"/"heun")
    default_cfg_scale: float = 3.0  # this checkpoint's correct guidance scale (only used by flow_matching)
    cond_px: int = 518  # square conditioning resolution it was trained at; see `checkpoint_cond_resolution`

    # Set for a LiToDiTMultiTrainer checkpoint: the recorded `valid_samplers` entry this slot
    # serves, and the recipe it resolved to (see `resolve_multi_sampler_recipe`). For a released
    # plain LiToDiTTrainer checkpoint `sampling_recipe` is its `release.sampler` (see
    # `release_sampler_recipe`); for any other plain checkpoint it is `{}`.
    multi_sampler: T.Optional[str] = None
    sampling_recipe: T.Dict[str, T.Any] = dataclasses.field(default_factory=dict)

    # The checkpoint's local file (on a Mac the SDF mesh decoder is read from it) and, for a LiToDiTMultiTrainer
    # checkpoint, the generator this slot serves.
    checkpoint_filename: T.Optional[str] = None
    multi_generator: T.Optional[str] = None


model_slots: T.Dict[str, ModelSlot] = {}

# Cache for preprocessed images: preprocess_id -> {resolution r: (r, r, 4rgba) [0, 1]}, one entry per
# distinct `ModelSlot.cond_px`.
preprocess_cache: T.Dict[str, T.Dict[int, torch.Tensor]] = {}

# Meshes: the tokens of the latest generations, which a mesh decode reads by result_id ("SDF mesh", "PBR mesh"), and
# one mesh decode at a time, as the two kinds share the GPU's memory.
MESH_MAX_RESULTS = 32  # generations whose tokens are kept
mesh_tokens: T.Dict[str, T.Any] = dict(
    results=collections.OrderedDict(),  # result_id -> {model_id, latent (1, nl, dl), latent_coord (1, nl, 3) or None}
    lock=threading.Lock(),
)
mesh_decode_lock = threading.Lock()
#: The tokenizer (lito_new.ckpt) with its voxel decoder fine-tuned on mesh occupancy: both meshes' default cells.
FINETUNED_VOXEL_DECODER_URL = "https://huggingface.co/apple/FLiTo/resolve/v1.0/lito_new_ft_voxel.ckpt"
#: url -> {module, encoder_digest}: the fine-tuned voxel decoders loaded so far (`load_finetuned_voxel_decoder`).
finetuned_voxel_decoders: T.Dict[str, T.Dict[str, T.Any]] = {}

# SDF mesh: the decoder (None: off), each slot's mesh decoder (`setup_sdf_mesh`) and the GLBs made (keyed by the request).
SDF_MAX_GLBS = 64  # GLB files kept in ASSETS_DIR for a repeated request
sdf: T.Dict[str, T.Any] = dict(
    decoder=None,  # sdf_mesh.SdfMeshDecoder
    pairing={},  # model_id -> {decoder_id, reason, cell_sources}: the slot's mesh decoder, or why it has none
    glbs=collections.OrderedDict(),  # request key -> {filename, event}
)

# PBR mesh (--enable_pbr_mesh): the decoder (None: off), which slots it decodes (`setup_pbr_mesh`) and the GLBs made.
PBR_MESH_WIP_NOTE = (
    "PBR mesh is work in progress. Specifically, at regions with complex geometry it usually produces triangle soups."
)
#: The O-Voxel head the PBR mesh decodes with (`lito.models.ovoxel_mesh`).
PBR_MESH_HEAD_URL = "https://huggingface.co/apple/FLiTo/resolve/v1.0/lito_ovoxel_head.ckpt"
PBR_MAX_GLBS = 64  # GLB files kept in ASSETS_DIR for a repeated request
PBR_FACE_OPTIONS = [200_000, 500_000, 1_000_000]  # the page's face budgets for a simplified PBR mesh
pbr: T.Dict[str, T.Any] = dict(
    decoder=None,  # ovoxel_mesh.OVoxelMeshDecoder
    pairing={},  # model_id -> {available, reason, cell_sources}: whether the head decodes the slot's tokens, and cells
    glbs=collections.OrderedDict(),  # request key -> {filename, event}
    runs_on_apple_gpu=False,  # the decodes run on this Mac's GPU, which a browser on it shares
)
#: One PLY -> SPZ compression at a time (`/compress-spz`); a repeated request reuses the file.
spz_lock = threading.Lock()


# detect available attention backend
if torch.cuda.is_available():
    try:
        import xformers

        attn_backend = "xformers"
    except ImportError:
        try:
            import flash_attn

            attn_backend = "flash"
        except ImportError:
            attn_backend = "pytorch"
else:
    attn_backend = "pytorch"  # CPU / MPS

# detect MLX availability (Apple Silicon only)
try:
    import mlx.core as _mx  # noqa: F401

    HAS_MLX = True
except ImportError:
    HAS_MLX = False


# ============================================================================
# FastAPI App
# ============================================================================

# DINOv2's torch.hub code warns once per layer type when xFormers is missing (always on a Mac), then uses PyTorch's
# attention, as the demo expects.
warnings.filterwarnings("ignore", message=r"xFormers is not available \(", category=UserWarning)
# On a Mac, PYTORCH_ENABLE_MPS_FALLBACK (set above) runs the few ops MPS lacks on the CPU; PyTorch warns each time.
warnings.filterwarnings("ignore", message=r"The operator .* is not currently supported on the MPS backend")

app = FastAPI(title="Image to 3D Generator")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# the mesh view's modes and lighting editor (static/mesh_view.js, static/lighting.js)
app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")), name="static")


# ============================================================================
# Model Loading
# ============================================================================


def _auto_device() -> torch.device:
    """Pick the best available device when none is explicitly requested."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def checkpoint_cond_resolution(model: lito_dit_trainer.LiToDiTTrainer) -> int:
    """The square conditioning resolution a LiTo checkpoint was trained at.

    Read from the trainer's ``cond_width_px`` / ``cond_height_px``: 518 for the FLiTo models, 1036 for
    the 1B flow-matching model. A wrong resolution does not fail (DINOv2 takes any multiple of its
    patch size); it conditions the model off its training distribution.

    Args:
        model:
            The loaded trainer, before `torch.compile` wraps it.

    Returns:
        The side length in pixels.
    """
    width, height = model.cond_width_px, model.cond_height_px
    if isinstance(width, (list, tuple)):  # one entry per conditioning view
        if len(set(width)) != 1 or len(set(height)) != 1:
            raise ValueError(f"conditioning views of different sizes are not supported: {width} x {height}")
        width, height = width[0], height[0]
    if width != height:
        raise ValueError(f"non-square conditioning ({width} x {height}) is not supported")
    return int(width)


def release_sampler_recipe(sampler: T.Mapping[str, T.Any]) -> T.Dict[str, T.Any]:
    """A released plain checkpoint's ``release.sampler``, checked, as a sampling recipe.

    A released LiToDiTTrainer checkpoint records the sampler its reported results use (the
    flow-matching teacher: Heun, 25 steps, CFG 3.0), as a LiToDiTMultiTrainer export records
    ``valid_samplers``. Same keys as those recipes, minus ``generator``.

    Args:
        sampler:
            dict, ``engine`` ("fm" or "imf"), ``method``, ``steps``, ``cfg_scale``, ``use_ema``.

    Returns:
        A copy, in `resolve_multi_sampler_recipe`'s format.

    Raises:
        ValueError: A key is missing, or the engine is not one the demo samples.
    """
    recipe = dict(sampler)
    missing = sorted({"engine", "method", "steps", "cfg_scale", "use_ema"} - set(recipe))
    if missing:
        raise ValueError(f"release.sampler is missing {missing}: {recipe}")
    if recipe["engine"] not in ("fm", "imf"):
        raise ValueError(f"release.sampler engine {recipe['engine']!r} is not one the demo samples (fm, imf)")
    return recipe


def resolve_multi_sampler_recipe(
    mdict: T.Dict[str, T.Any],
    multi_sampler: T.Optional[str],
) -> T.Dict[str, T.Any]:
    """Which recorded sampler recipe (if any) this checkpoint should be served with.

    For a ``LiToDiTMultiTrainer`` checkpoint the sampler that produced the training FID is recorded
    in ``mdict["multi_samplers"]`` (see ``lito.trainers.multi.export.sampler_recipes``), and it can
    disagree with the unwrapped generator's own ``mode``: a distilled student's ``mode`` is inherited
    from its ``init_from`` ancestor and can name the wrong sampler entirely (e.g. a 1-step meanflow
    student reporting ``mode == "flow_matching"``). Sampling it via ``model.mode`` then does not raise
    and does not look wrong -- it just produces garbage. So ``--multi_sampler`` is REQUIRED whenever
    the checkpoint records more than one, with no fallback.

    Args:
        mdict: ``load_model``'s result dict.
        multi_sampler: Name of the ``valid_samplers`` entry to serve. May be None when the checkpoint
            records exactly one, which is then used.

    Returns:
        The recipe dict (``generator``/``engine``/``method``/``steps``/``use_ema``/``cfg_scale``/
        ``init_coord_src``), or ``{}`` for a plain LiToDiTTrainer checkpoint -- callers treat a
        missing key as "unspecified, use the pre-existing model.mode-based default".

    Raises:
        ValueError: The checkpoint records samplers and ``multi_sampler`` is missing, or
            ``multi_sampler`` was given for a checkpoint that records none. (A checkpoint recording
            exactly one sampler needs no ``multi_sampler``.)
    """
    recipes: T.Dict[str, T.Dict[str, T.Any]] = mdict.get("multi_samplers") or {}
    if not recipes:
        if multi_sampler is not None:
            raise ValueError(
                f"--multi_sampler={multi_sampler!r} was given, but this checkpoint records no "
                f"`valid_samplers` (it is not a LiToDiTMultiTrainer checkpoint). Drop the flag."
            )
        return {}
    if multi_sampler is None and len(recipes) == 1:
        # Nothing to choose between (released checkpoints record exactly one sampler).
        (multi_sampler,) = recipes
        print(f"using the checkpoint's only recorded sampler {multi_sampler!r}")
    if multi_sampler is None:
        raise ValueError(
            f"this is a LiToDiTMultiTrainer checkpoint with {len(recipes)} recorded sampler(s), and "
            f"they are NOT interchangeable -- they differ in engine, step count, guidance and even "
            f"which generator they read, so serving the wrong one is silent. Pass --multi_sampler "
            f"with one of:\n{multi_export.describe_recipes(recipes)}"
        )
    # `multi_sampler not in recipes` is already checked (and raised) inside `load_model` before
    # `mdict` is returned. What is left is that the sampler reads the generator that was loaded: an
    # exported generator keeps the whole run's recipes, including ones that read OTHER generators
    # (e.g. the teacher's `anchor`), and serving those with the student's weights is silent garbage.
    recipe = recipes[multi_sampler]
    loaded_generator = mdict.get("multi_generator")
    if loaded_generator is not None and recipe["generator"] != loaded_generator:
        raise ValueError(
            f"sampler {multi_sampler!r} reads generator {recipe['generator']!r}, but this checkpoint "
            f"holds generator {loaded_generator!r}. Pick a sampler of that generator:\n"
            f"{multi_export.describe_recipes(recipes)}"
        )
    return recipe


#: Iteration marker a checkpoint filename carries, e.g. `model-best-iter00785000-loss0.0.ckpt`.
#: The `0*` eats the zero padding so the captured group is the plain number (`785000`).
_CHECKPOINT_ITER_RE = re.compile(r"iter0*(\d+)")


def resolve_iteration(checkpoint_url: str, mdict: T.Dict[str, T.Any]) -> T.Optional[int]:
    """Training iteration this checkpoint is from, for the column label.

    Read from the FILENAME first (`...-iter00785000-loss...ckpt` -> 785000), not from the
    checkpoint's own ``global_step``. The two can legitimately disagree -- Lightning counts
    optimizer steps, so gradient accumulation or a resume offsets them -- and a label that
    contradicts the URL you pasted is worse than no label.

    ``global_step`` is the fallback, which is what makes a checkpoint whose name carries no
    iteration (the default `lito_dit.ckpt`, or anything hand-renamed) still report one.

    Args:
        checkpoint_url:
            str, Checkpoint location; only its basename is searched, so an `iter...` earlier in
            the path can't be mistaken for the checkpoint's own.
        mdict:
            ``load_model``'s result dict, read for ``global_step``.

    Returns:
        int or None, The iteration, or None when neither source has one.
    """
    match = _CHECKPOINT_ITER_RE.search(os.path.basename(urlparse(checkpoint_url).path))
    if match is not None:
        return int(match.group(1))
    global_step = mdict.get("global_step")
    return None if global_step is None else int(global_step)


def resolve_display_name(
    name: T.Optional[str],
    mdict: T.Dict[str, T.Any],
    checkpoint_url: str,
) -> T.Dict[str, str]:
    """The label this slot is shown under, and where it came from.

    Three sources, most-specific first:
      1. ``--name`` for this slot -- the only way to label two checkpoints from the same run, or to
         give a sweep point a short name.
      2. The checkpoint's own ``config["name"]`` (``load_model`` hands this back as ``ori_config``,
         already loaded -- reading it does not cost a second multi-GB ``torch.load``). This is the
         RAW checkpoint config, so for a LiToDiTMultiTrainer checkpoint it is the recipe's name
         rather than the unwrapped generator's; that is the wanted label, since the panel already
         appends which sampler it serves.
      3. The checkpoint filename, the pre-existing behaviour.

    Args:
        name:
            str or None, This slot's ``--name`` value, or None/"" to fall through.
        mdict:
            ``load_model``'s result dict.
        checkpoint_url:
            str, Checkpoint location, used for the filename fallback.

    Returns:
        ``{"display_name": str, "name_source": "--name"|"config"|"url"}`` -- the source is reported
        at startup so a surprising label is traceable without guessing.
    """
    if name:
        return {"display_name": name, "name_source": "--name"}
    config_name = (mdict.get("ori_config") or {}).get("name")
    if config_name:
        return {"display_name": str(config_name), "name_source": "config"}
    return {
        "display_name": os.path.basename(urlparse(checkpoint_url).path) or checkpoint_url,
        "name_source": "url",
    }


def load_model_slot(
    model_id: str,
    checkpoint_url: str,
    device: torch.device,
    gs_decoder_backend_arg: str,
    dino_backend_arg: str,
    download_dir_root: str = "artifacts/checkpoints",
    multi_sampler: T.Optional[str] = None,
    name: T.Optional[str] = None,
    compile_model: bool = True,
) -> ModelSlot:
    """
    Load one FLiTo / LiTo generative model + tokenizer onto its own device.

    Args:
        model_id:
            str, Short key identifying this slot (e.g. "a", "b").
        checkpoint_url:
            str, It can be the url of the checkpoint file, or a local filename.
        device:
            torch.device, Device this slot's model/inference will run on.
        gs_decoder_backend_arg:
            str, '--gs_decoder_backend' CLI value ('auto'|'mlx'|'torch'), resolved per-device.
        dino_backend_arg:
            str, '--dino_backend' CLI value ('auto'|'mlx'|'torch'), resolved per-device.
        download_dir_root:
            str, If checkpoint_url is remote, where to download the checkpoint locally.
        multi_sampler:
            str, For a checkpoint recording several `valid_samplers` (a LiToDiTMultiTrainer
            checkpoint or a generator exported from one), the name of the entry this slot should
            serve; None when it records exactly one. See `resolve_multi_sampler_recipe`. Must be None
            for a checkpoint that records none.
        name:
            str, This slot's '--name' value, or None to fall back to the checkpoint's own
            `config["name"]` and then to its filename. See `resolve_display_name`.
        compile_model:
            bool, `torch.compile` the generator (the default). False skips compilation: faster startup,
            slower sampling.

    Returns:
        ModelSlot with `model`/`st_model` populated and ready for inference.
    """
    dtype = torch.float
    print(f"[Model:{model_id}] Using device: {device}")
    print(f"[Model:{model_id}] Using attn_backend: {attn_backend}")

    print(f"[Model:{model_id}] Loading generative model from {checkpoint_url} ...")
    mdict = load_model(
        checkpoint_url=checkpoint_url,
        download_dir_root=download_dir_root,
        overwrite=False,
        dtype=dtype,
        device=device,
        load_params=True,
        multi_sampler=multi_sampler,
        # config_overwrite=dict(
        #     plm_config=dict(
        #         params=dict(
        #             load_pretrained_tokenizer_checkpoint=False,
        #         ),
        #     ),
        # ),
        # config_overwrite_allow_new_key=True,
    )
    sampling_recipe = resolve_multi_sampler_recipe(mdict, multi_sampler)
    if sampling_recipe and multi_sampler is None:
        multi_sampler = next(iter(mdict["multi_samplers"]))  # the only one, see resolve_multi_sampler_recipe
    if sampling_recipe:
        print(
            f"[Model:{model_id}] multi-trainer ckpt: sampler {multi_sampler!r} -> generator "
            f"{mdict.get('multi_generator')!r} engine={sampling_recipe['engine']} "
            f"steps={sampling_recipe['steps']} method={sampling_recipe['method']} "
            f"cfg_scale={sampling_recipe['cfg_scale']} use_ema={sampling_recipe['use_ema']} "
            f"init_coord_src={sampling_recipe['init_coord_src']!r}"
        )
    elif mdict.get("release_sampler"):
        sampling_recipe = release_sampler_recipe(mdict["release_sampler"])
        print(
            f"[Model:{model_id}] release checkpoint: sampler engine={sampling_recipe['engine']} "
            f"steps={sampling_recipe['steps']} method={sampling_recipe['method']} "
            f"cfg_scale={sampling_recipe['cfg_scale']} use_ema={sampling_recipe['use_ema']}"
        )
    model = mdict["model"]
    model.to(device=device)
    model.eval()
    model.freeze()
    cond_px = checkpoint_cond_resolution(model)  # before torch.compile wraps it

    # compile
    if compile_model:
        print(f"[Model:{model_id}] Compiling, may take some time...")
        model = torch.compile(model)

    st_model = model.pretrained_tokenizer
    print(f"[Model:{model_id}] Loaded successfully!")

    ui_defaults = _ui_defaults_for_recipe(model.mode, sampling_recipe)
    name_dict = resolve_display_name(name=name, mdict=mdict, checkpoint_url=checkpoint_url)
    slot = ModelSlot(
        model_id=model_id,
        checkpoint_url=checkpoint_url,
        device=device,
        gs_decoder_backend=_resolve_gs_decoder_backend(gs_decoder_backend_arg, device),
        dino_backend=_resolve_dino_backend(dino_backend_arg, device),
        display_name=name_dict["display_name"],
        iteration=resolve_iteration(checkpoint_url=checkpoint_url, mdict=mdict),
        model=model,
        st_model=st_model,
        default_inference_mode=ui_defaults["inference_mode"],
        default_sampling_steps=ui_defaults["sampling_steps"],
        default_ode_sampling_method=ui_defaults["ode_sampling_method"],
        default_cfg_scale=ui_defaults["cfg_scale"],
        cond_px=cond_px,
        multi_sampler=multi_sampler,
        sampling_recipe=sampling_recipe,
        checkpoint_filename=mdict.get("checkpoint_filename"),
        multi_generator=mdict.get("multi_generator"),
    )
    print(
        f"[Model:{model_id}] display_name={slot.display_name!r} (from {name_dict['name_source']}), "
        f"iteration={slot.iteration}, cond_px={slot.cond_px}"
    )
    print(f"[Model:{model_id}] gs_decoder_backend={slot.gs_decoder_backend}, dino_backend={slot.dino_backend}")
    print(
        f"[Model:{model_id}] default_inference_mode={slot.default_inference_mode}, "
        f"default_sampling_steps={slot.default_sampling_steps}, "
        f"default_ode_sampling_method={slot.default_ode_sampling_method}, "
        f"default_cfg_scale={slot.default_cfg_scale}"
    )
    return slot


# ============================================================================
# Background removal
# ============================================================================

#: BRIA RMBG-2.0 on Hugging Face, gated: accept BRIA's terms there once. On a Mac its PyTorch model runs on the GPU.
#: Pinned, as `from_pretrained` runs this commit's birefnet.py (trust_remote_code). Its onnx/model.onnx is the file
#: rembg's "bria-rmbg" downloads, so the two give the same masks.
BRIA_RMBG_REPO = "briaai/RMBG-2.0"
BRIA_RMBG_REVISION = "6a88d6a65119856a743be87ec1e6bee6f08e1f93"
BRIA_RMBG_LICENSE = "BRIA RMBG-2.0 is licensed for non-commercial use only (CC BY-NC 4.0)."


class _TorchInnerSession:
    """The two `onnxruntime.InferenceSession` methods rembg's `BriaRmBgSession.predict` calls, run by PyTorch."""

    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.lock = threading.Lock()  # one forward at a time, while an onnxruntime session may be shared by threads

    def get_inputs(self) -> T.List[types.SimpleNamespace]:
        return [types.SimpleNamespace(name="pixel_values")]  # the ONNX model's input

    def run(
        self,
        output_names: T.Optional[T.List[str]],
        input_feed: T.Dict[str, np.ndarray],
        run_options: T.Any = None,
    ) -> T.List[np.ndarray]:
        """The ONNX model's forward.

        Args:
            output_names:
                Unused: the model has one output.
            input_feed:
                {"pixel_values": (1, 3, 1024, 1024) float32}, the image as rembg normalized it.
            run_options:
                Unused.

        Returns:
            [(1, 1, 1024, 1024) float32 [0, 1]], the alpha, as the ONNX model's "alphas".
        """
        x = torch.from_numpy(input_feed["pixel_values"]).to(self.device)  # (1, 3, 1024, 1024)
        with self.lock, torch.inference_mode():
            logits = self.model(x)[-1]  # (1, 1, 1024, 1024), the finest of BiRefNet's outputs
            alpha = logits.sigmoid().float().cpu().numpy()  # (1, 1, 1024, 1024); the ONNX export ends in this sigmoid
        return [alpha]


class TorchBriaRmBgSession(rembg.sessions.BriaRmBgSession):
    """rembg's "bria-rmbg" session, with BRIA's PyTorch RMBG-2.0 in place of its ONNX model.

    rembg's own `predict` (its resizing, normalization, min-max and resizing back) runs the model, so on 50 photos
    the masks on MPS (fp32) are within 3/255 of rembg's on the CPU.
    """

    def __init__(self, model: torch.nn.Module, device: torch.device):
        # not BaseSession.__init__, which opens the ONNX model
        self.model_name = "bria-rmbg"
        self.device = device
        self.inner_session = _TorchInnerSession(model=model, device=device)


def load_bria_rmbg_torch(device: torch.device) -> TorchBriaRmBgSession:
    """BRIA's PyTorch RMBG-2.0 (fp32) on `device`, downloaded from Hugging Face on first use (885 MB).

    Once downloaded it loads without network or login (the revision is pinned).

    Args:
        device:
            torch.device to run on.

    Returns:
        The session.

    Raises:
        PermissionError: this machine's Hugging Face login, or the lack of one, has no access to BRIA's gated repo.
        Exception: anything else that stops it loading, e.g. no network, or a package its code imports.
    """
    import huggingface_hub  # only on this path
    from huggingface_hub.errors import GatedRepoError

    cached = huggingface_hub.try_to_load_from_cache(BRIA_RMBG_REPO, "model.safetensors", revision=BRIA_RMBG_REVISION)
    if not isinstance(cached, str):
        try:
            huggingface_hub.auth_check(BRIA_RMBG_REPO)
        except GatedRepoError as e:
            raise PermissionError(f"no access to {BRIA_RMBG_REPO}") from e
        print(f"Background removal: downloading BRIA RMBG-2.0 from huggingface.co/{BRIA_RMBG_REPO} (885 MB, once)")
    from transformers import AutoModelForImageSegmentation

    with warnings.catch_warnings():
        # BRIA's birefnet.py (trust_remote_code) imports timm.models.layers / .registry, which timm deprecated
        warnings.filterwarnings("ignore", message="Importing from timm", category=FutureWarning)
        model = AutoModelForImageSegmentation.from_pretrained(
            BRIA_RMBG_REPO,
            revision=BRIA_RMBG_REVISION,
            trust_remote_code=True,
        )
    return TorchBriaRmBgSession(model=model.eval().to(device=device, dtype=torch.float32), device=device)


def bria_rmbg_access_steps() -> str:
    """How to give this machine access to BRIA's gated RMBG-2.0 on Hugging Face, as indented, numbered lines."""
    import huggingface_hub

    steps = [f"accept BRIA's terms at https://huggingface.co/{BRIA_RMBG_REPO} (once; access is granted automatically)"]
    if huggingface_hub.get_token() is None:
        steps.append("log in to Hugging Face: hf auth login (e.g. pixi run hf auth login)")
    else:
        steps[0] += ", with the account this machine is logged in to"
    steps.append("restart the demo")
    return "\n".join(f"    {i}. {step}" for i, step in enumerate(steps, 1))


def apple_gpu_available() -> bool:
    """Whether this is a Mac whose GPU torch can use (MPS)."""
    return sys.platform == "darwin" and torch.backends.mps.is_available()


def new_onnx_rembg_session(model_name: str, threads: int, cpu_only: bool):
    """rembg's own onnxruntime session for `model_name`, with `threads` intra-op threads on the CPU.

    Not `rembg.new_session`, which sets them to OMP_NUM_THREADS: 1 in this server, 2.5x slower on a Mac's CPU.

    Args:
        model_name:
            str, a rembg model name.
        threads:
            int, intra-op threads; 0: onnxruntime's default, one per physical core.
        cpu_only:
            bool, only the CPU; else rembg's choice: CUDA when onnxruntime-gpu finds it.

    Returns:
        The rembg session.
    """
    session_class = next((sc for sc in rembg.sessions.sessions_class if sc.name() == model_name), None)
    if session_class is None:
        raise ValueError(f"unknown rembg model: {model_name}")
    options = ort.SessionOptions()
    if threads == 0 and hasattr(os, "sched_getaffinity"):
        # onnxruntime's default (0) pins a thread to each physical core it counts, which fails, with an error line per
        # thread, in a container whose CPU set holds only some of them. The same count, set explicitly, is not pinned.
        threads_per_core = max(1, (os.cpu_count() or 1) // max(1, psutil.cpu_count(logical=False) or 1))
        threads = max(1, len(os.sched_getaffinity(0)) // threads_per_core)
    options.intra_op_num_threads = threads
    if cpu_only:
        return session_class(model_name, options, providers=["CPUExecutionProvider"])
    return session_class(model_name, options)


def new_rembg_session(model_name: str, device: str, threads: int):
    """The rembg session for `model_name` on `device`, saying where it runs.

    "auto": on a Mac, "bria-rmbg" runs BRIA's PyTorch RMBG-2.0 on the GPU when this machine may download it from
    Hugging Face (`load_bria_rmbg_torch`); else, with the same masks, rembg's onnxruntime session on the CPU, saying
    how to get the GPU. Other models, and every model elsewhere, run rembg's onnxruntime session, on CUDA when
    onnxruntime-gpu finds it. "mps": BRIA's PyTorch RMBG-2.0 on the GPU, else RuntimeError. "cpu": onnxruntime on
    the CPU only.

    Args:
        model_name:
            str, a rembg model name (--rembg_model).
        device:
            str, "auto", "mps" or "cpu" (--rembg_device).
        threads:
            int, onnxruntime's intra-op threads on the CPU (--rembg_threads); 0: its default, one per physical core.

    Returns:
        The rembg session: `rembg.remove` calls its `predict`.

    Raises:
        RuntimeError: `device` is "mps", and BRIA's RMBG-2.0 cannot run on this machine's GPU.
    """
    if device == "mps" and model_name != "bria-rmbg":
        raise RuntimeError(f"--rembg_device mps runs only bria-rmbg (BRIA's PyTorch RMBG-2.0), not {model_name}")
    if device == "mps" and not apple_gpu_available():
        raise RuntimeError("--rembg_device mps needs a Mac with an Apple GPU")
    license_note = f" {BRIA_RMBG_LICENSE}" if model_name == "bria-rmbg" else ""
    gpu_note = None  # why bria-rmbg is not on the Apple GPU, and what to do
    if device in ("auto", "mps") and model_name == "bria-rmbg" and apple_gpu_available():
        try:
            session = load_bria_rmbg_torch(torch.device("mps"))
            print(f"Background removal: bria-rmbg with PyTorch on the Apple GPU (mps).{license_note}")
            return session
        except PermissionError:
            gpu_note = "this machine may not download BRIA's PyTorch model from Hugging Face yet:\n"
            gpu_note += bria_rmbg_access_steps()
        except Exception as e:  # whatever it is, the CPU gives the same masks
            first_line = (str(e).strip().splitlines() or [""])[0]
            gpu_note = f"BRIA's PyTorch RMBG-2.0 did not load: {type(e).__name__}: {first_line}"
        if device == "mps":
            raise RuntimeError(f"bria-rmbg cannot run on the Apple GPU: {gpu_note}")
    session = new_onnx_rembg_session(model_name=model_name, threads=threads, cpu_only=device == "cpu")
    providers = session.inner_session.get_providers()
    if providers == ["CPUExecutionProvider"]:
        n_threads = "a thread per core" if threads == 0 else "1 thread" if threads == 1 else f"{threads} threads"
        where = f"the CPU ({n_threads})"
    else:
        where = " / ".join(p.removesuffix("ExecutionProvider") for p in providers)  # e.g. CUDA / CPU
    print(f"Background removal: {model_name} with onnxruntime on {where}.{license_note}")
    if gpu_note is not None:
        print(f"  The Apple GPU runs it several times faster, with the same masks, but {gpu_note}")
        print("  --rembg_device cpu skips this check.")
    return session


def get_rembg_session():
    """The rembg session for `rembg_model_name` on `rembg_device`, created (and its weights downloaded) on first use."""
    global _rembg_session
    if _rembg_session is None:
        _rembg_session = new_rembg_session(model_name=rembg_model_name, device=rembg_device, threads=rembg_threads)
    return _rembg_session


# ============================================================================
# Image Preprocessing
# ============================================================================


ROTATION_MASK_FUSIONS = ("none", "average", "min")


def rembg_alpha(
    img: Image.Image,
    alpha_power: float = 1.0,
    alpha_sharpness: float = 1.0,
    rotation_mask_fusion: str = "min",
) -> np.ndarray:
    """Foreground alpha from rembg, optionally debiased and reshaped.

    Args:
        img:
            PIL.Image RGB, (h, w), already EXIF-transposed.
        alpha_power:
            float, Exponent p, a <- a**p. p > 1 tightens soft edges, p < 1 widens them.
        alpha_sharpness:
            float, Logit scale k applied after the power, a <- sigmoid(k * logit(a)) = a**k / (a**k + (1-a)**k).
            Keeps 0, 0.5, 1 fixed; k = 1 is identity, k > 1 pushes toward a binary mask thresholded at 0.5
            (so with the power, the effective threshold is 0.5**(1/p)).
        rotation_mask_fusion:
            str, How to combine the mask with one from the 180-degree-rotated image, which cancels the
            model's ~0.15-0.3 px up-left mask bias (top-left halo) at 2x rembg cost.
            "none": single pass. "average": unbiased, keeps thin strands. "min": also tightens edges
            (~0.1-0.4 px), but erodes thin strands.

    Returns:
        (h, w) float64 [0, 1], alpha.
    """
    if rotation_mask_fusion not in ROTATION_MASK_FUSIONS:
        raise ValueError(f"unknown rotation_mask_fusion: {rotation_mask_fusion}")
    mask = rembg.remove(img, session=get_rembg_session(), only_mask=True)  # (h, w) uint8
    a = np.array(mask).astype(np.float64) / 255.0  # (h, w) [0, 1]
    if rotation_mask_fusion != "none":
        # the bias flips direction under a 180-degree rotation, so fusing the two cancels it
        mask_rot = rembg.remove(
            img.transpose(Image.Transpose.ROTATE_180),
            session=get_rembg_session(),
            only_mask=True,
        )  # (h, w) uint8, rotated frame
        a_rot = np.array(mask_rot).astype(np.float64)[::-1, ::-1] / 255.0  # (h, w) [0, 1]
        if rotation_mask_fusion == "average":
            a = 0.5 * (a + a_rot)  # (h, w) [0, 1]
        else:
            a = np.minimum(a, a_rot)  # (h, w) [0, 1]
    a = a**alpha_power  # (h, w) [0, 1]
    if alpha_sharpness != 1.0:
        # a**k + (1-a)**k >= 2 * 0.5**k > 0, and 0 / 1 map exactly to 0 / 1
        a_k = a**alpha_sharpness  # (h, w)
        a = a_k / (a_k + (1.0 - a) ** alpha_sharpness)  # (h, w) [0, 1]
    return a  # (h, w) [0, 1]


def decontaminate_rgb(
    rgb: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Replace observed colors with an estimated foreground so soft edges carry no background color.

    Solves I = a*F + (1-a)*B for a smooth foreground F (Germer et al. 2020,
    "Fast Multi-Level Foreground Estimation").

    Args:
        rgb:
            (h, w, 3) uint8, Observed image I.
        alpha:
            (h, w) float [0, 1], Foreground alpha a.

    Returns:
        (h, w, 3) uint8, Straight foreground F.
    """
    fg = estimate_foreground_ml(
        image=rgb.astype(np.float64) / 255.0,  # (h, w, 3) [0, 1]
        alpha=alpha.astype(np.float64),
    )  # (h, w, 3) [0, 1] straight
    return np.round(np.clip(fg, 0.0, 1.0) * 255.0).astype(np.uint8)  # (h, w, 3)


def environment_photo(
    rgb: np.ndarray,
    alpha: T.Optional[np.ndarray],
    max_side: int = 256,
) -> T.Optional[np.ndarray]:
    """
    The photo around the object, for the mesh view's "photo" lighting (static/lighting.js `photoRadiance`): the
    original photo downscaled to a longer side of max_side, with the object (alpha > 0.05, grown by 3% of the side)
    filled from the background around it by push-pull. An area-averaged pyramid of the background is built; going back
    down, each level keeps its own average where it saw background and takes the coarser level's elsewhere; the fill is
    then blurred (3% of the side) to hide the pyramid's blocks.

    Args:
        rgb: (h, w, 3) uint8, the original photo (sRGB).
        alpha: (h, w) [0, 1], the object's alpha at the photo's resolution; None keeps the whole photo.
        max_side: the result's longer side, pixels.

    Returns:
        (h', w', 3) uint8 sRGB, or None if the object covers nearly all of the photo (under 2% background).
    """
    import cv2

    h, w = rgb.shape[:2]
    scale = max_side / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))  # cv2's (width, height)
    img = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32)  # (h', w', 3)
    if alpha is None:
        return np.clip(np.round(img), 0, 255).astype(np.uint8)
    grow = 2 * max(1, round(0.03 * max_side)) + 1  # odd kernel size of the dilation
    small = cv2.resize(np.asarray(alpha, dtype=np.float32), size, interpolation=cv2.INTER_AREA)  # (h', w')
    obj = cv2.dilate((small > 0.05).astype(np.uint8), np.ones((grow, grow), np.uint8)) > 0  # (h', w')
    known = (~obj).astype(np.float32)  # (h', w')
    if known.mean() < 0.02:
        return None
    levels = [(img * known[..., None], known)]  # (colour sum, background fraction) per level
    while max(levels[-1][1].shape) > 1:
        colour, frac = levels[-1]
        half = (max(1, (frac.shape[1] + 1) // 2), max(1, (frac.shape[0] + 1) // 2))
        colour = cv2.resize(colour, half, interpolation=cv2.INTER_AREA).reshape(half[1], half[0], 3)
        levels.append((colour, cv2.resize(frac, half, interpolation=cv2.INTER_AREA).reshape(half[1], half[0])))
    fill = levels[-1][0] / np.maximum(levels[-1][1], 1e-6)[..., None]  # (1, 1, 3)
    for colour, frac in reversed(levels[:-1]):
        size_l = (frac.shape[1], frac.shape[0])
        coarse = cv2.resize(fill, size_l, interpolation=cv2.INTER_LINEAR).reshape(size_l[1], size_l[0], 3)
        own = colour / np.maximum(frac, 1e-6)[..., None]
        fill = frac[..., None] * own + (1 - frac[..., None]) * coarse
    fill = cv2.GaussianBlur(fill, (0, 0), sigmaX=0.03 * max_side)  # the pyramid's blocks smoothed
    out = np.where(obj[..., None], fill, img)  # (h', w', 3)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def preprocess_image(
    input_img: Image.Image,
    crop: bool = True,
    remove_bg: bool = True,
    fill_ratio: float = 0.8,
    keep_optical_axis: bool = True,
    img_resolution: int = 518,
    alpha_power: float = 1.0,
    alpha_sharpness: float = 1.0,
    decontaminate: bool = False,
    rotation_mask_fusion: str = "min",
) -> T.Dict[str, torch.Tensor]:
    """Preprocess the input image.

    Args:
        input_img: Input PIL image
        crop: Whether to crop/center the object
        remove_bg: Whether to remove background using rembg
        fill_ratio: Target ratio of object size to canvas size
        img_resolution: Output side length (a checkpoint's conditioning resolution)
        alpha_power: Exponent on rembg's alpha, see `rembg_alpha`. Only applies when rembg computes the
            mask (not to uploads that already have alpha).
        alpha_sharpness: Logit scale on rembg's alpha, see `rembg_alpha`. Same scope as `alpha_power`.
        decontaminate: Whether to replace edge colors with an estimated foreground so they carry no
            background color, see `decontaminate_rgb`. Same scope as `alpha_power`.
        rotation_mask_fusion: "none" | "average" | "min", see `rembg_alpha`. Same scope as `alpha_power`.
    """
    return preprocess_image_at(
        input_img,
        img_resolutions=[img_resolution],
        crop=crop,
        remove_bg=remove_bg,
        fill_ratio=fill_ratio,
        keep_optical_axis=keep_optical_axis,
        alpha_power=alpha_power,
        alpha_sharpness=alpha_sharpness,
        decontaminate=decontaminate,
        rotation_mask_fusion=rotation_mask_fusion,
    )[img_resolution]


def preprocess_image_at(
    input_img: Image.Image,
    img_resolutions: T.Sequence[int],
    crop: bool = True,
    remove_bg: bool = True,
    fill_ratio: float = 0.8,
    keep_optical_axis: bool = True,
    alpha_power: float = 1.0,
    alpha_sharpness: float = 1.0,
    decontaminate: bool = False,
    rotation_mask_fusion: str = "min",
) -> T.Dict[int, T.Dict[str, torch.Tensor]]:
    """`preprocess_image` at several resolutions: background removal and the crop run once, then one
    resize per resolution, each identical to `preprocess_image` at that resolution alone.

    Args:
        input_img: Input PIL image
        img_resolutions: Output side lengths, e.g. each served checkpoint's conditioning resolution
        The rest: as `preprocess_image`.

    Returns:
        ``{resolution: preprocess_image's dict at that resolution}``, each also holding ``environment_photo``: the photo
        without its object (`environment_photo`, the same at every resolution), or None for an upload with alpha.
    """
    # Apply EXIF orientation to fix rotated images (especially from phones)
    input_img = ImageOps.exif_transpose(input_img)

    # Original RGB with its real background, kept so we can emit a "cropped_with_bg"
    # artifact. Captured before any background removal / mode change, so it shares the
    # (h, w) of the alpha mask and the same crop box / pads apply identically below.
    orig_rgb = np.array(input_img.convert("RGB"))  # (h, w, 3) uint8, original background
    env_photo = None  # the photo without its object (environment_photo); None: no background

    if remove_bg:
        # Check if image already has alpha channel with transparency
        has_alpha = False
        if input_img.mode == "RGBA":
            alpha = np.array(input_img)[:, :, 3]
            if not np.all(alpha == 255):
                has_alpha = True

        if has_alpha:
            output_np = np.array(input_img)  # (h, w, 4) uint8, PNG alpha is straight
            rgb_is_premultiplied = False
        else:
            # remove background ourselves
            input_img = input_img.convert("RGB")
            a = rembg_alpha(
                img=input_img,
                alpha_power=alpha_power,
                alpha_sharpness=alpha_sharpness,
                rotation_mask_fusion=rotation_mask_fusion,
            )  # (h, w) [0, 1]
            env_photo = environment_photo(rgb=orig_rgb, alpha=a)
            if decontaminate:
                rgb = decontaminate_rgb(rgb=orig_rgb, alpha=a)  # (h, w, 3) uint8 straight
            else:
                # observed colors as straight rgb; edges keep whatever background was mixed in
                rgb = orig_rgb  # (h, w, 3) uint8
            output_np = np.concatenate(
                (rgb, np.round(a[..., None] * 255.0)),
                axis=-1,
            ).astype(np.uint8)  # (h, w, 4) uint8 straight
            rgb_is_premultiplied = False

        alpha = output_np[:, :, 3]  # (h, w) uint8
    else:
        # No background removal - just convert to RGBA with full opacity
        env_photo = environment_photo(rgb=orig_rgb, alpha=None)  # the object stays
        if input_img.mode != "RGBA":
            input_img = input_img.convert("RGBA")
        output_np = np.array(input_img)  # (h, w, 4) uint8
        # Ensure full opacity alpha channel
        output_np[:, :, 3] = 255
        alpha = output_np[:, :, 3]  # (h, w)
        rgb_is_premultiplied = False  # alpha == 1, so straight and premultiplied coincide

    if crop:
        cdict = st_paper_utils.determine_crop_and_pad(
            alpha=torch.from_numpy(alpha).float() / 255.0,
            keep_optical_axis=keep_optical_axis,
            fill_ratio=fill_ratio,
            th_alpha=0.8,
            pad_x_ratio=0.5,
            pad_y_ratio=0.5,
        )
        crop_x1 = cdict["crop_x1"]
        crop_y1 = cdict["crop_y1"]
        crop_x2 = cdict["crop_x2"]
        crop_y2 = cdict["crop_y2"]
        pad_left = cdict["pad_left"]
        pad_right = cdict["pad_right"]
        pad_top = cdict["pad_top"]
        pad_bottom = cdict["pad_bottom"]

        # actually crop
        rgba = torch.from_numpy(output_np)  # (h, w, 4rgba) uint8
        rgba = rgba[crop_y1:crop_y2, crop_x1:crop_x2].clone()  # (h', w', 4) uint8

        assert pad_left >= 0 and pad_right >= 0 and pad_top >= 0 and pad_bottom >= 0, (
            f"{pad_left}, {pad_right}, {pad_top}, {pad_bottom}"
        )

        if pad_left > 0 or pad_right > 0 or pad_top > 0 or pad_bottom > 0:
            rgba = torch.nn.functional.pad(
                rgba,  # (h', w', 4)
                ((0, 0, pad_left, pad_right, pad_top, pad_bottom)),
                mode="constant",
                value=0,
            )  # (h', w', 4)

        assert rgba.dtype == torch.uint8
        output_np = rgba.detach().cpu().clone().numpy()  # (h, w, 4rgba) uint8

        # Same crop box + pads on the original-background RGB. Pad by edge-replication
        # so the real background extends into the padded margin instead of going black.
        bg_np = orig_rgb[crop_y1:crop_y2, crop_x1:crop_x2]  # (h', w', 3) uint8
        if pad_left > 0 or pad_right > 0 or pad_top > 0 or pad_bottom > 0:
            bg_np = np.pad(
                bg_np,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="edge",
            )

    else:
        # No object-based cropping - make image square
        h, w = output_np.shape[:2]
        if remove_bg:
            # With background removal: pad to square
            max_dim = max(h, w)
            pad_h = max_dim - h
            pad_w = max_dim - w
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left

            output_np = np.pad(
                output_np,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="constant",
                constant_values=0,
            )
            # original-bg RGB padded to square via edge-replication
            bg_np = np.pad(
                orig_rgb,
                ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
                mode="edge",
            )
        else:
            # Without background removal: center crop to square
            min_dim = min(h, w)
            start_y = (h - min_dim) // 2
            start_x = (w - min_dim) // 2
            output_np = output_np[start_y : start_y + min_dim, start_x : start_x + min_dim]
            bg_np = orig_rgb[start_y : start_y + min_dim, start_x : start_x + min_dim]

    return {
        px: dict(
            _resize_square(
                output_np=output_np,
                bg_np=bg_np,
                rgb_is_premultiplied=rgb_is_premultiplied,
                img_resolution=px,
            ),
            environment_photo=env_photo,  # (h', w', 3) uint8 or None
        )
        for px in sorted(set(img_resolutions))
    }


def _resize_square(
    output_np: np.ndarray,
    bg_np: np.ndarray,
    rgb_is_premultiplied: bool,
    img_resolution: int,
) -> T.Dict[str, torch.Tensor]:
    """The last step of `preprocess_image_at`: the square crop, resized to ``img_resolution``.

    Args:
        output_np:
            (s, s, 4rgba) uint8, The cropped square; rgb straight unless ``rgb_is_premultiplied``.
        bg_np:
            (s, s, 3) uint8, The same crop of the original image, its background included.
        rgb_is_premultiplied:
            bool, Whether ``output_np``'s rgb is premultiplied by its alpha.
        img_resolution:
            int, Output side length r.

    Returns:
        ``premultiplied_rgb`` (r, r, 3), ``rgba`` (r, r, 4rgba) straight, ``cropped_rgb_with_bg`` (r, r, 3),
        all float [0, 1].
    """
    import cv2

    a = output_np[..., 3] / 255.0  # (h, w) [0, 1]
    if rgb_is_premultiplied:
        premultiplied_rgb = output_np[..., :3] / 255.0  # (h, w, 3) [0, 1]
    else:
        # Filtering must be alpha-weighted, else colors hidden under a=0 bleed into edges.
        # Weight in float so the straight uint8 input is not requantized.
        premultiplied_rgb = output_np[..., :3] / 255.0 * a[..., None]  # (h, w, 3) [0, 1]
    premultiplied_rgb_ds = cv2.resize(premultiplied_rgb, (img_resolution, img_resolution), interpolation=cv2.INTER_AREA)
    a_ds = cv2.resize(a, (img_resolution, img_resolution), interpolation=cv2.INTER_AREA)  # (h, w) [0, 1]
    a_ds = np.clip(a_ds, 0.0, 1.0)  # INTER_AREA weights don't sum to exactly 1 at non-integer scales
    # below ~1/255 alpha the uint8-quantized premultiplied rgb carries no usable color; clip rounding overshoot
    unpremultiplied_rgb = np.divide(
        premultiplied_rgb_ds,
        a_ds[..., None],
        out=np.zeros_like(premultiplied_rgb_ds),
        where=a_ds[..., None] >= 1.0 / 255.0,
    )  # (h, w, 3) [0, 1] straight
    unpremultiplied_rgb = np.clip(unpremultiplied_rgb, 0.0, 1.0)
    output = np.concatenate((unpremultiplied_rgb, a_ds[..., None]), axis=-1)

    output_with_alpha = output.copy()
    output = output[:, :, :3] * output[:, :, 3:4]

    # resize the original-background crop the same way (RGB, straight)
    bg_img = Image.fromarray(bg_np.astype(np.uint8)).resize((img_resolution, img_resolution), Image.Resampling.LANCZOS)
    cropped_rgb_with_bg = np.array(bg_img).astype(np.float32) / 255  # (h, w, 3) [0, 1]

    return dict(
        premultiplied_rgb=torch.from_numpy(output).float(),  # premultiplied (h, w, 3) [0, 1]
        rgba=torch.from_numpy(output_with_alpha).float(),  # (h, w, 4rgba) [0, 1] straight
        cropped_rgb_with_bg=torch.from_numpy(cropped_rgb_with_bg).float(),  # (h, w, 3) [0, 1] original bg
    )


# ============================================================================
# 3D Generation with Progress
# ============================================================================


def _format_size(size_bytes: int) -> str:
    """Bytes as the page shows them."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def decode_gaussians(
    slot: ModelSlot,
    latent: torch.Tensor,
    latent_coord: T.Optional[torch.Tensor],
) -> T.Dict[str, torch.Tensor]:
    """
    The Gaussians of a generation's tokens, as the page shows them: at the slot's recipe's cells (else its voxel
    decoder's, else sampled points), on its Gaussian decoder backend. Shared by generation and the SDF mesh's colours.

    Args:
        slot: the generator.
        latent: (b, nl, dl) unnormalized LiTo tokens, on the slot's device.
        latent_coord: (b, nl, 3) the tokens' xyz, or None.

    Returns:
        the first decode's xyz_w, rgb_sh, opacity, scaling, quaternion (`inference_estimate_gaussians`).
    """
    st_model = slot.st_model
    recipe_init_coord_src = slot.sampling_recipe.get("init_coord_src")
    with torch.no_grad(), torch.autocast(device_type=slot.device.type, enabled=True):
        if recipe_init_coord_src is not None:
            init_coord_src = recipe_init_coord_src
        elif st_model.voxel_decoder is not None:
            init_coord_src = "voxel_decoder"
        else:
            init_coord_src = "sample_xyz"

        if slot.gs_decoder_backend == "mlx":
            gs_dicts = st_model.inference_estimate_gaussians_mlx(
                fpoint_latent=latent,  # (b, nl, dl)
                latent_coord=latent_coord,  # (b, nl, 3) or None
                init_coord_src=init_coord_src,
                steps_for_sample_xyz=50,
                mlx_compute_dtype="float16",  # "bfloat16"
            )
        else:
            gs_dicts = st_model.inference_estimate_gaussians(
                fpoint_latent=latent,  # (b, nl, dl)
                latent_coord=latent_coord,  # (b, nl, 3) or None
                init_coord_src=init_coord_src,
                steps_for_sample_xyz=50,
                attn_backend=attn_backend,
            )
    return gs_dicts[0]


def generate_3d_with_progress(
    slot: ModelSlot,
    sampling_steps: int,
    cfg_scale: float,
    cond_rgba: torch.Tensor,
    compress_spz: bool = False,
    inference_mode: str = "flow_matching",
    ode_sampling_method: str = "heun",
):
    """Generator that yields progress updates during 3D generation.

    Args:
        slot:
            ModelSlot, The loaded model/tokenizer/device to run generation with.
        sampling_steps:
            int, Number of sampling steps
        cfg_scale:
            float, CFG scale for generation
        cond_rgba:
            (h, w, 4rgba) [0, 1] Pre-processed conditioning image tensor
        compress_spz: Whether to compress to SPZ format
        ode_sampling_method:
            str, ODE solver used when `inference_mode == "flow_matching"` (e.g. "euler",
            "heun"). Ignored by the meanflow modes, which don't take an ODE solver choice.
    """
    model = slot.model
    st_model = slot.st_model
    device = slot.device
    recipe = slot.sampling_recipe

    if model is None or st_model is None:
        yield {"type": "error", "message": "Models not loaded yet"}
        return

    # Recorded-recipe defaults for a LiToDiTMultiTrainer checkpoint (see
    # `resolve_multi_sampler_recipe`); `{}` for a plain checkpoint, in which case every `.get`
    # below falls through to the pre-existing hardcoded default.
    recipe_flow_use_ema = recipe.get("use_ema")
    if recipe_flow_use_ema is None:
        recipe_flow_use_ema = True

    timings = {}
    num_steps = 5 if compress_spz else 4

    # Step 1: Preprocessing (already done, just mark as complete)
    yield {
        "type": "progress",
        "step": "preprocess",
        "progress": 0,
        "message": "Using cached preprocessed image...",
        "num_steps": num_steps,
    }
    timings["preprocess"] = 0.0
    yield {"type": "progress", "step": "preprocess", "progress": 100, "time": timings["preprocess"]}

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_id = str(uuid.uuid4())[:8]
    output_dir = os.path.join(RESULTS_DIR, f"{slot.model_id}_{timestamp}_{unique_id}")
    os.makedirs(output_dir, exist_ok=True)

    input_img_path = os.path.join(output_dir, "input.png")
    Image.fromarray((cond_rgba.numpy() * 255).astype(np.uint8)).save(input_img_path)

    # Step 2: Sampling
    yield {"type": "progress", "step": "sampling", "progress": 0, "message": "Sampling shape tokens..."}
    t0 = time.time()

    if device.type == "cuda":
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
            if inference_mode == "flow_matching":
                out_dict = model.inference_sample_latent(
                    cond_rgba=cond_rgba.unsqueeze(0).unsqueeze(0),  # (b=1, q=1, h, w, 4rgba) [0, 1] rgb is straight
                    ode_sampling_method=ode_sampling_method,
                    ode_num_steps=sampling_steps,
                    cfg_scale=cfg_scale,
                    use_ema=recipe_flow_use_ema,
                )
            elif inference_mode == "meanflow":
                out_dict = model.inference_sample_latent_imf(
                    cond_rgba=cond_rgba.unsqueeze(0).unsqueeze(0),  # (b=1, q=1, h, w, 4rgba) [0, 1] rgb is straight
                    ode_num_steps=sampling_steps,
                    use_ema=True,
                )
            elif inference_mode == "meanflow_noema":
                out_dict = model.inference_sample_latent_imf(
                    cond_rgba=cond_rgba.unsqueeze(0).unsqueeze(0),  # (b=1, q=1, h, w, 4rgba) [0, 1] rgb is straight
                    ode_num_steps=sampling_steps,
                    use_ema=False,
                )
            else:
                raise NotImplementedError(inference_mode)
    elif device.type in ["mps", "cpu"]:
        # use mlx
        use_mlx_dino = slot.dino_backend == "mlx"
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=True):
            if inference_mode == "flow_matching":
                out_dict = model.inference_sample_latent_mlx(
                    cond_rgba=cond_rgba.unsqueeze(0).unsqueeze(0),  # (b=1, q=1, h, w, 4rgba) [0, 1] rgb is straight
                    ode_sampling_method=ode_sampling_method,
                    ode_num_steps=sampling_steps,
                    cfg_scale=cfg_scale,
                    use_ema=recipe_flow_use_ema,
                    mlx_compute_dtype="float16",  # dit_imf MLPs internally promote to fp32 for accumulation, bfloat16 is slower than float16
                    compile_mode="none",
                    # compile_mode="full",
                    # compile_mode="velocity",  # "none", "velocity", "full"
                    # quantize_bits=4,  # None (no quantization), 4, 8
                    # quantize_group_size=64,
                    use_mlx_dino=use_mlx_dino,
                )
            elif inference_mode == "meanflow":
                out_dict = model.inference_sample_latent_imf_mlx(
                    cond_rgba=cond_rgba.unsqueeze(0).unsqueeze(0),  # (b=1, q=1, h, w, 4rgba) [0, 1] rgb is straight
                    ode_num_steps=sampling_steps,
                    use_ema=True,
                    mlx_compute_dtype="float16",  # dit_imf MLPs internally promote to fp32 for accumulation, bfloat16 is slower than float16
                    use_mlx_dino=use_mlx_dino,
                )
            elif inference_mode == "meanflow_noema":
                out_dict = model.inference_sample_latent_imf_mlx(
                    cond_rgba=cond_rgba.unsqueeze(0).unsqueeze(0),  # (b=1, q=1, h, w, 4rgba) [0, 1] rgb is straight
                    ode_num_steps=sampling_steps,
                    use_ema=False,
                    mlx_compute_dtype="float16",  # dit_imf MLPs internally promote to fp32 for accumulation, bfloat16 is slower than float16
                    use_mlx_dino=use_mlx_dino,
                )
            else:
                raise NotImplementedError(inference_mode)
    else:
        raise NotImplementedError(device)

    timings["sampling"] = time.time() - t0
    yield {"type": "progress", "step": "sampling", "progress": 100, "time": timings["sampling"]}

    # keep the tokens for a later SDF mesh
    result_id = remember_result(slot=slot, out_dict=out_dict, output_dir=output_dir)

    # Step 3: Decoding
    yield {"type": "progress", "step": "decoding", "progress": 0, "message": "Decoding gaussians..."}
    t0 = time.time()

    gs_dict = decode_gaussians(
        slot=slot,
        latent=out_dict["unnormalized_latent"],  # (b, nl, dl)
        latent_coord=out_dict["latent_coord"],  # (b, nl, 3) or None
    )

    timings["decoding"] = time.time() - t0
    yield {"type": "progress", "step": "decoding", "progress": 100, "time": timings["decoding"]}

    # Step 4: Saving
    #
    # Saving strategy:
    #   - SPZ is what the viewer renders. Save it FIRST (uncontended) and yield
    #     "complete" the moment it's on disk so the browser can fetch and render.
    #   - PLY is large (a big file write). Run it
    #     SYNCHRONOUSLY *after* the SPZ "complete" event has been yielded — that
    #     way it can't starve the SPZ save, the SSE chunk send, or the asyncio
    #     loop's dispatch of the browser's /assets/{spz} fetch. From the browser's
    #     point of view PLY is "in the background" because the model is already
    #     visible by the time PLY save begins.
    yield {
        "type": "progress",
        "step": "saving",
        "progress": 0,
        "message": "Saving SPZ..." if compress_spz else "Saving PLY...",
    }
    t0 = time.time()

    _sh_degree = sh_utils.get_sh_degree_from_total_dim(gs_dict["rgb_sh"].size(-2))
    ngs = math.prod(gs_dict["xyz_w"].shape[:-1])
    gs = gs_utils.Gaussians(
        sh_degree=_sh_degree,
        xyz_w=gs_dict["xyz_w"].reshape(ngs, 3),  # (n, 3xyz)
        rgb_sh=gs_dict["rgb_sh"].reshape(ngs, -1, 3),
        rgb_sh_dc=None,
        rgb_sh_rest=None,
        scaling_logit=None,
        quaternion_prenorm=None,
        opacity_logit=None,
        scaling=gs_dict["scaling"].reshape(ngs, 3),  # (n, 3xyz)
        quaternion=gs_dict["quaternion"].reshape(ngs, 4),  # (n, 4xyzw)
        opacity=gs_dict["opacity"].reshape(ngs, 1),  # (n, 1)
        min_scaling=0,  # handled by network
        scaling_activation_type="none",
    )

    asset_stem = f"{slot.model_id}_{timestamp}_{unique_id}"
    spz_filename = f"{asset_stem}.spz"
    ply_filename = f"{asset_stem}.ply"
    spz_path = os.path.join(ASSETS_DIR, spz_filename)
    ply_path = os.path.join(ASSETS_DIR, ply_filename)
    os.makedirs(ASSETS_DIR, exist_ok=True)

    if compress_spz:
        # SPZ first (uncontended).
        spz_ok = True
        try:
            gs.save_spz(filename=spz_path, antialiased=True)
        except Exception as e:
            print(f"[Warning] SPZ save failed: {e}")
            spz_ok = False

        timings["saving"] = time.time() - t0
        yield {"type": "progress", "step": "saving", "progress": 100, "time": timings["saving"]}

        if spz_ok:
            spz_size_bytes = os.path.getsize(spz_path)
            # Yield SPZ-ready completion BEFORE starting PLY so the viewer can render NOW.
            yield {
                "type": "complete",
                "result_id": result_id,  # for its SDF mesh
                "has_spz": True,
                "ply_pending": True,
                "spz_filename": spz_filename,
                "spz_url": f"./assets/{spz_filename}",
                "spz_size": _format_size(spz_size_bytes),
                "spz_size_bytes": spz_size_bytes,
                "timings": dict(timings),
                "total_time": sum(timings.values()),
            }

            # Step 5: PLY synchronously (overlaps with the browser downloading + rendering SPZ).
            yield {
                "type": "progress",
                "step": "compressing",
                "progress": 0,
                "message": "Saving PLY...",
            }
            t0 = time.time()
            ply_error: T.Optional[BaseException] = None
            try:
                gs.save_ply(filename=ply_path)
            except BaseException as e:
                ply_error = e
            timings["compressing"] = time.time() - t0
            yield {"type": "progress", "step": "compressing", "progress": 100, "time": timings["compressing"]}

            if ply_error is not None:
                yield {"type": "ply_error", "message": f"PLY save failed: {ply_error}"}
                return

            ply_size_bytes = os.path.getsize(ply_path)
            yield {
                "type": "ply_ready",
                "ply_filename": ply_filename,
                "ply_url": f"./assets/{ply_filename}",
                "ply_size": _format_size(ply_size_bytes),
                "ply_size_bytes": ply_size_bytes,
                "timings": dict(timings),
                "total_time": sum(timings.values()),
            }
        else:
            # SPZ failed — fall back to PLY-only complete.
            try:
                gs.save_ply(filename=ply_path)
            except Exception as e:
                yield {"type": "error", "message": f"SPZ and PLY save both failed: {e}"}
                return
            ply_size_bytes = os.path.getsize(ply_path)
            yield {
                "type": "complete",
                "result_id": result_id,  # for its SDF mesh
                "has_spz": False,
                "ply_filename": ply_filename,
                "ply_url": f"./assets/{ply_filename}",
                "ply_size": _format_size(ply_size_bytes),
                "ply_size_bytes": ply_size_bytes,
                "timings": timings,
                "total_time": sum(timings.values()),
            }
    else:
        # PLY only — synchronous save.
        gs.save_ply(filename=ply_path)
        timings["saving"] = time.time() - t0
        yield {"type": "progress", "step": "saving", "progress": 100, "time": timings["saving"]}

        ply_size_bytes = os.path.getsize(ply_path)
        yield {
            "type": "complete",
            "result_id": result_id,  # for its SDF mesh
            "has_spz": False,
            "ply_filename": ply_filename,
            "ply_url": f"./assets/{ply_filename}",
            "ply_size": _format_size(ply_size_bytes),
            "ply_size_bytes": ply_size_bytes,
            "timings": timings,
            "total_time": sum(timings.values()),
        }


# ============================================================================
# Multi-model concurrent generation
# ============================================================================


def generate_multi_with_progress(
    model_ids: T.List[str],
    sampling_steps_by_model: T.Dict[str, int],
    cfg_scale_by_model: T.Dict[str, float],
    cond_rgba_by_px: T.Dict[int, torch.Tensor],
    compress_spz: bool = False,
    inference_mode_by_model: T.Dict[str, str] = None,
    ode_sampling_method_by_model: T.Dict[str, str] = None,
):
    """Run the same conditioning image through several model slots concurrently.

    Each slot runs `generate_3d_with_progress` in its own thread (they hold the GIL only
    briefly since the heavy lifting is CUDA/MLX ops); when slots are pinned to different
    devices this genuinely overlaps on the GPU, not just on the CPU. Every yielded update
    is tagged with `model_id` so callers/clients can route it to the right UI panel.

    Args:
        model_ids:
            list of str, Keys into `model_slots` to run, e.g. ["a", "b"].
        sampling_steps_by_model:
            dict of str -> int, Per-slot sampling step count (different checkpoints can
            require different step counts, e.g. a meanflow model vs. a flow-matching one).
        cfg_scale_by_model:
            dict of str -> float, Per-slot CFG scale. Per-slot rather than shared because the
            right guidance scale is a property of how the checkpoint was trained (and for a
            LiToDiTMultiTrainer checkpoint it is recorded in the sampler recipe). Only the
            flow-matching mode consumes it; the meanflow modes ignore it.
        cond_rgba_by_px:
            dict of int -> (r, r, 4rgba) [0, 1], The conditioning image at each slot's `cond_px`.
        compress_spz:
            Forwarded to `generate_3d_with_progress` for every slot.
        inference_mode_by_model:
            dict of str -> str, Per-slot inference mode (e.g. "flow_matching" vs. "meanflow") —
            this is a property of how the checkpoint was trained, so different slots commonly
            need different modes.
        ode_sampling_method_by_model:
            dict of str -> str, Per-slot ODE solver (e.g. "euler", "heun") used when that
            slot's inference mode is "flow_matching"; ignored otherwise.
    """
    update_queue = queue.Queue()
    _SENTINEL = object()

    def _worker(mid: str):
        slot = model_slots[mid]
        try:
            for update in generate_3d_with_progress(
                slot=slot,
                sampling_steps=sampling_steps_by_model[mid],
                cfg_scale=cfg_scale_by_model[mid],
                cond_rgba=cond_rgba_by_px[slot.cond_px],
                compress_spz=compress_spz,
                inference_mode=inference_mode_by_model[mid],
                ode_sampling_method=ode_sampling_method_by_model[mid],
            ):
                update = dict(update)
                update["model_id"] = mid
                update_queue.put(update)
        except Exception as e:
            update_queue.put({"type": "error", "model_id": mid, "message": str(e)})
        finally:
            update_queue.put(_SENTINEL)

    threads = [threading.Thread(target=_worker, args=(mid,), daemon=True) for mid in model_ids]
    for t in threads:
        t.start()

    remaining = len(threads)
    while remaining > 0:
        update = update_queue.get()
        if update is _SENTINEL:
            remaining -= 1
            continue
        yield update


# ============================================================================
# Meshes: the tokens they decode, and the fine-tuned voxel decoder of their cells
# ============================================================================


def remember_result(slot: ModelSlot, out_dict: T.Dict[str, T.Any], output_dir: str) -> str:
    """
    Keep one generation's tokens (on the CPU) under a new result id, for the mesh decodes (`/decode-sdf-mesh-stream`,
    `/decode-pbr-mesh-stream`); the oldest beyond MESH_MAX_RESULTS are dropped. Also saved beside the generation's
    outputs (latent.pt).

    Args:
        slot: the generator.
        out_dict: its sampling output: unnormalized_latent (1, nl, dl), latent_coord (1, nl, 3) or None.
        output_dir: the generation's output folder.

    Returns:
        the result id.
    """
    latent = out_dict["unnormalized_latent"].detach().float().cpu()  # (1, nl, dl)
    coord = out_dict.get("latent_coord")
    coord = None if coord is None else coord.detach().float().cpu()  # (1, nl, 3)
    result_id = uuid.uuid4().hex[:12]
    with mesh_tokens["lock"]:
        mesh_tokens["results"][result_id] = dict(model_id=slot.model_id, latent=latent, latent_coord=coord)
        while len(mesh_tokens["results"]) > MESH_MAX_RESULTS:
            mesh_tokens["results"].popitem(last=False)
    torch.save(dict(model_id=slot.model_id, latent=latent, latent_coord=coord), os.path.join(output_dir, "latent.pt"))
    return result_id


def stored_result(result_id: str) -> T.Optional[T.Dict[str, T.Any]]:
    """A generation's kept tokens (`remember_result`), or None once dropped or never made."""
    with mesh_tokens["lock"]:
        return mesh_tokens["results"].get(result_id)


def load_finetuned_voxel_decoder(url: str, template: torch.nn.Module) -> T.Dict[str, T.Any]:
    """
    The fine-tuned voxel decoder of --voxel_decoder_checkpoint_url (`sdf_mesh.load_voxel_decoder`), loaded once for both
    meshes' cells.

    Args:
        url: local path or http(s) URL of the tokenizer checkpoint that holds it.
        template: a voxel decoder of the same architecture (a slot's tokenizer's).

    Returns:
        module (on the template's device, eval mode), encoder_digest (the tokens it reads, or None).

    Raises:
        OSError, RuntimeError: not downloadable, or not this tokenizer's architecture.
    """
    if url not in finetuned_voxel_decoders:
        finetuned_voxel_decoders[url] = sdf_mesh.load_voxel_decoder(
            checkpoint_url=url,
            template=template,
            download_dir_root=os.path.abspath(os.path.join("artifacts", "checkpoints")),
        )
    return finetuned_voxel_decoders[url]


# ============================================================================
# SDF meshes
# ============================================================================


def setup_sdf_mesh(args: argparse.Namespace) -> None:
    """
    Pair every slot with its tokenizer's mesh decoder and build the SDF mesh decoder. On Linux the tokenizer has built
    and loaded its mesh decoder (TRELLIS's sparse head, spconv), which is used as is; on a Mac it has none, and one is
    read from the slot's checkpoint (`sparse_mesh_head`, no spconv) onto the slot's device: one module per weight set
    and device (FLiTo's generators share their tokenizer). The fine-tuned voxel decoder (--voxel_decoder_checkpoint_url)
    gives the default cells of the slots whose tokenizer it was fine-tuned from.

    Args:
        args: the parsed command line (its sdf_mesh_* flags and --voxel_decoder_checkpoint_url).
    """
    if args.sdf_mesh == "off":
        print("[SDF mesh] off (--sdf_mesh off)")
        return
    t0 = time.time()
    modules, pairing = {}, {}  # decoder_id -> MeshDecoder_v2; model_id -> {decoder_id, reason, cell_sources}
    for mid, slot in model_slots.items():
        st_model = slot.st_model
        if getattr(st_model, "mesh_decoder_config", None) is None or slot.checkpoint_filename is None:
            pairing[mid] = dict(decoder_id=None, reason="the tokenizer has no mesh decoder", cell_sources=[])
            continue
        if getattr(st_model, "voxel_decoder", None) is None:
            pairing[mid] = dict(decoder_id=None, reason="the tokenizer has no voxel decoder", cell_sources=[])
            continue
        try:
            found = sdf_mesh.mesh_decoder_digest(
                checkpoint_filename=slot.checkpoint_filename,
                multi_generator=slot.multi_generator,
            )
        except KeyError:
            pairing[mid] = dict(decoder_id=None, reason="the checkpoint holds no mesh decoder weights", cell_sources=[])
            continue
        decoder_id = f"{found['digest'][:8]}@{slot.device}"
        if decoder_id not in modules:
            own = getattr(st_model, "mesh_decoder", None)  # built and loaded by the tokenizer (Linux)
            if own is None:
                own = sdf_mesh.load_mesh_decoder(
                    checkpoint_filename=slot.checkpoint_filename,
                    mesh_decoder_config=st_model.mesh_decoder_config,
                    device=slot.device,
                    multi_generator=slot.multi_generator,
                    conv_backend=args.sdf_mesh_conv_backend,
                )["module"]
            modules[decoder_id] = own
        pairing[mid] = dict(decoder_id=decoder_id, reason=None, cell_sources=[])
    sdf["pairing"] = pairing
    if not modules:
        print(f"[SDF mesh] off: no slot's checkpoint holds a mesh decoder ({pairing})")
        return

    voxel_decoder, encoder_digest = None, None
    url = args.voxel_decoder_checkpoint_url
    if url and url.lower() != "none":
        first = model_slots[next(mid for mid, p in pairing.items() if p["decoder_id"] is not None)]
        try:
            loaded = load_finetuned_voxel_decoder(url=url, template=first.st_model.voxel_decoder)
            voxel_decoder, encoder_digest = loaded["module"], loaded["encoder_digest"]
        except (OSError, RuntimeError) as e:  # not downloadable, or not this tokenizer's architecture
            print(
                f"[SDF mesh] warning: no fine-tuned voxel decoder ({type(e).__name__}: {e}); the tokenizer's cells only"
            )
    decoder = sdf_mesh.SdfMeshDecoder(
        mesh_decoders=modules,
        finetuned_voxel_decoder=voxel_decoder,
        attn_backend=attn_backend,
        autocast_dtype=torch.bfloat16,
        flexicubes_device=args.sdf_mesh_flexicubes_device,
    )
    # The fine-tuned voxel decoder reads the tokens of the tokenizer it was fine-tuned from: a slot with another
    # tokenizer gets its own cells only.
    encoder_digests = {}  # id(st_model) -> tensor_digest of its fpoint_encoder
    for mid, p in pairing.items():
        if p["decoder_id"] is None:
            continue
        p["cell_sources"] = list(decoder.cell_sources)
        if voxel_decoder is not None and encoder_digest is not None:
            st_model = model_slots[mid].st_model
            if id(st_model) not in encoder_digests:
                encoder_digests[id(st_model)] = sdf_mesh.tensor_digest(st_model.fpoint_encoder.state_dict())
            if encoder_digests[id(st_model)] != encoder_digest:
                p["cell_sources"] = ["original"]
    sdf["decoder"] = decoder
    for mid, p in pairing.items():
        if p["decoder_id"] is None:
            print(f"[SDF mesh] model {mid}: {p['reason']}")
            continue
        label = decoder.label(p["decoder_id"])
        print(f"[SDF mesh] model {mid}: mesh decoder {p['decoder_id']} ({label}), cells {p['cell_sources']}")
        if voxel_decoder is not None and "finetuned" not in p["cell_sources"]:
            print(f"[SDF mesh] model {mid}: the fine-tuned voxel decoder was trained on another tokenizer's tokens")
    on_mps = [
        dec
        for dec in decoder.mesh_decoders.values()
        if getattr(dec, "sparse_impl", None) == "lito" and next(dec.parameters(), torch.empty(0)).device.type == "mps"
    ]
    if on_mps and args.sdf_mesh_conv_backend == "auto" and not sparse_mesh_head.flex_gemm_available():
        print("[SDF mesh] tip: `pixi run setup_mtlgemm` (Metal FlexGEMM) runs the mesh decoder about 3x faster")
    flexicubes_device = args.sdf_mesh_flexicubes_device or "each mesh decoder's device (the CPU for MPS)"
    print(f"[SDF mesh] ready in {time.time() - t0:.0f} s, FlexiCubes on {flexicubes_device}")


def sdf_mesh_info() -> T.Optional[T.Dict[str, T.Any]]:
    """The page's SDF mesh settings (`/models`' "sdf_mesh"), or None with SDF meshes off."""
    decoder = sdf["decoder"]
    if decoder is None:
        return None
    devices = {next(m.parameters()).device.type for m in decoder.mesh_decoders.values()}
    if decoder.flexicubes_device is not None:
        devices.add(decoder.flexicubes_device.type)
    return dict(
        default_cells=decoder.cell_sources[0],
        cell_sources=decoder.cell_sources,
        colour="gaussians",
        colour_options=list(sdf_mesh.COLOUR_OPTIONS),
        steps=list(sdf_mesh.DECODE_STEPS),
        backends={decoder_id: decoder.label(decoder_id) for decoder_id in decoder.mesh_decoders},
        runs_on_apple_gpu=bool(devices & {"mps", "cpu"}),
    )


def decode_sdf_mesh_with_progress(
    result_id: str,
    model_id: str,
    cells: T.Optional[str] = None,
    colour: str = "gaussians",
):
    """
    Generator of one "SDF mesh" request's SSE updates: the decode's progress per step (`sdf_mesh.DECODE_STEPS`), then
    `complete` with the GLB's URL and stats, or `error`. A request seen before is answered from its GLB file.

    Args:
        result_id: the generation whose tokens to decode (`remember_result`).
        model_id: its slot.
        cells: "finetuned" or "original"; None: the slot's default (the first of its cell_sources).
        colour: "gaussians" (the result's Gaussians) or "none" (geometry only).
    """
    decoder = sdf["decoder"]
    result = stored_result(result_id)
    if decoder is None:
        yield {"type": "error", "message": "SDF meshes are off on this server"}
        return
    if result is None or result["model_id"] != model_id or model_id not in model_slots:
        yield {"type": "error", "message": "unknown or expired result; generate again"}
        return
    pairing = sdf["pairing"].get(model_id, dict(decoder_id=None, reason="unknown model", cell_sources=[]))
    if pairing["decoder_id"] is None:
        yield {"type": "error", "message": f"no SDF mesh for this model: {pairing['reason']}"}
        return
    cells = pairing["cell_sources"][0] if cells is None else cells
    for value, options, name in [
        (cells, pairing["cell_sources"], "cells"),
        (colour, sdf_mesh.COLOUR_OPTIONS, "colour"),
    ]:
        if value not in options:
            yield {"type": "error", "message": f"unknown {name} {value!r}; options: {list(options)}"}
            return
    key = (result_id, cells, colour)
    cached = sdf["glbs"].get(key)
    if cached is not None and os.path.exists(os.path.join(ASSETS_DIR, cached["filename"])):
        for step in sdf_mesh.DECODE_STEPS:
            yield {"type": "progress", "step": step, "progress": 0}
            yield {"type": "progress", "step": step, "progress": 100, "time": 0.0}
        yield dict(cached["event"], total_time=0.0, glb_reused=True, stats=dict(cached["event"]["stats"], cached=True))
        return

    updates = queue.Queue()
    done = object()

    def work() -> None:
        slot = model_slots[model_id]
        latent = result["latent"].to(slot.device)  # (1, nl, dl)
        coord = None if result["latent_coord"] is None else result["latent_coord"].to(slot.device)  # (1, nl, 3)
        try:
            with mesh_decode_lock:
                out = decoder.decode(
                    st_model=slot.st_model,
                    fpoint_latent=latent,
                    decoder_id=pairing["decoder_id"],
                    cells=cells,
                    colour=colour,
                    gaussians_fn=lambda: decode_gaussians(slot=slot, latent=latent, latent_coord=coord),
                    cache_key=result_id,
                    progress=lambda step, pct, seconds=None: updates.put(
                        {
                            "type": "progress",
                            "step": step,
                            "progress": pct,
                            **({} if seconds is None else {"time": seconds}),
                        }
                    ),
                )
            filename = f"{model_id}_{result_id}_sdf_{cells}{'' if colour == 'gaussians' else '_geo'}.glb"
            with open(os.path.join(ASSETS_DIR, filename), "wb") as f:
                f.write(out["glb"])
            event = {
                "type": "complete",
                "glb_url": f"./assets/{filename}",
                "glb_filename": filename,
                "glb_size": _format_size(len(out["glb"])),
                "glb_size_bytes": len(out["glb"]),
                "total_time": round(sum(out["timings"].values()), 3),
                "timings": out["timings"],
                "stats": out["stats"],
            }
            sdf["glbs"][key] = dict(filename=filename, event=event)
            while len(sdf["glbs"]) > SDF_MAX_GLBS:
                sdf["glbs"].popitem(last=False)
            updates.put(event)
        except Exception as e:  # noqa: BLE001  (reported to the page)
            traceback.print_exc()
            updates.put({"type": "error", "message": str(e)})
        finally:
            updates.put(done)

    threading.Thread(target=work, daemon=True).start()
    while True:
        update = updates.get()
        if update is done:
            return
        yield update


# ============================================================================
# PBR meshes (work in progress: PBR_MESH_WIP_NOTE), only with --enable_pbr_mesh
# ============================================================================


def setup_pbr_mesh(args: argparse.Namespace) -> None:
    """
    Load the O-Voxel head (--pbr_mesh_head_checkpoint_url), the fine-tuned voxel decoder (shared with the SDF mesh) and
    TRELLIS.2's decoders (downloaded once) on the first slot's device, and pair every slot whose tokens the head reads.
    Called only with --enable_pbr_mesh. If something it needs is missing, it says why and the PBR mesh stays off.

    PBR mesh is work in progress. Specifically, at regions with complex geometry it usually produces triangle soups.

    Args:
        args: the parsed command line (its pbr_mesh_* flags and --voxel_decoder_checkpoint_url).
    """
    from lito.eval_scripts import st_model_utils
    from lito.integrations.trellis2 import trellis2_utils
    from lito.models import ovoxel_mesh

    print(f"[PBR mesh] {PBR_MESH_WIP_NOTE}")
    t0 = time.time()
    first = next(iter(model_slots.values()))
    device = first.device
    try:
        backend = ovoxel_mesh.resolve_backend(args.pbr_mesh_backend, device)
    except RuntimeError as e:
        print(f"[PBR mesh] off: {e}")
        return
    if backend == "torch" and not trellis2_utils.flex_gemm_installed():
        print("[PBR mesh] off: TRELLIS.2's decoders need FlexGEMM on CUDA: run `pixi run setup_pbr_mesh` and restart")
        return
    dtype = (
        args.pbr_mesh_dtype if args.pbr_mesh_dtype != "auto" else ("float32" if device.type == "cuda" else "float16")
    )
    try:
        head_path = st_model_utils.fetch_checkpoint(
            checkpoint_url=args.pbr_mesh_head_checkpoint_url,
            download_dir_root=os.path.abspath(os.path.join("artifacts", "checkpoints")),
        )
        head = ovoxel_mesh.load_ovoxel_head(head_path).to(device)
        ckpt_dir = ovoxel_mesh.trellis2_decoder_dir(os.path.abspath(os.path.join("artifacts", "trellis2_4b_decoders")))
        decoders = ovoxel_mesh.Trellis2Decoders(ckpt_dir=ckpt_dir, device=device, backend=backend, dtype=dtype)
    except Exception as e:  # noqa: BLE001  (a download or a load: the rest of the demo still runs)
        traceback.print_exc()
        print(f"[PBR mesh] off: {type(e).__name__}: {e}")
        return
    voxel_decoder, cells_digest = None, None
    url = args.voxel_decoder_checkpoint_url
    if url and url.lower() != "none" and getattr(first.st_model, "voxel_decoder", None) is not None:
        try:
            loaded = load_finetuned_voxel_decoder(url=url, template=first.st_model.voxel_decoder)
            voxel_decoder, cells_digest = loaded["module"], loaded["encoder_digest"]
        except (OSError, RuntimeError) as e:  # not downloadable, or not this tokenizer's architecture
            print(
                f"[PBR mesh] warning: no fine-tuned voxel decoder ({type(e).__name__}: {e}); the tokenizer's cells only"
            )
    decoder = ovoxel_mesh.OVoxelMeshDecoder(
        head=head,
        decoders=decoders,
        finetuned_voxel_decoder=voxel_decoder,
        attn_backend=attn_backend,
        autocast_dtype=torch.bfloat16,
    )
    # The head reads the tokens of the tokenizer it was trained on, and the fine-tuned cells those of theirs.
    pairing, digests = {}, {}  # model_id -> {available, reason, cell_sources}; id(st_model) -> its encoder's digest
    for mid, slot in model_slots.items():
        st_model = slot.st_model
        if getattr(st_model, "voxel_decoder", None) is None:
            pairing[mid] = dict(available=False, reason="the tokenizer has no voxel decoder", cell_sources=[])
            continue
        if id(st_model) not in digests:
            digests[id(st_model)] = sdf_mesh.tensor_digest(st_model.fpoint_encoder.state_dict())
        digest = digests[id(st_model)]
        if head.info["encoder_digest"] not in (None, digest):
            reason = "the PBR mesh's head was trained on another tokenizer's tokens"
            pairing[mid] = dict(available=False, reason=reason, cell_sources=[])
        elif head.requires_latent_coord and not getattr(slot.model, "include_latent_coord", False):
            reason = "the PBR mesh's head reads token xyz, which this generator does not output"
            pairing[mid] = dict(available=False, reason=reason, cell_sources=[])
        else:
            finetuned = voxel_decoder is not None and cells_digest in (None, digest)
            pairing[mid] = dict(
                available=True, reason=None, cell_sources=decoder.cell_sources if finetuned else ["original"]
            )
    pbr.update(decoder=decoder, pairing=pairing, runs_on_apple_gpu=device.type in ("mps", "cpu"))
    for mid, p in pairing.items():
        print(f"[PBR mesh] model {mid}: " + (f"cells {p['cell_sources']}" if p["available"] else p["reason"]))
    if backend == "mlx":
        print("[PBR mesh] tip: `pixi run setup_mtlgemm` (Metal FlexGEMM) runs TRELLIS.2's decoders about 2x faster")
    try:
        import fast_simplification  # noqa: F401
    except ImportError:
        print("[PBR mesh] tip: `pixi run setup_pbr_mesh` installs fast-simplification (Simplify 10-30x faster)")
    print(f"[PBR mesh] ready on {device} ({decoders.label}, head {head.info['label']}) in {time.time() - t0:.0f} s")


def pbr_mesh_info() -> T.Optional[T.Dict[str, T.Any]]:
    """The page's PBR mesh settings (`/models`' "pbr_mesh"), or None with PBR meshes off."""
    decoder = pbr["decoder"]
    if decoder is None:
        return None
    from lito.models import ovoxel_mesh

    return dict(
        note=PBR_MESH_WIP_NOTE,
        head=decoder.head.info["label"],
        backend=decoder.decoders.label,
        runs_on_apple_gpu=pbr["runs_on_apple_gpu"],
        default_cells=decoder.cell_sources[0],
        cell_sources=decoder.cell_sources,
        steps=list(ovoxel_mesh.DECODE_STEPS),
        simplify="none",
        simplify_options=list(ovoxel_mesh.SIMPLIFY_OPTIONS),
        face_options=PBR_FACE_OPTIONS,
        fill_holes=True,
    )


def decode_pbr_mesh_with_progress(
    result_id: str,
    model_id: str,
    cells: T.Optional[str] = None,
    simplify: str = "none",
    num_faces: int = PBR_FACE_OPTIONS[0],
    with_material: bool = True,
    fill_holes: bool = True,
):
    """
    Generator of one "PBR mesh" request's SSE updates: the decode's progress per step (`ovoxel_mesh.DECODE_STEPS`), then
    `complete` with the GLB's URL and stats, or `error`. A request seen before is answered from its GLB file; other
    post-processing settings of a recent decode only redo the post-processing.

    Args:
        result_id: the generation whose tokens to decode (`remember_result`).
        model_id: its slot.
        cells: "finetuned" or "original"; None: the slot's default (the first of its cell_sources).
        simplify: "none" (the full mesh) or "quadric" (to num_faces).
        num_faces: face budget of the simplification.
        with_material: decode the material latent (else geometry only).
        fill_holes: fill holes of up to about 31 voxels around, before and after simplifying.
    """
    decoder = pbr["decoder"]
    result = stored_result(result_id)
    if decoder is None:
        yield {"type": "error", "message": "PBR meshes are off on this server (start it with --enable_pbr_mesh)"}
        return
    from lito.models import ovoxel_mesh

    if result is None or result["model_id"] != model_id or model_id not in model_slots:
        yield {"type": "error", "message": "unknown or expired result; generate again"}
        return
    pairing = pbr["pairing"].get(model_id, dict(available=False, reason="unknown model", cell_sources=[]))
    if not pairing["available"]:
        yield {"type": "error", "message": f"no PBR mesh for this model: {pairing['reason']}"}
        return
    cells = pairing["cell_sources"][0] if cells is None else cells
    for value, options, name in [
        (cells, pairing["cell_sources"], "cells"),
        (simplify, ovoxel_mesh.SIMPLIFY_OPTIONS, "simplification"),
    ]:
        if value not in options:
            yield {"type": "error", "message": f"unknown {name} {value!r}; options: {list(options)}"}
            return
    if simplify != "none" and int(num_faces) <= 0:
        yield {"type": "error", "message": f"a face budget must be positive, not {num_faces}"}
        return
    budget = 0 if simplify == "none" else int(num_faces)
    key = (result_id, cells, budget, bool(with_material), bool(fill_holes))
    cached = pbr["glbs"].get(key)
    if cached is not None and os.path.exists(os.path.join(ASSETS_DIR, cached["filename"])):
        for step in [s for s in ovoxel_mesh.DECODE_STEPS if with_material or s != "material"]:
            yield {"type": "progress", "step": step, "progress": 0}
            yield {"type": "progress", "step": step, "progress": 100, "time": 0.0}
        yield dict(cached["event"], total_time=0.0, glb_reused=True, stats=dict(cached["event"]["stats"], cached=True))
        return

    updates = queue.Queue()
    done = object()

    def work() -> None:
        slot = model_slots[model_id]
        latent = result["latent"].to(slot.device)  # (1, nl, dl)
        coord = None if result["latent_coord"] is None else result["latent_coord"].to(slot.device)  # (1, nl, 3)
        try:
            with mesh_decode_lock:
                out = decoder.decode(
                    st_model=slot.st_model,
                    fpoint_latent=latent,
                    latent_coord=coord,
                    cells=cells,
                    num_faces=budget,
                    with_material=bool(with_material),
                    fill_holes=bool(fill_holes),
                    simplify=simplify,
                    cache_key=result_id,
                    progress=lambda step, pct, seconds=None: updates.put(
                        {
                            "type": "progress",
                            "step": step,
                            "progress": pct,
                            **({} if seconds is None else {"time": seconds}),
                        }
                    ),
                )
            faces_tag = "full" if simplify == "none" else f"{budget}f"
            tags = ("" if with_material else "_geo") + ("_filled" if fill_holes else "")
            filename = f"{model_id}_{result_id}_pbr_{cells}_{faces_tag}{tags}.glb"
            with open(os.path.join(ASSETS_DIR, filename), "wb") as f:
                f.write(out["glb"])
            event = {
                "type": "complete",
                "glb_url": f"./assets/{filename}",
                "glb_filename": filename,
                "glb_size": _format_size(len(out["glb"])),
                "glb_size_bytes": len(out["glb"]),
                "total_time": round(sum(out["timings"].values()), 3),
                "timings": out["timings"],
                "stats": out["stats"],
            }
            pbr["glbs"][key] = dict(filename=filename, event=event)
            while len(pbr["glbs"]) > PBR_MAX_GLBS:
                pbr["glbs"].popitem(last=False)
            updates.put(event)
        except Exception as e:  # noqa: BLE001  (reported to the page)
            traceback.print_exc()
            updates.put({"type": "error", "message": str(e)})
        finally:
            updates.put(done)

    threading.Thread(target=work, daemon=True).start()
    while True:
        update = updates.get()
        if update is done:
            return
        yield update


# ============================================================================
# API Endpoints
# ============================================================================


def _ui_defaults_for_recipe(model_mode: T.Optional[str], recipe: T.Dict[str, T.Any]) -> T.Dict[str, T.Any]:
    """Map a checkpoint's resolved sampling recipe (or, absent one, its trainer `mode`) to the demo
    UI's default inference_mode + sampling_steps + ODE solver + CFG scale.

    `recipe["engine"]` -- not `model_mode` -- is what actually determines how a LiToDiTMultiTrainer
    checkpoint samples (see `resolve_multi_sampler_recipe`): a distilled student's `mode` is
    inherited from its `init_from` ancestor and can name the wrong sampler entirely. So `engine`
    wins whenever the checkpoint recorded a recipe (`recipe` is non-empty); a plain LiToDiTTrainer
    checkpoint has no recorded `engine`, so `model_mode` is trustworthy there.

    Returns:
        {"inference_mode": str, "sampling_steps": int, "ode_sampling_method": str,
        "cfg_scale": float} — the ODE solver and the CFG scale are both ignored by the meanflow
        modes.
    """
    engine = recipe.get("engine")
    if engine == "fm":
        return {
            "inference_mode": "flow_matching",
            "sampling_steps": recipe["steps"],
            "ode_sampling_method": recipe["method"],
            "cfg_scale": recipe["cfg_scale"],
        }
    if engine == "imf":
        return {
            "inference_mode": "meanflow" if recipe["use_ema"] else "meanflow_noema",
            "sampling_steps": recipe["steps"],
            # Both ignored by the meanflow sampling calls (`inference_sample_latent_imf(_mlx)` takes
            # neither a solver nor a guidance argument) -- shown as the recorded recipe's own values
            # rather than hardcoded ones purely so the panel doesn't display settings this
            # checkpoint was never run with.
            "ode_sampling_method": recipe["method"],
            "cfg_scale": recipe["cfg_scale"],
        }
    if engine is not None:
        raise NotImplementedError(f"demo does not support sampler engine {engine!r}")

    # No recorded recipe (a plain LiToDiTTrainer checkpoint): dispatch on the trainer's own mode.
    print(f"model_mode: {model_mode}")
    if model_mode in ["af", "imf", "tvm"]:
        return {
            "inference_mode": "meanflow",
            "sampling_steps": 5,
            "ode_sampling_method": "heun",
            "cfg_scale": 3.0,
        }
    elif model_mode in ["fd", "af+fd"]:
        return {
            "inference_mode": "meanflow_noema",
            "sampling_steps": 1,
            "ode_sampling_method": "heun",
            "cfg_scale": 3.0,
        }
    return {
        "inference_mode": "flow_matching",
        "sampling_steps": 20,
        "ode_sampling_method": "heun",
        "cfg_scale": 3.0,
    }


def _resolve_gs_decoder_backend(requested: str, device: torch.device) -> str:
    """Resolve --gs_decoder_backend ('auto'|'mlx'|'torch') to either 'mlx' or 'torch'.

    'auto' picks mlx on Apple Silicon (when MLX is installed) and torch on CUDA.
    Explicit 'mlx' falls back to torch with a warning when MLX isn't available.
    """
    if requested == "auto":
        if device.type == "cuda":
            return "torch"
        return "mlx" if HAS_MLX else "torch"
    if requested == "mlx" and not HAS_MLX:
        print("[Warning] gs_decoder_backend='mlx' requested but MLX not installed; using torch")
        return "torch"
    return requested


def _resolve_dino_backend(requested: str, device: torch.device) -> str:
    """Resolve --dino_backend ('auto'|'mlx'|'torch') to either 'mlx' or 'torch'.

    Mirrors ``_resolve_gs_decoder_backend``: 'auto' picks mlx on Apple Silicon
    (when MLX is installed) and torch on CUDA. The MLX dino path is only
    consulted on the mps/cpu inference branch — on CUDA the torch path runs
    regardless of this flag.
    """
    if requested == "auto":
        if device.type == "cuda":
            return "torch"
        return "mlx" if HAS_MLX else "torch"
    if requested == "mlx" and not HAS_MLX:
        print("[Warning] dino_backend='mlx' requested but MLX not installed; using torch")
        return "torch"
    return requested


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the main HTML page (read fresh on each request for hot-reload).

    Per-model sampling-mode/steps defaults are seeded client-side from `/models` into each
    output panel's own controls (see `buildPanel` in the page's script) — not patched here,
    since different checkpoints can need different settings.
    """
    html_path = os.path.join(os.path.dirname(__file__), "templates", "index_flito.html")
    with open(html_path, "r") as f:
        html = f.read()
    return html


@app.get("/models")
async def list_models():
    """Report which model slots are loaded, for the UI to decide single vs. side-by-side layout.

    Includes each slot's auto-detected `default_inference_mode`/`default_sampling_steps`/
    `default_ode_sampling_method`/`default_cfg_scale` so the UI can seed that model's own sampling
    controls correctly (different checkpoints commonly need different inference modes/step
    counts/solvers/guidance scales, so these are per-model, not shared).

    `multi_sampler` is the `--multi_sampler` value this slot was loaded with (None for a plain
    LiToDiTTrainer checkpoint); `sampler_engine` is that recipe's resolved `engine`, for display.

    `display_name` is what the UI labels the column with (`--name`, else the checkpoint's own
    `config["name"]`, else its filename -- see `resolve_display_name`); `checkpoint_name` is always
    the filename, so the UI can still surface which file a named column actually came from.
    `iteration` is the training iteration parsed from that filename (see `resolve_iteration`), shown
    beside the name; None when neither the filename nor the checkpoint records one.

    `runs_on_apple_gpu` is True when this slot samples with MLX on the server Mac's own GPU (the same
    `device.type` test `generate_3d_with_progress` dispatches on). A browser on that Mac shares the
    GPU, so the UI stops redrawing its splat viewers while such a slot generates; for a remote CUDA
    server they stay live.

    `sdf_mesh` (per model) is the slot's mesh decoder and the cells its tokens can use, or why it has
    none; the top-level `sdf_mesh` holds the SDF mesh settings (`sdf_mesh_info`), None when off.
    `pbr_mesh` (per model) is whether the PBR mesh's head decodes the slot's tokens and with which cells, or why not;
    the top-level `pbr_mesh` holds the PBR mesh settings and its work-in-progress note (`pbr_mesh_info`), None unless
    the server runs with --enable_pbr_mesh.
    `first_splat_format` ("ply" or "spz", --first_splat_format) is the 3DGS file the page asks generation for.
    """
    return {
        "model_ids": list(model_slots.keys()),
        "models": [
            {
                "model_id": mid,
                "display_name": slot.display_name,
                "checkpoint_name": os.path.basename(urlparse(slot.checkpoint_url).path) or slot.checkpoint_url,
                "iteration": slot.iteration,
                "device": str(slot.device),
                "runs_on_apple_gpu": slot.device.type in ("mps", "cpu"),
                "default_inference_mode": slot.default_inference_mode,
                "default_sampling_steps": slot.default_sampling_steps,
                "default_ode_sampling_method": slot.default_ode_sampling_method,
                "default_cfg_scale": slot.default_cfg_scale,
                "cond_px": slot.cond_px,
                "multi_sampler": slot.multi_sampler,
                "sampler_engine": slot.sampling_recipe.get("engine"),
                "sdf_mesh": sdf["pairing"].get(
                    mid, dict(decoder_id=None, reason="SDF meshes are off", cell_sources=[])
                ),
                "pbr_mesh": pbr["pairing"].get(
                    mid, dict(available=False, reason="PBR meshes are off", cell_sources=[])
                ),
            }
            for mid, slot in model_slots.items()
        ],
        "sdf_mesh": sdf_mesh_info(),
        "pbr_mesh": pbr_mesh_info(),
        "first_splat_format": first_splat_format,
    }


@app.post("/preprocess")
async def preprocess_endpoint(
    image: UploadFile = File(...),
    crop: str = Form("true"),
    remove_bg: str = Form("true"),
    keep_optical_axis: str = Form("true"),
    alpha_power: float = Form(1.0),
    alpha_sharpness: float = Form(1.0),
    decontaminate: str = Form("false"),
    rotation_mask_fusion: str = Form("min"),
):
    """Preprocess an image, cache it, and return as base64 with a cache ID."""
    global preprocess_cache

    contents = await image.read()
    pil_image = Image.open(io.BytesIO(contents))
    if pil_image.mode not in ("RGB", "RGBA"):
        pil_image = pil_image.convert("RGB")

    crop_bool = crop.lower() == "true"
    remove_bg_bool = remove_bg.lower() == "true"
    keep_optical_axis_bool = keep_optical_axis.lower() == "true"
    # One conditioning image per resolution the loaded checkpoints were trained at.
    resolutions = sorted({slot.cond_px for slot in model_slots.values()}) or [518]
    by_px = preprocess_image_at(
        pil_image,
        img_resolutions=resolutions,
        crop=crop_bool,
        remove_bg=remove_bg_bool,
        keep_optical_axis=keep_optical_axis_bool,
        alpha_power=alpha_power,
        alpha_sharpness=alpha_sharpness,
        decontaminate=decontaminate.lower() == "true",
        rotation_mask_fusion=rotation_mask_fusion,
    )
    img_dict = by_px[resolutions[-1]]  # the largest, for the previews
    cond_rgba = img_dict["rgba"]  # (r, r, 4rgba) [0, 1]

    # Generate a unique ID and cache the preprocessed tensors
    preprocess_id = str(uuid.uuid4())
    preprocess_cache[preprocess_id] = {px: d["rgba"] for px, d in by_px.items()}  # r -> (r, r, 4rgba) [0, 1]

    # Clean up old cache entries (keep only last 10)
    if len(preprocess_cache) > 10:
        oldest_key = next(iter(preprocess_cache))
        del preprocess_cache[oldest_key]

    # Convert to base64 for preview
    img_np = (cond_rgba.numpy() * 255).astype(np.uint8)  # (h, w, 4rgba) uint8
    pil_result = Image.fromarray(img_np)

    buffer = io.BytesIO()
    pil_result.save(buffer, format="PNG")
    img_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    # Same crop, but showing the original background (opaque RGB)
    bg_np = (img_dict["cropped_rgb_with_bg"].numpy() * 255).astype(np.uint8)  # (h, w, 3) uint8
    bg_buffer = io.BytesIO()
    Image.fromarray(bg_np).save(bg_buffer, format="PNG")
    cropped_with_bg_base64 = base64.b64encode(bg_buffer.getvalue()).decode("utf-8")

    # The photo without its object, for the mesh view's "photo" lighting
    environment_base64 = None
    if img_dict["environment_photo"] is not None:
        env_buffer = io.BytesIO()
        Image.fromarray(img_dict["environment_photo"]).save(env_buffer, format="PNG")
        environment_base64 = base64.b64encode(env_buffer.getvalue()).decode("utf-8")

    return {
        "image_base64": img_base64,
        "cropped_with_bg_base64": cropped_with_bg_base64,
        "environment_base64": environment_base64,
        "preprocess_id": preprocess_id,
    }


@app.post("/generate-stream")
async def generate_stream(
    preprocess_id: str = Form(...),
    sampling_steps_by_model: str = Form(...),
    cfg_scale_by_model: str = Form(...),
    compress_spz: str = Form("false"),
    inference_mode_by_model: str = Form(...),
    ode_sampling_method_by_model: str = Form(...),
    model_ids: str = Form("a"),
):
    """Generate with streaming progress (SSE) using cached preprocessed image.

    The crop setting is already applied during preprocessing, so we just use
    the cached tensor directly. When the user changes the crop checkbox,
    a new preprocess call happens which updates the cache with a new ID.

    `model_ids` is a comma-separated list of `model_slots` keys (e.g. "a" or "a,b"). It carries only
    the slots the UI actually wants run — a panel whose "Generate" toggle is off is simply omitted,
    so it costs no GPU time.
    `sampling_steps_by_model`/`cfg_scale_by_model`/`inference_mode_by_model`/
    `ode_sampling_method_by_model` are JSON objects mapping each requested model_id to its own step
    count / CFG scale / inference mode / ODE solver (different checkpoints commonly need different
    sampling settings, so these aren't shared across slots).
    All requested slots run concurrently against the same conditioning image; every
    SSE event carries a `model_id` field so the client can route it to the right panel.
    """
    global preprocess_cache

    # Get cached preprocessed image
    if preprocess_id not in preprocess_cache:
        return StreamingResponse(
            iter(
                [
                    f"data: {json.dumps({'type': 'error', 'message': 'Preprocessed image not found. Please re-upload the image.'})}\n\n"
                ]
            ),
            media_type="text/event-stream",
        )

    requested_ids = [mid.strip() for mid in model_ids.split(",") if mid.strip()]
    unknown_ids = [mid for mid in requested_ids if mid not in model_slots]
    if unknown_ids:
        return StreamingResponse(
            iter(
                [
                    f"data: {json.dumps({'type': 'error', 'message': f'Unknown or unloaded model_ids: {unknown_ids}'})}\n\n"
                ]
            ),
            media_type="text/event-stream",
        )

    try:
        sampling_steps_by_model_dict = {k: int(v) for k, v in json.loads(sampling_steps_by_model).items()}
        cfg_scale_by_model_dict = {k: float(v) for k, v in json.loads(cfg_scale_by_model).items()}
        inference_mode_by_model_dict = json.loads(inference_mode_by_model)
        ode_sampling_method_by_model_dict = json.loads(ode_sampling_method_by_model)
    except (json.JSONDecodeError, ValueError, AttributeError) as e:
        return StreamingResponse(
            iter([f"data: {json.dumps({'type': 'error', 'message': f'Malformed per-model settings: {e}'})}\n\n"]),
            media_type="text/event-stream",
        )

    missing_ids = [
        mid
        for mid in requested_ids
        if mid not in sampling_steps_by_model_dict
        or mid not in cfg_scale_by_model_dict
        or mid not in inference_mode_by_model_dict
        or mid not in ode_sampling_method_by_model_dict
    ]
    if missing_ids:
        return StreamingResponse(
            iter(
                [
                    f"data: {json.dumps({'type': 'error', 'message': f'Missing sampling settings for model_ids: {missing_ids}'})}\n\n"
                ]
            ),
            media_type="text/event-stream",
        )

    cond_rgba_by_px = preprocess_cache[preprocess_id]  # r -> (r, r, 4rgba) [0, 1]
    compress_spz_bool = compress_spz.lower() == "true"

    def event_generator():
        for update in generate_multi_with_progress(
            model_ids=requested_ids,
            sampling_steps_by_model=sampling_steps_by_model_dict,
            cfg_scale_by_model=cfg_scale_by_model_dict,
            cond_rgba_by_px=cond_rgba_by_px,
            compress_spz=compress_spz_bool,
            inference_mode_by_model=inference_mode_by_model_dict,
            ode_sampling_method_by_model=ode_sampling_method_by_model_dict,
        ):
            yield f"data: {json.dumps(update)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.post("/compress-spz")
def compress_spz_endpoint(ply_filename: str = Form(...)):
    """
    The SPZ of a generation's PLY, for the page's "3DGS SPZ" button. The page generates PLY only, so the result shows
    without waiting for SPZ compression (about 1 s); the SPZ is compressed on its first request and kept beside the PLY.
    It is byte for byte the SPZ generation would have written (`Gaussians.ply_to_spz`).

    Args:
        ply_filename: the PLY's file name in the assets folder, as `/generate-stream` returned it.

    Returns:
        JSON {spz_url, spz_filename, spz_size, spz_size_bytes, time}; HTTP 400 for a name that is not a PLY file name,
        404 for a PLY this server does not have.
    """
    if os.path.basename(ply_filename) != ply_filename or not re.fullmatch(r"[\w.-]+\.ply", ply_filename):
        raise HTTPException(status_code=400, detail=f"not a PLY file name: {ply_filename!r}")
    ply_path = os.path.join(ASSETS_DIR, ply_filename)
    if not os.path.isfile(ply_path):
        raise HTTPException(status_code=404, detail="unknown PLY; generate again")
    spz_filename = ply_filename[: -len(".ply")] + ".spz"
    spz_path = os.path.join(ASSETS_DIR, spz_filename)
    t0 = time.time()
    with spz_lock:
        if not os.path.isfile(spz_path):
            tmp_path = f"{spz_path}.{uuid.uuid4().hex[:8]}.tmp"
            gs_utils.Gaussians.ply_to_spz(ply_filename=ply_path, spz_filename=tmp_path, antialiased=True)
            os.replace(tmp_path, spz_path)  # a concurrent reader never sees a half-written file
    size = os.path.getsize(spz_path)
    return dict(
        spz_url=f"./assets/{spz_filename}",
        spz_filename=spz_filename,
        spz_size=_format_size(size),
        spz_size_bytes=size,
        time=round(time.time() - t0, 3),
    )


@app.post("/decode-sdf-mesh-stream")
async def decode_sdf_mesh_stream(
    result_id: str = Form(...),
    model_id: str = Form(...),
    cells: T.Optional[str] = Form(None),
    colour: str = Form("gaussians"),
):
    """
    Decode one generation's tokens into its tokenizer's FlexiCubes mesh, with streaming progress (SSE): the page's
    "SDF mesh". cells: "finetuned" / "original" (omitted: the model's default); colour: "gaussians" / "none".

    Events: progress {step (`sdf_mesh.DECODE_STEPS`), progress (0 at a step's start, 100 at its end), time}; complete
    {glb_url, glb_filename, glb_size, glb_size_bytes, total_time, timings, glb_reused (only for a repeated request),
    stats: num_cells, num_voxels, num_faces, cells, colour, flexicubes, backend, cached (the mesh was reused: only the
    colours and the GLB ran)}; error {message}. Every event carries model_id.
    """

    def event_generator():
        for update in decode_sdf_mesh_with_progress(
            result_id=result_id,
            model_id=model_id,
            cells=cells,
            colour=colour,
        ):
            yield f"data: {json.dumps(dict(update, model_id=model_id))}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.post("/decode-pbr-mesh-stream")
async def decode_pbr_mesh_stream(
    result_id: str = Form(...),
    model_id: str = Form(...),
    cells: T.Optional[str] = Form(None),
    simplify: str = Form("none"),
    num_faces: int = Form(PBR_FACE_OPTIONS[0]),
    with_material: str = Form("true"),
    fill_holes: str = Form("true"),
):
    """
    Decode one generation's tokens into an O-Voxel PBR mesh, with streaming progress (SSE): the page's "PBR mesh" (only
    with --enable_pbr_mesh; work in progress, see PBR_MESH_WIP_NOTE). cells: "finetuned" / "original" (omitted: the
    model's default); simplify: "none" / "quadric" (to num_faces); with_material, fill_holes: "true" / "false".

    Events: progress {step (`ovoxel_mesh.DECODE_STEPS`), progress (0 at a step's start, 100 at its end), time}; complete
    {glb_url, glb_filename, glb_size, glb_size_bytes, total_time, timings, glb_reused (only for a repeated request),
    stats: num_cells, num_voxels, num_faces_full, num_faces, cells, with_material, fill_holes, filled_holes, simplify,
    backend, cached (the full decode was reused: only the post-processing and the GLB ran)}; error {message}. Every
    event carries model_id.
    """

    def event_generator():
        for update in decode_pbr_mesh_with_progress(
            result_id=result_id,
            model_id=model_id,
            cells=cells,
            simplify=simplify,
            num_faces=num_faces,
            with_material=with_material.lower() == "true",
            fill_holes=fill_holes.lower() == "true",
        ):
            yield f"data: {json.dumps(dict(update, model_id=model_id))}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.get("/assets/{filename}")
async def serve_asset(filename: str):
    """Serve PLY or SPZ file with correct headers."""
    file_path = os.path.join(ASSETS_DIR, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")

    return FileResponse(
        file_path,
        media_type="application/octet-stream",
        filename=filename,
    )


@app.get("/health")
async def health():
    """Health check."""
    return {
        "status": "healthy" if model_slots else "starting",
        "model_ids": list(model_slots.keys()),
        "devices": {mid: str(slot.device) for mid, slot in model_slots.items()},
        "sdf_mesh": None if sdf["decoder"] is None else sorted(sdf["decoder"].mesh_decoders),
        "pbr_mesh": None if pbr["decoder"] is None else pbr["decoder"].decoders.label,
    }


def choose_checkpoints(args: argparse.Namespace) -> T.Optional[T.List[str]]:
    """The checkpoints to serve, one per model slot, as http(s) URLs or local paths.

    --checkpoint_url's values, with the released models' short names turned into their URLs. Without it: what the user
    picks from the menu of released models (`model_menu`) when the demo starts in a terminal, or None if they quit;
    elsewhere (a pipe, a job's log) the default model, saying how to pick another.

    Args:
        args: the parsed arguments: checkpoint_url, and, for the menu's note on the tokenizer's download,
            voxel_decoder_checkpoint_url, sdf_mesh and enable_pbr_mesh.

    Raises:
        ValueError: a --checkpoint_url value is no http(s) URL, existing file or released model's short name.
    """
    names = args.checkpoint_url
    if names is None and model_menu.interactive():
        tokenizer_url = args.voxel_decoder_checkpoint_url
        needs_tokenizer = tokenizer_url.startswith(("http://", "https://")) and (
            args.sdf_mesh != "off" or args.enable_pbr_mesh
        )
        cached = model_menu.downloaded(
            [m["url"] for m in model_menu.RELEASED_MODELS] + ([tokenizer_url] if needs_tokenizer else []),
            download_dir_root=os.path.abspath(os.path.join("artifacts", "checkpoints")),
        )
        picks = model_menu.pick_models(
            model_menu.machine_profile(model_menu.probe_machine()),
            cached,
            tokenizer_cached=cached.get(tokenizer_url, True),
        )
        if picks is None:
            return None
        print(model_menu.describe_pick(picks))
        names = [m["name"] for m in picks]
    elif names is None:
        default = model_menu.model_by_name(model_menu.DEFAULT_MODEL)
        print(
            f"Model: {default['label']}, the default (pick another with --checkpoint_url, e.g. "
            "--checkpoint_url flito_4step_dmdinit, or start the demo in a terminal to choose from a menu)"
        )
        names = [default["name"]]
    return [model_menu.resolve_checkpoint(name) for name in names]


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FLiTo image to 3D demo")
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="the port to run the server on",
    )
    parser.add_argument(
        "--checkpoint_url",
        type=str,
        nargs="+",
        default=None,
        help="One or more checkpoints: released models by short name ("
        + ", ".join(m["name"] for m in model_menu.RELEASED_MODELS)
        + "), local paths or http(s) URLs. Each becomes its own model slot ('a', 'b', 'c', ...) and the input image "
        "is run through all of them concurrently, shown side by side. Without it, a menu of the released models opens "
        f"when the demo starts in a terminal; elsewhere the demo serves {model_menu.DEFAULT_MODEL}.",
    )
    parser.add_argument(
        "--rembg_model",
        type=str,
        default=rembg_model_name,
        help="rembg model for background removal. The default, bria-rmbg (BRIA RMBG-2.0), is licensed "
        "for non-commercial use only (CC BY-NC 4.0); use e.g. u2net for a permissively licensed model.",
    )
    parser.add_argument(
        "--rembg_device",
        type=str,
        default=rembg_device,
        choices=["auto", "mps", "cpu"],
        help="Where background removal runs. 'auto': on a Mac, bria-rmbg runs BRIA's PyTorch RMBG-2.0 on the GPU "
        "when this machine may download it from Hugging Face (accept BRIA's terms at "
        f"https://huggingface.co/{BRIA_RMBG_REPO} once, then `hf auth login`), else on the CPU with the same masks; "
        "other models, and every model elsewhere, run rembg's onnxruntime session (on CUDA with onnxruntime-gpu). "
        "'mps': BRIA's PyTorch RMBG-2.0 on the Apple GPU, or exit. 'cpu': onnxruntime on the CPU only.",
    )
    parser.add_argument(
        "--rembg_threads",
        type=int,
        default=rembg_threads,
        help="onnxruntime's intra-op threads for background removal on the CPU. 0: its default, one per physical core.",
    )
    parser.add_argument(
        "--first_splat_format",
        type=str,
        default=first_splat_format,
        choices=["ply", "spz"],
        help="The 3DGS file a generation writes and the page shows first. 'ply' shows the result about 1 s sooner "
        "and compresses the SPZ when its tab is pressed. 'spz' compresses first: about 11x smaller to download, better "
        "when the browser reaches this server over a slow link (e.g. an ssh tunnel).",
    )
    parser.add_argument(
        "--device",
        type=str,
        nargs="+",
        default=None,
        help="Device for each checkpoint slot, in order, e.g. --device cuda:0 cuda:1 cuda:2. Must "
        "have the same count as --checkpoint_url if given. Defaults to auto-detecting the first "
        "device and spreading remaining slots across distinct CUDA devices, falling back to sharing "
        "the first device when there aren't enough GPUs.",
    )
    parser.add_argument(
        "--img_resolution",
        type=int,
        default=None,
        help="conditioning image resolution for every checkpoint (default: each checkpoint's own, the "
        "resolution it was trained at)",
    )
    parser.add_argument(
        "--gs_decoder_backend",
        type=str,
        default="auto",
        choices=["auto", "mlx", "torch"],
        help="Backend for the Gaussian decoder. 'auto' picks mlx on Apple Silicon, torch on CUDA.",
    )
    parser.add_argument(
        "--dino_backend",
        type=str,
        default="auto",
        choices=["auto", "mlx", "torch"],
        help="Backend for the SpatialDinov2 patch encoder. 'auto' picks mlx on Apple Silicon, torch on CUDA. Only consulted on mps/cpu inference paths.",
    )
    parser.add_argument(
        "--name",
        type=str,
        nargs="+",
        default=None,
        help=(
            "Display name for each checkpoint slot, in order, e.g. --name baseline dmd-t0.7. Must "
            "have the same count as --checkpoint_url if given; pass '' for a slot that should fall "
            "back. A slot with no name falls back to the checkpoint's own `config['name']` (the "
            "training run's name, recorded in every checkpoint) and then to the checkpoint "
            "filename. Use this to tell apart two checkpoints from the same run, or to shorten a "
            "long sweep name."
        ),
    )
    parser.add_argument(
        "--multi_sampler",
        type=str,
        nargs="+",
        default=None,
        help=(
            "One entry per --checkpoint_url ('' or 'none' for a slot that needs none). For a "
            "checkpoint that records several `valid_samplers` (a LiToDiTMultiTrainer checkpoint), "
            "the name of the entry to serve (e.g. 'q'); a checkpoint recording exactly one uses it "
            "automatically. It fixes both which generator that slot serves and how to sample it "
            "(engine / steps / method / cfg_scale / use_ema / init_coord_src) -- see "
            "`resolve_multi_sampler_recipe`. There is deliberately no default among several: a "
            "recipe's samplers are not interchangeable (a 1-step meanflow student, its non-EMA twin, "
            "and a 20-step flow-matching teacher can all be declared side by side) and serving the "
            "wrong one produces garbage WITHOUT raising. Run "
            "`python scripts/export_generator_ckpt.py --input <ckpt> --list` to see the options, or "
            "just run this and read the error, which lists them."
        ),
    )
    parser.add_argument(
        "--sdf_mesh",
        type=str,
        default="auto",
        choices=["auto", "off"],
        help="The page's 'SDF mesh': the tokenizer's own FlexiCubes mesh of a result's tokens, coloured from its "
        "Gaussians. 'auto': on for every slot whose checkpoint holds the tokenizer's mesh decoder.",
    )
    parser.add_argument(
        "--voxel_decoder_checkpoint_url",
        type=str,
        default=FINETUNED_VOXEL_DECODER_URL,
        help="Tokenizer checkpoint whose voxel decoder gives the meshes' default cells (SDF and PBR): by default the LiTo "
        "tokenizer with its voxel decoder fine-tuned on mesh occupancy (local path or http(s) URL, downloaded once "
        "into artifacts/checkpoints). 'none': only the tokenizer's own cells, those of the Gaussians.",
    )
    parser.add_argument(
        "--sdf_mesh_conv_backend",
        type=str,
        default="auto",
        choices=list(sparse_mesh_head.CONV_BACKENDS),
        help="Without spconv (on a Mac), the 3x3x3 convs of the mesh decoder's sparse head. 'auto': FlexGEMM if it "
        "is installed, else PyTorch.",
    )
    parser.add_argument(
        "--sdf_mesh_flexicubes_device",
        type=str,
        default=None,
        help="Where FlexiCubes runs (e.g. cpu, cuda:0). Default: where the mesh decoder runs (the slot's GPU) on CUDA, "
        "and the CPU on a Mac, as torch's MPS boolean-mask indexing returns wrong rows at FlexiCubes' sizes. The CPU "
        "repeats bit for bit: 1-1.5 s at 0.3-0.6M faces with this server's one OpenMP thread.",
    )
    parser.add_argument(
        "--no_sdf_mesh_warmup",
        action="store_true",
        help="Skip the startup SDF mesh decode (the first decode on a device compiles its kernels).",
    )
    parser.add_argument(
        "--enable_pbr_mesh",
        action="store_true",
        help="Offer the page's 'PBR mesh': an O-Voxel PBR mesh of a result's tokens, decoded with TRELLIS.2-4B's "
        f"decoders (off by default). {PBR_MESH_WIP_NOTE} It downloads its head (330 MB) and TRELLIS.2's decoders "
        "(1.9 GB) once, and needs FlexGEMM: `pixi run setup_pbr_mesh` on Linux; on a Mac `pixi run setup_mtlgemm` (else "
        "it runs on MLX, about 2x slower).",
    )
    parser.add_argument(
        "--pbr_mesh_head_checkpoint_url",
        type=str,
        default=PBR_MESH_HEAD_URL,
        help="The PBR mesh's O-Voxel head (local path or http(s) URL, downloaded once into artifacts/checkpoints).",
    )
    parser.add_argument(
        "--pbr_mesh_backend",
        type=str,
        default="auto",
        choices=["auto", "torch", "mlx"],
        help="Backend of TRELLIS.2's decoders. 'auto': torch on CUDA; on a Mac torch MPS with Metal FlexGEMM if it is "
        "installed (`pixi run setup_mtlgemm`), else MLX.",
    )
    parser.add_argument(
        "--pbr_mesh_dtype",
        type=str,
        default="auto",
        choices=["auto", "float32", "float16"],
        help="Precision of TRELLIS.2's decoders. 'auto': float32 on CUDA, float16 (their released torso) on a Mac.",
    )
    parser.add_argument(
        "--no_pbr_mesh_warmup",
        action="store_true",
        help="Skip the startup PBR mesh decode (the first decode on a device compiles its kernels).",
    )
    args = parser.parse_args()
    rembg_model_name = args.rembg_model
    rembg_device = args.rembg_device
    rembg_threads = args.rembg_threads
    first_splat_format = args.first_splat_format

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)

    print("=" * 60)
    print("FLiTo - Image to 3D Generator")
    print("=" * 60)

    # The models to serve: --checkpoint_url's, or the user's pick from the menu, or the default model
    try:
        checkpoint_urls = choose_checkpoints(args)
    except ValueError as e:  # a --checkpoint_url value that names nothing
        parser.error(str(e))
    if checkpoint_urls is None:
        print("No model picked; the demo did not start.")
        sys.exit(0)

    # Where background removal runs is settled (and said, with how to get the Apple GPU) now, not on a request
    try:
        get_rembg_session()
    except RuntimeError as e:  # --rembg_device mps, but it cannot run there
        sys.exit(f"[Background removal] {e}")

    model_ids = [chr(ord("a") + i) for i in range(len(checkpoint_urls))]

    if args.device:
        if len(args.device) != len(checkpoint_urls):
            parser.error(
                f"--device given {len(args.device)} value(s) but --checkpoint_url has "
                f"{len(checkpoint_urls)}; provide exactly one device per checkpoint."
            )
        devices = [torch.device(d) for d in args.device]
    else:
        devices = [_auto_device()]
        for i in range(1, len(checkpoint_urls)):
            if torch.cuda.is_available() and torch.cuda.device_count() > i:
                devices.append(torch.device(f"cuda:{i}"))
            else:
                devices.append(devices[0])
                if devices[0].type == "cuda":  # a Mac has one GPU, which every model shares
                    print(
                        f"[Warning] No distinct CUDA device available for checkpoint {i} "
                        f"(model '{model_ids[i]}'); it will share device {devices[0]} with model "
                        f"'{model_ids[0]}' (runs concurrently but contends for the same GPU)."
                    )

    if args.multi_sampler:
        if len(args.multi_sampler) != len(checkpoint_urls):
            parser.error(
                f"--multi_sampler given {len(args.multi_sampler)} value(s) but --checkpoint_url has "
                f"{len(checkpoint_urls)}; provide exactly one entry per checkpoint ('' for a slot "
                f"that needs none)."
            )
        multi_samplers = [None if s == "" or s.lower() == "none" else s for s in args.multi_sampler]
    else:
        multi_samplers = [None] * len(checkpoint_urls)

    if args.name:
        if len(args.name) != len(checkpoint_urls):
            parser.error(
                f"--name given {len(args.name)} value(s) but --checkpoint_url has "
                f"{len(checkpoint_urls)}; provide exactly one entry per checkpoint ('' for a slot "
                f"that should fall back to the checkpoint's own config name)."
            )
        names = [n if n else None for n in args.name]
    else:
        names = [None] * len(checkpoint_urls)

    for model_id, checkpoint_url, device, multi_sampler, name in zip(
        model_ids, checkpoint_urls, devices, multi_samplers, names
    ):
        print(f"\nLoading model {model_id.upper()}...")
        model_slots[model_id] = load_model_slot(
            model_id=model_id,
            checkpoint_url=checkpoint_url,
            device=device,
            gs_decoder_backend_arg=args.gs_decoder_backend,
            dino_backend_arg=args.dino_backend,
            download_dir_root=os.path.abspath(os.path.join("artifacts", "checkpoints")),
            multi_sampler=multi_sampler,
            name=name,
        )
    if args.img_resolution:
        for slot in model_slots.values():
            if slot.cond_px != args.img_resolution:
                print(f"[Model:{slot.model_id}] --img_resolution {args.img_resolution} overrides its {slot.cond_px}")
            slot.cond_px = int(args.img_resolution)

    setup_sdf_mesh(args)
    if args.enable_pbr_mesh:
        setup_pbr_mesh(args)

    # Warmup: run full pipeline with a dummy image to trigger torch.compile for each slot.
    # Mirror the UI defaults so we compile the same inference path the user will hit first
    # (e.g. "af" checkpoints land on Mean Flow / 5 steps, not Flow Matching / 20; a
    # LiToDiTMultiTrainer checkpoint's --multi_sampler recipe wins over model.mode).
    print("\n[Warmup] Running generation with dummy image to compile the model(s)...")
    resolutions = sorted({slot.cond_px for slot in model_slots.values()})
    dummy_img = Image.fromarray(np.random.randint(0, 255, (resolutions[-1], resolutions[-1], 3), dtype=np.uint8))
    warmup_by_px = {
        px: d["rgba"]  # (r, r, 4rgba) [0, 1]
        for px, d in preprocess_image_at(dummy_img, img_resolutions=resolutions, crop=False, remove_bg=False).items()
    }
    # also exercise the rembg + foreground-estimation path so numba JIT runs before the first request
    preprocess_image(dummy_img, crop=False, remove_bg=True, img_resolution=resolutions[0], decontaminate=True)
    for slot in model_slots.values():
        for update in generate_3d_with_progress(
            slot=slot,
            sampling_steps=slot.default_sampling_steps,
            cfg_scale=slot.default_cfg_scale,
            cond_rgba=warmup_by_px[slot.cond_px],
            compress_spz=False,
            inference_mode=slot.default_inference_mode,
            ode_sampling_method=slot.default_ode_sampling_method,
        ):
            if update["type"] == "progress":
                print(f"  [Warmup:{slot.model_id}] {update.get('message', update['step'])} {update['progress']}%")
            elif update["type"] == "complete":
                print(f"  [Warmup:{slot.model_id}] Done in {update['total_time']:.1f}s")
            elif update["type"] == "error":
                print(f"  [Warmup:{slot.model_id}] Error: {update['message']}")
    print("[Warmup] Model compilation complete!\n")

    # One SDF mesh decode per mesh decoder, of a warm-up generation's tokens (the first decode compiles its kernels)
    latest = {r["model_id"]: rid for rid, r in mesh_tokens["results"].items()}
    if sdf["decoder"] is not None and not args.no_sdf_mesh_warmup:
        warmed = set()
        for mid, p in sdf["pairing"].items():
            if p["decoder_id"] is None or p["decoder_id"] in warmed or mid not in latest:
                continue
            warmed.add(p["decoder_id"])
            t0 = time.time()
            for update in decode_sdf_mesh_with_progress(result_id=latest[mid], model_id=mid):
                if update["type"] == "complete":
                    print(f"[Warmup:SDF mesh:{mid}] {update['stats']} in {time.time() - t0:.1f}s")
                elif update["type"] == "error":
                    print(f"[Warmup:SDF mesh:{mid}] Error: {update['message']}")
    # One PBR mesh decode, of the first paired slot's warm-up generation (the first decode compiles its kernels)
    if pbr["decoder"] is not None and not args.no_pbr_mesh_warmup:
        paired = [mid for mid, p in pbr["pairing"].items() if p["available"] and mid in latest]
        if paired:
            t0 = time.time()
            for update in decode_pbr_mesh_with_progress(result_id=latest[paired[0]], model_id=paired[0]):
                if update["type"] == "complete":
                    print(f"[Warmup:PBR mesh:{paired[0]}] {update['stats']} in {time.time() - t0:.1f}s")
                elif update["type"] == "error":
                    print(f"[Warmup:PBR mesh:{paired[0]}] Error: {update['message']}")

    port = int(args.port)
    print(f"\nStarting server on http://0.0.0.0:{port}")
    print("=" * 60)

    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
