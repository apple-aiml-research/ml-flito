#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Model slots: one per ``--checkpoint_url`` entry, each pinned to its own device.

Mirrors ``demos/flito/fastapi_flito_demo.py``'s slot format, extended with reserved entries for the
baselines:

    https://...ckpt | /path/model.ckpt     LiTo / FLiTo checkpoint (loaded by the FLiTo demo's
                                           `load_model_slot`)
    sam3d | sam3d_distill | sam3d_distill_ss | sam3d_distill_slat [:<checkpoint_dir>]
                                           SAM 3D Objects, the recipe of that name (which stages run
                                           the distilled sampler; see `SAM3D_VARIANTS`)
    mdt_dist[:<student_dir>]               MDT-dist student (TRELLIS pipeline with swapped flow weights)
    trellis[:<teacher_dir>]                released TRELLIS (the teacher MDT-dist distils), same runner

Import order: `prepare_imports` must run before anything imports ``lito`` when a ``mdt_dist`` /
``trellis`` slot is requested -- TRELLIS latches its sparse / attention backends into module
constants at import, and ``baselines.mdt`` is what sets them.
"""

import dataclasses
import os
import sys
import threading
import time
import typing as T

import numpy as np

import torch

from compare_demo import alignment

_REPO_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
#: Where `demos/compare/download_checkpoints.sh` puts the baselines' releases.
DEFAULT_SAM3D_CHECKPOINT_DIR = os.path.join(_REPO_ROOT, "artifacts", "compare", "sam-3d-objects", "checkpoints")
DEFAULT_MDT_TEACHER_DIR = os.path.join(_REPO_ROOT, "artifacts", "compare", "TRELLIS-image-large")
DEFAULT_MDT_STUDENT_DIR = os.path.join(_REPO_ROOT, "artifacts", "compare", "mdt-dist")

#: SAM3D slot entries = the recipe names (`baselines.sam3d.runner.SAM3D_METHODS`), which say per stage
#: whether the distilled shortcut sampler runs (stage 1 = sparse structure, stage 2 = structured latent
#: / appearance) -> default column label. Longest first, for prefix parsing.
SAM3D_VARIANTS: T.Dict[str, str] = {
    "sam3d_distill_slat": "SAM3D-distilled (appearance only)",  # original ss, distilled slat
    "sam3d_distill_ss": "SAM3D-distilled (structure only)",  # distilled ss, original slat
    "sam3d_distill": "SAM3D-distilled",  # both stages distilled
    "sam3d": "SAM3D",  # released, full CFG, both stages original
}

#: Distilled SAM3D variants and MDT-dist default to 1 step; the panel's steps box overrides it per run.
#: SAM3D-distilled is step-robust (1 vs 4 steps: silhouette IoU 0.88 on a test object). The standard
#: (undistilled) models, "sam3d" and "trellis", default to 20 steps per stage (their releases ship 25).
SAM3D_DEFAULT_STEPS = 1
STANDARD_DEFAULT_STEPS = 20
#: MDT-dist's release uses 2 steps per stage; with its CFG-interval samplers 1 step already decodes an
#: object (silhouette fit score at 1 / 2 / 4 steps on a test object: 0.62 / 0.74 / 0.81). An empty
#: occupancy grid shows as a panel error.
MDT_DEFAULT_STEPS = 1

#: Reserved entry name -> (family, variant).
_RESERVED_ENTRIES: T.Dict[str, T.Tuple[str, str]] = {
    **{name: (alignment.FAMILY_SAM3D, name) for name in SAM3D_VARIANTS},
    "mdt_dist": (alignment.FAMILY_MDT, "mdt_dist"),
    "trellis": (alignment.FAMILY_MDT, "trellis"),
}

#: TRELLIS-pipeline variant -> default column label. Both are sampled exactly as their release ships
#: them -- their own ``pipeline.json`` samplers (CFG-interval Euler, CFG strengths, interval,
#: rescale_t); only the step count is the slot's. MDT-dist's release: CFG 5 / 1 (scale 6 / 2) on t in
#: [0.5, 1], rescale_t 1, 2 / 2 steps; TRELLIS's: CFG 5 / 5 on [0.5, 1], rescale_t 3, 25 / 25 steps.
TRELLIS_VARIANTS: T.Dict[str, str] = {
    "mdt_dist": "MDT-dist",
    "trellis": "TRELLIS",
}


def _apply_release_samplers(pipeline: T.Any, release_dir: str) -> T.Dict[str, T.Any]:
    """Point a TRELLIS pipeline's sampler params at ``<release_dir>/pipeline.json``'s.

    The MDT-dist student is built from the TRELLIS release (decoders, architecture) with its two flow
    transformers' weights swapped in, so without this it would sample with TRELLIS's params.
    `baselines.mdt.runtime.MdtRunner` keeps the pipeline's own samplers, i.e. these.

    Returns:
        ``{"sparse_structure": params, "slat": params}`` as installed.

    Raises:
        ValueError: The release names a sampler class other than the one the pipeline was built with.
    """
    import json

    with open(os.path.join(release_dir, "pipeline.json")) as f:
        args = json.load(f)["args"]
    installed = {}
    for stage, attr in (("sparse_structure", "sparse_structure_sampler"), ("slat", "slat_sampler")):
        release = args[f"{stage}_sampler"]
        built = type(getattr(pipeline, attr)).__name__
        if built != release["name"]:
            raise ValueError(f"{release_dir}: {stage} sampler {release['name']!r} but the pipeline built {built!r}")
        setattr(pipeline, f"{attr}_params", dict(release["params"]))
        installed[stage] = dict(release["params"])
    return installed


#: One lock per loaded baseline pipeline: slots sharing a cached pipeline (same checkpoint + GPU)
#: must not run it concurrently (the SAM3D runner re-points its CFG strengths on every call).
_PIPELINE_LOCKS: T.Dict[str, threading.Lock] = {}


def parse_slot_entry(entry: str) -> T.Tuple[str, T.Optional[str], T.Optional[str]]:
    """``--checkpoint_url`` entry -> ``(family, variant, path)``.

    Args:
        entry:
            str, A LiTo checkpoint url / path, or a reserved name with an optional ``:<dir>``:
            one of `SAM3D_VARIANTS`, ``mdt_dist`` or ``trellis``.

    Returns:
        ``(family, variant, path)``: ``variant`` is the reserved name (None for LiTo); ``path`` is None
        for a baseline using its default directory.
    """
    for name in sorted(_RESERVED_ENTRIES, key=len, reverse=True):
        family, variant = _RESERVED_ENTRIES[name]
        if entry == name:
            return family, variant, None
        if entry.startswith(name + ":"):
            return family, variant, entry[len(name) + 1 :]
    return alignment.FAMILY_LITO, None, entry


def prepare_imports(
    families: T.Sequence[str],
    sam3d_root: str,
) -> None:
    """Put SAM 3D Objects on ``sys.path`` and fix TRELLIS's backends, before any ``lito`` import.

    Args:
        families:
            list of str, Families of every requested slot.
        sam3d_root:
            str, The ``third_party/sam-3d-objects`` checkout (``import sam3d_objects``), needed only by
            SAM3D slots.
    """
    if alignment.FAMILY_SAM3D in families and sam3d_root not in sys.path:
        sys.path.insert(0, sam3d_root)
    if alignment.FAMILY_MDT in families:
        import baselines.mdt  # noqa: F401  (sets SPARSE_BACKEND / ATTN_BACKEND; must precede trellis)


@dataclasses.dataclass
class RunParams:
    """Per-slot sampling knobs of one generate request; None falls back to the slot default."""

    steps: T.Optional[int] = None
    cfg: T.Optional[float] = None
    seed: int = 42
    inference_mode: T.Optional[str] = None  # LiTo only
    ode_sampling_method: T.Optional[str] = None  # LiTo only

    @classmethod
    def from_json(cls, d: T.Dict[str, T.Any]) -> "RunParams":
        return cls(
            steps=None if d.get("steps") in (None, "") else int(d["steps"]),
            cfg=None if d.get("cfg") in (None, "") else float(d["cfg"]),
            seed=42 if d.get("seed") in (None, "") else int(d["seed"]),  # empty box = default, like steps
            inference_mode=d.get("inference_mode") or None,
            ode_sampling_method=d.get("ode_sampling_method") or None,
        )


@dataclasses.dataclass
class CompareSlot:
    """One loaded method, pinned to ``device``.

    Attributes:
        slot_id: "a", "b", ... in ``--checkpoint_url`` order.
        family: `alignment.FAMILY_*`.
        entry: the raw ``--checkpoint_url`` entry.
        device: CUDA device everything of this slot runs on.
        display_name: column label.
        align_mode: default alignment mode for new generations.
        default_steps / default_cfg / default_inference_mode / default_ode_sampling_method: UI
            defaults (the LiTo ones come from the checkpoint, see the LiTo demo's
            `_ui_defaults_for_recipe`).
        handle: the family's loaded object -- LiTo demo `ModelSlot`, or a SAM3D / TRELLIS pipeline.
        lock: serializes this slot's GPU work (the SAM3D runner mutates its pipeline).
    """

    slot_id: str
    family: str
    entry: str
    device: torch.device
    display_name: str
    align_mode: str
    default_steps: int
    default_cfg: T.Optional[float] = None
    default_inference_mode: T.Optional[str] = None
    default_ode_sampling_method: T.Optional[str] = None
    checkpoint_name: str = ""
    iteration: T.Optional[int] = None
    multi_sampler: T.Optional[str] = None
    variant: T.Optional[str] = None  # SAM3D recipe name / "mdt_dist" / "trellis"; None for LiTo
    compile_model: bool = True  # LiTo only: False = run every sampler eagerly (see `_lito_sampler`)
    handle: T.Any = None
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    def to_json(self) -> T.Dict[str, T.Any]:
        return dict(
            slot_id=self.slot_id,
            family=self.family,
            variant=self.variant,
            display_name=self.display_name,
            checkpoint_name=self.checkpoint_name,
            iteration=self.iteration,
            multi_sampler=self.multi_sampler,
            device=str(self.device),
            align_mode=self.align_mode,
            align_modes=list(alignment.ALIGN_MODES[self.family]),
            default_steps=self.default_steps,
            default_cfg=self.default_cfg,
            default_inference_mode=self.default_inference_mode,
            default_ode_sampling_method=self.default_ode_sampling_method,
        )


# ============================================================================
# Loading
# ============================================================================


def load_slot(
    slot_id: str,
    entry: str,
    device: torch.device,
    name: T.Optional[str],
    multi_sampler: T.Optional[str],
    align_mode: T.Optional[str],
    download_dir_root: str,
    mdt_teacher_dir: str = DEFAULT_MDT_TEACHER_DIR,
    compile_model: bool = True,
) -> CompareSlot:
    """Load one slot onto ``device``.

    Args:
        slot_id:
            str, "a", "b", ...
        entry:
            str, The ``--checkpoint_url`` entry (see `parse_slot_entry`).
        device:
            torch.device, CUDA device for this slot.
        name:
            str or None, ``--name`` override for the column label.
        multi_sampler:
            str or None, LiTo only: ``--multi_sampler`` for a LiToDiTMultiTrainer checkpoint.
        align_mode:
            str or None, Baselines only: default alignment mode; None uses the family default.
        download_dir_root:
            str, Where remote LiTo / FLiTo checkpoints are cached.
        mdt_teacher_dir:
            str, TRELLIS release the MDT-dist student's pipeline is built from.
        compile_model:
            bool, LiTo only: `torch.compile` the generator (baselines are never compiled).

    Returns:
        CompareSlot, ready to `generate`.
    """
    family, variant, path = parse_slot_entry(entry)
    if align_mode is None:
        align_mode = alignment.DEFAULT_ALIGN_MODE[family]
    if align_mode not in alignment.ALIGN_MODES[family]:
        raise ValueError(f"slot {slot_id} ({family}): align mode {align_mode!r} not in {alignment.ALIGN_MODES[family]}")
    if family != alignment.FAMILY_LITO and multi_sampler is not None:
        raise ValueError(f"slot {slot_id} ({family}): --multi_sampler only applies to LiTo checkpoints")
    assert device.type == "cuda", f"the comparison demo is CUDA-only, got {device}"

    if family == alignment.FAMILY_LITO:
        import fastapi_flito_demo as lito_demo

        lito_slot = lito_demo.load_model_slot(
            model_id=slot_id,
            checkpoint_url=path,
            device=device,
            gs_decoder_backend_arg="torch",
            dino_backend_arg="torch",
            download_dir_root=download_dir_root,
            multi_sampler=multi_sampler,
            name=name,
            compile_model=compile_model,
        )
        return CompareSlot(
            slot_id=slot_id,
            family=family,
            entry=entry,
            device=device,
            display_name=lito_slot.display_name,
            align_mode=align_mode,
            default_steps=lito_slot.default_sampling_steps,
            default_cfg=lito_slot.default_cfg_scale,
            default_inference_mode=lito_slot.default_inference_mode,
            default_ode_sampling_method=lito_slot.default_ode_sampling_method,
            checkpoint_name=os.path.basename(path.rstrip("/")),
            iteration=lito_slot.iteration,
            multi_sampler=multi_sampler,
            compile_model=compile_model,
            handle=lito_slot,
        )

    if family == alignment.FAMILY_SAM3D:
        from baselines.sam3d import runner as sam3d_runner, runtime as sam3d_runtime

        if set(SAM3D_VARIANTS) != set(sam3d_runner.SAM3D_METHODS):
            raise RuntimeError(
                f"SAM3D_VARIANTS {sorted(SAM3D_VARIANTS)} != recipes {sorted(sam3d_runner.SAM3D_METHODS)}"
            )
        recipe = sam3d_runner.SAM3D_METHODS[variant]
        checkpoint_dir = path or DEFAULT_SAM3D_CHECKPOINT_DIR
        config_path = sam3d_runtime.resolve_config_path(checkpoint_dir)
        print(f"[Slot:{slot_id}] Loading SAM3D ({variant}: {recipe}) from {config_path} on {device}")
        cache_identifier = f"sam3d|{config_path}|{device.index}"  # one pipeline serves every variant
        # Load under the device so bare "cuda" defaults inside the pipeline resolve to this GPU.
        with torch.cuda.device(device):
            pipeline = sam3d_runtime.load_pipeline_cached(
                cache_identifier=cache_identifier,
                config_path=config_path,
                device_id=device.index,
            )
        # pipeline.yaml gives the MoGe depth model no `device`, so `baselines.sam3d.runtime` leaves it at
        # bare "cuda" (= cuda:0 at load time); pin it, or every call on another GPU mixes devices.
        depth_model = getattr(pipeline, "depth_model", None)
        if depth_model is not None:
            depth_model.device = device
            depth_model.model.to(device)
        display_name, checkpoint_name = SAM3D_VARIANTS[variant], os.path.basename(checkpoint_dir.rstrip("/"))
        if recipe["ss_distill"] or recipe["slat_distill"]:
            default_steps = SAM3D_DEFAULT_STEPS
        else:
            default_steps = STANDARD_DEFAULT_STEPS
    else:
        from baselines.mdt import runtime as mdt_runtime

        display_name = TRELLIS_VARIANTS[variant]
        if variant == "mdt_dist":
            # The student's two flow transformers replace the teacher's in place, so it is its own
            # pipeline (never shared with a `trellis` slot), built from the teacher release.
            student_dir = path or DEFAULT_MDT_STUDENT_DIR
            pipeline_dir, checkpoint_dir = mdt_teacher_dir, student_dir
            cache_identifier = f"student|{mdt_teacher_dir}|{student_dir}|{device.index}"
            default_steps = MDT_DEFAULT_STEPS
        else:
            student_dir = None
            pipeline_dir = checkpoint_dir = path or mdt_teacher_dir
            cache_identifier = f"teacher|{pipeline_dir}|{device.index}"
            default_steps = STANDARD_DEFAULT_STEPS
        print(f"[Slot:{slot_id}] Loading {display_name} from {checkpoint_dir} on {device}")
        with torch.cuda.device(device):
            pipeline = mdt_runtime.load_pipeline_cached(
                cache_identifier=cache_identifier,
                pipeline_dir=pipeline_dir,
                device_id=device.index,
                student_dir=student_dir,
            )
        # Both variants sample with their own release's samplers (TRELLIS: already its pipeline.json).
        release = _apply_release_samplers(pipeline, checkpoint_dir)
        print(f"[Slot:{slot_id}] {display_name} release samplers: {release}")
        checkpoint_name = os.path.basename(checkpoint_dir.rstrip("/"))

    return CompareSlot(
        slot_id=slot_id,
        family=family,
        entry=entry,
        device=device,
        display_name=name or display_name,
        align_mode=align_mode,
        default_steps=default_steps,
        checkpoint_name=checkpoint_name,
        variant=variant,
        handle=pipeline,
        lock=_PIPELINE_LOCKS.setdefault(cache_identifier, threading.Lock()),
    )


def prime_cuda_linalg(devices: T.Sequence[torch.device]) -> None:
    """Load PyTorch's lazily-loaded CUDA linalg library once, from the calling (main) thread.

    ``libtorch_cuda_linalg.so`` is loaded on the process's FIRST CUDA linalg call, and that load is
    not thread-safe: two slots making their first call at once (e.g. two SAM3D slots warming up in
    parallel -- MoGe solves on the GPU) fail with ``RuntimeError: lazy wrapper should be called at most
    once`` (``aten/src/ATen/native/cuda/LinearAlgebraStubs.cpp``). Call before any concurrent work.

    Args:
        devices:
            list of torch.device, The slots' CUDA devices (one tiny op each).
    """
    for device in dict.fromkeys(devices):
        with torch.cuda.device(device):
            torch.linalg.inv(torch.eye(3, device=device))  # (3, 3)
            torch.cuda.synchronize(device)


# ============================================================================
# Sampling
# ============================================================================


def _lito_sampler(slot: CompareSlot, name: str) -> T.Callable[..., T.Any]:
    """``slot``'s LiTo sampling method ``name``, compiled or not as the slot asks.

    ``LiToDiTTrainer.inference_sample_latent`` / ``inference_sample_latent_imf`` are decorated with
    ``@torch.compile`` in the trainer itself, so skipping the demo's ``torch.compile(model)`` alone
    still compiles them on first call. With ``compile_model=False`` this returns the undecorated
    function (``_torchdynamo_orig_callable``) bound to the model; callers already run under
    ``torch.no_grad()``, which the decorator stack would otherwise have added.
    """
    model = slot.handle.model
    if slot.compile_model:
        return getattr(model, name)
    module = getattr(model, "_orig_mod", model)
    raw = getattr(getattr(type(module), name), "_torchdynamo_orig_callable", None)
    if raw is None:  # not compiled at the source: nothing to skip
        return getattr(module, name)
    return raw.__get__(module, type(module))


def _generate_lito(
    slot: CompareSlot,
    cond_lito_rgba: torch.Tensor,
    params: RunParams,
) -> T.Dict[str, torch.Tensor]:
    """LiTo sample + gaussian decode; mirrors the CUDA branch of the FLiTo demo's
    `generate_3d_with_progress`, returning the gaussians instead of saving them.

    Args:
        slot:
            CompareSlot, a LiTo slot.
        cond_lito_rgba:
            (h, w, 4rgba) [0, 1], straight RGB, the LiTo crop.
        params:
            RunParams.

    Returns:
        This package's flat gs_dict on ``slot.device``, SH degree of the tokenizer (3).
    """
    import fastapi_flito_demo as lito_demo

    lito_slot = slot.handle
    recipe = lito_slot.sampling_recipe
    use_ema = recipe.get("use_ema")
    use_ema = True if use_ema is None else use_ema
    mode = params.inference_mode or slot.default_inference_mode
    steps = int(params.steps or slot.default_steps)
    cond_rgba = cond_lito_rgba.unsqueeze(0).unsqueeze(0)  # (b=1, q=1, h, w, 4rgba) [0, 1], rgb straight
    # LiTo's samplers take no seed argument. Seed only this device's generator: `torch.manual_seed`
    # would reseed every GPU, including slots sampling concurrently in other threads.
    torch.cuda.manual_seed(int(params.seed))
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
        if mode == "flow_matching":
            out_dict = _lito_sampler(slot, "inference_sample_latent")(
                cond_rgba=cond_rgba,
                ode_sampling_method=params.ode_sampling_method or slot.default_ode_sampling_method,
                ode_num_steps=steps,
                cfg_scale=float(params.cfg if params.cfg is not None else slot.default_cfg),
                use_ema=use_ema,
            )
        elif mode in ("meanflow", "meanflow_noema"):
            out_dict = _lito_sampler(slot, "inference_sample_latent_imf")(
                cond_rgba=cond_rgba,
                ode_num_steps=steps,
                use_ema=mode == "meanflow",
            )
        else:
            raise NotImplementedError(mode)

    st_model = lito_slot.st_model
    if recipe.get("init_coord_src") is not None:
        init_coord_src = recipe["init_coord_src"]
    elif st_model.voxel_decoder is not None:
        init_coord_src = "voxel_decoder"
    else:
        init_coord_src = "sample_xyz"
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=True):
        gs_dicts = st_model.inference_estimate_gaussians(
            fpoint_latent=out_dict["unnormalized_latent"],  # (b, nl, dl)
            latent_coord=out_dict["latent_coord"],  # (b, nl, 3) or None
            init_coord_src=init_coord_src,
            steps_for_sample_xyz=50,
            attn_backend=lito_demo.attn_backend,
        )
    return alignment.flatten_lito_gs_dict(gs_dicts[0])


def generate(
    slot: CompareSlot,
    cond_full_rgba: np.ndarray,
    cond_lito_rgba: torch.Tensor,
    params: RunParams,
) -> T.Dict[str, T.Any]:
    """Run one slot on one upload.

    Args:
        slot:
            CompareSlot.
        cond_full_rgba:
            (h, w, 4rgba) uint8, straight RGB + mask as alpha, upload resolution (SAM3D / MDT input;
            both crop to the mask themselves).
        cond_lito_rgba:
            (r, r, 4rgba) [0, 1], straight RGB, the LiTo crop.
        params:
            RunParams.

    Returns:
        ``{"family", "gs_dict"}`` for LiTo (already in the world frame, on ``slot.device``), or
        ``{"family", "raw"}`` for a baseline (`alignment.raw_to_cpu` output), plus ``"time"`` and
        the resolved ``"params"``.
    """
    steps = int(params.steps or slot.default_steps)
    resolved = dict(steps=steps, seed=int(params.seed))
    t0 = time.time()
    with slot.lock, torch.cuda.device(slot.device):
        if slot.family == alignment.FAMILY_LITO:
            resolved.update(
                inference_mode=params.inference_mode or slot.default_inference_mode,
                ode_sampling_method=params.ode_sampling_method or slot.default_ode_sampling_method,
                cfg=params.cfg if params.cfg is not None else slot.default_cfg,
            )
            result: T.Dict[str, T.Any] = {"gs_dict": _generate_lito(slot, cond_lito_rgba, params)}
        elif slot.family == alignment.FAMILY_SAM3D:
            from baselines.sam3d import runner as sam3d_runner

            # The recipe of this slot's name: per stage, distilled shortcut sampler (CFG 0) or the
            # original generator at the checkpoint's own CFG (restored every call). Both stages at `steps`.
            runner = sam3d_runner.Sam3dRunner(
                slot.handle,
                **sam3d_runner.SAM3D_METHODS[slot.variant],
                ss_num_steps=steps,
                slat_num_steps=steps,
            )
            result = {"raw": alignment.raw_to_cpu(slot.family, runner(cond_full_rgba, seed=int(params.seed)))}
        else:
            from baselines.mdt import runtime as mdt_runtime

            # The pipeline's own samplers, which `_apply_release_samplers` set to this variant's release.
            # `steps` for both stages.
            runner = mdt_runtime.MdtRunner(slot.handle, num_steps=steps)
            result = {"raw": alignment.raw_to_cpu(slot.family, runner(cond_full_rgba, seed=int(params.seed)))}
        torch.cuda.synchronize(slot.device)
    result.update(family=slot.family, time=time.time() - t0, params=resolved)
    return result
