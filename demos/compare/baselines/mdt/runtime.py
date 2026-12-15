#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Load + sample TRELLIS and MDT-dist.

MDT-dist distills TRELLIS's two flow transformers without touching their architecture, so one
pipeline definition serves both methods and they differ only in

* which weights the two ``*_flow_model`` entries hold, and
* the sampler PARAMS their releases ship: TRELLIS-image-large's ``pipeline.json`` samples 25 steps per
  stage at CFG strength 5.0 on the ``[0.5, 1]`` interval with ``rescale_t`` 3.0; MDT-dist's samples 2
  steps per stage, CFG strength 5.0 (stage 1) / 1.0 (stage 2) on the same interval, ``rescale_t`` 1.0.
  Same sampler class (`FlowEulerGuidanceIntervalSampler`).

The pipeline is always built from the TRELLIS release; `load_student_weights` swaps MDT-dist's flow
weights in, and the demo installs the release's sampler params (`compare_demo.slots`).
"""

import glob
import os
import re
import threading
import types
import typing as T

import numpy as np
from PIL import Image

import torch

import baselines.mdt  # noqa: F401  (sets the sparse / attention backends before trellis loads)
import lito.integrations.trellis  # noqa: F401  (puts third_party/TRELLIS on sys.path)

# isort: off
from trellis.pipelines import TrellisImageTo3DPipeline  # noqa: E402  (needs the two imports above, in order)

# isort: on

# The two models MDT-dist replaces, and the substrings that identify each one's file in a released
# checkpoint directory.
STUDENT_MODEL_KEYS: T.Dict[str, T.Tuple[str, ...]] = {
    "sparse_structure_flow_model": ("ss_flow", "sparse_structure_flow", "stage1"),
    "slat_flow_model": ("slat_flow", "structured_latent_flow", "stage2"),
}

# Models the demo never calls. Dropped before the pipeline moves to the GPU, so their weights never
# reach VRAM.
UNUSED_MODEL_KEYS = ("slat_decoder_rf", "slat_encoder", "sparse_structure_encoder")


def resolve_pipeline_dir(path: str) -> str:
    """``path`` if it holds a ``pipeline.json``, else raise with an actionable message."""
    if os.path.isfile(os.path.join(path, "pipeline.json")):
        return path
    raise FileNotFoundError(
        f"no pipeline.json under {path!r}. Download the checkpoints first (demos/compare/README.md, 'Checkpoints')."
    )


def _step_of(filename: str) -> int:
    """Training step embedded in a TRELLIS trainer checkpoint name (-1 when absent)."""
    match = re.search(r"step0*(\d+)", os.path.basename(filename))
    return int(match.group(1)) if match else -1


def find_student_checkpoint(student_dir: str, model_key: str, prefer_ema: bool = True) -> str:
    """Pick the file in ``student_dir`` holding MDT-dist's weights for ``model_key``.

    MDT-dist releases the distilled weights for TRELLIS's two flow transformers; the layout of that
    release is not fixed, so both shapes are accepted:

    * TRELLIS's own ``<name>.json`` + ``<name>.safetensors`` pair (loadable by
      ``trellis.models.from_pretrained``), or
    * the raw ``<name>[_ema<rate>]_step<N>.pt`` state dicts its ``BasicTrainer.save`` writes
      (``third_party/TRELLIS/trellis/trainers/basic.py``).

    Among the candidates, EMA weights win over raw ones (the config trains with ``ema_rate: [0.9999]``,
    which is what a released checkpoint is expected to be) and the latest step wins over earlier ones.

    Args:
        student_dir: str, Directory holding the release (searched one level deep too).
        model_key: str, Key into `STUDENT_MODEL_KEYS`.
        prefer_ema: bool, Rank ``*_ema*`` files above non-EMA ones.

    Returns:
        Path to a ``.safetensors`` or ``.pt``.

    Raises:
        FileNotFoundError: When nothing in ``student_dir`` matches.
    """
    tags = STUDENT_MODEL_KEYS[model_key]
    candidates: T.List[str] = []
    for pattern in ("*.safetensors", "*.pt", "*/*.safetensors", "*/*.pt"):
        candidates.extend(glob.glob(os.path.join(student_dir, pattern)))
    matched = [p for p in candidates if any(tag in os.path.basename(p).lower() for tag in tags)]
    if not matched:
        raise FileNotFoundError(
            f"no MDT-dist checkpoint for {model_key!r} under {student_dir!r} "
            f"(looked for files whose name contains any of {tags}). Files present: "
            f"{sorted(os.path.basename(p) for p in candidates)[:20]}"
        )
    matched.sort(key=lambda p: (prefer_ema and "ema" in os.path.basename(p).lower(), _step_of(p)), reverse=True)
    return matched[0]


def _unwrap_state_dict(obj: T.Any) -> T.Dict[str, torch.Tensor]:
    """Get the tensor state dict out of a ``torch.load``ed trainer checkpoint.

    TRELLIS's trainer saves a bare state dict per model, but distillation forks commonly wrap it
    (``{"denoiser": ...}``, ``{"model": ...}``, ``{"state_dict": ...}``), so unwrap one level when the
    top level is not itself tensors.
    """
    if isinstance(obj, dict) and obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
        return obj
    if isinstance(obj, dict):
        for key in ("denoiser", "model", "state_dict", "ema", "module"):
            if key in obj:
                return _unwrap_state_dict(obj[key])
    raise ValueError(
        f"cannot find a state dict in a checkpoint with keys {list(obj)[:10] if isinstance(obj, dict) else type(obj)}"
    )


def load_student_weights(
    pipeline: TrellisImageTo3DPipeline,
    student_dir: str,
    overrides: T.Optional[T.Dict[str, str]] = None,
) -> T.Dict[str, str]:
    """Replace the pipeline's two flow transformers with MDT-dist's distilled weights.

    The student keeps the teacher's architecture, so the modules the teacher pipeline already built are
    reused and only their parameters are overwritten -- which also means a shape mismatch (i.e. a
    checkpoint that is *not* a distilled TRELLIS flow model) is a hard error rather than a silently
    half-loaded model.

    Also records, as ``pipeline.student_weight_delta``, what fraction of each model's weights the swap
    actually changed, measured in the MODULE's dtypes. That is the number that matters, not the
    checkpoint's: the release is fp32 but the modules are mostly fp16, and the distillation moved the
    weights by only ~1e-3 relative -- about one fp16 step -- so the cast could in principle round most
    of it away. Measured on the release: 65% (stage 1) and 51% (stage 2) of the weights differ from the
    teacher after the cast. A value near zero would mean the "student" samples as the teacher.

    Args:
        pipeline: An instantiated `TrellisImageTo3DPipeline`, still on the CPU.
        student_dir: str, Directory holding the release.
        overrides: dict or None, Explicit ``{model_key: path}``, bypassing `find_student_checkpoint`.

    Returns:
        ``{model_key: resolved path}``.
    """
    overrides = overrides or {}
    resolved: T.Dict[str, str] = {}
    delta: T.Dict[str, T.Dict[str, T.Any]] = {}
    for model_key in STUDENT_MODEL_KEYS:
        path = overrides.get(model_key) or find_student_checkpoint(student_dir, model_key)
        module = pipeline.models[model_key]
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file

            state_dict = load_file(path)
        else:
            state_dict = _unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=False))
        current = module.state_dict()  # references into the module, not copies
        changed = total = 0
        for key, incoming in state_dict.items():
            if key in current and current[key].shape == incoming.shape:
                changed += int((incoming.to(current[key].dtype) != current[key]).sum())
                total += current[key].numel()
        # The modules are fp16 (``use_fp16: true``); load_state_dict casts fp32 masters down.
        missing, unexpected = module.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"{model_key}: {path} is not a distilled TRELLIS {type(module).__name__} "
                f"({len(missing)} missing / {len(unexpected)} unexpected keys; "
                f"e.g. missing={missing[:3]} unexpected={unexpected[:3]})"
            )
        resolved[model_key] = path
        delta[model_key] = dict(changed_fraction=changed / max(total, 1), numel=total)
        print(f"[mdt] {model_key} <- {path} ({changed / max(total, 1):.1%} of weights changed)")
    pipeline.student_weight_delta = delta
    return resolved


def xformers_runs_fp32(device: torch.device) -> bool:
    """Whether xFormers' ``memory_efficient_attention`` has a float32 kernel on ``device``.

    Probed with a tiny call rather than looked up by GPU name. xFormers 0.0.33's only float32 forward
    (``cutlassF``) stops at compute capability 9.0, so on a B200 (10.0) the call raises.

    Args:
        device:
            torch.device, The GPU the pipeline runs on.

    Returns:
        True when the float32 call runs, or when xFormers is not installed (DINOv2 then never calls it).
    """
    try:
        from xformers.ops import memory_efficient_attention
    except ImportError:
        return True
    q = torch.zeros(1, 1, 1, 64, device=device)  # (b, n, heads, d)
    try:
        memory_efficient_attention(q, q, q)
    except NotImplementedError:
        return False
    return True


def _dinov2_attention_without_xformers(self, x: torch.Tensor, attn_bias=None) -> torch.Tensor:
    """DINOv2's ``MemEffAttention.forward`` as DINOv2 runs it when xFormers is absent.

    Args:
        x:
            (b, n, d), Tokens.
        attn_bias:
            Passed only for nested-tensor inputs, which need xFormers. TRELLIS never passes one.

    Returns:
        (b, n, d), The parent ``Attention.forward``: torch ``scaled_dot_product_attention``.
    """
    if attn_bias is not None:
        raise AssertionError("xFormers is required for using nested tensors")
    return super(type(self), self).forward(x)


def use_torch_attention(dinov2: torch.nn.Module) -> int:
    """Run one DINOv2 model's attention through PyTorch instead of xFormers.

    TRELLIS runs its DINOv2 conditioning encoder in float32, and DINOv2's torch.hub code calls xFormers
    whenever xFormers imports. Where xFormers has no float32 kernel (`xformers_runs_fp32`), every
    TRELLIS / MDT-dist generation fails. This switches the model's ``MemEffAttention`` blocks to the path
    DINOv2 itself takes without xFormers: the same weights and math, PyTorch's attention kernel. Only
    this model changes. The LiTo and SAM3D slots keep xFormers: they run their DINOv2s under bf16 / fp16
    autocast, which xFormers supports.

    Args:
        dinov2:
            torch.nn.Module, A torch.hub DINOv2 (``pipeline.models["image_cond_model"]``).

    Returns:
        The number of attention blocks switched.
    """
    count = 0
    for module in dinov2.modules():
        if type(module).__name__ == "MemEffAttention":
            module.forward = types.MethodType(_dinov2_attention_without_xformers, module)
            count += 1
    return count


def _load_pipeline(
    pipeline_dir: str,
    device_id: int,
    student_dir: T.Optional[str] = None,
    student_overrides: T.Optional[T.Dict[str, str]] = None,
) -> TrellisImageTo3DPipeline:
    """Build the TRELLIS image-to-3D pipeline, optionally with MDT-dist's student weights.

    Args:
        pipeline_dir: str, Directory holding ``pipeline.json`` + ``ckpts/`` (the TRELLIS release).
        device_id: int, CUDA ordinal to pin the pipeline to.
        student_dir: str or None, MDT-dist's release; its two flow models replace TRELLIS's after
            construction.
        student_overrides: dict or None, Explicit per-model checkpoint paths (see
            `load_student_weights`).

    Returns:
        The pipeline, on ``cuda:device_id``, in eval mode.
    """
    pipeline_dir = resolve_pipeline_dir(pipeline_dir)
    print(f"[mdt] loading TrellisImageTo3DPipeline from {pipeline_dir} onto cuda:{device_id}")
    pipeline = TrellisImageTo3DPipeline.from_pretrained(pipeline_dir)

    for key in UNUSED_MODEL_KEYS:
        pipeline.models.pop(key, None)

    pipeline.student_weight_delta = {}
    student_info: T.Dict[str, str] = {}
    if student_dir is not None:
        student_info = load_student_weights(pipeline, student_dir, student_overrides)

    device = torch.device(f"cuda:{device_id}")
    pipeline.to(device)
    for model in pipeline.models.values():
        model.eval()
    if not xformers_runs_fp32(device):
        count = use_torch_attention(pipeline.models["image_cond_model"])
        print(
            f"[mdt] xFormers has no float32 attention on {torch.cuda.get_device_name(device)}: "
            f"TRELLIS's float32 DINOv2 uses PyTorch attention ({count} blocks)"
        )
    pipeline.student_checkpoints = student_info
    pipeline.pipeline_dir = pipeline_dir
    return pipeline


# Loading is slow, so one pipeline per (release, GPU) serves every slot that asks for it. TRELLIS and
# MDT-dist are cached separately (they are ~2.3 GB of flow weights apart) rather than hot-swapping
# weights per call, so slots can interleave methods without any risk of a stale swap.
_PIPELINE_CACHE: T.Dict[str, TrellisImageTo3DPipeline] = {}
_PIPELINE_CACHE_LOCK = threading.Lock()


def load_pipeline_cached(cache_identifier: str, **kwargs) -> TrellisImageTo3DPipeline:
    """`_load_pipeline`, memoized per process on ``cache_identifier``."""
    with _PIPELINE_CACHE_LOCK:
        if cache_identifier not in _PIPELINE_CACHE:
            _PIPELINE_CACHE[cache_identifier] = _load_pipeline(**kwargs)
        return _PIPELINE_CACHE[cache_identifier]


class MdtRunner:
    """Turn ``(conditioning RGBA, seed)`` into TRELLIS gaussians with the pipeline's own samplers.

    The returned dict is shaped like SAM3D's (``{"gaussian": [Gaussian]}``) so
    `baselines.mdt.align_trellis` and `baselines.sam3d.align` can share code.

    Args:
        pipeline: An instantiated pipeline (see `load_pipeline_cached`), with the sampler params of the
            release it samples as (the demo sets them from that release's ``pipeline.json``).
        num_steps: int or None, Steps for *both* stages; ``None`` keeps the sampler params' own.
        stage1_num_steps / stage2_num_steps: int or None, Per-stage overrides, winning over
            ``num_steps``.
        cfg_scale: float or None, Overrides both stages' CFG strength.
        rescale_t: float or None, Overrides both stages' timestep rescaling.
    """

    def __init__(
        self,
        pipeline: TrellisImageTo3DPipeline,
        num_steps: T.Optional[int] = None,
        stage1_num_steps: T.Optional[int] = None,
        stage2_num_steps: T.Optional[int] = None,
        cfg_scale: T.Optional[float] = None,
        rescale_t: T.Optional[float] = None,
    ):
        self.pipeline = pipeline
        self.stage1_num_steps = stage1_num_steps if stage1_num_steps is not None else num_steps
        self.stage2_num_steps = stage2_num_steps if stage2_num_steps is not None else num_steps
        self.cfg_scale = cfg_scale
        self.rescale_t = rescale_t

    def _stage_params(self, num_steps: T.Optional[int]) -> T.Dict[str, T.Any]:
        """Per-call sampler overrides, merged over the pipeline's own params."""
        params: T.Dict[str, T.Any] = {}
        if num_steps is not None:
            params["steps"] = int(num_steps)
        if self.cfg_scale is not None:
            params["cfg_strength"] = float(self.cfg_scale)
        if self.rescale_t is not None:
            params["rescale_t"] = float(self.rescale_t)
        return params

    @torch.no_grad()
    def __call__(self, rgba_uint8: np.ndarray, seed: int) -> T.Dict[str, T.Any]:
        """Generate one object from a masked RGBA image.

        Inlines ``TrellisImageTo3DPipeline.run`` rather than calling it, for one reason: a few-step
        sampler can decode an **empty** sparse structure (no voxel over the occupancy threshold), and
        the pipeline then dies inside ``sp.SparseTensor`` with a ``max(): Expected reduction dim...``
        that says nothing about what went wrong. The stage boundary is also where the voxel count is
        available.

        Args:
            rgba_uint8: (h, w, 4rgba) uint8, Straight (non-premultiplied) RGB + alpha -- the
                conditioning view and nothing else. TRELLIS crops it to the alpha bbox and resizes to
                518x518 itself, exactly as it does on user images.
            seed: int, Sampling seed.

        Returns:
            ``{"gaussian": [Gaussian], "num_voxels": int}``; the gaussians are in TRELLIS's canonical
            [-0.5, 0.5]^3 frame.
        """
        assert rgba_uint8.ndim == 3 and rgba_uint8.shape[-1] == 4 and rgba_uint8.dtype == np.uint8, (
            f"{rgba_uint8.shape=} {rgba_uint8.dtype=}"
        )
        if bool((rgba_uint8[..., 3] == 255).all()):
            # preprocess_image would fall back to rembg (a download + a segmentation the demo does
            # not need) for a fully opaque image.
            raise ValueError("the conditioning image has no transparent background; its alpha mask is required")

        pipeline = self.pipeline
        image = pipeline.preprocess_image(Image.fromarray(rgba_uint8, mode="RGBA"))
        cond = pipeline.get_cond([image])
        torch.manual_seed(int(seed))

        coords = pipeline.sample_sparse_structure(cond, 1, self._stage_params(self.stage1_num_steps))
        num_voxels = int(coords.shape[0])
        if num_voxels == 0:
            raise RuntimeError(
                "the sparse-structure stage decoded an empty occupancy grid (stage-1 steps="
                f"{self._stage_params(self.stage1_num_steps).get('steps', 'default')}): the sampler "
                "produced nothing above the decoder's threshold, so there is no object to texture."
            )

        slat = pipeline.sample_slat(cond, coords, self._stage_params(self.stage2_num_steps))
        out = pipeline.decode_slat(slat, ["gaussian"])
        if not out.get("gaussian"):
            raise RuntimeError("TRELLIS returned no gaussians")
        out["num_voxels"] = num_voxels
        return out
