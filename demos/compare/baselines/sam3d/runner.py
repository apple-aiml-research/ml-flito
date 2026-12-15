#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Sample SAM 3D Objects with per-stage control: which stages run the distilled sampler, and how many
steps each takes."""

import typing as T

import numpy as np

import torch

# Importing `runtime` runs `runtime.bootstrap()`, which must happen before anything pulls in
# `sam3d_objects` (it picks the attention / sparse backends and skips the package's non-public `init`
# module). Nothing here imports `sam3d_objects` itself.
from baselines.sam3d import runtime  # noqa: F401

#: The generator configurations the demo offers. Stage 1 is the SPARSE STRUCTURE (geometry /
#: occupancy); stage 2 is the STRUCTURED LATENT that decodes to the gaussians (appearance, plus the
#: within-voxel gaussian placement -- which is why "texture" would be the wrong word for it).
#:
#: A distilled stage runs the shortcut sampler at CFG strength 0, which ALSO makes the sampler skip its
#: unconditional forward(s) entirely (`is_cond` in
#: ``sam3d_objects.model.backbone.generator.classifier_free_guidance``), so it is cheaper PER STEP as
#: well as needing fewer steps: stage 1 goes ~3 forwards -> 1 (the pointmap pipeline's stage 1 is a
#: three-branch CFG) and stage 2 goes 2 -> 1. A non-distilled stage keeps the checkpoint's own
#: strength -- 7 for stage 1 and 1 for stage 2 in the released checkpoint, i.e. guidance scales
#: w = 1 + strength of 8 and 2.
SAM3D_METHODS: T.Dict[str, T.Dict[str, bool]] = {
    "sam3d": dict(ss_distill=False, slat_distill=False),  # released, full CFG
    "sam3d_distill": dict(ss_distill=True, slat_distill=True),  # both stages distilled
    "sam3d_distill_ss": dict(ss_distill=True, slat_distill=False),  # geometry only
    "sam3d_distill_slat": dict(ss_distill=False, slat_distill=True),  # appearance only
}

#: Attribute the checkpoint's own CFG strengths are cached under, on the pipeline object. See
#: `_pristine_cfg`.
_PRISTINE_CFG_ATTR = "_sam3d_pristine_cfg"


def _pristine_cfg(pipeline) -> T.Dict[str, float]:
    """The pipeline's CFG strengths as the checkpoint's yaml left them, captured once.

    `Sam3dRunner` overrides these by ASSIGNING to the pipeline, and the pipeline is cached per process
    and shared by every slot that loads the same checkpoint on the same GPU. Without a pristine copy,
    one call that passed an explicit strength would leak it into a later call that passed none --
    which reads as "the checkpoint's own value" and is not. So the runner always assigns both, taking
    the value from here when it has nothing of its own.

    Stored on the pipeline rather than in a module dict so it cannot outlive the object it describes.

    Args:
        pipeline:
            An instantiated SAM3D inference pipeline.

    Returns:
        ``{ss_cfg_strength, ss_cfg_strength_pm, slat_cfg_strength}`` as floats.
    """
    cached = getattr(pipeline, _PRISTINE_CFG_ATTR, None)
    if cached is None:
        cached = dict(
            ss_cfg_strength=float(pipeline.ss_cfg_strength),
            ss_cfg_strength_pm=float(pipeline.ss_cfg_strength_pm),
            slat_cfg_strength=float(pipeline.slat_cfg_strength),
        )
        setattr(pipeline, _PRISTINE_CFG_ATTR, cached)
    return cached


class Sam3dRunner:
    """Turns ``(rgba image, seed)`` into SAM3D's raw output, with per-stage control.

    * **The two stages distill independently** (`SAM3D_METHODS`): ``use_stage{1,2}_distillation``
      are separate ``pipeline.run`` kwargs.
    * **The step counts are resolved to ints HERE and passed on every call.** Upstream's
      `sample_sparse_structure` / `sample_slat` restore ``inference_steps`` outside any ``finally``
      and guard the override with a FALSY ``if inference_steps:`` -- so one raising sample leaves the
      mutated count behind, and a later call passing ``None`` silently inherits it. Passing an
      explicit int every time makes that unreachable. ``0`` is rejected for the same reason: it is
      falsy and would be ignored rather than honoured.
    * **The CFG strengths are per stage**, restored from `_pristine_cfg` when not overridden.

    NOT THREAD-SAFE, and cannot be made so: `sample_sparse_structure` configures the SHARED, cached
    generator by mutating ``no_shortcut`` / ``reverse_fn.strength`` / ``inference_steps`` immediately
    before sampling. Two concurrent calls with different modes or step counts race and produce a
    silent mix, so callers sharing a pipeline must serialize (the demo holds one lock per pipeline).

    Args:
        pipeline:
            An instantiated SAM3D inference pipeline (see `runtime.load_pipeline_cached`).
        ss_distill / slat_distill:
            bool, Whether each stage uses its distilled shortcut sampler.
        ss_num_steps / slat_num_steps:
            int or None, Sampling steps per stage. None resolves to the generator's own
            ``inference_steps`` (25 on the released checkpoint) at construction time, so the value
            that reaches `pipeline.run` is always an int.
        ss_cfg_strength / slat_cfg_strength:
            float or None, Override the checkpoint's CFG EXCESS for that stage (guidance scale
            ``w = 1 + strength``). None keeps the checkpoint's own. Ignored for a distilled stage,
            where SAM3D forces 0.

    Raises:
        ValueError: If a step count is not a positive int.
    """

    def __init__(
        self,
        pipeline,
        ss_distill: bool = False,
        slat_distill: bool = False,
        ss_num_steps: T.Optional[int] = None,
        slat_num_steps: T.Optional[int] = None,
        ss_cfg_strength: T.Optional[float] = None,
        slat_cfg_strength: T.Optional[float] = None,
    ):
        self.pipeline = pipeline
        self.ss_distill = bool(ss_distill)
        self.slat_distill = bool(slat_distill)
        self.ss_cfg_strength = ss_cfg_strength
        self.slat_cfg_strength = slat_cfg_strength
        self.is_pointmap_pipeline = bool(getattr(pipeline, "is_pointmap_pipeline", False))

        # Resolved once, here, from the generators themselves -- never left as None. See the class
        # docstring for why an int has to reach `pipeline.run` on every call.
        self.ss_num_steps = self._resolve_steps(ss_num_steps, pipeline.models["ss_generator"], "ss_num_steps")
        self.slat_num_steps = self._resolve_steps(slat_num_steps, pipeline.models["slat_generator"], "slat_num_steps")

        # Captured before the first override, so a later call with no override restores rather than
        # inherits.
        _pristine_cfg(pipeline)

    @staticmethod
    def _resolve_steps(requested: T.Optional[int], generator, name: str) -> int:
        """``requested``, or the generator's own ``inference_steps`` when it is None.

        Args:
            requested: int or None, The requested count for this stage.
            generator: The stage's generator, read for its default step count.
            name: str, The argument name, for the error message.

        Returns:
            A positive int.

        Raises:
            ValueError: If ``requested`` is not a positive int, or the fallback is unusable.
        """
        steps = int(generator.inference_steps) if requested is None else int(requested)
        if steps <= 0:
            raise ValueError(
                f"{name}={requested!r} resolved to {steps} steps. Upstream guards its override with a "
                f"falsy `if inference_steps:`, so a non-positive count is silently IGNORED rather than "
                f"honoured -- it must be rejected here instead."
            )
        return steps

    def _apply_cfg(self) -> None:
        """Point the pipeline's CFG strengths at this runner's, restoring the rest.

        Assigns all three unconditionally (from `_pristine_cfg` where this runner has no opinion)
        rather than only the overridden ones, so nothing leaks between two runners sharing one cached
        pipeline. `sample_sparse_structure` / `sample_slat` re-read these attributes on every call in
        their non-distilled branch, so assigning here is enough.
        """
        pristine = _pristine_cfg(self.pipeline)
        self.pipeline.ss_cfg_strength = (
            pristine["ss_cfg_strength"] if self.ss_cfg_strength is None else float(self.ss_cfg_strength)
        )
        self.pipeline.ss_cfg_strength_pm = pristine["ss_cfg_strength_pm"]
        self.pipeline.slat_cfg_strength = (
            pristine["slat_cfg_strength"] if self.slat_cfg_strength is None else float(self.slat_cfg_strength)
        )

    @torch.no_grad()
    def __call__(
        self,
        rgba_uint8: np.ndarray,  # (h, w, 4rgba) uint8
        seed: int,
    ) -> T.Dict[str, T.Any]:
        """Run SAM3D on one masked image and return its raw output dict.

        No outer autocast, deliberately: SAM3D autocasts internally at its own ``self.dtype`` (float16
        in the released yaml), and wrapping it would run a configuration its authors did not ship.

        Args:
            rgba_uint8:
                (h, w, 4rgba) uint8, Straight RGB with the object mask as alpha.
            seed:
                int, Sampling seed.

        Returns:
            The pipeline's output, which carries ``gaussian`` plus the predicted ``rotation`` /
            ``translation`` / ``scale``.

        Raises:
            RuntimeError: If the pipeline returned no gaussians.
        """
        assert rgba_uint8.ndim == 3 and rgba_uint8.shape[-1] == 4 and rgba_uint8.dtype == np.uint8, (
            f"{rgba_uint8.shape=} {rgba_uint8.dtype=}"
        )
        self._apply_cfg()

        run_kwargs: T.Dict[str, T.Any] = dict(
            image=rgba_uint8,
            mask=None,  # the mask already lives in the alpha channel
            seed=int(seed),
            stage1_only=False,
            with_mesh_postprocess=False,
            with_texture_baking=False,
            use_vertex_color=True,
            stage1_inference_steps=self.ss_num_steps,
            stage2_inference_steps=self.slat_num_steps,
            use_stage1_distillation=self.ss_distill,
            use_stage2_distillation=self.slat_distill,
            decode_formats=["gaussian"],
        )
        if self.is_pointmap_pipeline:
            # Layout post-optimization re-fits the predicted pose against the estimated scene pointmap.
            # The demo re-solves placement itself (`baselines.sam3d.align`), so keep it off rather than
            # run a second, differently-conditioned fit underneath ours.
            run_kwargs["with_layout_postprocess"] = False

        out = self.pipeline.run(**run_kwargs)
        if not out.get("gaussian"):
            raise RuntimeError("SAM3D returned no gaussians")
        return out
