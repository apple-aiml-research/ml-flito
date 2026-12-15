#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Negative image-image similarity in a contrastive embedding space (CLIP / SigLIP), as a single
# frozen-judge nn.Module.
#
# WHY THIS LOSS EXISTS. In single-image -> 3D, the generator sees ONE view, so the unseen regions
# of the object (the back) have no usable ground truth. Supervising them against whatever back
# side the dataset happened to render punishes *plausible* deviation, and the minimizer of that is
# the conditional mean -- blurry backs. A contrastive image embedding scores "this still depicts
# the same object" WITHOUT demanding pixel identity, so its low dimensionality is the feature, not
# a limitation.
#
# WHAT THE SIGNAL ACTUALLY IS, measured:
#   * The same-object-vs-different-object gap is ~0.14-0.23 raw, Cohen's d ~3.1.
#   * The two distributions OVERLAP, so this is a batch-averaged training signal and never a sharp
#     per-sample reward. A flat curve on run 1 is not by itself evidence of a bug.
#   * The similarity vs viewing-angle curve is nearly FLAT and non-monotonic (range 0.06 over the
#     whole sphere, and the back scores higher than the side). So this measures "same object",
#     weakly, with viewpoint as a second-order effect -- not "how far around have we gone".
#   * Absolute levels are meaningless; only differences are. Set ``margin`` by measurement and the
#     phase ``weight`` by ``grad_x1_norm``, never by eye.
#
# TWO PAIRINGS, one encoder. The above describes ``pairing="cross_view"``, the default and the
# reason the class was written. ``pairing="same_view"`` compares the render against the ground
# truth AT THE SAME POSE instead -- a semantic reconstruction term (the published CLIP-I metric)
# rather than a viewpoint-invariant identity one, over views that DO have ground truth. Read the
# flat-angle-curve bullet above before reaching for it: because similarity barely moves with
# viewing angle, the same-pose score sits close to the mismatched-pose score, which is exactly what
# the ``similarity_cross_view`` diagnostic measures. See ``PAIRINGS``.
#
# This is layer 1 of the framework's three-layer loss shape (documentation/reward-loss-design.md §1): it
# sees TENSORS ONLY -- no ctx, no trainer, no gs_dicts, no batch. Everything that knows about
# rollouts and cameras is the adapter in multi/loss_types.py. Sibling of fd_loss.py.

import typing as T

import torch
from torch import nn

from lito.models.feature_encoders import build_feature_encoder

#: Supported background compositing modes. ``random_*`` draw ONE value per SAMPLE, shared by that
#: sample's reference and scored views -- see ``_draw_background``.
BG_MODES: T.Tuple[str, ...] = ("black", "white", "gray", "random_gray", "random_rgb")

#: How the per-view scores collapse to one number per sample. NAMED BY MEANING, not by arithmetic
#: (``min`` / ``max``), and that is the whole point: this judge and ``HPSv3Loss`` reduce a per-view
#: SCORE while ``PairedHPSv3Loss`` reduces a per-view LOSS, so ``min`` would select the worst view in
#: one and the BEST view in another under the same config key, in the same phase. The metrics already
#: spoke this vocabulary (``similarity_worst_view``) while the knob did not.
#:
#: Duplicated in ``hpsv3_loss.py`` and, as a literal, in ``trainers/multi/spec.py``'s validator (which
#: must stay torch-free). Unlike ``BG_MODES``, whose right value genuinely differs per judge, this
#: vocabulary MUST be identical across all three -- so a divergence is caught twice: by the assert in
#: each ``forward`` and by ``_validate_references`` at startup.
VIEW_REDUCTIONS: T.Tuple[str, ...] = ("mean", "worst_view", "best_view")

#: Pre-rename spellings, still accepted so an existing config or script keeps working. Silent rather
#: than deprecated: on a judge that reduces a SCORE, ``min`` is unambiguous (a lower score IS the
#: worse view), so this is a spelling difference and not a semantic one -- there is nothing to migrate
#: away from and nothing to warn about.
#:
#: ``PairedHPSv3Loss`` deliberately has NO alias. It reduces a per-view LOSS, so ``min`` there would
#: select the BEST view -- the exact trap the rename closes -- and being new, it has no existing
#: config to stay compatible with. ``trainers/multi/spec.py`` mirrors that split by keying its alias
#: map on the loss type.
VIEW_REDUCTION_ALIASES: T.Mapping[str, str] = {"min": "worst_view"}

#: Which reference view each scored view is compared against. NAMED BY MEANING, following the same
#: discipline as ``VIEW_REDUCTIONS`` -- and here it matters more, because these are two different
#: QUESTIONS rather than two reductions of one quantity, and they want OPPOSITE things of their two
#: view sets:
#:
#:   ``"cross_view"`` -- every reference view against every scored view, averaged over the reference
#:     axis. The two sets are DISJOINT by construction: the anchor is the input photograph and the
#:     scored views are ones with NO ground truth. Asks "does this novel view still depict the object
#:     in the reference image", which is viewpoint-invariant and is the reason this loss exists.
#:   ``"same_view"`` -- view ``i`` of the reference against view ``i`` of the render, and nothing
#:     else. The two sets are the SAME poses, so this requires ground truth at every scored view.
#:     Asks "does this render match the ground truth at this pose" SEMANTICALLY rather than per
#:     pixel -- the published CLIP-I metric, and the perceptual counterpart of ``img_recon``.
#:
#: The distinction is not expressible as a ``view_reduction``: that collapses the SCORED axis after
#: the reference axis is already gone, and by then the cross terms have been averaged in.
PAIRINGS: T.Tuple[str, ...] = ("cross_view", "same_view")


class CLIPSimilarityLoss(nn.Module):
    """Negative image-image cosine similarity between reference and scored views.

    The default objective: renders of the generated 3D from OTHER cameras should still depict the
    object in the reference image. It is the semantic complement to ``img_recon`` -- that term pins
    pixels at the views it supervises and a billboard can satisfy it, while this one is
    viewpoint-invariant and penalizes a novel view that no longer reads as the same object.

    ``pairing="same_view"`` asks a DIFFERENT question with the same encoder -- "does this render
    match the ground truth AT THIS POSE, semantically" -- over views that do have ground truth. See
    ``PAIRINGS``; the two are separate loss types in the multi-trainer (``clip_similarity`` and
    ``clip_similarity_same_view``) because their view sets are disjoint in one case and identical in
    the other, but ONE instance of this class serves both.

    See documentation/reward-loss-design.md §2 for the judge conventions this follows, and why there is
    deliberately NO judge base class. Frozen and eval-pinned at the end of ``__init__``; the
    trainer additionally registers ``judges.<name>`` in ``_frozen_module_paths`` and asserts that
    at startup, which is an EXACT check (it observes ``requires_grad``) rather than a declared one.

    Named ``CLIPSimilarityLoss`` for continuity, but it is a CLIP-*style* similarity loss, not a
    CLIP-only one: any single-layer ``FeatureEncoder`` works and the default is SigLIP.

    WHAT ``__init__`` TAKES vs WHAT ``forward`` TAKES, since the split is deliberate:
    ``__init__`` holds what defines the MODEL and its input distribution (``encoder_name``,
    ``bg_mode``); ``forward`` holds what defines the SCALAR (``pairing``, ``reduction``,
    ``view_reduction``, ``margin``, ``use_grad_checkpointing``). The consequence is the point -- two
    losses in one recipe share ONE encoder instance (300M-1B parameters) while scoring with
    different pairings, reductions and margins, and no ``_SHAREABLE_JUDGE_MODULES`` entry is needed
    to arrange it because they are the same class.

    Args:
        encoder_name:
            Passed to ``build_feature_encoder``. Must be SINGLE-layer: the similarity is between
            one embedding per image, so a multi-layer encoder would be ambiguous. Asserted.

            ``"siglip_so400m"`` (default) -- already registered, and its ``attn_pool`` (MAP head)
            output IS SigLIP's contrastive embedding (``fc_norm`` and ``head`` are both
            ``Identity``), so nothing needed building. 1152-d at 224 px.

            ``"clip_vitl14_proj"`` -- the CLIP arm of the A/B, if built. It must emit the
            PROJECTED 768-d joint space, never the 1024-d pre-projection trunk CLS that
            ``"clip_vitl14"`` returns for ``FDLoss``: CLIP's contrastive objective was trained on
            the projected embedding, so that is the only space where a cosine similarity is
            calibrated, and it is the space the published image-image metric (CLIP-I) uses.

            The two tie on effect size (d 3.05 vs 3.13), so this stays a config knob.
        bg_mode:
            How the premultiplied inputs are composited before encoding; one of ``BG_MODES``. The
            renders arrive premultiplied on black, and black is measurably the WORST choice --
            ``random_gray`` buys ~0.06 of separation over white and a little over black for
            SigLIP. One draw per sample, shared by that sample's reference and scored views.
        sanity_check:
            Run ``_sanity_check`` at the end of construction. Cheap insurance against a failure
            mode already seen in this repo: an unwarmed tokenizer or a silently-failed weight load
            returns a near-constant embedding for every input, and a reward that is silently
            constant does not crash, does not move the loss curve, and trains on nothing.

    Note:
        Follows the standard ``nn.Module`` convention -- the encoder is built on CPU. Call
        ``.to(device)``, or rely on ``parent_module.to(device)`` propagation.
    """

    def __init__(
        self,
        encoder_name: str = "siglip_so400m",
        bg_mode: str = "random_gray",
        sanity_check: bool = True,
    ):
        super().__init__()
        assert bg_mode in BG_MODES, f"unknown bg_mode {bg_mode!r}; valid: {list(BG_MODES)}"
        self.encoder_name = encoder_name
        self.bg_mode = bg_mode

        self.img_encoder = build_feature_encoder(encoder_name)  # built on CPU
        assert self.img_encoder.num_layers == 1, (
            f"CLIPSimilarityLoss needs a single-layer encoder (one embedding per image, so one "
            f"cosine similarity per pair); {encoder_name!r} emits {self.img_encoder.num_layers} "
            f"layers. Use the family name without a layer-index suffix."
        )
        # Advertised so `_print_resolved_spec` can show what resolution this judge wants and the
        # adapter can assert `width_px >= target_size` rather than upsampling into it. The
        # encoder resizes internally (bicubic + antialias), so a LARGER input is always fine and
        # is in fact preferred for the reference side, which pays no splat.
        self.target_size = int(self.img_encoder.target_size)
        self.feat_dim = int(self.img_encoder.feat_dim)

        # Frozen and eval-pinned HERE, explicitly, at the point where the model is created --
        # which is where a reader looks. `FeatureEncoder` already does both for its own weights
        # (and its `train()` is a permanent no-op); repeating it costs nothing and means this
        # holds for any future encoder that is less careful.
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

        if sanity_check:
            self._sanity_check()

    # ------------------------------------------------------------------
    # Construction-time check
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _sanity_check(self):
        """Assert the encoder discriminates: an image scores 1 against itself, lower against another.

        Two uniform-noise images are not semantically meaningful, which is exactly the point: a
        BROKEN encoder returns the same embedding for both and therefore scores ~1.0 on the second
        check too. So the pair of assertions brackets the metric from both ends, and only a real
        weight load passes both.

        Goes through ``_embed`` rather than ``forward`` so it is ONE encoder forward over two
        images instead of four single-image forwards -- this runs on CPU at construction, where
        that is the difference between negligible and noticeable.

        Raises:
            AssertionError: If self-similarity is not ~1, or if two different images are
                indistinguishable from an identical pair.
        """
        pair = torch.rand(1, 2, 64, 64, 3)  # (1, 2, 64, 64, 3) two unrelated images
        embed = self._embed(pair)  # (1, 2, d) unit-norm
        same = float((embed[:, 0] * embed[:, 0]).sum(-1).item())
        diff = float((embed[:, 0] * embed[:, 1]).sum(-1).item())
        assert same > 0.99, (
            f"{self.encoder_name}: an image scored against itself gave similarity {same:.4f}, "
            f"expected ~1.0. The embedding is not being L2-normalized, or the encoder's weights "
            f"or preprocessing are wrong."
        )
        assert diff < same - 1e-3, (
            f"{self.encoder_name}: two unrelated images scored {diff:.4f} against each other vs "
            f"{same:.4f} for an identical pair -- the encoder is returning a near-constant "
            f"embedding, so this loss would be silently constant and train on nothing. Check that "
            f"pretrained weights actually loaded."
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _draw_background(
        self,
        num_samples: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Draw the background to composite over, one value per sample.

        PER SAMPLE, not per view and not per batch. Per view would put the background difference
        itself into the similarity, which is the one thing the compositing must not do. Per batch
        would correlate every sample in a step and buy a weaker signal for the same compute -- the
        same argument ``cond_camera_drop`` makes for its Bernoulli.

        Deliberately NOT rank-synced: it is a per-sample nuisance that does not change the graph,
        so ranks may draw independently (same reasoning as ``DMDLoss._sample_t``).

        Args:
            num_samples: Batch size ``b``.
            device: Device to draw on.
            dtype: dtype of the images this will be composited against.

        Returns:
            (b, 1, 1, 1, c) with ``c`` either 1 (a gray level) or 3 (an RGB colour), broadcastable
            against (b, q, h, w, 3) for any ``q`` / ``h`` / ``w``.
        """
        shape = (num_samples, 1, 1, 1, 1)
        # Drawn in fp32 then cast: `torch.rand` in a reduced dtype quantizes the draw for no
        # reason, and the cast is 1-3 floats per sample.
        if self.bg_mode == "black":
            bg = torch.zeros(shape, device=device)
        elif self.bg_mode == "white":
            bg = torch.ones(shape, device=device)
        elif self.bg_mode == "gray":
            bg = torch.full(shape, 0.5, device=device)
        elif self.bg_mode == "random_gray":
            bg = torch.rand(shape, device=device)
        elif self.bg_mode == "random_rgb":
            bg = torch.rand((num_samples, 1, 1, 1, 3), device=device)
        else:
            raise NotImplementedError(f"unknown bg_mode {self.bg_mode!r}")
        return bg.to(dtype)  # (b, 1, 1, 1, 1) or (b, 1, 1, 1, 3)

    @staticmethod
    def _composite(
        premultiplied_rgb: torch.Tensor,
        alpha: torch.Tensor,
        bg: torch.Tensor,
    ) -> torch.Tensor:
        """Composite a premultiplied render over a background.

        The over-operator with a PREMULTIPLIED source is ``out = src + (1 - a) * bg``. No
        division, so it is numerically stable exactly at the object edge where ``alpha -> 0`` --
        which is why this judge takes premultiplied rgb + alpha rather than straight rgb.
        ``render_gaussians`` produces no straight render anyway, and recovering one means dividing
        by alpha.

        Args:
            premultiplied_rgb: (b, q, h, w, 3) in [0, 1], premultiplied on black.
            alpha: (b, q, h, w, 1) in [0, 1].
            bg: (b, 1, 1, 1, 1) or (b, 1, 1, 1, 3), from ``_draw_background``.

        Returns:
            (b, q, h, w, 3) composited, in [0, 1].
        """
        return premultiplied_rgb + (1.0 - alpha) * bg  # (b, q, h, w, 3)

    def _embed(
        self,
        composited_rgb: torch.Tensor,
        use_grad_checkpointing: bool = False,
    ) -> torch.Tensor:
        """L2-normalized embedding of every view.

        Args:
            composited_rgb:
                (b, q, h, w, 3) in [0, 1], ALREADY composited over the background.
            use_grad_checkpointing:
                Recompute the encoder forward during the backward instead of holding its
                activations. Only meaningful when the input carries gradient.

        Returns:
            (b, q, d), unit-norm fp32 embeddings.
        """
        b, q = composited_rgb.shape[:2]
        # (b, q, h, w, 3) -> (b*q, 3, h, w), the encoder's contract: pixels in [0, 1], any size.
        #
        # THE PER-MODEL NORMALIZATION IS THE ENCODER'S JOB, and is easy to look for here and not
        # find. `_TimmViTEncoder._preprocess` does the resize to `target_size` (bicubic +
        # antialias) AND the shift/scale `(x - mean) / std`, with mean/std read from that
        # checkpoint's own `timm.data.resolve_data_config(model.pretrained_cfg)`. Doing it there
        # rather than here is what makes `encoder_name` a safe config swap: the two encoders do
        # NOT agree on the statistics --
        #     clip_vitl14_proj  mean (0.4815, 0.4578, 0.4082)  std (0.2686, 0.2613, 0.2758)
        #     siglip_so400m     mean (0.5, 0.5, 0.5)           std (0.5, 0.5, 0.5)
        # -- so normalizing here would hardcode one model's stats and silently feed the other
        # off-distribution input, which degrades the embedding without raising anything.
        #
        # A larger input than `target_size` is fine, and preferred: the encoder's downsample is
        # antialiased while an upstream one may not be, and an aliased resize measures a judge
        # that is not the one that runs (it inflated the measured separation by ~5%).
        #
        # NOTE channels-LAST on the way in, unlike `FDLoss.forward`'s (b, 3, h, w). Deliberate:
        # this is exactly what `ctx.render` / `ctx.gt_views` return, so an adapter passes them
        # through unreshaped, and the (b, q) -> (b*q) flatten belongs to whoever owns the
        # reduction over views -- this class.
        imgs = composited_rgb.flatten(0, 1).permute(0, 3, 1, 2)  # (b*q, 3, h, w)

        def _encode(x: torch.Tensor) -> torch.Tensor:
            """(n, 3, h, w) -> (n, d). Single-layer encoder, so the list has length 1."""
            return self.img_encoder(x)[0]  # (n, d)

        # A side carrying no gradient is encoded under no_grad: 400M-1B parameters' worth of
        # activations saved, and the reference side IS gradient-free under `reference: "gt"`.
        if not composited_rgb.requires_grad:
            with torch.no_grad():
                embed = _encode(imgs)  # (b*q, d)
        elif use_grad_checkpointing:
            # The composite happens OUTSIDE this boundary, on purpose. The background draw is the
            # only RNG in the whole forward, and recomputing it during the backward would silently
            # composite over a DIFFERENT background than the forward did -- so the hazard is
            # removed structurally rather than managed with `preserve_rng_state`. Nothing inside
            # the encoder is stochastic (it is frozen and eval-pinned), so the recompute is exact.
            embed = torch.utils.checkpoint.checkpoint(_encode, imgs, use_reentrant=False)  # (b*q, d)
        else:
            embed = _encode(imgs)  # (b*q, d)

        # fp32 for the dot product. The encoder may run bf16 under autocast, but a cosine
        # similarity of 768/1152-d bf16 vectors loses precision exactly where this loss lives, and
        # the whole usable range is ~0.14 wide. Same discipline as DMDLoss: fp32 arithmetic,
        # reduced-precision network.
        embed = embed.float()  # (b*q, d)
        # MANDATORY, not an optimization. This is a COSINE similarity; an unnormalized dot product
        # is dominated by feature magnitude, and it still trains -- badly, and with no symptom.
        embed = torch.nn.functional.normalize(embed, dim=-1)  # (b*q, d)
        return embed.reshape(b, q, -1)  # (b, q, d)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        premultiplied_rgb_ref: torch.Tensor,
        alpha_ref: torch.Tensor,
        premultiplied_rgb: torch.Tensor,
        alpha: torch.Tensor,
        pairing: str = "cross_view",
        reduction: str = "mean",
        view_reduction: str = "mean",
        margin: T.Optional[float] = None,
        use_grad_checkpointing: bool = False,
    ) -> T.Dict[str, torch.Tensor]:
        """Similarity of every scored view against the reference view(s), as a loss.

        Under ``pairing="cross_view"`` the reference and scored sides need NOT agree on ``h`` /
        ``w`` (the encoder resizes each to ``target_size``) nor on the number of views; under
        ``"same_view"`` the view counts MUST agree, since view ``i`` is compared against view ``i``.
        Either way they must agree on the batch size.

        Args:
            premultiplied_rgb_ref:
                (b, qa, h, w, 3) in [0, 1], premultiplied on black. The anchor -- the input
                photograph (``ctx.gt_views``) or a render at the input pose (``ctx.render``,
                which MUST then be detached). Gradient flows only if it carries any, so a GT
                anchor costs no activations.
            alpha_ref:
                (b, qa, h, w, 1) in [0, 1].
            premultiplied_rgb:
                (b, qb, h, w, 3) in [0, 1], WITH gradient -- the views being scored. The loss
                reaches the generator through render -> decode -> rollout.
            alpha:
                (b, qb, h, w, 1) in [0, 1].
            pairing:
                Which reference view each scored view is compared against; one of ``PAIRINGS``.
                  ``"cross_view"`` (default) -- every reference view against every scored view,
                    averaged over the reference axis. The two sides are DISJOINT view sets.
                  ``"same_view"`` -- view ``i`` against view ``i``, requiring ``qa == qb`` and the
                    SAME poses on both sides. A semantic reconstruction term over views that have
                    ground truth, rather than a viewpoint-invariant identity term over views that
                    do not.
                See ``PAIRINGS`` for why this is not expressible as a ``view_reduction``.
            reduction:
                ``"mean"`` -> (,); ``"per_sample"`` -> (b,). ``per_sample`` is what a future
                best-of-k selection or a GRPO advantage needs, so the vocabulary is fixed now
                rather than retrofitted. NOTE the framework's adapters hard-code ``"mean"``:
                ``_compute_phase_loss`` logs every key a loss returns, and a (b,) loss would
                break ``self.log``.
            view_reduction:
                How the per-scored-view similarities collapse. NAMED BY MEANING rather than by
                arithmetic -- see ``VIEW_REDUCTIONS`` for why ``min`` / ``max`` would be a trap.
                  ``"mean"`` -- average over scored views. The plain consistency objective, and
                    the measured default: over random views ``worst_view`` mostly selects view
                    NOISE (worst-of-3 sits 0.036 below mean-of-3, which is 42% of the whole
                    same-vs-different separation) rather than a genuinely hard viewpoint.
                  ``"worst_view"`` -- the LOWEST similarity per sample. This is the generative
                    branch's ``ClipHardViewReward``, obtained here by a config value rather than
                    a second class. It needs a LOWER ``margin`` than ``"mean"`` does (measured
                    0.85 vs 0.88 on sphere renders); a margin set for one and used with the
                    other either never binds or never releases.
                  ``"best_view"`` -- the HIGHEST similarity per sample. DISCOURAGED: it scores
                    the view that already needs the least work, so the loss can be satisfied
                    without ever fixing a bad viewpoint. Present so the vocabulary is identical
                    across all three judges rather than nearly so.
                ``"min"`` is still accepted as the pre-rename spelling of ``"worst_view"``; see
                ``VIEW_REDUCTION_ALIASES``.
            margin:
                ``None`` -> the loss is ``-similarity``, which always pulls harder.
                A float -> ``relu(margin - similarity)``, which stops pushing once the scored
                views are as consistent as real renders of a real object are, so the loss cannot
                demand more than the data itself achieves. Applied AFTER the view reduction:
                reducing first means "penalize if the worst view is below margin", while hinging
                first and then taking the smallest per-view PENALTY would select the
                least-penalized view and invert the intent. That ordering matters here and not in
                ``PairedHPSv3Loss`` because ``relu`` has a dead zone -- a view whose hinge is
                exactly 0 contributes no gradient, so selecting it kills the step -- while
                ``softplus`` does not.

                NOT transferable between pairings: the reachable level under ``"same_view"`` is
                set by the splat-vs-Blender domain gap at a matched pose, which is a different
                number from the cross-view consistency of real renders. Re-measure at step 0.
            use_grad_checkpointing:
                Trade one encoder recompute for its activations, on the gradient-carrying side
                only. The reference side is gradient-free by construction and already runs under
                ``no_grad``, where checkpointing would be pure overhead.

        Returns:
            dict with:
                loss:
                    (,) or (b,). A quantity to MINIMIZE -- every loss in this framework is, and
                    returning a score instead inverts the objective, which produces a
                    plausible-looking curve with a diverging model.
                similarity:
                    (,) detached mean cosine similarity in [-1, 1]. THE number to read: it is
                    interpretable on its own, unlike the negated-or-hinged loss.
                similarity_worst_view:
                    (,) detached mean over samples of the per-sample MINIMUM over scored views.
                    Reported even under ``view_reduction="mean"``, because "the average view is
                    fine and one view is broken" is the failure this loss exists to catch and the
                    mean hides it.
                similarity_cross_view:
                    (,) detached, ``pairing="same_view"`` with ``q >= 2`` ONLY -- the same score at
                    MISMATCHED poses (the off-diagonal). A DIAGNOSTIC, not part of the objective:
                    ``similarity - similarity_cross_view`` is how much of the score comes from
                    getting the POSE right rather than merely depicting the same object, and this
                    encoder's similarity-vs-angle curve is nearly flat (module header), so that gap
                    can be small. Near zero means this loss is doing the job ``"cross_view"``
                    already does. Present exactly when ``pairing`` and ``q`` say so, both of which
                    are config -- a rank-uniform predicate, as ``sync_dist`` logging requires.
                avg_bg_value:
                    (,) detached MEAN over samples of the background level drawn this call, so a
                    stuck or degenerate ``bg_mode`` is visible in the logs. Named for what it is:
                    the draw is per sample (and per channel under ``random_rgb``), so there is no
                    single "the" background value to report.
                bg_color:
                    (b, 1, 1, 1, c) detached, the ACTUAL draw that was composited over, with
                    ``c`` either 1 or 3. Non-scalar, so ``_keep_scalars`` drops it before the
                    metrics reach ``self.log`` -- it is here for tests and for reproducing a
                    render, which is exactly what that filter exists to allow.

        Raises:
            NotImplementedError: On an unknown ``reduction``.
            AssertionError: On an unknown ``pairing`` / ``view_reduction`` or mismatched shapes.
        """
        # The trainer's `train()` override re-pins every declared-frozen path, so in a real run
        # this is already False and the guard makes the call free. Measured: `.eval()` recurses
        # 540 submodules at ~750 us -- negligible per step, but ~10% of this judge's own GPU
        # forward, which is worth not paying twice per step for nothing. Unguarded `.eval()` in
        # `_embed` would pay it on BOTH sides.
        if self.training:
            self.eval()
        # `"min"` is accepted as the pre-rename spelling of `"worst_view"` -- see
        # `VIEW_REDUCTION_ALIASES` for why that is safe here and NOT on `PairedHPSv3Loss`. Normalized
        # before the assert, so everything downstream sees exactly one vocabulary.
        view_reduction = VIEW_REDUCTION_ALIASES.get(view_reduction, view_reduction)
        assert view_reduction in VIEW_REDUCTIONS, (
            f"view_reduction must be one of {list(VIEW_REDUCTIONS)} (or the legacy alias "
            f"{sorted(VIEW_REDUCTION_ALIASES)}), got {view_reduction!r}"
        )
        assert pairing in PAIRINGS, f"pairing must be one of {list(PAIRINGS)}, got {pairing!r}"
        assert premultiplied_rgb_ref.ndim == 5 and premultiplied_rgb.ndim == 5, (
            f"expected (b, q, h, w, 3) channels-last inputs, got ref={tuple(premultiplied_rgb_ref.shape)} "
            f"scored={tuple(premultiplied_rgb.shape)}"
        )
        assert premultiplied_rgb_ref.shape[0] == premultiplied_rgb.shape[0], (
            f"reference and scored sides disagree on batch size: {premultiplied_rgb_ref.shape[0]} vs "
            f"{premultiplied_rgb.shape[0]}. Their view counts and resolutions may differ; the batch cannot."
        )
        # Checked BEFORE the two encoder forwards, not after: this is the one shape error that
        # `"cross_view"` tolerates by design, so a config that flips `pairing` without also making the
        # two view sets the same is the expected way to reach it, and it should not cost 2 x 400M
        # parameters of forward first.
        assert pairing != "same_view" or premultiplied_rgb_ref.shape[1] == premultiplied_rgb.shape[1], (
            f"pairing='same_view' compares view i against view i, so the two sides must deliver the same "
            f"number of views; got {premultiplied_rgb_ref.shape[1]} reference vs {premultiplied_rgb.shape[1]} "
            f"scored. They must also be the same POSES, which nothing here can check -- see "
            f"`_clip_similarity_same_view_from_context`, which takes both sides from ONE `ctx.render` so "
            f"that holds by construction."
        )
        assert premultiplied_rgb_ref.shape[:4] == alpha_ref.shape[:4], (
            f"alpha_ref {tuple(alpha_ref.shape)} does not match premultiplied_rgb_ref "
            f"{tuple(premultiplied_rgb_ref.shape)} over (b, q, h, w)"
        )
        assert premultiplied_rgb.shape[:4] == alpha.shape[:4], (
            f"alpha {tuple(alpha.shape)} does not match premultiplied_rgb "
            f"{tuple(premultiplied_rgb.shape)} over (b, q, h, w)"
        )

        # ONE draw, shared by both sides of the comparison. Drawn against the SCORED side's dtype
        # and device: it is the side that must stay in the autograd graph.
        bg = self._draw_background(
            num_samples=premultiplied_rgb.shape[0],
            device=premultiplied_rgb.device,
            dtype=premultiplied_rgb.dtype,
        )  # (b, 1, 1, 1, c)
        comp_ref = self._composite(
            premultiplied_rgb=premultiplied_rgb_ref,
            alpha=alpha_ref,
            bg=bg.to(premultiplied_rgb_ref.dtype),
        )  # (b, qa, h, w, 3)
        comp = self._composite(
            premultiplied_rgb=premultiplied_rgb,
            alpha=alpha,
            bg=bg,
        )  # (b, qb, h, w, 3)

        embed_ref = self._embed(comp_ref)  # (b, qa, d)
        embed = self._embed(comp, use_grad_checkpointing=use_grad_checkpointing)  # (b, qb, d)

        # Which pairs are compared is `pairing`'s job; either branch produces a per-SCORED-view
        # similarity, which is the axis `view_reduction` governs below.
        extra: T.Dict[str, torch.Tensor] = {}
        if pairing == "cross_view":
            # (b, qa, d) x (b, qb, d) -> (b, qa, qb). Every reference view is an equally valid
            # anchor, so that axis is averaged unconditionally.
            sim = torch.einsum("bad,bqd->baq", embed_ref, embed)  # (b, qa, qb)
            if sim.size(1) == 1:
                sim_per_view = sim.squeeze(1)  # (b, qb)
            else:
                sim_per_view = sim.mean(dim=1)  # (b, qb)
        elif pairing == "same_view":
            # The DIAGONAL of the same matrix, computed directly rather than by building (b, q, q)
            # and taking `diagonal()`: the cross terms are not part of this objective, and forming
            # them on the graph would hold q times the activations for values that are then thrown
            # away. The shape agreement was asserted before the encoder ran.
            sim_per_view = (embed_ref * embed).sum(dim=-1)  # (b, q)

            num_views = sim_per_view.size(1)
            if num_views >= 2:
                # The OFF-diagonal, as a diagnostic only -- DETACHED first, so this builds no graph
                # and costs one einsum on unit vectors. `similarity - similarity_cross_view` is how
                # much of the score comes from getting the pose right rather than merely depicting
                # the same object; see the `Returns` docstring for why that gap can be small.
                cross = torch.einsum("bad,bqd->baq", embed_ref.detach(), embed.detach())  # (b, q, q)
                off_diag = ~torch.eye(num_views, dtype=torch.bool, device=cross.device)  # (q, q)
                extra["similarity_cross_view"] = cross[:, off_diag].mean()  # (,)
        else:
            raise NotImplementedError(f"pairing must be one of {list(PAIRINGS)}, got {pairing!r}")

        worst_per_sample = sim_per_view.amin(dim=-1)  # (b,)

        if view_reduction == "mean":
            per_sample = sim_per_view.mean(dim=-1)  # (b,)
        elif view_reduction == "worst_view":
            per_sample = worst_per_sample  # (b,) the LOWEST similarity -- amin, because this is a SCORE
        elif view_reduction == "best_view":
            per_sample = sim_per_view.amax(dim=-1)  # (b,) the HIGHEST similarity
        else:
            raise NotImplementedError(f"view_reduction must be one of {list(VIEW_REDUCTIONS)}, got {view_reduction!r}")

        # Hinge AFTER the view reduction -- see the `margin` docstring for why the other order
        # inverts the intent under `view_reduction="worst_view"`.
        objective = -per_sample if margin is None else torch.relu(margin - per_sample)  # (b,)

        if reduction == "mean":
            loss = objective.mean()  # (,)
        elif reduction == "per_sample":
            loss = objective  # (b,)
        else:
            raise NotImplementedError(f"reduction must be 'mean' or 'per_sample', got {reduction!r}")

        return dict(
            loss=loss,
            similarity=sim_per_view.detach().mean(),  # (,)
            similarity_worst_view=worst_per_sample.detach().mean(),  # (,)
            # Both, because they answer different questions. The scalar is what can be LOGGED
            # (`_compute_phase_loss` forwards every returned key to `self.log`); the tensor is
            # what was actually drawn. Returning only the tensor would make the log
            # batch-size-dependent: `_keep_scalars` keeps anything with numel 1, so a
            # (1, 1, 1, 1, 1) draw at batch_size 1 would be logged and b > 1 silently dropped.
            avg_bg_value=bg.detach().float().mean(),  # (,)
            bg_color=bg.detach(),  # (b, 1, 1, 1, c)
            # `similarity_cross_view` under `pairing="same_view"` with q >= 2, and nothing
            # otherwise. Both conditions are fixed by config, so the key set is rank-uniform.
            **extra,
        )
