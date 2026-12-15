#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# End-to-end Fréchet-Distance loss as a single nn.Module.
#
# Wraps:
#   - One frozen feature encoder (built directly via build_feature_encoder).
#   - K (gen, ref) FeatureQueue pairs, one per extracted layer.
#   - The full per-step pipeline: encode → diff_all_gather → per-layer FD →
#     update queues → return loss.
#
# Reference is computed *on the fly*: every step also encodes the GT renders,
# gathers them across DDP ranks, and blends them into a parallel set of
# "ref" queues. This eliminates camera-distribution drift between an offline
# reference-stat computation and training, and gives variance-reduction
# from correlated conditioning batches (gen and ref see the same conditioning
# images, so the FD difference cancels out conditioning noise).
#
# For multi-encoder ensembles (e.g. FD-SIM = SigLIP + MAE + Inception),
# instantiate multiple FDLoss objects and sum their losses externally.

import typing as T

import torch
from torch import nn

from lito.models.feature_encoders import build_feature_encoder
from lito.models.feature_queue import FeatureQueue, diff_all_gather
from lito.models.frechet import compute_frechet_distance


class FDLoss(nn.Module):
    """End-to-end Fréchet-Distance loss for one feature encoder.

    Wraps a frozen feature encoder + per-layer ``(gen, ref)`` queue pairs +
    the full per-step pipeline (encode → diff_all_gather → per-layer FD →
    update queues). For multi-layer encoders, each extracted layer gets its
    own pair of queues (gen + ref), so the K covariance matrices are
    ``(d, d)`` each instead of one big ``(K·d, K·d)`` — quadratic FLOP and
    memory savings.

    The ``name`` argument is passed straight to ``build_feature_encoder``,
    so any encoder name supported by the registry works directly. To get
    multi-layer features from DINOv2-L at blocks 4/11/17/23, pass
    ``"dinov2_vitl14_4_11_17_23"`` — the same trailing-integer-suffix
    convention as ``build_feature_encoder``.

    Caller idiom::

        self.fd = FDLoss("dinov2_vitl14_4_11_17_23", weight=1.0)
        ...
        out = self.fd(gen_imgs, ref_imgs)
        out["loss"].backward()
        # ``out`` also has per-layer keys ``"<name>_layer<layer_idx>"``:
        # for FDLoss("dinov2_vitl14_4_11_17_23") the per-layer keys are
        # "dinov2_vitl14_4_11_17_23_layer4", "..._layer11",
        # "..._layer17", "..._layer23" → raw FD values for logging.

    For multi-encoder ensembles (e.g. FD-SIM = SigLIP + MAE + Inception),
    instantiate multiple FDLoss objects and sum their losses externally::

        outs = [self.fd_siglip(g, r), self.fd_mae(g, r), self.fd_inception(g, r)]
        total = sum(o["loss"] for o in outs)
        logs = {k: v for o in outs for k, v in o.items() if k != "loss"}

    Args:
        name:
            Encoder name, passed through to ``build_feature_encoder``. The
            registry currently supports:

            Single-layer (paper-default config from ``feature_encoders.py``):
              - ``"inception"`` — guided-diffusion InceptionV3 (2048-d, 299px).
              - ``"convnext_v2_base"`` — ConvNeXt-V2 base (1024-d, 224px).
              - ``"dinov2_vitl14"`` — DINOv2 ViT-L/14 CLS (1024-d, 252px).
              - ``"mae_vitl16"`` — MAE ViT-L/16 CLS (1024-d, 224px).
              - ``"siglip_so400m"`` — SigLIP SO400M attn_pool (1152-d, 224px).
              - ``"clip_vitl14"`` — CLIP ViT-L/14 CLS (1024-d, 252px).

            Multi-layer (curated block indices, suggested for layer-wise FD):
              - ``"dinov2_vitl14_4_11_17_23"`` — DINOv2 multi-layer (24 blocks).
              - ``"mae_vitl16_5_11_17_23"`` — MAE multi-layer (24 blocks).
              - ``"siglip_so400m_6_13_19_26"`` — SigLIP multi-layer (27 blocks;
                pool falls back to mean since attn_pool is not per-layer).
              - ``"clip_vitl14_5_11_17_23"`` — CLIP multi-layer (24 blocks).

            Multi-layer is not supported for ``"convnext_v2_base"`` or
            ``"inception"`` in v1.

            To use a different layer-index combination, register a new
            entry in ``feature_encoders.py``. There is no implicit
            promotion from a family name to a multi-layer variant.
        queue_mode:
            ``"ema"`` (Welford EMA) or ``"buffer"`` (cumulative-trick circular
            buffer). See ``FeatureQueue``.
        ema_beta:
            EMA decay (used in ``queue_mode="ema"``).
        buffer_size:
            Circular-buffer capacity (used in ``queue_mode="buffer"``).
        resync_every:
            Periodic-resync interval for buffer mode.
        accum_dtype:
            dtype of the queue's running statistics (default fp64).
        fd_norm_eps:
            ε in the per-layer self-normalization
            ``fd_k / (fd_k.detach() + ε)``. Keeps the gradient signal scale-
            invariant across layers whose absolute FD values can differ by
            orders of magnitude.
        weight:
            External scalar multiplier applied to the total loss. Useful when
            balancing FDLoss against other terms in a multi-loss training
            objective.

            LEAVE THIS AT 1.0 UNDER ``LiToDiTMultiTrainer``: there the phase
            applies the loss declaration's own ``weight`` / ``weight_schedule``
            (``_compute_phase_loss``), so a constructor weight would be applied
            twice, and the ``fd`` adapter asserts it is 1.0. The argument exists
            because this class predates that framework.
        layer_weights:
            Optional per-layer weights (length must equal
            ``encoder.num_layers``). Default: uniform 1.0.

    Note:
        FDLoss follows the standard ``nn.Module`` construction convention —
        the encoder + queues are built on CPU. Call ``self.fd.to(device)``
        (or rely on ``parent_module.to(device)`` propagation) to move
        everything to the training device.
    """

    #: Submodule prefixes whose state is NOT rebuildable from a config and must therefore
    #: survive a checkpoint round-trip.
    #:
    #: Read by ``LiToDiTMultiTrainer.on_save_checkpoint``, which otherwise strips ``judges.*``
    #: wholesale — correct for a judge whose weights are a pretrained download (HPSv3 is 7B),
    #: and wrong here: these queues are the RUN's accumulated reference distribution. Losing
    #: them restarts the FD from a cold, rank-deficient covariance for ~1/(1-ema_beta) samples
    #: after every preemption, during which the gradient is differently scaled and spikier.
    #:
    #: The encoder is deliberately NOT listed — ``build_feature_encoder`` rebuilds it.
    persistent_state_prefixes: T.Tuple[str, ...] = ("gen_queues", "ref_queues")

    def __init__(
        self,
        name: str,
        queue_mode: str = "ema",
        ema_beta: float = 0.999,
        buffer_size: int = 50_000,
        resync_every: int = 10_000,
        accum_dtype: torch.dtype = torch.float64,
        fd_norm_eps: float = 0.01,
        weight: float = 1.0,
        layer_weights: T.Optional[T.List[float]] = None,
    ):
        super().__init__()

        # ---- Encoder ----
        # build_feature_encoder constructs the encoder on CPU; user calls
        # .to(device) after FDLoss construction to move everything.
        self.encoder = build_feature_encoder(name)
        self.name = name  # informative; used for the "loss" key namespace

        # ---- Per-layer config ----
        # The encoder always exposes num_layers (1 for single-layer, K for
        # multi-layer) and feat_dim (per-layer dim D, regardless of K).
        num_layers = self.encoder.num_layers
        per_layer_dim = self.encoder.feat_dim
        self._num_layers = num_layers
        self._per_layer_dim = per_layer_dim

        # ---- Per-layer dict-key labels ----
        # Multi-layer ViT encoders expose ``encoder.layers`` listing the
        # extracted block indices. Use those as the per-layer labels for
        # output-dict keys (e.g. "dinov2_vitl14_4"). Single-layer encoders
        # have ``encoder.layers is None``; label the sole layer "last".
        encoder_layers = getattr(self.encoder, "layers", None)
        if encoder_layers is None:
            self.layer_idx_labels: T.List[str] = ["last"]
        else:
            assert len(encoder_layers) == num_layers, (
                f"encoder.layers={encoder_layers} length mismatch with num_layers={num_layers}"
            )
            self.layer_idx_labels = [str(i) for i in encoder_layers]

        # ---- Per-layer queues ----
        # ModuleList registers the queues so their buffers (mu, sigma, etc.)
        # are part of state_dict and travel with .to(device).
        self.gen_queues = nn.ModuleList(
            [
                FeatureQueue(
                    feat_dim=per_layer_dim,
                    mode=queue_mode,
                    ema_beta=ema_beta,
                    buffer_size=buffer_size,
                    resync_every=resync_every,
                    accum_dtype=accum_dtype,
                )
                for _ in range(num_layers)
            ]
        )
        self.ref_queues = nn.ModuleList(
            [
                FeatureQueue(
                    feat_dim=per_layer_dim,
                    mode=queue_mode,
                    ema_beta=ema_beta,
                    buffer_size=buffer_size,
                    resync_every=resync_every,
                    accum_dtype=accum_dtype,
                )
                for _ in range(num_layers)
            ]
        )

        # ---- Loss config ----
        self.fd_norm_eps = float(fd_norm_eps)
        self.weight = float(weight)

        if layer_weights is None:
            self.layer_weights: T.List[float] = [1.0] * num_layers
        else:
            if len(layer_weights) != num_layers:
                raise ValueError(
                    f"layer_weights has length {len(layer_weights)}, expected {num_layers} (one per extracted layer)"
                )
            self.layer_weights = [float(w) for w in layer_weights]

        # ---- Frozen + eval-pinned, explicitly, at the END of __init__ ----
        # The encoder already does both for its own weights (`FeatureEncoder.train` is a
        # permanent no-op) and the queues hold buffers rather than parameters, so today this
        # is belt-and-braces. It is here because it is the judge convention -- see
        # `multi.spec.JudgeSpec` -- and because the trainer enforces the first half:
        # `judges.<name>` goes into `_frozen_module_paths`, and
        # `_assert_declared_frozen_is_frozen` fails at startup on a live parameter. Callers
        # that already did this externally (`lito_dit_trainer.__init__`) are unaffected.
        for param in self.parameters():
            param.requires_grad_(False)
        self.eval()

    # ------------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------------

    @property
    def target_size(self) -> int:
        """Side length the encoder resizes every input to, in pixels.

        Advertised so a judge consumer can assert it renders at or above this rather than
        upsampling into the encoder, and so ``_print_resolved_spec`` can report it. Forwarded
        from the encoder because that is where the resize happens.
        """
        return int(self.encoder.target_size)

    @property
    def num_layers(self) -> int:
        """Number of extracted layers (``K``). 1 for single-layer encoders."""
        return self._num_layers

    @property
    def per_layer_dim(self) -> int:
        """Feature dim per layer (``D``)."""
        return self._per_layer_dim

    # ------------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------------

    def forward(
        self,
        gen_images: torch.Tensor,  # (b_local, 3, h, w) [0, 1], grad on
        ref_images: torch.Tensor,  # (b_local, 3, h, w) [0, 1]
        update_queues: bool = True,
        use_grad_checkpointing: bool = False,
    ) -> T.Dict[str, torch.Tensor]:
        """Compute per-layer FDs and the total loss; advance queues internally.

        The reference path is always detached — gradients don't flow through
        ``ref_images`` even if ``ref_images.requires_grad`` is True.

        Args:
            gen_images:
                (b_local, 3, h, w) in [0, 1], on this rank. Differentiable
                generated renders.
            ref_images:
                (b_local, 3, h, w) in [0, 1], on this rank. Ground-truth
                renders. The forward computes their features under
                ``torch.no_grad`` semantics regardless of upstream grad state.
            update_queues:
                Advance the running statistics with this batch. THE ONLY SIDE
                EFFECT THIS MODULE HAS, and the reason the argument exists:
                ``LiToDiTMultiTrainer`` evaluates every loss during validation
                too, so an unguarded validation pass would move the TRAINING
                reference by a whole validation epoch's worth of batches. Its
                ``fd`` adapter passes ``ctx.optimize``. Default True, so every
                existing caller is unchanged.

                The returned loss is identical either way: ``stats_with_grad``
                already returns what the queue WOULD become, and ``update`` runs
                after it.
            use_grad_checkpointing:
                Recompute the GENERATED side's encoder forward during the backward
                instead of holding its activations. Gradient-transparent: the
                encoder is frozen and eval-pinned, so there is no dropout and no
                RNG anywhere inside the recomputed region, and the queue update
                below is ``@torch.no_grad`` state that the recompute never reads.
                Same knob, same meaning, as ``CLIPSimilarityLoss.forward``'s.

                THE REFERENCE SIDE IS UNAFFECTED and deliberately so -- it already
                runs under ``no_grad`` and holds no activations, so checkpointing
                it would be a pure recompute for nothing.

                Ignored when ``gen_images`` carries no gradient (a validation pass
                under ``no_grad``): there is no backward to recompute for, and the
                gate keeps that path exactly as it was.

                WORTH IT WHEN THE ENCODER IS THE PEAK, which for an fd ENSEMBLE is
                the common case: N encoders each hold their own activations over
                ``b*q`` images, and unlike the judges that render their own view set
                these all share one splat, so the encoders are the term that scales.

        Returns:
            Dict with keys:
              - ``"loss"``: scalar tensor with grad. Backprop this.
              - ``"<name>_layer<layer_idx>"``: per-layer raw FD values
                (scalar tensors, grad attached) for logging. ``name`` is
                the FDLoss instance's ``self.name`` (the encoder name
                passed at construction; for multi-layer encoders it
                includes the layer-index suffix). ``layer_idx`` is the
                actual block index for multi-layer encoders, or ``"last"``
                for single-layer. For
                ``FDLoss("dinov2_vitl14_4_11_17_23")`` the per-layer keys
                are ``"dinov2_vitl14_4_11_17_23_layer4"``, ``..._layer11``,
                ``..._layer17``, ``..._layer23``.
        """
        # Guarded rather than unconditional: `nn.Module.train()` recurses into every child, so
        # a parent flipping to train mode would bring this along, and the guard costs one bool
        # read in the normal case instead of an eval() that walks every submodule. Same shape
        # as `CLIPSimilarityLoss.forward` / `HPSv3Loss.forward`.
        if self.training:
            self.eval()

        # print(f"gen_images={gen_images.shape} {gen_images.device}")
        # print(f"ref_images={ref_images.shape} {ref_images.device}")

        # ------------------------------------------------------------------
        # 1. Encode. Encoder handles its own preprocessing (resize +
        #    normalize) and pooling. Returns a List[Tensor] of length K,
        #    each (B_local, D).
        # ------------------------------------------------------------------
        def _encode(imgs: torch.Tensor) -> T.Tuple[torch.Tensor, ...]:
            """Encode one side.

            Args:
                imgs: (n, 3, h, w) in [0, 1].

            Returns:
                ``K`` tensors of (n, D). A TUPLE rather than the encoder's list because that is
                what ``torch.utils.checkpoint`` supports as an output structure.
            """
            return tuple(self.encoder(imgs))  # K * (n, D)

        if use_grad_checkpointing and gen_images.requires_grad:
            # Nothing inside the encoder is stochastic (frozen + eval-pinned above), so the
            # recompute is exact -- there is no RNG to preserve, unlike `CLIPSimilarityLoss`
            # where the background draw is why the composite stays OUTSIDE the boundary. The
            # queue `update()` below happens between this forward and the recompute, but it
            # writes buffers this function never reads, so it cannot perturb the recompute
            # either.
            gen_per_layer_local: T.List[torch.Tensor] = list(
                torch.utils.checkpoint.checkpoint(_encode, gen_images, use_reentrant=False)
            )  # K * (b_local, D), grad on
        else:
            gen_per_layer_local = list(_encode(gen_images))  # K * (b_local, D), grad on
        with torch.no_grad():
            # Ref features are never used to compute gradients; running them
            # under no_grad saves activation memory on the encoder.
            ref_per_layer_local: T.List[torch.Tensor] = list(_encode(ref_images))  # K * (b_local, D)

        # ------------------------------------------------------------------
        # 2. Gather across DDP ranks so every rank computes the same global
        #    stats. diff_all_gather keeps grad only on the local slice
        #    (gen side); ref side stays detached either way.
        # ------------------------------------------------------------------
        gen_per_layer = [diff_all_gather(f) for f in gen_per_layer_local]  # K * (B, D), grad on local slice
        ref_per_layer = [diff_all_gather(f).detach() for f in ref_per_layer_local]  # K * (B, D), no grad

        # ------------------------------------------------------------------
        # 3. Per-layer FD. For each layer:
        #      - stats_with_grad: blend the running EMA/buffer state with the
        #        current batch. Returns (μ, Σ) with grad through the new batch
        #        only; stored running state is treated as detached.
        #      - compute_frechet_distance: scalar FD between (μ_gen, Σ_gen)
        #        and (μ_ref, Σ_ref).
        #      - self-normalize: fd / (fd.detach() + eps). Makes the per-layer
        #        contribution scale-invariant — late-layer DINOv2 FDs may be
        #        ~0.1 while early-layer FDs may be ~10; without normalization
        #        the early layers would dominate the gradient direction.
        #      - update queues. update() is @torch.no_grad, so it can be
        #        called *after* stats_with_grad without affecting the autograd
        #        graph already constructed.
        # ------------------------------------------------------------------
        out: T.Dict[str, torch.Tensor] = {}
        # Accumulator for the total loss; cast to fp32 once at the end.
        accum = gen_per_layer[0].new_zeros((), dtype=torch.float32)
        for layer_i in range(self._num_layers):
            gen_k = gen_per_layer[layer_i]  # (B, D), grad on local slice
            ref_k = ref_per_layer[layer_i]  # (B, D), no grad

            mu_gen, sigma_gen = self.gen_queues[layer_i].stats_with_grad(gen_k)  # (D,), (D, D)
            mu_ref, sigma_ref = self.ref_queues[layer_i].stats_with_grad(ref_k)  # (D,), (D, D)

            fd_k = compute_frechet_distance(mu_ref, sigma_ref, mu_gen, sigma_gen)  # ()
            loss_k = self.layer_weights[layer_i] * (fd_k / (fd_k.detach() + self.fd_norm_eps))  # ()
            accum = accum + loss_k.float()

            # Per-layer raw FD for monitoring. The key uses the FDLoss
            # instance's full ``self.name`` (the encoder name passed at
            # construction) as the prefix, then ``_layer<layer_idx>``. For
            # ``FDLoss("dinov2_vitl14_4_11_17_23")`` the keys are
            # ``"dinov2_vitl14_4_11_17_23_layer4"``, ``..._layer11``,
            # ``..._layer17``, ``..._layer23``. Values keep grad attached
            # (no .detach()) — they share the autograd graph with
            # ``out["loss"]``; .backward() through ``loss`` still works,
            # and ``.item()`` for logging is unaffected.
            out[f"{self.name}_layer{self.layer_idx_labels[layer_i]}"] = fd_k.float()

            # Advance the queues. update() is no_grad so the autograd graph
            # already built by stats_with_grad above is unaffected -- which is
            # also why gating it changes nothing about `loss`.
            if update_queues:
                self.gen_queues[layer_i].update(gen_k.detach())
                self.ref_queues[layer_i].update(ref_k.detach())

        # ------------------------------------------------------------------
        # 4. DDP gradient compensation. Every rank computed the same global
        #    loss after diff_all_gather, so DDP's automatic averaging of
        #    parameter gradients by 1/world_size shrinks the gradient
        #    incorrectly for losses based on global aggregates (the global
        #    1/B_global normalization is already inside the loss). Multiplying
        #    by world_size before backward cancels DDP's averaging and
        #    recovers the correct global gradient.
        #
        #    See FeatureQueue.ddp_loss_scale() for the full derivation.
        # ------------------------------------------------------------------
        ddp_scale = self.gen_queues[0].ddp_loss_scale()  # = world_size if DDP, else 1.0
        out["loss"] = self.weight * ddp_scale * accum

        return out
