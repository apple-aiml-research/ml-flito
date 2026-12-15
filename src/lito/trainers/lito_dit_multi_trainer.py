#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# ``LiToDiTMultiTrainer``: manual-optimization, N-optimizer, composable-loss trainer
# for LiTo generators.
#
# See documentation/multi-trainer-design.md for the full design. The three decisions worth
# restating at the top of the file, because everything else follows from them:
#
# 1. COMPOSITION, NOT INHERITANCE. This class HOLDS ``LiToDiTTrainer`` instances in
#    an ``nn.ModuleDict`` rather than subclassing one. ``LiToDiTTrainer`` is never
#    modified. The decisive benefit is that Lightning resolves hooks against the
#    top-level module only, so ``LiToDiTTrainer.on_before_backward`` — which
#    updates the EMA and would otherwise fire on EVERY ``manual_backward``, i.e.
#    once per phase — is inert by construction. Not overridden; never called.
#    It also removes the 60-line ``super().__init__(...)`` pass-through that
#    ``LiToDiTGanTrainer`` pays, and makes multiple model instances (teacher,
#    fake-score net, reference policy) natural instead of awkward.
#
# 2. PULL, NOT PUSH. Loss families are plain functions that pull memoized
#    intermediates from a context. There are no stages, so there is no "insert a
#    stage in the middle" operation and no need to understand other families to add
#    one. See multi/context.py.
#
# 3. EXPLICIT CONFIG. No ``mode`` string, no presets, no reference sigils. Five
#    config blocks (generators / rollouts / phases / losses / valid_samplers),
#    every cross-reference a plain name validated at startup. See multi/spec.py.
#
# Implemented: spec validation, construction, N optimizers, phase execution, the
# latent-space losses (fm / af / imf / imf_v2 / tvm), the render path
# (``ctx.decode`` / ``ctx.render`` + ``img_recon``), the DMD pair
# (``dmd_fake_flow_matching`` / ``dmd_kl``), validation samplers with FID/KID, and image
# plots. Not implemented: discriminators and the ``gan_*`` / ``fd`` / ``mind``
# losses, and manual gradient accumulation.

import contextlib
import copy
import gc
import math
import os
import pathlib
import shutil
import tempfile
import time
import typing as T

from cleanfid import fid
import PIL.Image

import torch
from torch import nn
import torch.distributed as dist

from lito.models import clip_similarity_loss, fd_loss, feature_encoders, hpsv3_loss, pickscore_loss
from lito.script_utils import cache_dirs, config_utils
from lito.trainers import base as base_trainer, lito_dit_trainer
from lito.trainers.multi import (
    buffers as buffers_mod,
    cameras as cameras_mod,
    loss_types as loss_types_mod,
    spec as spec_mod,
)
from lito.trainers.multi.context import _BatchCache, _StepContext

#: Module-attribute prefixes that belong to a ``LiToDiTTrainer`` and therefore need
#: the ``generators.<main>.`` prefix added when a bare ``LiToDiTTrainer`` state dict
#: is loaded into this class (a cross-recipe finetune). Anything not listed here is
#: assumed to be owned by this class and is passed through untouched.
_GENERATOR_STATE_DICT_PREFIXES: T.Tuple[str, ...] = (
    "velocity_estimator",
    "velocity_estimator_ema",
    "velocity_estimator_ema_target",
    "patch_encoder",
    "pretrained_tokenizer",
    "pretrained_generator",
    "fd_loss_rgb_fns",
    "fd_loss_alpha_fns",
    "mind_loss_rgb_fns",
    "mind_loss_alpha_fns",
)


def _do_nothing():
    """Replacement for a LightningOptimizer step hook; see `_uncounted_step`."""


class LiToDiTMultiTrainer(base_trainer.BaseTrainer):
    """Alternating-optimization trainer over one or more ``LiToDiTTrainer``s.

    Config blocks (all validated by ``multi.spec.resolve_training_spec``):
        generators:
            Every ``LiToDiTTrainer`` instance. ``init_from`` supplies BOTH config
            and weights from a checkpoint, so a pretrained generator needs no
            architecture YAML.
        rollouts:
            Named sampling recipes. Two losses naming the same rollout share ONE
            forward pass.
        buffers:
            Named replay pools of past rollout samples: a rollout's ``save_to_buffer``
            writes, a loss role's ``buffer`` reads. Amortizes an expensive rollout
            across the cheaper steps that follow it.
        phases:
            One entry == one optimizer == one backward + one step. LIST ORDER IS
            EXECUTION ORDER.
            Each declares its own nested ``losses``:
            ``{loss_type, weight, ...roles}``. The phase objective is
            ``sum_i(weight_i * loss_i)`` with exactly one ``manual_backward``.
        valid_samplers:
            Evaluation protocol, declared independently of training so metrics are
            comparable across recipes. All samplers are scored against one shared
            ground-truth bucket, so they must agree on ``view_indices``.

    Manual-optimization requirements, all of which fail loudly if unmet:
        - Trainer ``gradient_clip_val`` MUST be ``null``, not ``0``.
          ``LightningModule.clip_gradients`` raises when the Trainer value is
          non-None and differs from the manual value, and ``0`` is non-None. Real
          clip magnitudes live in ``phases[].grad_clip``.
        - ``accumulate_grad_batches`` must be 1 (see ``_optimizer_update``).
        - DDP needs ``find_unused_parameters: true``: alternating optimization
          leaves toggled-off parameters gradient-free in every backward.
          Incompatible with ``static_graph: true``.
    """

    def __init__(
        self,
        optim_config: T.Dict[str, T.Any],
        generators: T.Dict[str, T.Any],
        phases: T.List[T.Dict[str, T.Any]],
        discriminators: T.Optional[T.Dict[str, T.Any]] = None,
        rollouts: T.Optional[T.Dict[str, T.Any]] = None,
        buffers: T.Optional[T.Dict[str, T.Any]] = None,
        judges: T.Optional[T.Dict[str, T.Any]] = None,
        cameras: T.Optional[T.Dict[str, T.Any]] = None,
        valid_samplers: T.Optional[T.List[T.Dict[str, T.Any]]] = None,
        main_generator: T.Optional[str] = None,
        tracked_phase: T.Optional[str] = None,
        unassigned_ok: T.Optional[T.List[str]] = None,
        run_label: str = "",
        debug: bool = False,
    ):
        """Validate the spec, then construct every declared module.

        Args:
            optim_config:
                Hyperparameters only — no structure. Recognized keys:

                Behavior:
                  ``monitor_loss_name`` ("loss/total_loss") — name of the summed
                      scalar logged as ``{split}/{name}``. NOTE this is only a log
                      key; what ModelCheckpoint RANKS on is the top-level
                      ``model_saving_monitor_loss``, and the sum over phases is
                      usually a poor choice for it.
                  ``skip_step_on_nonfinite_grad`` (True)
                  ``reset_train_iter_on_finetune`` (True)
                  ``share_frozen_modules`` (True) — rebind identical FROZEN
                      submodules across generators to one instance; see
                      ``_SHAREABLE_FROZEN_MODULES``.
                  ``share_judge_encoders`` (True) — the same for the frozen
                      encoders inside JUDGES, across judges and across judge
                      classes; see ``_SHAREABLE_JUDGE_MODULES``. An N-encoder x
                      2-channel FD ensemble goes from 2N resident trunks to N.
                  ``strip_reconstructible_weights`` (False) — omit from the
                      checkpoint the generator weights construction rebuilds from
                      ``init_from`` anyway; see
                      ``_reconstructible_state_prefixes`` for exactly which, and
                      why the main generator is never among them. ``share_*``
                      above save RUNTIME memory; this is the checkpoint-bytes
                      half, and on a DMD recipe it is most of the file. Off by
                      default because it trades self-contained checkpoints for
                      a dependency on the ``init_from`` URLs still resolving.
                  ``gt_resize_antialias`` (False) — low-pass the ground truth
                      when ``ctx.render`` / ``ctx.gt_views`` DOWNSAMPLE it. Only
                      fires when a loss overrides the render size below what the
                      dataloader delivers, and it matters because the estimate
                      side is rasterised at the target size (band-limited) while
                      this side is resampled — so an aliased target is a
                      systematic estimate-vs-target difference. Off by default
                      because it changes pixel values; it is one switch per run
                      rather than per loss, since ``gt_views`` memoizes on
                      ``(rollout, views, size)`` and two losses disagreeing would
                      silently share whichever ran first.
                  ``log_context_stats`` (True) — logs ``{phase}/num_rollouts``,
                      ``num_decodes``, ``num_renders`` and the buffer counters.

                NOTE the gradient probes are NOT here. They live in
                ``phases[].probe`` (see ``spec.ProbeSpec``) because their cadences are in
                units of a specific phase's updates — as ``optim_config`` keys compared
                against ``train_iter`` they could silently never fire.

                Forwarded onto each generator's TOKENIZER ``optim_config``, which is
                where ``LightTokenizationTrainer`` reads them from (setting them here
                is the only way to reach it):
                  ``gs_decoder_use_grad_checkpointing``,
                  ``lpips_use_grad_checkpointing``, ``max_lpips_size``.

                Validation sampling / FID:
                  ``max_sampling_num_batches`` (-1 = unlimited)
                  ``fid_width_px`` / ``fid_height_px`` (518) — the INTERMEDIATE size
                      images are accumulated at; cleanfid then resizes to 299.

                Image plots:
                  ``train_plot_every_iters`` (500; <= 0 disables)
                  ``train_plot_samplers`` / ``valid_plot_samplers`` — lists of
                      ``valid_samplers`` names. None (default) = ALL of them; ``[]`` =
                      off for that split. Two knobs because a validation plot only adds
                      a render (the FID pass already paid for the rollout and decode)
                      while a training plot adds a whole rollout + decode + render.
                      Validation additionally plots only samplers ACTIVE that epoch, so
                      an ``every_n_val`` sampler is never rolled out just to draw it.
                  ``plot_num_views`` (4), ``plot_num_samples`` (4)
                  ``plot_width_px`` / ``plot_height_px`` (256)

                Also read by ``BaseTrainer`` / ``scripts/train.py`` rather than by
                this class: ``val_check_interval``, ``max_epochs``, ``max_steps``,
                ``num_sanity_val_steps``, ``batch_size``, ``gradient_clip_val``.
            generators:
                The ``generators`` block; see ``spec.GeneratorSpec``.
            phases:
                The ``phases`` list in execution order; see ``spec.PhaseSpec``. Each
                entry declares its own nested ``losses``; there is no separate
                top-level losses block.
            discriminators:
                The ``discriminators`` block, or None. Not implemented yet.
            rollouts:
                The ``rollouts`` block, or None.
            buffers:
                The ``buffers`` block, or None; see ``spec.BufferSpec``.
            judges:
                The ``judges`` block, or None; see ``spec.JudgeSpec``. Frozen scoring
                models (CLIP / SigLIP / preference models) built once per RECIPE and
                shared by every loss naming them -- NOT once per generator, which is
                what building them inside a generator would give.
            cameras:
                The ``cameras`` block, or None; see ``spec.CameraSpec``. Named recipes for
                SYNTHESIZING poses, so a judge can score a different novel viewpoint every
                iteration instead of the fixed set the dataloader delivers. Holds no state
                and builds no module -- unlike ``judges`` it is pure config, read by
                ``_StepContext.render``.
            valid_samplers:
                The ``valid_samplers`` list, or None.
            main_generator:
                Which generator owns the "primary" weights. Auto-derived when
                exactly one generator is trainable. It decides which generator a
                bare ``LiToDiTTrainer`` checkpoint is remapped into on finetune, so
                it must be explicit when ambiguous.
            tracked_phase:
                Which phase's ``optimizer.step()`` advances Lightning's
                ``global_step``; every other phase steps uncounted. Without this an
                N-phase run advances it ~Nx per iteration, so checkpoint filenames,
                ``every_n_train_steps`` and ``max_steps`` all silently mean something
                different per recipe. Auto-derived when exactly one phase steps on
                every iteration.
            unassigned_ok:
                Module paths whose trainable parameters are deliberately owned by
                no optimizer (exempt from the assignment-completeness assert).
            run_label:
                Free text for logging / run naming. No behavior.
            debug:
                Extra finite-value assertions on every loss.
        """
        super().__init__()
        self.save_hyperparameters()

        # Manual optimization: we drive N optimizers ourselves. Set before anything
        # can call `self.optimizers()`.
        self.automatic_optimization = False

        self.optim_config = optim_config
        self.run_label = run_label
        self.debug = debug

        # ---- 1. Validate the declaration (pure; no torch, no I/O) ----
        self.spec: spec_mod.TrainingSpec = spec_mod.resolve_training_spec(
            generators=generators,
            phases=phases,
            discriminators=discriminators,
            rollouts=rollouts,
            buffers=buffers,
            judges=judges,
            cameras=cameras,
            valid_samplers=valid_samplers,
            main_generator=main_generator,
            tracked_phase=tracked_phase,
            unassigned_ok=unassigned_ok,
        )
        loss_types_mod.assert_registry_complete()
        cameras_mod.assert_camera_registry_complete()

        # Replay pools of past rollout samples, one per (name, split). A PLAIN attribute,
        # not a registered buffer: keeping it out of `state_dict` avoids a resume-time
        # shape landmine for storage that refills within `capacity` iterations anyway,
        # and the contents live on the host, so there is nothing for `.to(device)` to do.
        self._rollout_buffers: T.Dict[T.Tuple[str, str], buffers_mod._RolloutBuffer] = (
            buffers_mod.build_rollout_buffers(buffers=self.spec.buffers)
        )

        # ---- 2. Construct generators ----
        # Dotted paths of submodules that must be re-pinned to eval() on every
        # `train()` call; see the `train` override for why this is necessary.
        self._frozen_module_paths: T.List[str] = []
        # Checkpoints read during construction, cached by URL: three DMD generators
        # share one source file, and without this that is three torch.load calls of
        # a multi-GB file on every rank at startup.
        self._ckpt_cache: T.Dict[str, T.Dict[str, T.Any]] = {}
        #: Optimizer ids already checked by `_assert_every_owned_param_got_gradient`.
        self._grad_coverage_checked: T.Set[int] = set()
        #: Generators whose conditioning resolution has been compared against a real
        #: batch by `_BatchCache._warn_once_if_upsampling`. Process-level, so the
        #: warning fires once per run rather than once per batch.
        self._cond_resolution_warned: T.Set[str] = set()
        # Generators whose `init_from` checkpoint actually contained EMA weights.
        # `ema.replace_live_weights` asserts against this: ModelEmaV2 always builds an
        # EMA module (deepcopying live), so without this we could not tell a real EMA
        # from a copy of live, and the replace would silently do nothing.
        self._generators_with_loaded_ema: T.Set[str] = set()
        # The RESOLVED {target, params} each generator was built from, recorded so a
        # checkpoint written by this class is self-describing for its generators the
        # same way `init_from` relies on a LiToDiTTrainer checkpoint being
        # self-describing. Without it, exporting a bare generator checkpoint would
        # have to re-fetch every init_from source just to recover an architecture.
        self._resolved_generator_configs: T.Dict[str, T.Dict[str, T.Any]] = {}
        # {generator: int} count of EMA updates applied, logged so the real rate is
        # visible: under a phase ratio the EMA advances once per UPDATE, not per
        # iteration, so a decay of 0.999 has a longer horizon than it looks.
        self._ema_num_updates: T.Dict[str, int] = {}

        self.generators = nn.ModuleDict()
        for name, gspec in self.spec.generators.items():
            self.generators[name] = self._build_generator(gspec=gspec)

        # The cache can be large; drop it as soon as construction is done.
        self._ckpt_cache = {}

        if self.optim_config.get("share_frozen_modules", True):
            self._share_frozen_modules()
        if self.optim_config.get("strip_reconstructible_weights", False):
            self._report_reconstructible_strip()
        self._configure_tokenizer_render_knobs()
        self._report_conditioning()
        self._warn_generator_owned_fd_modules()

        # ---- 3. Construct discriminators (not implemented) ----
        self.discriminators = nn.ModuleDict()
        if self.spec.discriminators:
            raise NotImplementedError(
                "discriminators are not implemented; they arrive with the gan_d / gan_g losses. "
                "See documentation/multi-trainer-design.md §9."
            )

        # ---- 3b. Construct judges ----
        # Frozen scoring models (CLIP / SigLIP / PickScore / HPSv3) shared by every loss that
        # names them. Built HERE, not inside a generator: a judge is per-RECIPE, so per-generator
        # construction would instantiate a multi-GB preference model once per generator -- three
        # times in a DMD recipe. Everything else falls out of mechanisms that already exist:
        # `nn.ModuleDict` on a LightningModule gets moved by Lightning, `_select_params` filters
        # on `requires_grad` so no optimizer claims them, and
        # `_assert_param_assignment_complete` skips frozen parameters so none needs an
        # `unassigned_ok` entry.
        self.judges = nn.ModuleDict()
        for name, jspec in self.spec.judges.items():
            # No isinstance check beyond what ModuleDict enforces. There is deliberately no judge
            # base class: the property that matters -- actually frozen -- is checked EXACTLY by
            # `_assert_declared_frozen_is_frozen` through the path registered below, which
            # observes `requires_grad` rather than trusting an inherited marker. See
            # documentation/reward-loss-design.md §2.
            self.judges[name] = config_utils.instantiate_from_config(config=jspec.config)
            self._frozen_module_paths.append(f"judges.{name}")
        self._share_judge_encoders()

        # ---- 4. Schedule counter ----
        # Our own per-iteration counter. We do NOT use `self.global_step`: under
        # manual optimization Lightning increments it once per `optimizer.step()`,
        # so with N phases it advances by up to N per iteration and irregularly,
        # making `global_step % every_n_iters` meaningless. A registered buffer is
        # saved in the checkpoint, so schedules survive a resume; it is reset on a
        # cross-recipe finetune (see `on_train_start`).
        self.register_buffer("train_iter", torch.zeros((), dtype=torch.long))

        # ---- 5. Validation accumulators ----
        # sampler name (plus "gt") -> list of gathered uint8 image batches. Only rank
        # 0 holds images, so nothing rank-uniform may be decided from these.
        self.validation_images: T.Dict[str, T.List[torch.Tensor]] = {}
        self._num_validations_done = 0
        # How many batches fed the sampler buckets this validation epoch. Counted on
        # EVERY rank precisely because `validation_images` is rank-0-only: see
        # `on_validation_epoch_end` for why the epoch-end path must not branch on
        # anything only rank 0 can see.
        self._num_sampler_batches = 0

        # Set by `load_state_dict`; consulted in `on_train_start`.
        self._loaded_state_dict_keys: T.Set[str] = set()
        # Judge state bytes are reported on the FIRST save only -- the number is fixed by the
        # judges' shapes, so repeating it every checkpoint would be noise.
        self._judge_state_bytes_reported = False
        # Plot failures are swallowed (a visualization must not kill a run) but the
        # first reason is printed; see _plot_sample_grid.
        self._plot_failure_reported = False

        self._assert_step_hooks_present()
        if self.global_rank == 0:
            tracked = self.spec.phase(self.spec.tracked_phase).schedule
            note = (
                ""
                if (tracked.every_n_iters == 1 and tracked.first_iter == 0 and tracked.updates_per_iter == 1)
                else " (SCHEDULED -- global_step stalls when this phase does not step)"
            )
            print(
                f"[multi] global_step tracks phase {self.spec.tracked_phase!r}{note}; "
                f"the other {len(self.spec.phases) - 1} phase(s) step uncounted",
                flush=True,
            )

        # Resolve both plot selections now so a typo'd or removed key fails at startup
        # rather than at the first plot -- which, being inside a best-effort try, would
        # otherwise surface as "plots silently stopped".
        self._plot_sampler_specs(split="train")
        self._plot_sampler_specs(split="valid")

        # Asking for plots with nothing to sample from would silently produce none --
        # but only complain when the request was EXPLICIT. Left at its default, plots
        # are simply off for a config that declares no samplers, which is what a
        # loss-only config should get without having to opt out.
        if int(self.optim_config.get("train_plot_every_iters", 500)) > 0:
            assert "train_plot_every_iters" not in self.optim_config or self._plot_sampler_specs(split="train"), (
                "optim_config.train_plot_every_iters > 0 but no train plot samplers resolve, so there "
                "is no sampling recipe to plot with. Declare a `valid_samplers` entry (plots deliberately "
                "reuse a validation sampler so the pictures match the metric), or set "
                "train_plot_every_iters: 0."
            )

        self._print_resolved_spec()

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _load_generator_source(self, url: str) -> T.Dict[str, T.Any]:
        """Read a generator checkpoint once, cached by URL for this ``__init__``.

        A checkpoint is self-describing: ``checkpoint["config"]["plm_config"]`` is
        the config that built it. That is what makes ``init_from`` able to supply
        the architecture as well as the weights — and it eliminates a whole class
        of bug, because the architecture cannot mismatch its own weights. (Compare
        ``convert_1head_to_multihead_state_dict`` and the
        ``imf_convert_1head_to_multihead`` flag, which exist because it did.)

        The download is cached under ``$LITO_CACHE_DIR/checkpoints`` (default
        ``artifacts/checkpoints``), shared across ranks and restarts. There is no per-process
        alternative and no knob to select one: ``safe_fetch`` makes the shared path safe, so the
        ephemeral variant this used to have was pure cost. See ``lito_dit_trainer.__init__``.

        Args:
            url: Local path or ``http(s)://`` URL of the checkpoint.

        Returns:
            dict with:
                plm_config: ``{target, params}`` that built the checkpoint.
                state_dict: The checkpoint's ``state_dict``.

        Raises:
            AssertionError: If the checkpoint carries no embedded config.
        """
        if url in self._ckpt_cache:
            return self._ckpt_cache[url]

        print(f"[multi] loading generator checkpoint {url}", flush=True)
        # Same helper (and therefore the same cache layout) `st_model_utils.load_model` uses, so one
        # cache serves both. Shared across ranks and restarts, and safe to share because
        # `fetch_checkpoint` goes through `safe_fetch`; see `lito_dit_trainer.__init__`.
        from lito.eval_scripts.st_model_utils import fetch_checkpoint

        local = fetch_checkpoint(
            checkpoint_url=url,
            download_dir_root=str(cache_dirs.persistent_cache_dir("checkpoints")),
        )
        ckpt = torch.load(local, map_location="cpu", weights_only=False)
        assert "config" in ckpt and "plm_config" in ckpt["config"], (
            f"checkpoint {url} carries no embedded `config.plm_config`, so `init_from` cannot recover the "
            f"architecture. Supply an explicit `config:` for this generator instead."
        )
        self._ckpt_cache[url] = dict(
            # `scripts/train.py` sets `plm.config = input_config`, which may be an
            # OmegaConf node. Normalize to plain containers with interpolations
            # resolved, so the frozen spec never holds a live OmegaConf node and
            # `_deep_merge` cannot accidentally copy an unresolved reference.
            plm_config=spec_mod._as_plain(ckpt["config"]["plm_config"]),
            state_dict=ckpt["state_dict"],
        )
        return self._ckpt_cache[url]

    def _build_generator(self, gspec: spec_mod.GeneratorSpec) -> lito_dit_trainer.LiToDiTTrainer:
        """Instantiate one generator and apply its weights / freezing / cond wiring.

        Load order, stated so it is never inferred: ``init_from`` runs HERE, at
        construction. The outer ``finetune_checkpoint_url`` / resume
        ``load_state_dict`` runs afterwards and WINS for any key it carries. So a
        frozen teacher loaded via ``init_from`` is only safe if the outer checkpoint
        does not also contain ``generators.<teacher>.*`` —
        ``_report_generator_load`` makes which generators the outer load touched
        visible rather than inferred.

        Args:
            gspec: Validated generator spec.

        Returns:
            The constructed ``LiToDiTTrainer``.
        """
        # ---- resolve the config ----
        if gspec.init_from is not None:
            src_config = self._load_generator_source(url=gspec.init_from)
            if gspec.config is not None:
                # Explicit config wins over the checkpoint's; the spec already
                # demanded allow_unsafe_overrides for this combination, because the
                # weights are then loaded against an architecture they did not come
                # from.
                plm_config = copy.deepcopy(dict(gspec.config))
            else:
                plm_config = copy.deepcopy(dict(src_config["plm_config"]))
            if gspec.config_overrides:
                plm_config["params"] = _deep_merge(
                    base=plm_config.get("params", {}),
                    override=gspec.config_overrides,
                )
                if gspec.allow_unsafe_overrides and self.global_rank == 0:
                    unsafe = sorted(set(gspec.config_overrides) - spec_mod.SAFE_OVERRIDE_KEYS)
                    if unsafe:
                        print(
                            f"[multi] WARNING generators.{gspec.name}: applying UNSAFE config_overrides "
                            f"{unsafe} on top of `init_from` weights. Shape changes will raise at load; "
                            f"`latent_mean` / `latent_std` / `pretrained_model_checkpoint_url` will NOT — "
                            f"they silently change what a latent means.",
                            flush=True,
                        )
        else:
            src_config = None
            plm_config = dict(gspec.config)

        # Conditioning knobs stated on the spec win over whatever the config or the
        # `init_from` checkpoint carried. Injected here, ABOVE the resolved-config
        # record, precisely because -- unlike the debug cache dir below -- the
        # resolution IS part of the architecture this run trained at, so a checkpoint
        # written by this run (and anything exported from it) must carry it. Otherwise
        # exporting a generator that ran at 518 would hand back a config claiming
        # whatever its ancestor checkpoint said.
        cond_overrides = gspec.cond_overrides
        if cond_overrides:
            plm_config = _deep_merge(base=plm_config, override={"params": cond_overrides})

        # Nothing is injected into `plm_config` after this point, so what is recorded IS what built
        # the generator. That used to need a comment warning that a local cache path was injected
        # below and must not be recorded; the injection is gone -- each generator now resolves the
        # checkpoint cache itself from `cache_dirs`, so there is nothing to forward and no local path
        # that could leak into a checkpoint's exported config.
        self._resolved_generator_configs[gspec.name] = copy.deepcopy(plm_config)

        gen: lito_dit_trainer.LiToDiTTrainer = config_utils.instantiate_from_config(plm_config)
        assert isinstance(gen, lito_dit_trainer.LiToDiTTrainer), (
            f"generators.{gspec.name}.config.target must build a LiToDiTTrainer, got {type(gen).__name__}"
        )

        # ---- apply weights ----
        if src_config is not None:
            if any(k.startswith("velocity_estimator_ema.") for k in src_config["state_dict"]):
                self._generators_with_loaded_ema.add(gspec.name)
            result = gen.load_state_dict(src_config["state_dict"], strict=False)
            self._assert_velocity_estimator_loaded(
                where=f"generators.{gspec.name} init_from",
                missing_keys=result.missing_keys,
                state_dict_keys=src_config["state_dict"].keys(),
                prefix="velocity_estimator.",
            )
            from lito.eval_scripts.st_model_utils import assert_tokenizer_loaded

            assert_tokenizer_loaded(model=gen, state_dict=src_config["state_dict"], checkpoint_url=gspec.init_from)
            if self.global_rank == 0 and result.unexpected_keys:
                print(
                    f"[multi] generators.{gspec.name}: {len(result.unexpected_keys)} unexpected key(s) in "
                    f"init_from checkpoint (first few: {sorted(result.unexpected_keys)[:5]})",
                    flush=True,
                )

        # ---- freezing ----
        if not gspec.trainable:
            # freeze the whole gen
            gen.freeze()  # requires_grad=False + .eval()
            self._frozen_module_paths.append(gspec.module_path)
        else:
            # freeze only the freeze_submodules (not the whole gen)
            for sub in gspec.freeze_submodules:
                module = _get_submodule(gen, sub)
                for p in module.parameters():
                    p.requires_grad_(False)
                module.eval()
                self._frozen_module_paths.append(f"{gspec.module_path}.{sub}")

        # The tokenizer is always frozen inside LiToDiTTrainer.__init__, but that
        # `.eval()` is constructor-time only — see the `train` override.
        self._frozen_module_paths.append(f"{gspec.module_path}.pretrained_tokenizer")
        if getattr(gen, "pretrained_generator", None) is not None:
            self._frozen_module_paths.append(f"{gspec.module_path}.pretrained_generator")

        # SpatialDinov2 freezes and eval()s its DINO trunk in __init__ but has no
        # train() override, so Lightning's model.train() would put it back into
        # train mode. Its weights are frozen in EVERY configuration -- only the
        # learnable head on top is ever trained -- so pin it unconditionally, even
        # when the surrounding patch_encoder is trainable.
        if getattr(gen, "patch_encoder", None) is not None:
            if getattr(gen.patch_encoder, "dinov2_model", None) is not None:
                self._frozen_module_paths.append(f"{gspec.module_path}.patch_encoder.dinov2_model")

        self._setup_ema(gen=gen, gspec=gspec)
        return gen

    def _setup_ema(
        self,
        gen: lito_dit_trainer.LiToDiTTrainer,
        gspec: spec_mod.GeneratorSpec,
    ):
        """Freeze, optionally drop, and configure a generator's EMA weight copies.

        ``timm``'s ``ModelEmaV2.__init__`` does only ``deepcopy(model)`` plus
        ``.eval()`` — it never sets ``requires_grad=False``, and that ``.eval()`` is
        constructor-time only. So without this, every generator arrives with a whole
        duplicate velocity estimator that is marked trainable and will be flipped
        back into train mode by Lightning's ``model.train()``.

        Three things happen here:

        1. **Freeze + eval-pin.** Left trainable, the copy is reported by
           ``_assert_param_assignment_complete`` as unclaimed and aborts the run at
           ``configure_optimizers``; claiming it in a phase instead would be worse,
           since AdamW would hold state for a second full model. Left in train mode,
           a DiT with ``drop_path > 0`` applies stochastic depth inside EMA forwards.
        2. **Drop when nothing reads it** (``ema.keep``). For an auxiliary trainable
           generator — DMD's fake-score network, say — the EMA is a whole DiT of
           memory and checkpoint bytes that nothing ever looks at. Dropping is
           always EXPLICIT (``keep: false``); the default is ``true``. ``keep`` used
           to be tri-state, with ``null`` auto-resolving from four separate inputs,
           and ``_validate_ema`` now covers the case that made auto tempting: it
           refuses ``keep: false`` on a generator some rollout or sampler reads with
           ``use_ema: true``.
        3. **Apply decay overrides.** ``ModelEmaV2.decay`` is a plain attribute, so
           the ``ema:`` block can set it without touching the generator's config.

        Args:
            gen: The constructed generator.
            gspec: Its spec, for ``ema`` and the eval-pin module paths.
        """
        self._maybe_replace_live_weights_with_ema(gen=gen, gspec=gspec)
        # `ema.keep` is a plain bool now (default True). It used to be tri-state, with
        # None meaning 'auto: keep it if something reads it' -- inference over four
        # inputs, which is exactly the implicitness this schema is removing. The cost
        # is memory for EMA copies nothing reads; set `keep: false` for those.
        keep = gspec.ema.keep

        for attr, decay_override in (
            ("velocity_estimator_ema", gspec.ema.decay),
            ("velocity_estimator_ema_target", gspec.ema.decay_target),
        ):
            ema = getattr(gen, attr, None)
            if ema is None:
                continue

            # Both slots follow the same single bool. This used to fork -- slot 1 could
            # be dropped by the auto-resolution, slot 2 only by an explicit false --
            # but with `keep` a plain bool `not keep` and `keep is False` are the same
            # test, so the fork was two spellings of one condition.
            if not keep:
                setattr(gen, attr, None)
                if self.global_rank == 0:
                    print(
                        f"[multi] generators.{gspec.name}: dropped {attr} (ema.keep is false)",
                        flush=True,
                    )
                continue

            for p in ema.parameters():
                p.requires_grad_(False)
            ema.eval()
            if decay_override is not None:
                ema.decay = float(decay_override)
            self._frozen_module_paths.append(f"{gspec.module_path}.{attr}")

    def _maybe_replace_live_weights_with_ema(
        self,
        gen: lito_dit_trainer.LiToDiTTrainer,
        gspec: spec_mod.GeneratorSpec,
    ):
        """Copy the EMA weights over the live estimator, once, if the spec asks.

        For a frozen reference whose source run set ``eval_ema: True``, the EMA copy is
        the model that would be shipped -- so without this the reference is the non-EMA
        weights, which nobody ships. Doing it here rather than plumbing a selector to
        every reader means EVERY consumer sees the right weights: the DMD denoisers,
        rollouts, samplers, plots and export alike.

        A value copy rather than rebinding ``velocity_estimator = ema.module``. The two
        are observably identical afterwards and cost the same memory (``ModelEmaV2``
        already deepcopied at construction), but rebinding hands the generator a module
        this method is about to freeze and eval-pin -- so a TRAINABLE generator would end
        up with a live estimator at ``requires_grad=False``, whose phase then selects zero
        parameters and aborts ``configure_optimizers``. Copying values leaves every
        structural property where it was.

        Runs BEFORE the keep decision and the freezing, both of which read the result.

        Args:
            gen: The constructed generator, already loaded from ``init_from``.
            gspec: Its spec.

        Raises:
            AssertionError: If there is no EMA module, or the checkpoint supplied no EMA
                weights (in which case the copy would be a silent no-op).
        """
        if not gspec.ema.replace_live_weights:
            return

        ema = getattr(gen, "velocity_estimator_ema", None)
        assert ema is not None, (
            f"generators.{gspec.name}.ema.replace_live_weights is set, but this generator has no "
            f"velocity_estimator_ema to copy from."
        )
        # `ModelEmaV2.__init__` deepcopies the LIVE weights, so an EMA module always
        # exists -- it just holds a copy of live when the checkpoint had no EMA of its
        # own. Copying that would be a no-op, and silently leave the non-EMA weights in
        # place, which is the exact bug this option exists to fix.
        assert gspec.name in self._generators_with_loaded_ema, (
            f"generators.{gspec.name}.ema.replace_live_weights is set, but its `init_from` checkpoint "
            f"contains no `velocity_estimator_ema.*` keys -- so the EMA module is just a copy of the "
            f"live weights and this would silently do nothing. Either the checkpoint has no EMA "
            f"(remove the option) or it was not loaded via init_from."
        )

        gen.velocity_estimator.load_state_dict(ema.module.state_dict())
        if self.global_rank == 0:
            print(
                f"[multi] generators.{gspec.name}: replaced live velocity_estimator weights with its EMA "
                f"(ema.replace_live_weights)",
                flush=True,
            )

    #: Frozen submodules that may be rebound across generators, as
    #: ``(dotted path relative to the generator, generator attribute that identifies it)``.
    #:
    #: Rule: **share frozen modules; never share trainable ones.** Both entries are
    #: frozen in EVERY configuration, which is what makes them unconditionally safe:
    #:
    #:   ``pretrained_tokenizer``       frozen by ``LiToDiTTrainer.__init__``, and the
    #:                                  latent space has to match anyway for any
    #:                                  cross-generator loss to mean anything.
    #:   ``patch_encoder.dinov2_model`` the DINO ViT itself -- ``SpatialDinov2.__init__``
    #:                                  ``.eval()``s it and clears ``requires_grad`` on
    #:                                  every parameter. ~304M params, so ~1.2 GB fp32 per
    #:                                  avoided duplicate.
    #:
    #: NOTE the second entry is the DINO **inside** the patch encoder, not the encoder.
    #: ``SpatialDinov2`` also owns ``learnable_model``, ``learnable_linear_layernorm``,
    #: ``learnable_paddings`` and ``learnable_joint_layernorm`` -- all trainable. Aliasing
    #: the wrapper would couple one generator's conditioning to another phase's optimizer,
    #: AND make those parameters' names depend on generator declaration order, since
    #: ``named_parameters(remove_duplicate=True)`` keeps the first name it encounters.
    #: Keeping the boundary at ``dinov2_model`` means the rule holds unconditionally, with
    #: no interaction with ``freeze_submodules``.
    #:
    #: The KEY has to determine the module's behavior, not just its weights.
    #: ``patch_encoder_name`` is used rather than the DINO variant because it also selects
    #: ``dino_layer_idxs`` and ``dino_normalize_tokens``, and BOTH live on the trunk
    #: (``Dinov2.layer_idxs`` / ``.normalize``) and are read at forward time. Two encoders
    #: can share ``model_type="dinov2_vitl14_reg"`` while extracting different layers --
    #: ``dinov2_vitl14_reg_rgba`` takes ``[-1]``, ``dinov2_vitl14_reg_rgba_4_11_17_23``
    #: takes ``[4, 11, 17, 23]`` -- so keying on the variant alone would silently give one
    #: generator the other's layer selection.
    _SHAREABLE_FROZEN_MODULES: T.Tuple[T.Tuple[str, str], ...] = (
        ("pretrained_tokenizer", "pretrained_model_checkpoint_url"),
        ("patch_encoder.dinov2_model", "patch_encoder_name"),
    )

    def _share_frozen_modules(self):
        """Rebind identical frozen submodules across generators to one instance.

        See ``_SHAREABLE_FROZEN_MODULES`` for what is shared, what deliberately is not,
        and how the sharing key is chosen.

        Two consequences of Python-level aliasing worth knowing:
        ``named_parameters(remove_duplicate=True)`` (the default) dedups a shared module,
        so optimizer selectors and the assignment-completeness assert see it once --
        harmless here since every shared module is frozen and therefore skipped by that
        assert anyway. ``state_dict()`` does NOT dedup, so the checkpoint still carries
        each shared module under every generator prefix: this saves RUNTIME memory, not
        checkpoint bytes. It also does not save compute -- the module is shared, the
        forwards are not.
        """
        for path, key_attr in self._SHAREABLE_FROZEN_MODULES:
            self._share_one_frozen_module(path=path, key_attr=key_attr)

    def _share_one_frozen_module(self, path: str, key_attr: str):
        """Rebind one frozen submodule across every generator that agrees on its key.

        Args:
            path: Dotted submodule path relative to a generator.
            key_attr: Generator attribute whose value identifies the module. Generators
                sharing a value share the module; a generator whose value is None is
                left alone.

        Raises:
            AssertionError: If the donor module has trainable parameters, which would
                couple two generators to one optimizer.
        """
        donor_by_key: T.Dict[T.Any, str] = {}
        for name in self.spec.generators:
            gen = self.generators[name]
            key = getattr(gen, key_attr, None)
            if key is None:
                # e.g. the tokenizer arrived via pretrained_dit_checkpoint_url rather
                # than pretrained_model_checkpoint_url. Leave it alone.
                continue
            if _get_submodule(gen, path, missing_ok=True) is None:
                continue

            if key not in donor_by_key:
                donor_by_key[key] = name
                continue

            donor_name = donor_by_key[key]
            shared = _get_submodule(self.generators[donor_name], path)
            assert all(not p.requires_grad for p in shared.parameters()), (
                f"refusing to share generators.{donor_name}.{path} with generators.{name}: it has "
                f"trainable parameters, so sharing would couple two generators to one optimizer -- and "
                f"would make those parameters' names depend on generator declaration order. Only "
                f"unconditionally frozen modules belong in _SHAREABLE_FROZEN_MODULES."
            )
            # The key is a CONFIG string while the weights come from each generator's own
            # `init_from` checkpoint, loaded above -- so two generators can agree on
            # `patch_encoder_name` and still hold different trunks, and sharing then silently
            # discards one of them. WARN rather than raise: this sharing already ships and
            # works, and with real checkpoints the two are loaded from the same URL, so a
            # difference is either a genuine anomaly or a module that was randomly initialized
            # rather than loaded. Turning a working path into a startup crash over that trade is
            # the wrong way round -- the diagnostic is what was missing, not the failure.
            diff = _same_state_diff(a=shared, b=_get_submodule(gen, path))
            if diff is not None and self.global_rank == 0:
                print(
                    f"[multi] WARNING sharing generators.{name}.{path} with generators.{donor_name} "
                    f"({key_attr}={key}), but {diff}. The donor's state wins under BOTH names. Expected "
                    f"for a randomly-initialized module; for a loaded one it means the two came from "
                    f"different sources.",
                    flush=True,
                )
            parent_path, _, attr = path.rpartition(".")
            parent = _get_submodule(gen, parent_path) if parent_path else gen
            setattr(parent, attr, shared)
            if self.global_rank == 0:
                print(
                    f"[multi] generators.{name}.{path} -> shared with generators.{donor_name} (same {key_attr}={key})",
                    flush=True,
                )

    def _reconstructible_state_prefixes(self) -> T.Dict[str, T.Tuple[str, ...]]:
        """Generator state this trainer's OWN construction restores, so the checkpoint need not.

        The same argument the judge strip rests on, applied to generators: a weight that
        ``__init__`` puts back byte-for-byte is dead weight in the file. It is worth more here
        than for judges, because a DMD recipe's duplication is structural -- three generators off
        one ``init_from`` write three copies of one tokenizer and one DINO trunk, and
        ``share_frozen_modules`` does NOT help (``state_dict()`` does not dedup aliases; see
        ``_share_frozen_modules``).

        WHAT QUALIFIES, and the reconstruction argument for each:

        * **A whole ``trainable: false`` generator.** Nothing mutates it after construction: no
          optimizer can own it (``_assert_param_assignment_complete`` skips frozen params) and
          ``_update_emas`` returns early on ``not gspec.trainable``, so even a kept EMA copy is
          frozen at its construction value. ``init_from`` -- plus any
          ``ema.replace_live_weights``, which is applied in ``_setup_ema`` at construction --
          reproduces it exactly.
        * **Each OTHER generator's entries from ``_SHAREABLE_FROZEN_MODULES``** (the tokenizer and
          the DINO trunk). That table is already curated as "frozen AND stateless", which is the
          same predicate this needs; reusing it means the two features cannot drift apart about
          what counts as frozen.

        WHAT DOES NOT, and why the omissions are the load-bearing part:

        * **The main generator, entirely.** ``scripts/export_generator_ckpt.py`` is deliberately
          offline (see ``multi/export.py``) and reads exactly this generator, tokenizer included.
          Stripping it would trade a training-time saving for a download on every export.
        * **A generator with no ``init_from``.** Its weights came from a random init that this
          process will not reproduce, so "reconstructible" is simply false for it.
        * **``velocity_estimator_ema`` of a TRAINABLE generator.** Frozen, and therefore in
          ``_frozen_module_paths`` -- which is exactly why that registry is NOT the basis here. It
          is the run's accumulated average, unrebuildable, and it is what
          ``model_saving_monitor_loss`` ranks on. Same class of mistake as stripping an
          ``FDLoss``'s queues.

        Returns:
            ``{generator name: key prefixes RELATIVE to ``generators.<name>.``}``. A ``""`` entry
            means the whole generator. Empty dict when nothing qualifies.
        """
        out: T.Dict[str, T.Tuple[str, ...]] = {}
        for name, gspec in self.spec.generators.items():
            if name == self.spec.main_generator or gspec.init_from is None:
                continue
            if not gspec.trainable:
                out[name] = ("",)
                continue
            gen = self.generators[name]
            paths = tuple(
                f"{path}."
                for path, _ in self._SHAREABLE_FROZEN_MODULES
                if _get_submodule(gen, path, missing_ok=True) is not None
            )
            if paths:
                out[name] = paths
        return out

    def _report_reconstructible_strip(self):
        """Print what ``strip_reconstructible_weights`` will omit, at STARTUP rather than at save.

        A knob that silently drops gigabytes out of every checkpoint has to be visible in the
        startup log next to the ``share_frozen_modules`` lines it complements -- not discovered
        later from a file that turned out not to contain what someone assumed. Printing it here
        also catches the inert case (a single-generator recipe, or generators built from
        ``config`` rather than ``init_from``), which otherwise looks identical to a working one.
        """
        if self.global_rank != 0:
            return
        prefixes = self._reconstructible_state_prefixes()
        if not prefixes:
            print(
                "[multi] WARNING strip_reconstructible_weights is on but nothing qualifies: no "
                "non-main generator has an `init_from` to rebuild from. The checkpoint is unchanged.",
                flush=True,
            )
            return
        for name, rel in sorted(prefixes.items()):
            state = self.generators[name].state_dict()
            nbytes = sum(
                v.numel() * v.element_size()
                for k, v in state.items()
                if k.startswith(rel) and isinstance(v, torch.Tensor)
            )
            what = "whole generator (trainable: false)" if rel == ("",) else ", ".join(r.rstrip(".") for r in rel)
            print(
                f"[multi] checkpoint omits generators.{name}: {what} -- {nbytes / 1e6:.1f} MB, rebuilt from init_from",
                flush=True,
            )

    #: Which JUDGE CLASSES hold a frozen, shareable submodule, and what that submodule is.
    #:
    #:     judge class -> (attribute on the judge, the type that attribute must have)
    #:
    #: Keyed by judge class rather than by "try these attribute names on everything", so the table
    #: reads as a statement about each judge -- and so a class listed here whose attribute has been
    #: renamed FAILS instead of silently sharing nothing (the symptom of which is gigabytes of
    #: duplicated weights, not an error). A judge that is not listed is skipped.
    #:
    #: The declared TYPE is a contract, not decoration. The sharing key is
    #: `(type(module), module.name)`, and `FeatureEncoder.name` is by construction the canonical
    #: string `build_feature_encoder` was called with -- so equal names mean an interchangeable
    #: module. A judge that put something else in `encoder` would key on an attribute meaning
    #: something different; the isinstance check is what stops that.
    #:
    #: SHARE THE ENCODER, NEVER PER-INSTANCE STATE. `FDLoss.gen_queues` / `ref_queues` are
    #: per-DISTRIBUTION running statistics; sharing them across an rgb and an alpha judge would
    #: accumulate two different image distributions into one Sigma, which is not a distance
    #: between either -- and it would bypass `spec._validate_judge_exclusivity`, which catches the
    #: config-level version of the same mistake. Same rule as `_SHAREABLE_FROZEN_MODULES`: frozen
    #: AND stateless, or it does not belong here.
    _SHAREABLE_JUDGE_MODULES: T.Dict[type, T.Tuple[str, type]] = {
        fd_loss.FDLoss: ("encoder", feature_encoders.FeatureEncoder),
        clip_similarity_loss.CLIPSimilarityLoss: ("img_encoder", feature_encoders.FeatureEncoder),
        # ~16.6 GB of bf16 Qwen2-VL per instance, so this entry is worth more than the other two put
        # together: an `hpsv3` loss and a `paired_hps` loss in one A/B recipe otherwise hold two
        # copies. `PairedHPSv3Loss` matches by ISINSTANCE, which is exactly what
        # `_shareable_submodule` documents that choice for -- it needs no entry of its own.
        #
        # `nn.Module` rather than `Qwen2VLRewardModelBT` as the declared type, unlike the two above.
        # Naming the concrete class here would import the vendored `hpsv3` package (and transitively
        # `transformers`, which is in pyproject's `eval` extra, not the core deps) at module import
        # time -- the exact thing `hpsv3_loss._build_model`'s seam exists to prevent. So this type
        # check is weak; `_same_state_diff` in `_share_judge_encoders` is the strong one, and it is
        # the one that matters, since it compares the weights themselves.
        #
        # STATELESS holds: the only mutable state on an HPSv3 judge is `_ids_cache`, which lives on
        # the JUDGE and not on `.model`, so two judges sharing a backbone keep independent memos.
        hpsv3_loss.HPSv3Loss: ("model", nn.Module),
        # 1.84 GiB of bf16 CLIP-H-14 per instance (986M parameters, measured). Worth an entry for the same reason as HPSv3's and
        # at a smaller scale: two `pickscore` judges declared to A/B `bg_mode` or `use_logit_scale`
        # (both `__init__` arguments, so they genuinely need two judge instances) otherwise hold two
        # towers. `nn.Module` as the declared type for the same reason as above -- naming `CLIPModel`
        # here would import `transformers` at module import time, which `pickscore_loss._build_model`'s
        # seam exists to prevent.
        #
        # STATELESS holds: the judge's only mutable state is `_text_cache`, which lives on the JUDGE
        # and not on `.clip`, so two judges sharing a tower keep independent memos.
        #
        # `PairedPickScoreLoss` needs no entry of its own -- it subclasses `PickScoreLoss` and
        # `_shareable_submodule` matches by ISINSTANCE, so a `pickscore` judge and a
        # `paired_pickscore` judge in one A/B recipe hold ONE tower. Same mechanism as
        # `PairedHPSv3Loss` above.
        pickscore_loss.PickScoreLoss: ("clip", nn.Module),
    }

    def _shareable_submodule(self, judge: nn.Module) -> T.Optional[T.Tuple[str, nn.Module]]:
        """The ``(attribute, module)`` this judge offers for sharing, or None.

        Matched with ``isinstance`` rather than an exact ``type(judge)`` lookup so a subclass
        inherits its parent's entry — the alternative silently stops sharing the moment anyone
        subclasses a judge, which is the failure mode a memory optimization must not have.

        Args:
            judge: A constructed judge.

        Returns:
            ``(attribute name, the submodule)``, or None if this judge declares nothing shareable.

        Raises:
            AssertionError: If the judge matches more than one table entry, if the declared
                attribute is missing, or if it is not the declared type.
        """
        matches = [(cls, entry) for cls, entry in self._SHAREABLE_JUDGE_MODULES.items() if isinstance(judge, cls)]
        if not matches:
            return None
        assert len(matches) == 1, (
            f"{type(judge).__name__} matches {len(matches)} _SHAREABLE_JUDGE_MODULES entries "
            f"({[c.__name__ for c, _ in matches]}), so which submodule to share is ambiguous. Remove the "
            f"redundant entry, or give the subclass its own."
        )
        cls, (attr, expected_type) = matches[0]  # FDLoss, ("encoder", feature_encoders.FeatureEncoder)
        module = getattr(judge, attr, None)
        assert isinstance(module, expected_type), (
            f"_SHAREABLE_JUDGE_MODULES declares {cls.__name__}.{attr} as {expected_type.__name__}, but this "
            f"instance has {type(module).__name__}. Update the table alongside the class."
        )
        return attr, module  # "encoder", fdloss.encoder

    def _share_judge_encoders(self):
        """Rebind identical frozen encoders across judges to one instance.

        Cuts an N-encoder x 2-channel FD ensemble from 2N resident trunks to N, and shares ACROSS
        judge classes — a ``CLIPSimilarityLoss(encoder_name="siglip_so400m")`` and an
        ``FDLoss(name="siglip_so400m")`` hold the same encoder configuration, so they become one
        instance. Runs after every judge is constructed, so it never changes what a judge would
        have built on its own, only which object it points at.

        Two consequences of Python-level aliasing, both already true of ``_share_frozen_modules``:
        ``named_parameters()`` dedups (harmless — these are frozen and skipped by the assignment
        assert) and ``state_dict()`` does NOT (irrelevant — ``on_save_checkpoint`` strips a judge's
        encoder anyway).
        """
        if not self.optim_config.get("share_judge_encoders", True):
            return
        donor_by_key: T.Dict[T.Any, T.Tuple[str, nn.Module]] = {}  # (type, name) -> (judge name, module)
        for name in self.spec.judges:
            found = self._shareable_submodule(self.judges[name])
            if found is None:
                continue
            attr, module = found  # "encoder", fdloss.encoder
            key = (type(module), module.name)
            if key not in donor_by_key:
                donor_by_key[key] = (name, module)
                continue
            donor_name, shared = donor_by_key[key]
            # Same guard, same reason as `_share_one_frozen_module`: a trainable shared module
            # would couple two owners to one optimizer and make its parameter NAMES depend on
            # declaration order. Judge encoders are unconditionally frozen, so this never fires --
            # it is here so that stops being an assumption.
            assert all(not p.requires_grad for p in shared.parameters()), (
                f"refusing to share judges.{donor_name}.{attr} with judges.{name}: it has trainable "
                f"parameters. Only unconditionally frozen modules belong in _SHAREABLE_JUDGE_MODULES."
            )
            # A hard failure here, unlike the generator path's warning, because this sharing is
            # new and the encoders are fully determined by `build_feature_encoder(name)` -- so
            # two judges keyed the same and holding different weights means one of them did not
            # load what it claims, which is a bug whether or not they get aliased.
            diff = _same_state_diff(a=shared, b=module)
            assert diff is None, (
                f"refusing to share judges.{donor_name}.{attr} with judges.{name}: they are keyed as the "
                f"same encoder ({module.name!r}) but {diff}. One of the two loaded from a different "
                f"source -- e.g. a stale or partial cache. Fix the load, or set "
                f"`optim_config.share_judge_encoders: false`."
            )
            setattr(self.judges[name], attr, shared)
            if self.global_rank == 0:
                print(
                    f"[multi] judges.{name}.{attr} -> shared with judges.{donor_name} (same name={key[1]})",
                    flush=True,
                )

    #: Render / LPIPS knobs that ``LightTokenizationTrainer`` reads from ITS OWN
    #: ``optim_config`` (see ``lito_trainer.py`` lines ~467, ~492, ~1293), not from
    #: the caller's. Forwarding them is therefore the only way a multi-trainer config
    #: can control the gaussian-decoder / LPIPS memory behavior of the render path.
    _TOKENIZER_RENDER_KNOBS: T.Tuple[str, ...] = (
        "gs_decoder_use_grad_checkpointing",
        "lpips_use_grad_checkpointing",
        "max_lpips_size",
    )

    def _configure_tokenizer_render_knobs(self):
        """Forward the render / LPIPS knobs onto each generator's tokenizer.

        These three are read from ``self.optim_config`` INSIDE
        ``LightTokenizationTrainer``, so setting them on this trainer's own
        ``optim_config`` has no effect -- they have to be written onto the tokenizer.

        Done once here rather than per step. ``LiToDiTGanTrainer._compute_render_losses``
        attempts the same forwarding on every G step and gets it wrong twice: it
        writes to ``self.pretrained_generator`` (``None`` unless
        ``pretrained_dit_checkpoint_url`` is set, so it raises ``AttributeError`` for
        every shipped GAN config with a render loss enabled) and it assigns all three
        values to the SAME key, so the two LPIPS knobs are silently dropped.

        Only keys the config actually sets are forwarded, so the tokenizer's own
        configuration is not clobbered with defaults.
        """
        for name in self.spec.generators:
            tokenizer = getattr(self.generators[name], "pretrained_tokenizer", None)
            if tokenizer is None or not hasattr(tokenizer, "optim_config"):
                continue
            for key in self._TOKENIZER_RENDER_KNOBS:
                if key in self.optim_config:
                    tokenizer.optim_config[key] = self.optim_config[key]

    def _print_resolved_spec(self):
        """Print what was actually built, on rank 0.

        The whole point of an explicit config is that nothing is implied — so the
        resolved view goes in the log where a future reader can see it next to the
        loss curves.
        """
        if self.global_rank != 0:
            return
        lines = [f"[multi] resolved training spec (run_label={self.run_label!r})"]
        lines.append(f"  main_generator: {self.spec.main_generator}")
        for name, g in self.spec.generators.items():
            bits = [f"trainable={g.trainable}"]
            if g.init_from:
                bits.append(f"init_from={os.path.basename(g.init_from)}")
            if g.freeze_submodules:
                bits.append(f"frozen={list(g.freeze_submodules)}")
            # Which weights this generator actually holds. Worth printing rather than
            # inferring: "is the reference the EMA model?" decided a real bug once.
            bits.append("weights=ema" if g.ema.replace_live_weights else "weights=live")
            lines.append(f"  generator {name}: {', '.join(bits)}")
        for name, r in self.spec.rollouts.items():
            steps = f"{r.num_steps_min}-{r.num_steps_max}" if r.is_num_steps_random else r.num_steps
            lines.append(
                f"  rollout {name}: gen={r.generator} engine={r.engine} steps={steps} "
                f"with_grad={r.with_grad} grad_method={r.grad_method}"
                # The truncation threshold is static config, so it belongs in the resolved-spec
                # log; how many STEPS it works out to varies with the drawn num_steps and is a
                # logged series ({phase}/{rollout}/backprop_steps) instead.
                + (f" backprop_from_t={r.backprop_from_t}" if r.backprop_from_t is not None else "")
                # Likewise static: the FUNCTION and its table are config, while what they
                # resolve to per step depends on the drawn num_steps and is reported as
                # {phase}/{rollout}/grad_weight_{sum,min,max,eff} instead. Printed at all
                # because a weight schedule silently changes the gradient magnitude, so
                # "was one in force?" must be answerable from the startup log alone.
                + (f" grad_weight_func={r.grad_weight_func}" if r.grad_weight_func is not None else "")
                + (
                    f" grad_weight_at_t={[list(row) for row in r.grad_weight_at_t]}"
                    if r.grad_weight_at_t is not None
                    else ""
                )
                + (f" -> buffer {r.save_to_buffer}" if r.save_to_buffer is not None else "")
            )
        for name, b in self.spec.buffers.items():
            # Bytes are not knowable yet -- storage is shaped by the first write -- so
            # report the shape of the decision instead. `buffer/<name>_train/size` shows
            # the fill level once running.
            lines.append(
                f"  buffer {name}: capacity={b.capacity} samples min_size={b.min_size} split={b.split} "
                f"clear_every_epoch={b.clear_every_epoch}"
            )
        for name in self.spec.judges:
            judge = self.judges[name]
            # `target_size` is printed because the render-resolution decision is
            # counter-intuitive and depends on it: a loss must render at >= this size or it
            # upsamples into the judge, and the adapter asserts exactly that. `encoder_name`
            # because the embedding space is what every measured `margin` was calibrated
            # against, so a swap invalidates the config's margin.
            bits = [f"target_size={getattr(judge, 'target_size', '?')}"]
            for attr in ("encoder_name", "name", "bg_mode"):
                if hasattr(judge, attr):
                    bits.append(f"{attr}={getattr(judge, attr)!r}")
            # RESIDENT WEIGHTS, because "one instance per recipe" is the entire justification for
            # this block and the number it trades is otherwise invisible. Parameters are deduped
            # across judges by `named_parameters`' own bookkeeping only WITHIN a module, so a
            # shared encoder is counted once per judge here -- the sharing lines printed above say
            # where the real total is lower.
            n_params = sum(p.numel() for p in judge.parameters())
            n_bytes = sum(p.numel() * p.element_size() for p in judge.parameters())
            bits.append(f"params={n_params / 1e6:.0f}M ({n_bytes / 1e9:.2f} GB)")
            # State that survives a checkpoint. Zero for a stateless judge; for `FDLoss` this is
            # what lands in every save, and `queue_mode: "buffer"` can make it large without the
            # config looking alarming.
            persist = getattr(judge, "persistent_state_prefixes", ())
            if persist:
                sd = judge.state_dict()
                keep = tuple(persist)
                state_bytes = sum(
                    v.numel() * v.element_size()
                    for k, v in sd.items()
                    if k.startswith(keep) and isinstance(v, torch.Tensor)
                )
                bits.append(f"persisted_state={state_bytes / 1e6:.1f} MB/ckpt")
            lines.append(f"  judge {name}: {type(judge).__name__}({', '.join(bits)})")
        for i, p in enumerate(self.spec.phases):
            s = p.schedule
            lines.append(
                f"  phase[{i}] {p.name}: lr={p.lr} every={s.every_n_iters} first={s.first_iter} "
                f"last={s.last_iter} updates={s.updates_per_iter} owns={list(p.params.include_modules)}"
            )
            if p.probe.any_enabled:
                # In ITERATIONS as well as runs. The whole point of moving these into the phase
                # was that "every n runs" needs its schedule to be read as a period, so print
                # the product rather than making the reader multiply.
                def _iters(n: int, every: int = s.every_n_iters) -> str:
                    """Render one cadence as runs and the iterations they amount to."""
                    return "off" if n <= 0 else f"{n} runs (= every {n * every} iters)"

                lines.append(
                    f"      probe: record={_iters(p.probe.every_n_runs)} "
                    f"plot={_iters(p.probe.plot_every_n_runs)} "
                    f"loss={_iters(p.probe.loss_every_n_runs)}"
                )
            for loss in self.spec.losses_for_phase(p.name):
                roles = ", ".join(
                    f"{r}={b.module}"
                    + (f"@{b.rollout}" if b.rollout is not None else "")
                    + ("(ema)" if b.use_ema else "")
                    # The read policy is the least visible part of a buffer recipe: nothing
                    # else in the log says whether a role replays, how often, or from when.
                    + (
                        f"[buf:{b.buffer} p={b.prob_from_buffer} from_iter={b.first_iter_from_buffer}"
                        f"{'' if b.buffer_draw_synced else ' unsynced'}]"
                        if b.buffer is not None
                        else ""
                    )
                    for r, b in sorted(loss.roles.items())
                )
                lines.append(f"      loss {loss.name}: loss_type={loss.loss_type} w={loss.weight} roles=[{roles}]")
        for s in self.spec.valid_samplers:
            lines.append(f"  sampler {s.name}: gen={s.generator} engine={s.engine} steps={s.steps}")
        print("\n".join(lines), flush=True)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    def gen(self, name: str) -> lito_dit_trainer.LiToDiTTrainer:
        """The named generator.

        Args:
            name: Key in the ``generators`` config block.

        Returns:
            The ``LiToDiTTrainer`` instance.
        """
        return self.generators[name]

    @property
    def main_gen(self) -> lito_dit_trainer.LiToDiTTrainer:
        """The main generator (see ``spec.main_generator``)."""
        return self.generators[self.spec.main_generator]

    def rollout_buffer(self, name: str, split: str) -> T.Optional["buffers_mod._RolloutBuffer"]:
        """The replay buffer instance for one name and split, if it exists.

        Returns None rather than raising when the named buffer has no instance for this
        split, because that is the mechanism by which a ``split: "train"`` buffer is
        simply absent during validation -- callers treat a missing instance the same as an
        underfull one and fall back to a live rollout. The NAME is validated at startup,
        so None here never means a typo.

        Args:
            name: Key in the ``buffers`` config block.
            split: ``"train"`` or ``"valid"``.

        Returns:
            The buffer, or None if this split has no instance of it.
        """
        return self._rollout_buffers.get((name, split), None)

    @property
    def velocity_estimator(self) -> nn.Module:
        """Alias for the main generator's velocity estimator.

        Convenience for helper code copied from ``LiToDiTGanTrainer``, which reads
        ``self.velocity_estimator``. Read-only on purpose: assignment must go
        to the generator explicitly so it is obvious which one is being replaced.
        """
        return self.main_gen.velocity_estimator

    # ------------------------------------------------------------------
    # Train / eval mode
    # ------------------------------------------------------------------
    def train(self, mode: bool = True) -> "LiToDiTMultiTrainer":
        """Set train mode, then re-pin every declared-frozen module to eval.

        Lightning calls ``model.train()`` at each epoch start and again after every
        validation loop, and ``nn.Module.train()`` recurses into all children — so a
        module frozen in ``__init__`` silently returns to train mode.
        ``requires_grad=False`` freezes NEITHER BatchNorm running statistics NOR
        Dropout / drop_path sampling, so a frozen teacher would start producing
        stochastic targets and a frozen BatchNorm would start drifting its running
        stats on generated data.

        Every ``.eval()`` call in ``LiToDiTTrainer`` / ``LightTokenizationTrainer``
        is constructor-time only, which is why this override is needed here. It
        mirrors ``models/feature_encoders.py``, which does the same for the FD/MIND
        encoders and whose docstring names this exact hazard.

        Args:
            mode: Passed through to ``nn.Module.train``.

        Returns:
            self, per the ``nn.Module.train`` contract.
        """
        super().train(mode)
        for path in self._frozen_module_paths:
            module = _get_submodule(self, path, missing_ok=True)
            if module is not None:
                module.eval()
        return self

    # ------------------------------------------------------------------
    # Optimizers
    # ------------------------------------------------------------------
    def _select_params(self, pspec: spec_mod.PhaseSpec) -> T.List[nn.Parameter]:
        """Trainable parameters claimed by one phase.

        Args:
            pspec: Phase spec carrying the selector.

        Returns:
            The claimed parameters, in ``named_parameters()`` order.
        """
        return [p for n, p in self.named_parameters() if p.requires_grad and pspec.params.matches(n)]

    def _assert_param_assignment_complete(self):
        """Assert every trainable parameter is claimed by exactly one phase.

        Startup assert #3. Both failure directions are silent without it:
            - zero claims: the parameter still RECEIVES gradients (wasting memory)
              but is never updated, so a run looks healthy and trains less than you
              think.
            - two claims: the parameter is stepped twice per iteration with two
              independent Adam states.

        ``LiToDiTGanTrainer`` gets this for free with two optimizers via "everything
        not under ``gan_discriminators.``". With N config-driven selectors it has to
        be checked.

        Raises:
            AssertionError: On any unclaimed or multiply-claimed parameter.
        """

        def _exempt(name: str) -> bool:
            """True if ``name`` is deliberately owned by no optimizer."""
            return any(spec_mod.is_under(name, p) for p in self.spec.unassigned_ok)

        claims: T.Dict[str, T.List[str]] = {}
        for name, param in self.named_parameters():
            if not param.requires_grad or _exempt(name):
                continue
            owners = [p.name for p in self.spec.phases if p.params.matches(name)]
            claims[name] = owners

        unclaimed = sorted(n for n, o in claims.items() if len(o) == 0)
        multi = sorted((n, o) for n, o in claims.items() if len(o) > 1)

        assert not unclaimed, (
            f"{len(unclaimed)} trainable parameter(s) are claimed by NO phase, so they receive gradients "
            f"but are never updated. Add them to a phase's `params.include_modules`, freeze them, or list "
            f"them in `unassigned_ok`. First few: {unclaimed[:8]}"
        )
        assert not multi, (
            f"{len(multi)} trainable parameter(s) are claimed by MORE THAN ONE phase and would be stepped "
            f"twice per iteration. Narrow the selectors with `params.exclude_modules`. "
            f"First few: {multi[:4]}"
        )

    def _assert_declared_frozen_is_frozen(self):
        """Assert declared-frozen modules really are frozen (startup assert #4).

        Raises:
            AssertionError: If a module registered for eval pinning still has a
                parameter with ``requires_grad=True``.
        """
        for path in self._frozen_module_paths:
            module = _get_submodule(self, path, missing_ok=True)
            if module is None:
                continue
            live = [n for n, p in module.named_parameters() if p.requires_grad]
            assert not live, (
                f"{path} is declared frozen but has {len(live)} parameter(s) with requires_grad=True "
                f"(first few: {live[:5]}). Frozen means requires_grad=False AND pinned to eval."
            )

    def configure_optimizers(self):
        """One AdamW per declared phase, in declared (execution) order.

        Lightning restores optimizer state BY LIST INDEX on resume, which is why
        ``on_save_checkpoint`` records the phase names and ``on_load_checkpoint``
        verifies them: reordering ``phases`` between runs would otherwise silently
        restore the wrong Adam moments.

        ``last_epoch=-1`` for every scheduler on purpose. ``trainer.global_step`` is
        meaningless here (it counts ``optimizer.step()`` calls across all phases),
        and Lightning restores scheduler state from the checkpoint anyway, so
        seeding ``last_epoch`` from a step count would be both wrong and redundant.

        Returns:
            A list of Lightning optimizer configs, one per phase, in phase order.
        """
        self._assert_param_assignment_complete()
        self._assert_declared_frozen_is_frozen()

        configs: T.List[T.Dict[str, T.Any]] = []
        for pspec in self.spec.phases:
            params = self._select_params(pspec)
            assert params, (
                f"phase {pspec.name!r} selected zero trainable parameters from "
                f"{list(pspec.params.include_modules)}. Check the module paths — they are "
                f"trainer-level and therefore prefixed, e.g. 'generators.student.velocity_estimator'."
            )
            # Start on the warmup betas when the phase declares them: they apply
            # while this phase trains alone, and `_apply_phase_optimizer_settings`
            # swaps them at the boundary.
            betas = pspec.betas_warmup if pspec.betas_warmup is not None else pspec.betas
            optimizer = torch.optim.AdamW(
                params,
                lr=pspec.lr_warmup if pspec.lr_warmup is not None else pspec.lr,
                weight_decay=pspec.weight_decay,
                betas=betas,
            )
            entry: T.Dict[str, T.Any] = {"optimizer": optimizer}
            if pspec.lr_scheduler_config is not None:
                entry["lr_scheduler"] = {
                    "scheduler": config_utils.instantiate_from_config(
                        config=pspec.lr_scheduler_config,
                        optimizer=optimizer,
                        last_epoch=-1,
                    ),
                    "interval": "step",
                    "frequency": 1,
                }
            configs.append(entry)

            if self.global_rank == 0:
                n_params = sum(p.numel() for p in params)
                print(
                    f"[multi] phase {pspec.name!r}: {len(params)} tensors / {n_params / 1e6:.1f}M params, "
                    f"lr={pspec.lr}, betas={betas}",
                    flush=True,
                )
        return configs

    def _phase_optimizer(self, phase_index: int) -> T.Dict[str, T.Any]:
        """The optimizer and scheduler for a phase, by execution index.

        ``self.optimizers()`` / ``self.lr_schedulers()`` return a bare object rather
        than a list when there is exactly one, so both are normalized here. Note the
        scheduler list only contains phases that declared one, so it cannot be
        indexed by phase index — it is matched by walking the phases in order.

        Args:
            phase_index: Index into ``spec.phases``.

        Returns:
            dict with:
                optimizer: The phase's optimizer.
                scheduler: The phase's scheduler, or None.
        """
        opts = self.optimizers()
        opts = list(opts) if isinstance(opts, (list, tuple)) else [opts]

        scheds = self.lr_schedulers()
        if scheds is None:
            scheds = []
        elif not isinstance(scheds, (list, tuple)):
            scheds = [scheds]

        # Lightning drops phases without a scheduler from the returned list, so map
        # phase index -> scheduler index by counting declared schedulers so far.
        sched_index = None
        seen = 0
        for i, pspec in enumerate(self.spec.phases):
            if pspec.lr_scheduler_config is None:
                continue
            if i == phase_index:
                sched_index = seen
                break
            seen += 1

        return dict(
            optimizer=opts[phase_index],
            scheduler=scheds[sched_index] if sched_index is not None and sched_index < len(scheds) else None,
        )

    # ------------------------------------------------------------------
    # Phase scheduling helpers
    # ------------------------------------------------------------------
    def _phase_in_warmup(self, phase_index: int, train_iter: int) -> bool:
        """Whether a phase is still training alone (its "warmup" window).

        Defined as: some LATER phase has not started yet. That is the window in
        which a critic can safely use an aggressive lr and momentum, because its
        adversary is frozen and there is no adversarial oscillation to damp. Once
        every later phase is live, the phase switches to its steady settings.

        Args:
            phase_index: Index into ``spec.phases``.
            train_iter: Completed training iterations.

        Returns:
            True if any later phase has not yet reached its ``first_iter``.
        """
        return any(train_iter < p.schedule.first_iter for p in self.spec.phases[phase_index + 1 :])

    def _apply_phase_optimizer_settings(
        self,
        optimizer: torch.optim.Optimizer,
        pspec: spec_mod.PhaseSpec,
        in_warmup: bool,
    ):
        """Idempotently set a phase's ``(lr, betas)`` for the current window.

        Writes straight onto the param groups, which assumes the phase has no lr
        scheduler — a scheduler would own the lr and this swap would fight it. So
        the lr half is skipped when one is declared.

        Args:
            optimizer: The phase's optimizer.
            pspec: The phase spec (holds both warmup and steady settings).
            in_warmup: From ``_phase_in_warmup``.
        """
        betas = pspec.betas_warmup if (in_warmup and pspec.betas_warmup is not None) else pspec.betas
        target_lr = None
        if pspec.lr_scheduler_config is None:
            target_lr = pspec.lr_warmup if (in_warmup and pspec.lr_warmup is not None) else pspec.lr

        group = optimizer.param_groups[0]
        needs_update = tuple(group["betas"]) != tuple(betas) or (target_lr is not None and group["lr"] != target_lr)
        if not needs_update:
            return
        for group in optimizer.param_groups:
            group["betas"] = tuple(betas)
            if target_lr is not None:
                group["lr"] = target_lr

    def _apply_phase_param_state(self, pspec: spec_mod.PhaseSpec, in_warmup: bool):
        """Apply a phase's warmup freezing.

        MUST run BEFORE ``toggle_optimizer``, which snapshots ``requires_grad`` for
        every parameter and restores it in ``untoggle_optimizer``. Editing after the
        toggle would be silently undone. This is the constraint
        ``LiToDiTGanTrainer._apply_d_trunk_trainable`` documents, generalized.

        Frozen parameters stay in the optimizer; they simply receive no gradient, so
        AdamW skips them and no weight decay is applied.

        Args:
            pspec: The phase spec.
            in_warmup: From ``_phase_in_warmup``.
        """
        if not pspec.freeze_during_warmup:
            return
        for path in pspec.freeze_during_warmup:
            module = _get_submodule(self, path, missing_ok=True)
            if module is None:
                continue
            for p in module.parameters():
                p.requires_grad_(not in_warmup)

    def _draw_iteration_randoms(self, train_iter: int) -> T.Dict[str, T.Any]:
        """Draw every per-iteration random value ONCE, identically on all ranks.

        Two independent reasons this cannot be done per family:
            - DDP: a rank-dependent draw makes ranks build different graphs and the
              gradient all-reduce deadlocks.
            - Memoization: a value that varies within an iteration would change the
              rollout's effective settings between two losses that named the same
              rollout, silently costing a second rollout.

        ``self.generator_shared`` is created in ``BaseTrainer.on_fit_start`` and
        seeded from ``torch.initial_seed()``, which is identical across ranks.

        Args:
            train_iter: Completed training iterations (unused today; kept so a
                future schedule-dependent draw has it).

        Returns:
            dict with:
                ``"num_steps::<rollout name>"`` -> int, for every rollout declaring
                    ``num_steps_min/max``.
                ``"from_buffer::<rollout name>"`` -> bool, for every rollout a loss role
                    reads from a replay buffer with ``buffer_draw_synced``.
        """
        draws: T.Dict[str, T.Any] = {}
        for name, rspec in self.spec.rollouts.items():
            if not rspec.is_num_steps_random:
                continue
            drawn = torch.randint(
                int(rspec.num_steps_min),
                int(rspec.num_steps_max) + 1,
                (1,),
                generator=self.generator_shared,
                device=self.device,
            ).item()
            draws[f"num_steps::{name}"] = int(drawn)

        # Keyed by ROLLOUT, not by role, so two roles naming one rollout keep sharing a
        # single sample -- `_validate_references` makes them agree on the policy, which
        # is what lets one draw serve both. Synced because DDP's backward all-reduce is a
        # barrier: with independent per-rank draws, one rank rolling out costs every rank
        # the wait, so the wall-clock saving decays as 1 - p**world_size. See
        # `RoleBinding.buffer_draw_synced`.
        for name, prob in self._synced_buffer_read_probs().items():
            drawn = torch.rand(
                (1,),
                generator=self.generator_shared,
                device=self.device,
            ).item()
            draws[f"from_buffer::{name}"] = bool(drawn < prob)

        _ = train_iter
        return draws

    def _synced_buffer_read_probs(self) -> T.Dict[str, float]:
        """Rollouts needing a rank-synced buffer-read draw, and their probabilities.

        Args:
            None.

        Returns:
            ``rollout name -> prob_from_buffer``, covering every role that binds a buffer
            with ``buffer_draw_synced``. One entry per rollout: roles naming the same
            rollout are validated to agree, so whichever is seen first is authoritative.
        """
        probs: T.Dict[str, float] = {}
        for lspec in self.spec.losses:
            for binding in lspec.roles.values():
                if binding.buffer is None or not binding.buffer_draw_synced:
                    continue
                assert binding.rollout is not None, (
                    f"internal: loss {lspec.name!r} binds a buffer with no rollout; "
                    f"resolve_training_spec should have rejected that."
                )
                probs[binding.rollout] = binding.prob_from_buffer
        return probs

    # ------------------------------------------------------------------
    # Optimizer update
    # ------------------------------------------------------------------
    def _assert_step_hooks_present(self):
        """Fail at startup if the hooks ``_uncounted_step`` suppresses have been renamed.

        ``_on_before_step`` / ``_on_after_step`` are private Lightning API. If a version
        bump renames them, ``_uncounted_step`` would silently stop suppressing anything
        and ``global_step`` would quietly go back to counting every phase -- restoring
        exactly the drift this machinery removes, with no error. Checking the CLASS at
        construction turns that into a startup failure.

        Raises:
            AssertionError: If ``LightningOptimizer.step`` no longer calls both hooks.
        """
        import inspect  # noqa: PLC0415

        from lightning.pytorch.core.optimizer import LightningOptimizer  # noqa: PLC0415

        # They are set in `__init__`, not on the class, so `hasattr` on the CLASS is
        # always False -- check that `step` still calls them instead. That is the
        # property `_uncounted_step` actually depends on.
        source = inspect.getsource(LightningOptimizer.step)
        missing = [h for h in ("_on_before_step", "_on_after_step") if h not in source]
        assert not missing, (
            f"lightning.pytorch.core.optimizer.LightningOptimizer.step no longer calls {missing}. "
            f"`_uncounted_step` suppresses those to keep global_step counting ITERATIONS rather than "
            f"optimizer steps across all phases; without them it silently does nothing. Update it to "
            f"whatever replaced them."
        )

    @staticmethod
    @contextlib.contextmanager
    def _uncounted_step(optimizer):
        """Let ``optimizer.step()`` run WITHOUT advancing Lightning's ``global_step``.

        Under manual optimization the loop installs ``_on_before_step`` /
        ``_on_after_step`` on every ``LightningOptimizer`` (``manual.py``), and the
        latter increments ``optim_step_progress`` -- which IS ``trainer.global_step``.
        So an N-phase iteration advances it N times, and since ``global_step`` is also
        the x-axis of checkpoint filenames, the period of ``every_n_train_steps`` and
        the budget for ``max_steps`` -- none redirectable -- the same config means
        something different for every phase count. Counting exactly one phase
        (``spec.tracked_phase``) restores one-per-iteration.

        BOTH hooks are suppressed, not just the second. ``optim_step_progress`` tracks
        ``ready`` and ``completed`` separately and ``reset_on_restart`` does
        ``ready = completed``; suppressing only ``_on_after_step`` leaves them diverged
        (measured 6 vs 3 over three iterations), so a mid-epoch resume would rewind.

        Args:
            optimizer: The ``LightningOptimizer`` to step uncounted.

        Yields:
            None, with the hooks disabled for the duration.
        """
        # Private Lightning API. Asserted at construction (`_assert_step_hooks_present`)
        # so a rename fails loudly at startup instead of silently restoring the N-times
        # counting this exists to remove.
        before, after = optimizer._on_before_step, optimizer._on_after_step
        optimizer._on_before_step = _do_nothing
        optimizer._on_after_step = _do_nothing
        try:
            yield
        finally:
            optimizer._on_before_step = before
            optimizer._on_after_step = after

    def _optimizer_update(
        self,
        optimizer: torch.optim.Optimizer,
        loss: torch.Tensor,
        grad_clip: T.Optional[float],
        scheduler: T.Optional[T.Any],
        skip_on_nonfinite: bool,
        counted: bool,
    ) -> T.Dict[str, bool]:
        """One update: ``zero_grad -> manual_backward -> clip -> step -> sched``.

        The single place this trainer touches an optimizer during training, so every
        manual-optimization subtlety is localized here:

        - ``grad_clip`` is the MANUAL clip magnitude, not the Trainer's
          ``gradient_clip_val`` — which must be ``null``, since
          ``clip_gradients`` raises if the Trainer value is non-None and differs
          from the manual one, and ``0`` is non-None.
        - Non-finite gradients are skipped rather than zeroed. Zeroing would still
          advance Adam's moment estimates on a garbage step; skipping leaves the
          optimizer state untouched. (Reimplemented here because
          ``base.SkipGradNaNTrainer`` hooks ``optimizer_step``, which Lightning
          never calls under manual optimization.)
        - No gradient accumulation. Manual optimization does not accumulate for
          you; supporting it means scaling the loss by ``1/N``, stepping only on
          the boundary iteration, and wrapping non-boundary backwards in
          ``self.trainer.strategy.block_backward_sync()`` to avoid an all-reduce
          per micro-batch. ``training_step`` asserts ``accumulate_grad_batches == 1``
          rather than silently giving wrong results.

        Args:
            optimizer: The phase's optimizer.
            loss: (,) scalar objective for this phase.
            grad_clip: Clip magnitude, or None to skip clipping.
            scheduler: The phase's scheduler, stepped after the optimizer.
            skip_on_nonfinite: Skip the step when any gradient is non-finite.
            counted:
                Whether this step advances Lightning's ``global_step``. True for exactly
                one phase (``spec.tracked_phase``); see ``_uncounted_step``.

        Returns:
            dict with:
                stepped: True if ``optimizer.step()` ran.
                skipped_nonfinite: True if the step was skipped for bad gradients.
                grad_norm:
                    (,) PRE-clip total L2 norm over this phase's owned gradients, or None
                    when the phase declares no ``grad_clip``. May be non-finite, which is
                    informative rather than a problem — logging it survives ``float()``.
                clipped:
                    True if ``grad_norm`` exceeded ``grad_clip``. None-safe (False). Note
                    ``inf > clip`` is True while ``nan > clip`` is False, so a ``nan``
                    gradient reads as ``clipped=False`` — ``skipped_nonfinite`` is what
                    distinguishes "huge but finite" from "broken".
        """
        optimizer.zero_grad()
        self.manual_backward(loss)
        self._assert_every_owned_param_got_gradient(optimizer=optimizer)

        # PRE-clip total norm, and the one number that says whether an unrolled objective is
        # vanishing or exploding — without it "is my 20-step rollout's gradient 1e-9 or 1e9?"
        # is unanswerable from the dashboard, which is the state this recipe was debugged in.
        #
        # `clip_grad_norm_` computes and RETURNS exactly this, so taking its return value
        # would be free — but `self.clip_gradients` below also enforces the Trainer-vs-manual
        # `gradient_clip_val` agreement this class depends on (see the class docstring) and
        # dispatches through the precision plugin. Keeping both and paying one extra pass is
        # the right trade: it is a few ms against a step that runs 30-50 DiT forwards, and it
        # does not quietly drop a guard. `get_total_norm` is the public helper
        # `clip_grad_norm_` itself uses, so the two agree by construction.
        grad_norm: T.Optional[torch.Tensor] = None
        clipped = False
        if grad_clip is not None:
            grads = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
            if grads:
                grad_norm = torch.nn.utils.get_total_norm(grads, error_if_nonfinite=False)  # (,)
                clipped = bool(grad_norm > grad_clip)
            self.clip_gradients(optimizer, gradient_clip_val=grad_clip)

        if skip_on_nonfinite and self._has_nonfinite_grad(optimizer):
            # Do NOT zero_grad-and-step: leave the moments alone entirely.
            optimizer.zero_grad(set_to_none=True)
            return dict(stepped=False, skipped_nonfinite=True, grad_norm=grad_norm, clipped=clipped)

        if counted:
            optimizer.step()
        else:
            with self._uncounted_step(optimizer):
                optimizer.step()
        if scheduler is not None:
            scheduler.step()
        return dict(stepped=True, skipped_nonfinite=False, grad_norm=grad_norm, clipped=clipped)

    def _assert_every_owned_param_got_gradient(self, optimizer: torch.optim.Optimizer):
        """Assert this phase's optimizer actually received gradients, once per process.

        THE hazard this design has to defend against. ``toggle_optimizer(opt)`` sets
        ``requires_grad=False`` on every OTHER optimizer's parameters, so a grad-carrying
        forward only reaches a module inside the phase whose optimizer owns it. Claim a
        patch encoder in phase B while only phase A builds a gradient into it and no
        gradient ever arrives: AdamW holds ~300M parameters it never updates, nothing
        raises, and both loss curves look perfectly healthy.

        This was a startup check driven by a ``RoleMeta.trainable`` declaration. Checking
        it here instead is EXACT rather than declared -- it observes the gradients that
        actually arrived, so there is no metadata to get wrong, and it generalizes past
        patch encoders to any owned-but-untrained module. The cost is that it fires at the
        first step of the phase rather than at startup.

        Runs once per optimizer, on its first update: the answer is a property of the
        config, so re-checking every step would only cost time.

        Args:
            optimizer: The phase optimizer whose parameters were just backwarded into.

        Raises:
            AssertionError: If any owned parameter received no gradient.
        """
        key = id(optimizer)
        if key in self._grad_coverage_checked:
            return
        self._grad_coverage_checked.add(key)

        owned = [p for group in optimizer.param_groups for p in group["params"]]
        by_param = {id(p): n for n, p in self.named_parameters()}
        starved = [by_param.get(id(p), "<unnamed>") for p in owned if p.grad is None]
        assert not starved, (
            f"{len(starved)} of {len(owned)} parameters owned by this phase's optimizer received NO "
            f"gradient from its losses, so the optimizer holds them and never updates them. Either a "
            f"loss that should train them is in a DIFFERENT phase (only the owning phase's "
            f"`toggle_optimizer` leaves them enabled), or this phase's `include_modules` claims more "
            f"than its losses touch. First few: {sorted(starved)[:5]}"
        )

    @staticmethod
    def _has_nonfinite_grad(optimizer: torch.optim.Optimizer) -> bool:
        """Whether any gradient in ``optimizer`` is NaN or Inf.

        Args:
            optimizer: Optimizer to scan.

        Returns:
            True if a non-finite gradient was found.
        """
        for group in optimizer.param_groups:
            for param in group["params"]:
                if param.grad is not None and not torch.isfinite(param.grad).all():
                    return True
        return False

    # ------------------------------------------------------------------
    # Phase execution
    # ------------------------------------------------------------------
    def _compute_phase_loss(
        self,
        ctx: _StepContext,
        pspec: spec_mod.PhaseSpec,
    ) -> T.Dict[str, T.Any]:
        """Sum the weighted losses tagged to one phase.

        The phase objective is ``sum_i(weight_i * loss_i)`` and exactly one
        ``manual_backward`` runs on it, so all of a phase's families share one
        backward pass.

        THEY ALSO SHARE THE SAMPLED LATENT, which is what makes that one backward
        sufficient rather than merely convenient. The losses are called in declaration
        order against ONE ``_StepContext``, and ``ctx.rollout`` memoizes by rollout name --
        so whichever loss asks first runs the ODE and every later one gets back the SAME
        TENSOR OBJECT with the SAME autograd graph. In ``singleview_dmd``'s
        ``opt_generator`` that is `img_recon` (which reaches it via ``render`` ->
        ``decode`` -> ``rollout``) paying for the rollout and `dmd_kl` reusing it, so the
        two gradients accumulate through one graph instead of two. At 15-30 checkpointed
        ODE steps that is the difference between a viable recipe and a 2x one; see
        ``_StepContext.rollout`` for the full contract, and watch
        ``{phase}/num_rollouts`` to confirm it is 1.

        Under validation, families are run without optimization; one that cannot
        even compute its VALUE inside ``torch.no_grad`` (an autograd gradient
        penalty, say) declares ``needs_grad_in_valid`` and is wrapped in
        ``enable_grad``.

        Args:
            ctx: The phase's context.
            pspec: The phase spec.

        Returns:
            dict with:
                loss: (,) weighted sum, or None when the phase has no losses.
                metrics: Flat ``{log key: scalar}`` for every family that ran.
        """
        total: T.Optional[torch.Tensor] = None
        metrics: T.Dict[str, T.Any] = {}

        # Declaration order, against ONE context -- so the first loss to pull a rollout,
        # decode or render pays for it and the rest hit the memo. See the docstring.
        for lspec in self.spec.losses_for_phase(pspec.name):
            weight = lspec.weight_at(train_iter=ctx.train_iter)
            if abs(weight) <= 1e-12:
                continue  # a ramped-to-zero loss should cost nothing at all

            fn = loss_types_mod.get_loss_fn(lspec.loss_type)
            if (not ctx.optimize) and lspec.meta.needs_grad_in_valid:
                with torch.enable_grad():
                    out = fn(ctx, lspec)
            else:
                out = fn(ctx, lspec)

            loss = out["loss"]
            if self.debug:
                assert torch.isfinite(loss).all(), (
                    f"loss {lspec.name!r} is not finite (nan={torch.isnan(loss).any()}, inf={torch.isinf(loss).any()})"
                )

            total = weight * loss if total is None else total + weight * loss
            # Phase-qualified, so two phases may each declare a loss with the same
            # name and a metric always says which optimizer it belongs to.
            prefix = lspec.log_prefix  # "{phase}/{name}"
            metrics[f"{prefix}/loss"] = loss.detach()
            metrics[f"{prefix}/weight"] = weight
            for key, val in out.items():
                if key == "loss":
                    continue
                metrics[f"{prefix}/{key}"] = val

        return dict(loss=total, metrics=metrics)

    def _run_phases(
        self,
        batch: T.Dict[str, T.Any],
        train_iter: int,
        optimize: bool,
        split: str,
    ) -> T.Dict[str, T.Any]:
        """Run every active phase in declared order.

        Shared by ``training_step`` (``optimize=True``) and ``validation_step``
        (``optimize=False``), so a validation loss is computed by exactly the same
        code path as the training loss it is compared against.

        Order matters and is validated at startup: a phase whose loss backprops
        through a module another phase owns must run AFTER it, because
        ``optimizer.step()`` mutates weights in place and a graph built through them
        afterwards raises a version-counter error. See
        a MODELING choice -- no autograd graph spans a step, see `_run_phases`.

        The context is rebuilt (and dropped) per update, so each phase's autograd
        graphs are freed before the next phase allocates its own. The batch-level cache
        persists across phases, but holds only DETACHED values (the tokenizer latent) --
        no graph outlives the phase that built it.

        Args:
            batch: Already-collated batch.
            train_iter: Completed training iterations; drives all schedules.
            optimize: Perform optimizer steps.
            split: ``"train"`` or ``"valid"``; the logging namespace.

        Returns:
            dict with:
                stepped: ``{phase name: bool}`` — did that phase step this call.
                losses: ``{phase name: float}`` — its scalar objective.
                metrics: ``{phase name: {log key: scalar}}``.
                batch_size: int, for ``self.log``.
        """
        iter_draw: T.Dict[str, int] = self._draw_iteration_randoms(
            train_iter=train_iter
        )  # number of iter for unrolling
        bcache = _BatchCache(trainer=self, batch=batch)
        batch_size = int(batch["point_xyz_w"].shape[0])

        stepped: T.Dict[str, bool] = {}
        losses: T.Dict[str, float] = {}
        all_metrics: T.Dict[str, T.Dict[str, T.Any]] = {}

        for phase_index, pspec in enumerate(self.spec.phases):
            stepped[pspec.name] = False
            if optimize and not pspec.schedule.is_active(train_iter=train_iter):
                continue

            in_warmup = self._phase_in_warmup(phase_index=phase_index, train_iter=train_iter)
            if optimize:
                # Both of these must precede toggle_optimizer: it snapshots and
                # restores requires_grad, so any edit after it is undone.
                self._apply_phase_param_state(pspec=pspec, in_warmup=in_warmup)
                phase_opt = self._phase_optimizer(phase_index=phase_index)
                self._apply_phase_optimizer_settings(
                    optimizer=phase_opt["optimizer"],
                    pspec=pspec,
                    in_warmup=in_warmup,
                )
            else:
                phase_opt = None

            # Validation runs each phase once regardless of updates_per_iter: the
            # repeats exist to take several optimizer steps on one batch, and there
            # are no steps here.
            num_updates = pspec.schedule.updates_per_iter if optimize else 1
            for update_index in range(num_updates):
                # create ctx that is shared between losses in this phase
                ctx = _StepContext(
                    trainer=self,
                    bcache=bcache,
                    phase=pspec.name,
                    optimize=optimize,
                    split=split,
                    train_iter=train_iter,
                    iter_draw=iter_draw,
                    # Read only by the gradient probes, whose cadence is in units of this
                    # phase's UPDATES; see spec.ProbeSpec.
                    update_index=update_index,
                )
                if optimize:
                    # Lightning's blessed manual pattern: toggle sets
                    # requires_grad=False on every OTHER optimizer's parameters,
                    # which is exactly "freeze the other networks for this
                    # backward".
                    self.toggle_optimizer(phase_opt["optimizer"])

                computed = self._compute_phase_loss(ctx=ctx, pspec=pspec)
                loss = computed["loss"]

                if loss is None:
                    # Every loss in this phase is ramped to zero. Nothing to do —
                    # but do not step, or AdamW would apply weight decay with no
                    # gradient.
                    if optimize:
                        self.untoggle_optimizer(phase_opt["optimizer"])
                    del ctx
                    continue

                if optimize:
                    result = self._optimizer_update(
                        optimizer=phase_opt["optimizer"],
                        loss=loss,
                        grad_clip=pspec.grad_clip,
                        scheduler=phase_opt["scheduler"],
                        skip_on_nonfinite=self.optim_config.get("skip_step_on_nonfinite_grad", True),
                        # Exactly one phase advances global_step, so it counts ITERATIONS
                        # rather than optimizer steps across all phases.
                        counted=(pspec.name == self.spec.tracked_phase),
                    )
                    self.untoggle_optimizer(phase_opt["optimizer"])
                    stepped[pspec.name] = stepped[pspec.name] or result["stepped"]
                    computed["metrics"][f"{pspec.name}/skipped_nonfinite"] = float(result["skipped_nonfinite"])
                    # Emitted only when the phase declares a `grad_clip`, which is a property
                    # of the config and therefore rank-uniform -- `_log_metrics` reduces per
                    # key with sync_dist, so a per-rank key set would mismatch.
                    if result["grad_norm"] is not None:
                        computed["metrics"][f"{pspec.name}/grad_norm"] = result["grad_norm"]
                        computed["metrics"][f"{pspec.name}/clipped"] = float(result["clipped"])
                    # AFTER the backward, necessarily: the hooks that fill the probe fire
                    # during it, so this cannot live in `_compute_phase_loss` (which builds
                    # its dict before). Empty unless `grad_probe_every_iters` fires.
                    for key, value in ctx.grad_probe_metrics().items():
                        computed["metrics"][f"{pspec.name}/{key}"] = value
                    if ctx.grad_probe_plot_enabled:
                        # The shape, on its own rarer cadence -- see
                        # `_plot_grad_probe_profile` for why a figure and not a series.
                        self._plot_grad_probe_profile(ctx=ctx, split=split)
                        # RANK 0 ONLY (the plot returns immediately elsewhere), which is exactly
                        # why this collection belongs here: the figure path leaves reference
                        # CYCLES behind, and one of them reaches this phase's `_StepContext` and
                        # through it the `_BatchCache` -- i.e. the whole batch, ~1.6 GB of point
                        # clouds on GPU. Refcounting cannot free a cycle, and CPython's cyclic
                        # collector triggers on object COUNT rather than bytes, so those batches
                        # sat on rank 0's device indefinitely while no other rank held one.
                        # Measured on 8xB200: rank 0's peak ran +1.77 GB over every other rank
                        # (76.2 vs 74.5 GB) and kept climbing, and since the caching allocator
                        # never returns a high-water mark, nvidia-smi showed the gap permanently.
                        # With this collect the peak gap is +14 MB. Costs ~4% of a step at
                        # `plot_every_n_runs: 1`, on a path that just paid for a backward through
                        # the whole unroll -- the same trade `_plot_train_samples` already makes.
                        gc.collect()

                losses[pspec.name] = float(loss.detach())
                phase_metrics = dict(computed["metrics"])  # metrics for monitoring purpose
                phase_metrics[f"{pspec.name}/phase_loss"] = loss.detach()
                if self.optim_config.get("log_context_stats", True):
                    # Makes shared-vs-duplicated work visible: if two losses that
                    # could have named one rollout name two, this says so.
                    phase_metrics[f"{pspec.name}/num_rollouts"] = float(ctx.stats.num_rollouts)
                    # Tracked all along but never surfaced. Worth logging next to the other two:
                    # the decode is camera-agnostic, so it should stay 1 no matter how many view
                    # sets a phase renders -- and if it does not, two losses are naming different
                    # rollouts when they could share one.
                    phase_metrics[f"{pspec.name}/num_decodes"] = float(ctx.stats.num_decodes)
                    phase_metrics[f"{pspec.name}/num_renders"] = float(ctx.stats.num_renders)
                    # UNCONDITIONAL, including the zeros. `_log_metrics` reduces with
                    # `sync_dist=True`, which allreduces per key, so ranks emitting
                    # different metric KEYS would mismatch in that collective -- a live
                    # risk here because `buffer_draw_synced: false` lets ranks disagree
                    # about whether they read.
                    phase_metrics[f"{pspec.name}/num_buffer_reads"] = float(ctx.stats.num_buffer_reads)
                    phase_metrics[f"{pspec.name}/num_buffer_writes"] = float(ctx.stats.num_buffer_writes)
                    # How long each grad-carrying rollout was and how much of it carried
                    # gradient. Not on the probe cadence: two ints, free, and with `num_steps`
                    # drawn per iteration and `backprop_from_t` truncating, neither is
                    # derivable from the config. Spec-derived keys, so rank-uniform.
                    for key, value in ctx.rollout_stats().items():
                        phase_metrics[f"{pspec.name}/{key}"] = value
                all_metrics.setdefault(pspec.name, {}).update(phase_metrics)

                # Drop the context so this phase's graphs die before the next
                # phase builds its own.
                del ctx

            # ---- BETWEEN-PHASE ALLOCATOR RESET: off by default, on the 80 GB arms ----
            # `del ctx` above already drops this phase's graphs, so the memory is FREE by
            # refcount -- but free to the caching allocator, not to the driver, and in blocks
            # sized for the phase that just ran. The next phase allocates a different shape
            # (opt_generator's judge stack vs opt_fake_score's score net), so what binds is
            # FRAGMENTATION rather than the high-water mark. `empty_cache` forces a
            # cudaFree/cudaMalloc cycle so the next phase carves a clean pool; `gc.collect`
            # runs first because a block still held by a reference CYCLE would otherwise not
            # be in the free pool for `empty_cache` to return (the same cycle problem the
            # grad-probe plot documents above).
            #
            # NOT FREE: `empty_cache` synchronizes the device and gives the pages back, so the
            # next allocation pays cudaMalloc again, and `gc.collect` is a full cyclic pass --
            # both once per FIRED boundary (see the gate below), in validation as well as
            # training. Only worth it where the headroom is genuinely gone: the H100 arms of
            # this sweep leave under 4 GB free on 80 GB (which is why their configs also drop
            # the `anchor` sampler and turn on per-step checkpointing). The 180 GB B200 arms
            # leave it off and keep the step time.
            #
            # THE GATE IS "A LATER PHASE WILL ACTUALLY RUN", not "this is not the last phase".
            # See `_later_phase_runs`.
            if self.optim_config.get("empty_cache_between_phases", False) and self._later_phase_runs(
                phase_index=phase_index,
                train_iter=train_iter,
                optimize=optimize,
            ):
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        for metrics in all_metrics.values():
            self._log_metrics(metrics=metrics, split=split, batch_size=batch_size)

        return dict(stepped=stepped, losses=losses, metrics=all_metrics, batch_size=batch_size)

    def _later_phase_runs(self, phase_index: int, train_iter: int, optimize: bool) -> bool:
        """Whether any phase after ``phase_index`` runs on this iteration.

        The gate for `empty_cache_between_phases`, and deliberately NOT
        ``phase_index < len(phases) - 1``. The two differ whenever a phase is scheduled
        sparsely: `opt_generator` typically runs `every_n_iters: 10`, so on 9 iterations in 10
        the phase loop ``continue``s past it and the boundary after `opt_fake_score` wraps into
        the NEXT iteration's `opt_fake_score` -- the same allocation shape that just ran, so
        there is nothing to defragment and the device sync plus full cyclic GC buy nothing.
        Gating on the schedule keeps the one fire that pays for itself (immediately before
        `opt_generator`, the peak phase, whose first backward is where the post-validation OOMs
        landed) and drops the other nine.

        Pure function of ``train_iter`` (`is_active` is), so every DDP rank decides the same
        way -- required, since `empty_cache` synchronizes the device.

        Args:
            phase_index: Index of the phase that just finished.
            train_iter: Completed training iterations; drives every phase schedule.
            optimize: False during validation, where the phase loop ignores the schedules and
                runs EVERY phase on EVERY batch -- so this must ignore them too.

        Returns:
            True if a later phase runs. False past the last phase (empty tail), which keeps the
            original "never after the LAST phase" behaviour.
        """
        return any(
            not optimize or later.schedule.is_active(train_iter=train_iter)
            for later in self.spec.phases[phase_index + 1 :]
        )

    def _log_metrics(
        self,
        metrics: T.Mapping[str, T.Any],
        split: str,
        batch_size: int,
    ):
        """Log a flat metric dict under ``{split}/{key}``.

        Args:
            metrics: ``{key: scalar}``; tensors must already be detached scalars.
            split: ``"train"`` or ``"valid"``.
            batch_size: Passed to ``self.log`` so Lightning weights epoch averages.
        """
        for key, val in metrics.items():
            if val is None:
                continue
            value = val.item() if isinstance(val, torch.Tensor) else float(val)
            self.log(
                name=f"{split}/{key}",
                value=value,
                on_step=True,
                on_epoch=True,
                prog_bar=key.endswith("/loss"),
                logger=True,
                batch_size=batch_size,
                sync_dist=True,
            )

    # ------------------------------------------------------------------
    # Lightning steps
    # ------------------------------------------------------------------
    def training_step(
        self,
        batch: T.Dict[str, T.Any],
        batch_idx: int,
    ):
        """One training iteration: run every active phase, then update EMAs.

        Returns nothing on purpose: under manual optimization Lightning does not use
        a returned loss, and returning a graph-carrying tensor would keep the whole
        graph alive past the step.

        Args:
            batch: Raw batch from the dataloader (collated here).
            batch_idx: Lightning's batch index. Not used for scheduling — see the
                ``train_iter`` buffer.
        """
        assert self.trainer.accumulate_grad_batches == 1, (
            f"LiToDiTMultiTrainer does not support accumulate_grad_batches > 1 "
            f"(got {self.trainer.accumulate_grad_batches}). Manual optimization does not accumulate "
            f"automatically; see _optimizer_update for what implementing it requires."
        )

        batch = self.main_gen._collate_batch(batch)
        train_iter = int(self.train_iter.item())

        out = self._run_phases(
            batch=batch,
            train_iter=train_iter,
            optimize=True,
            split="train",
        )

        self._update_emas(stepped=out["stepped"], train_iter=train_iter)
        self._log_metrics(
            metrics={f"{name}/ema_num_updates": float(n) for name, n in self._ema_num_updates.items()},
            split="train",
            batch_size=out["batch_size"],
        )
        # Per replay pool: fill level, and how stale its contents are. Both matter, and the
        # second is not redundant -- `size` SATURATES at `capacity` and then reports
        # nothing, so a pool that has stopped being written looks identical to a healthy one
        # while the loss trains on frozen samples. `age_max` growing without bound is the
        # only signal that says so; see `_RolloutBuffer.age_stats`. Keys are rank-uniform
        # (derived from the spec) and emitted unconditionally, as `_log_metrics`'
        # `sync_dist=True` requires -- it reduces per key, so a rank omitting one mismatches
        # in that collective.
        #
        # NOTE these reduce to rank MEANS: `age_max` is the mean over ranks of each rank's
        # maximum, not a global maximum, because pools are per-rank and local. Same for
        # `age_std`. True of every metric here (`num_rollouts` included).
        buffer_metrics: T.Dict[str, float] = {}
        for (name, split), buf in self._rollout_buffers.items():
            if split != "train":
                continue
            prefix = f"buffer/{name}_{split}"
            buffer_metrics[f"{prefix}/size"] = float(len(buf))
            for key, value in buf.age_stats(train_iter=train_iter).items():
                buffer_metrics[f"{prefix}/{key}"] = value
        self._log_metrics(
            metrics=buffer_metrics,
            split="train",
            batch_size=out["batch_size"],
        )

        # A single scalar under the user-configured key, so the progress bar has one
        # number. It is the sum over phases, which is NOT comparable across recipes and
        # in an alternating setup mixes objectives that move for unrelated reasons (a
        # falling fake-score loss says nothing about the generator). For model
        # selection set the top-level `model_saving_monitor_loss` to a per-sampler
        # metric — `valid/fid_<sampler>` or `valid/sample_<sampler>/l1_loss_epoch`.
        monitor_name = self.optim_config.get("monitor_loss_name", "loss/total_loss")
        if out["losses"]:
            self.log(
                name=f"train/{monitor_name}",
                value=float(sum(out["losses"].values())),
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                batch_size=out["batch_size"],
                sync_dist=True,
            )

        if self._should_plot_train(train_iter=train_iter):
            self._plot_train_samples(batch=batch, train_iter=train_iter)

        # Log the schedule counter itself. Every `every_n_iters` / `first_iter` /
        # `ema.start_iter` in the config is compared against THIS number, and without a
        # series for it nothing on a TensorBoard axis answers "had opt_generator started
        # by here?" -- you had to back it out from the phase config.
        #
        # It is also the honest x-axis. Scalars land on Lightning's `_batches_that_stepped`
        # (once per batch) while images and checkpoint filenames use `trainer.global_step`,
        # which under MANUAL optimization counts `optimizer.step()` calls across all
        # phases -- so with two phases the images read ~2x the curves. `train_iter` is the
        # one counter that means "batches seen" regardless of how many phases exist.
        self.log(
            name="train_iter",
            value=float(train_iter),
            on_step=True,
            on_epoch=False,
            prog_bar=True,
            logger=True,
            batch_size=out["batch_size"],
            sync_dist=False,  # a rank-uniform counter; reducing it would only cost a collective
        )

        # Advance exactly once per training_step, after every phase has read it.
        self.train_iter += 1

    @torch.no_grad()
    def validation_step(
        self,
        batch: T.Dict[str, T.Any],
        batch_idx: int,
    ):
        """Compute every phase's loss on a held-out batch.

        Runs the same ``_run_phases`` as training with ``optimize=False``, so
        validation numbers come from exactly the same code path as the training
        numbers they are compared against. ``train_iter`` is passed through so
        weight ramps evaluate at the same point as in training.

        Then, unless ``max_sampling_num_batches`` is exhausted, runs the declared
        ``valid_samplers`` to accumulate images for FID/KID.

        Returns nothing: Lightning does not need a value here; sampled images are
        accumulated into ``self.validation_images`` instead.

        Args:
            batch: Raw batch from the dataloader (collated here).
            batch_idx: Lightning's batch index.
        """
        batch = self.main_gen._collate_batch(batch)
        train_iter = int(self.train_iter.item())

        out = self._run_phases(
            batch=batch,
            train_iter=train_iter,
            optimize=False,
            split="valid",
        )

        monitor_name = self.optim_config.get("monitor_loss_name", "loss/total_loss")
        if out["losses"]:
            self.log(
                name=f"valid/{monitor_name}",
                value=float(sum(out["losses"].values())),
                on_step=True,
                on_epoch=True,
                prog_bar=True,
                logger=True,
                batch_size=out["batch_size"],
                sync_dist=True,
            )

        max_batches = self.optim_config.get("max_sampling_num_batches", -1)
        if max_batches >= 0 and batch_idx >= max_batches:
            return
        if self.spec.valid_samplers:
            self._run_valid_samplers(batch=batch, batch_idx=batch_idx)

    @torch.no_grad()
    def _run_valid_samplers(self, batch: T.Dict[str, T.Any], batch_idx: int):
        """Sample, render and accumulate one batch for every active sampler.

        Sampling goes through the SAME rollout / decode / render providers as
        training, via a rollout spec derived from each sampler. That is deliberate:
        a parallel sampling implementation is how the two drift on engine dispatch,
        fp32 accumulation, and view selection.

        Every sampler is scored against the same ground truth, at the same
        resolution, so ``valid/fid_<name>`` is comparable ACROSS samplers and across
        recipes. That comparability is the whole point of declaring the evaluation
        protocol in config rather than deriving it from the training mode.

        Args:
            batch: Already-collated batch.
            batch_idx: Batch index within the validation epoch.
        """
        bcache = _BatchCache(trainer=self, batch=batch)
        ctx = _StepContext(
            trainer=self,
            bcache=bcache,
            phase="valid_sampler",
            optimize=False,
            split="valid",
            train_iter=int(self.train_iter.item()),
            iter_draw={},
        )

        # NOTE what this controls. `cleanfid` bicubic-resizes every image to a fixed
        # 299x299 before Inception (see cleanfid/resize.py build_resizer), so this is
        # an INTERMEDIATE size: native -> fid_{width,height}_px -> 299. FID is famously
        # sensitive to the resize chain -- that sensitivity is cleanfid's whole reason
        # for existing -- so two runs must share this value to be comparable, even on
        # identical images. 518 matches the existing LiToDiTTrainer runs.
        fid_w = int(self.optim_config.get("fid_width_px", 518))
        fid_h = int(self.optim_config.get("fid_height_px", 518))
        batch_size = int(batch["point_xyz_w"].shape[0])
        gt_recorded = False

        # Counted on every rank, and with the SAME predicate `on_validation_epoch_end`
        # uses, so the two cannot disagree about which samplers ran.
        active = [s for s in self.spec.valid_samplers if s.is_active(num_validations_done=self._num_validations_done)]
        if active:
            self._num_sampler_batches += 1

        for sspec in active:
            rollout_name = ctx.register_rollout(sspec.to_rollout_spec())
            rendered = ctx.render(
                rollout_name=rollout_name,
                view_indices=sspec.view_indices,
                init_coord_src=sspec.init_coord_src,
            )

            # Per-sampler reconstruction metrics: cheap, immediate, and unlike FID
            # they are per-batch rather than per-epoch.
            gen = self.gen(sspec.generator)
            recon = gen.pretrained_tokenizer.compute_loss_recon(
                est=rendered["premultiplied_rgb"],  # (b, q', h, w, 3)
                tgt=rendered["gt_rgb"],  # (b, q', h, w, 3)
                loss_weight_l1=1.0,
                loss_weight_ssim=0.0,
                loss_weight_lpips=0.0,  # skipped: FID already covers perceptual quality
                compute_psnr=True,
            )
            self._log_metrics(
                metrics={
                    f"sample_{sspec.name}/{key}": val
                    for key, val in recon.items()
                    if isinstance(val, torch.Tensor) and val.numel() == 1
                },
                split="valid",
                batch_size=batch_size,
            )

            # GT is recorded once per batch, from the first active sampler's render,
            # so every bucket is scored against exactly the same reference set.
            if not gt_recorded:
                gathered_gt = self.gather_images_from_all_global_ranks(
                    images=rendered["gt_rgb"], new_width_px=fid_w, new_height_px=fid_h
                )
                if self.global_rank == 0:
                    self.validation_images.setdefault("gt", []).append(gathered_gt.detach().cpu())
                gt_recorded = True

            gathered = self.gather_images_from_all_global_ranks(
                images=rendered["premultiplied_rgb"], new_width_px=fid_w, new_height_px=fid_h
            )
            if self.global_rank == 0:
                self.validation_images.setdefault(sspec.name, []).append(gathered.detach().cpu())

        # Plot from the first batch only, and from THIS context so the rollout and
        # decode above are reused -- only the render (at plot resolution, over more
        # views) is new. No `every_n_iters` knob here: validation is already periodic.
        #
        # Restricted to samplers ACTIVE this epoch. An inactive one has not been rolled
        # out by the loop above, so plotting it would pay a fresh rollout (20 steps, for
        # the frozen teacher) purely to draw a picture -- and it would show a model whose
        # metrics were not measured this epoch, which is the opposite of "the pictures
        # match the metric".
        if batch_idx == 0 and self.global_rank == 0:
            active_names = {s.name for s in active}
            for plot_sampler in self._plot_sampler_specs(split="valid"):
                if plot_sampler.name not in active_names:
                    continue
                self._plot_sample_grid(
                    ctx=ctx,
                    sampler=plot_sampler,
                    split="valid",
                    tag=f"samples_{plot_sampler.name}",
                )

        del ctx

    def on_validation_epoch_start(self):
        """Clear every validation replay buffer that asked to be cleared.

        A persistent validation pool makes the validation metric a function of validation
        HISTORY -- the pass at iteration 2000 would read samples buffered at iteration
        1000 -- which breaks comparability across checkpoints, and
        ``model_saving_monitor_loss`` ranks checkpoints on exactly such a metric.
        Clearing makes each pass self-contained.

        Rank-uniform: it iterates the spec, which every rank shares, and touches only
        host storage. Only ``valid`` instances are reachable here, and
        ``resolve_training_spec`` rejects ``clear_every_epoch`` on a train-only buffer, so
        the flag can never silently do nothing.
        """
        for (name, split), buf in self._rollout_buffers.items():
            if split == "valid" and buf.spec.clear_every_epoch:
                buf.clear()
            _ = name

    @torch.no_grad()
    def on_validation_epoch_end(self):
        """Compute FID/KID per sampler bucket, visualize, then reset.

        Every sampler is compared against the one shared GT bucket, so the numbers are
        comparable across samplers.

        EVERY BRANCH HERE MUST BE RANK-UNIFORM. ``_compute_and_broadcast_fid`` ends in
        a ``dist.broadcast``, so a rank that skips a sampler the others still walk
        hangs the job in the collective — no error, no traceback, just a stalled run
        until the DDP timeout. Only rank 0 accumulates ``validation_images``, so
        "which samplers ran" is decided from ``SamplerSpec.is_active`` (a pure
        function of ``_num_validations_done``, which every rank advances in lockstep
        below) and "did anything run at all" from ``_num_sampler_batches`` (counted on
        every rank) — never from bucket presence.
        """
        if self.trainer.sanity_checking:
            # The sanity pass accumulates real images. Leaving them would put stale
            # entries in front of the first true validation epoch's, and every
            # bucket's [:n] slice would then be paired against the wrong GT rows.
            self._reset_validation_images()
            return

        active = [s for s in self.spec.valid_samplers if s.is_active(num_validations_done=self._num_validations_done)]
        if not active or self._num_sampler_batches == 0:
            # Nothing sampled: no samplers active this epoch, or validation never
            # reached `_run_valid_samplers` (e.g. max_sampling_num_batches: 0).
            self._reset_validation_images()
            self._num_validations_done += 1
            return

        rgb_gt = torch.cat(self.validation_images["gt"], dim=0) if self.global_rank == 0 else None

        for sspec in active:
            if self.global_rank == 0:
                # An active sampler with no bucket means `_run_valid_samplers` and this
                # method disagree about activity, which is the bug the rank-uniformity
                # rule above exists to prevent. Assert rather than skip: skipping is
                # what used to deadlock.
                bucket = self.validation_images.get(sspec.name, [])
                assert bucket, (
                    f"sampler {sspec.name!r} is active at validation "
                    f"{self._num_validations_done} but accumulated no images; "
                    f"_run_valid_samplers and on_validation_epoch_end disagree about which samplers ran."
                )
                rgb_est = torch.cat(bucket, dim=0)
                assert rgb_est.shape == rgb_gt.shape, f"{sspec.name}: {rgb_est.shape=} vs {rgb_gt.shape=}"
            else:
                rgb_est = None

            mdict = self._compute_and_broadcast_fid(rgb_gt=rgb_gt, rgb_est=rgb_est)
            for key in ("fid", "kid"):
                if key not in mdict:
                    continue
                self.log(
                    f"valid/{key}_{sspec.name}",
                    mdict[key],
                    on_epoch=True,
                    on_step=False,
                    logger=True,
                    prog_bar=(key == "fid"),
                    batch_size=1,
                    sync_dist=False,  # already broadcast, so identical on every rank
                )

        self._reset_validation_images()
        self._num_validations_done += 1

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _log_step(self) -> int:
        """The x-axis every artifact this class emits shares with the scalar curves.

        ``tracked_phase`` makes ``trainer.global_step`` advance exactly once per
        iteration (see ``_uncounted_step``), so it now agrees with Lightning's own
        logger axis (``_batches_that_stepped``, one per batch) and with ``train_iter``.
        Before that it counted ``optimizer.step()`` across all phases, so a two-phase run
        stamped images at ~2x the curves -- an image at 1302 beside a loss at 639.

        Lightning's counter is used rather than ``train_iter`` because it is what
        ``self.log`` stamps scalars with, so following it keeps images and curves aligned
        even across a resume (where ``_batches_that_stepped`` restarts from the
        checkpoint while ``train_iter`` is a restored buffer).

        Returns:
            The step to stamp non-scalar artifacts with.
        """
        # `_batches_that_stepped` is PRIVATE Lightning API. Falling back rather than
        # letting an AttributeError propagate: plotting runs inside a best-effort
        # `except`, so a rename in a Lightning upgrade would make the images silently
        # stop appearing. `global_step` is the right fallback now that the two agree.
        epoch_loop = getattr(getattr(self.trainer, "fit_loop", None), "epoch_loop", None)
        step = getattr(epoch_loop, "_batches_that_stepped", None)
        if step is None:
            return int(self.trainer.global_step)
        return int(step)

    def _plot_sampler_specs(self, split: str) -> T.List[spec_mod.SamplerSpec]:
        """The samplers to plot for ``split``, in declaration order.

        Plots reuse declared validation samplers rather than taking their own sampling
        settings, so the pictures you look at are produced the same way as the metric you
        trust. ``optim_config["{split}_plot_samplers"]`` selects which:

        - ``null`` (default) -> ALL declared samplers. Cheap at validation, where the
          rollout and decode are already paid for by the FID pass and only the render is
          new; deliberately not cheap during training, hence the separate knob.
        - a list of names -> exactly those, in the order given.
        - ``[]`` -> plotting off for this split, without touching
          ``train_plot_every_iters``.

        Train and valid are separate because their costs are not comparable: a validation
        plot adds a render, a training plot adds a whole rollout + decode + render.

        Args:
            split: ``"train"`` or ``"valid"``; selects the config key.

        Returns:
            Sampler specs to plot; empty when none are declared or the list is empty.

        Raises:
            AssertionError: On an unknown sampler name, a duplicate, or the removed
                ``plot_sampler`` key.
        """
        assert split in ("train", "valid"), split
        declared = list(self.spec.valid_samplers)

        # `optim_config` is a free dict with no unknown-key validation, so a leftover
        # `plot_sampler` would silently do nothing at all -- and it used to control both
        # splits, so silence would look like "plots stopped working".
        assert "plot_sampler" not in self.optim_config, (
            "optim_config.plot_sampler was replaced by `train_plot_samplers` / "
            "`valid_plot_samplers`, which take a LIST of valid_sampler names (null = all, "
            "[] = off) so the two splits can differ in cost. Rename it."
        )

        names = self.optim_config.get(f"{split}_plot_samplers", None)
        if names is None:
            return declared

        names = list(names)
        available = [s.name for s in declared]
        unknown = [n for n in names if n not in available]
        assert not unknown, (
            f"optim_config.{split}_plot_samplers {unknown} do not name declared valid_samplers; available: {available}"
        )
        duplicates = sorted({n for n in names if names.count(n) > 1})
        assert not duplicates, (
            f"optim_config.{split}_plot_samplers repeats {duplicates}. Each sampler logs under one "
            f"tag ({split}/samples_<name>), so a repeat would overwrite itself -- it is a typo."
        )
        by_name = {s.name: s for s in declared}
        return [by_name[n] for n in names]

    def _plot_view_indices(self, batch: T.Dict[str, T.Any]) -> T.Tuple[int, ...]:
        """Which conditioning views to show, starting with the input view.

        Independent of any loss's or sampler's ``view_indices``: a plot wants to show
        several viewpoints even when the objective only supervises the input one --
        which is precisely how you SEE a single-view objective collapsing to a
        billboard. View 0 is the input view.

        Args:
            batch: The collated batch.

        Returns:
            Up to ``optim_config["plot_num_views"]`` indices, clamped to what the
            dataloader provides.
        """
        q_avail = batch["rgbd_dict_cond"]["rgb"].size(1)
        n = min(int(self.optim_config.get("plot_num_views", 4)), q_avail)
        return tuple(range(n))

    @torch.no_grad()
    def _plot_grad_probe_profile(self, ctx: _StepContext, split: str):
        """Log ``||dL/dx_t|| / ||dL/dx_1||`` against ODE time as a TensorBoard figure.

        THE reason this exists rather than only the five scalars. "Is my 15-25 step unroll
        vanishing or exploding" is a question about a CURVE, and a curve is exactly what the
        scalar path cannot carry: ``num_steps`` is drawn per iteration, so a per-step series
        would need a fixed key set padded to ``num_steps_max``, and a padded ``0.0`` is
        indistinguishable from a genuinely zero gradient. A figure has no key set, so it
        carries the true step count -- and because the x-axis is ODE TIME rather than step
        index, a 15-step and a 25-step iteration overlay on the same axis instead of being
        two incomparable pictures.

        HOW TO READ IT. ``t = 0`` is noise, ``t = 1`` is data (the sampled latent), so the
        backward pass runs RIGHT TO LEFT. The curve is normalized to 1.0 at ``t = 1``, which
        divides out the overall gradient scale -- ``{phase}/grad_norm`` already tracks that
        -- leaving only the shape:

          * Falling to the left (``<< 1`` at small ``t``): VANISHING. The early, high-noise
            steps receive almost nothing, so backpropagating through them is pure cost and
            truncated backprop (DRaFT-K) is free.
          * Rising to the left (``>> 1`` at small ``t``): EXPLODING. The Jacobian product
            amplifies as it propagates back, which is what makes ``grad_clip`` rather than
            the learning rate the effective step size.
          * Flat: the unroll is well-conditioned and truncation would genuinely change the
            objective rather than just save compute.

        The leftmost point is ``{phase}/{rollout}/dLdx_in_over_out``, so the figure and that
        scalar are two views of one number and must agree. The absolute
        ``||dL/dx_1||`` is annotated per rollout, since normalizing would otherwise hide it.

        Log-scale y: these ratios routinely span orders of magnitude, and on a linear axis a
        vanishing curve is a flat line at zero.

        Best-effort and rank-0 only, like every other plot here: a visualization must never
        be able to interrupt training. Uses ``matplotlib.figure.Figure`` directly rather than
        ``pyplot`` so nothing is registered in pyplot's global figure list -- that registry
        is a leak in a long-running process, and ``add_figure`` closes what it is handed.

        Args:
            ctx: The phase context, read AFTER ``manual_backward`` so its hooks have fired.
            split: ``"train"`` or ``"valid"``; the logging namespace.
        """
        if self.global_rank != 0:
            return
        profiles = ctx.grad_probe_profiles()
        if not profiles:
            return
        try:
            from matplotlib.figure import Figure  # noqa: PLC0415

            fig = Figure(figsize=(6.0, 4.0), dpi=300)
            ax = fig.subplots()
            for name, prof in sorted(profiles.items()):
                out_norm = prof["norm"][-1]  # ||dL/dx_1||, the t=1 end
                if out_norm <= 0.0:
                    continue
                ax.plot(
                    prof["t"],
                    [n / out_norm for n in prof["norm"]],
                    marker="o",
                    markersize=3,
                    label=f"{name} (steps={len(prof['t'])}, ||dL/dx_1||={out_norm:.2e})",
                )
                # The EFFECTIVE curve, drawn only when a weight schedule is actually in force.
                # Parameter-space weighting leaves the adjoint alone, so the solid curve above
                # is still the unroll's own conditioning -- unchanged and comparable to every
                # trace collected before weights existed. What the optimizer receives is that
                # curve times w_t, and the gap between the two is the schedule's effect. Both
                # are wanted: the first says how ill-conditioned the unroll is, the second
                # whether the weights fixed it.
                weights = prof.get("w", None)
                if weights is not None and any(w != 1.0 for w in weights):
                    ax.plot(
                        prof["t"],
                        [w * n / out_norm for w, n in zip(weights, prof["norm"])],
                        marker="s",
                        markersize=3,
                        linestyle="--",
                        label=f"{name} x w(t) (sum w={sum(weights):.3g})",
                    )
                # The rank-0 log line, on the same cadence: when you are tailing a job rather
                # than opening TensorBoard, this is the same information. k is 1-based.
                bits = " ".join(f"t={t:.3f}:{n / out_norm:.3e}" for t, n in zip(prof["t"], prof["norm"]))
                print(
                    f"[multi] grad_probe iter={ctx.train_iter} phase={ctx.phase} rollout={name} "
                    f"||dL/dx_t||/||dL/dx_1|| {bits}",
                    flush=True,
                )
            if not ax.lines:
                return
            # A reference at 1.0 so "did it grow or shrink" is answerable without reading the
            # axis, and xlim [0, 1] so the missing left end is visibly missing: x_0 is the
            # sampled noise and does not require grad, so the profile starts at t_eps + 1/N.
            ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
            ax.set_yscale("log")
            ax.set_xlim(0.0, 1.0)
            ax.set_xlabel("ODE time t   (0 = noise, 1 = data; backward runs right to left)")
            ax.set_ylabel(r"$\|dL/dx_t\| \; / \; \|dL/dx_1\|$")
            ax.set_title(f"{ctx.phase}: gradient attenuation through the unroll (iter {ctx.train_iter})")
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(fontsize=7, loc="best")
            fig.tight_layout()

            self.loggers[0].experiment.add_figure(
                tag=f"{split}/grad_probe/{ctx.phase}",
                figure=fig,
                global_step=self._log_step(),
            )
        except Exception as exc:
            # Same contract as _plot_sample_grid: report the first failure, then stay quiet.
            if not self._plot_failure_reported:
                self._plot_failure_reported = True
                print(
                    f"[multi] WARNING gradient-probe plotting is disabled for the rest of this run: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )

    def _plot_sample_grid(
        self,
        ctx: _StepContext,
        sampler: spec_mod.SamplerSpec,
        split: str,
        tag: str,
    ):
        """Sample, render several GT cameras, and log an interleaved est/gt strip.

        One image per sample, laid out along the width as

            [ est_view_0 | gt_view_0 | est_view_1 | gt_view_1 | ... ]

        so each estimate sits directly beside the ground truth it should match, and
        view 0 (the input view) is leftmost. That beats separate est and gt blocks:
        comparing adjacent tiles is immediate, whereas comparing across a grid is not.

        Rendered through ``ctx``, so when validation passes its own context this reuses
        the rollout and decode it already paid for and only the render is new.
        Rendered at ``plot_{width,height}_px`` rather than the training resolution: at
        1036px, four views doubled would be an ~8000px-wide image per sample.

        Best-effort: any logger that cannot take images must not fail a step.

        Args:
            ctx: Context to pull the rollout / render from (must be grad-free).
            sampler: The sampler whose recipe to sample with.
            split: ``"train"`` or ``"valid"``; the logging namespace.
            tag: Tag suffix, appended as ``{split}/{tag}``.
        """
        try:
            view_indices = self._plot_view_indices(batch=ctx.batch)
            rollout_name = ctx.register_rollout(sampler.to_rollout_spec())
            rendered = ctx.render(
                rollout_name=rollout_name,
                view_indices=view_indices,
                init_coord_src=sampler.init_coord_src,
                width_px=int(self.optim_config.get("plot_width_px", 256)),
                height_px=int(self.optim_config.get("plot_height_px", 256)),
            )

            num_samples = min(
                int(self.optim_config.get("plot_num_samples", 4)),
                rendered["premultiplied_rgb"].shape[0],
            )
            est = rendered["premultiplied_rgb"][:num_samples]  # (b', q', h, w, 3)
            gt = rendered["gt_rgb"][:num_samples]  # (b', q', h, w, 3)

            grid = _interleave_est_gt(est=est, gt=gt)  # (b', h, 2*q'*w, 3) uint8
            self.loggers[0].experiment.add_images(
                tag=f"{split}/{tag}",
                img_tensor=grid,
                dataformats="NHWC",
                global_step=self._log_step(),
            )
        except Exception as exc:
            # A visualization must never be able to interrupt training -- but a
            # silently swallowed exception is how "the plots stopped appearing" becomes
            # a mystery. Report the first one per process, then stay quiet.
            if not self._plot_failure_reported:
                self._plot_failure_reported = True
                print(
                    f"[multi] WARNING image plotting is disabled for the rest of this run: {type(exc).__name__}: {exc}",
                    flush=True,
                )

    def _should_plot_train(self, train_iter: int) -> bool:
        """Whether to render a training visualization this iteration.

        Args:
            train_iter: Completed training iterations.

        Returns:
            True on rank 0 every ``train_plot_every_iters`` iterations. A value <= 0
            disables plotting entirely.
        """
        every = int(self.optim_config.get("train_plot_every_iters", 500))
        if every <= 0 or self.global_rank != 0:
            return False
        return train_iter % every == 0

    @torch.no_grad()
    def _plot_train_samples(self, batch: T.Dict[str, T.Any], train_iter: int):
        """Log a training sample grid, ONE THROWAWAY CONTEXT PER SAMPLER.

        A fresh context rather than one of the phases': a phase's context is dropped
        at the end of its update precisely so its autograd graphs die, and the plot
        rollout must not carry a graph at all.

        Every train plot sampler pays a full rollout + decode + render here -- unlike at
        validation, there is no FID pass to share the rollout with. That is why the two
        splits have separate lists. ``every_n_val`` is deliberately NOT consulted: it
        counts validation epochs, so it has no meaning per training iteration; the cadence
        here is ``train_plot_every_iters`` alone.

        WHY A CONTEXT PER SAMPLER, AND NOT ONE SHARED ACROSS THEM. This loop used to build a
        single context, on the theory that two samplers on the same generator and recipe would
        then share a rollout. THAT SHARING IS UNREACHABLE: the memo key is the rollout name,
        ``SamplerSpec.rollout_name`` is ``f"__sampler__{self.name}"`` -- derived from the
        sampler's NAME, not its recipe -- and ``_parse_samplers`` rejects duplicate names. So no
        two samplers can ever collide in that memo however identical their settings, and the
        shared context bought nothing while holding EVERY sampler's rollout, decode and render
        alive simultaneously.

        That cost was real and one-sided: this whole method runs on RANK 0 ONLY
        (``_should_plot_train``), so with the shipped three samplers rank 0 peaked at three
        concurrent decodes -- each carrying a data-dependent number of Gaussians -- plus three
        splats, while every other rank sat at the training steady state. Measured on 8xB200:
        87.9 GB on rank 0 against 80.0 GB elsewhere. Since rank 0 is then the first to OOM, that
        gap set the memory ceiling for the entire job.

        Note this does NOT apply to the validation path, which passes its own context into
        ``_plot_sample_grid`` -- there the reuse is genuine, because the FID pass already
        registered and paid for that exact rollout.

        Args:
            batch: The collated batch.
            train_iter: Completed training iterations.
        """
        samplers = self._plot_sampler_specs(split="train")
        if not samplers:
            return
        for sampler in samplers:
            ctx = _StepContext(
                trainer=self,
                bcache=_BatchCache(trainer=self, batch=batch),
                phase="train_plot",
                optimize=False,
                split="train",
                train_iter=train_iter,
                iter_draw={},
            )
            self._plot_sample_grid(ctx=ctx, sampler=sampler, split="train", tag=f"samples_{sampler.name}")
            # Before the next sampler's rollout, not after the loop. Under `no_grad` there is no
            # autograd graph and nothing outside this scope holds the context, so refcounting
            # releases the rollout / decode / render here -- which is the whole point: the peak is
            # now one sampler's worth rather than len(samplers).
            del ctx

        # Hand the freed segments back to the driver. This does NOT lower the peak above -- at the
        # peak those tensors are live -- and it is not why the change above works. Two other things
        # it does buy, both worth the cost here: rank 0 stops REPORTING a high-water mark the other
        # ranks never reach (the caching allocator otherwise keeps it forever, which is why the
        # imbalance looked permanent), and this path's block sizes stop fragmenting the pool the
        # next training step allocates from. It forces a cudaFree/cudaMalloc cycle and
        # synchronizes, so it belongs here -- rank 0 only, behind `train_plot_every_iters`, in a
        # method that just paid for a full rollout -- and nowhere hotter.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _reset_validation_images(self):
        """Drop every accumulated bucket and the (rank-uniform) batch counter.

        Both are reset together on purpose: ``on_validation_epoch_end`` decides whether
        anything was sampled from the counter, so a counter left set while the buckets
        were cleared would send rank 0 looking for images that are gone.
        """
        self.validation_images = {}
        self._num_sampler_batches = 0

    def _update_emas(self, stepped: T.Mapping[str, bool], train_iter: int):
        """Advance each generator's EMA, once, after a phase that owns it stepped.

        Explicitly here rather than in ``on_before_backward``. That hook fires on
        every ``manual_backward``, so with N phases it would advance the EMA N times
        per iteration — including on phases where the generator never moved.
        (``LiToDiTTrainer.on_before_backward`` does exactly that; composition means
        Lightning never calls it on our child modules, so it is inert.)

        NOTE the units: the EMA advances once per UPDATE, not per iteration. Under a
        phase ratio (``schedule.every_n_iters: 5``) that is once per 5 iterations, so
        ``ema.decay`` has a 5x longer horizon in iterations than the same number in a
        single-phase run. ``{generator}/ema_num_updates`` is logged so the real rate
        is visible rather than inferred.

        Args:
            stepped: ``{phase name: whether it stepped}`` from ``_run_phases``.
            train_iter: Completed training iterations, for ``ema.start_iter``.
        """
        for name, gspec in self.spec.generators.items():
            if not gspec.trainable or not gspec.ema.update:
                continue
            if train_iter < gspec.ema.start_iter:
                continue

            gen = self.generators[name]
            if getattr(gen, "velocity_estimator_ema", None) is None:
                # Dropped by ema.keep, or this generator never had one.
                continue

            if not self._ema_trigger_fired(gspec=gspec, stepped=stepped):
                continue

            gen.velocity_estimator_ema.update(gen.velocity_estimator)
            if getattr(gen, "velocity_estimator_ema_target", None) is not None:
                gen.velocity_estimator_ema_target.update(gen.velocity_estimator)
            self._ema_num_updates[name] = self._ema_num_updates.get(name, 0) + 1

    def _ema_trigger_fired(
        self,
        gspec: spec_mod.GeneratorSpec,
        stepped: T.Mapping[str, bool],
    ) -> bool:
        """Whether a phase that should advance this generator's EMA just stepped.

        With ``ema.update_when_phases`` set, only those phases count — useful when
        two phases touch one generator and only one of them represents "the model
        moved". With it unset, the default is any phase that owns the generator's
        velocity estimator, which is the natural reading and the previous behavior.

        Args:
            gspec: The generator spec.
            stepped: ``{phase name: whether it stepped}``.

        Returns:
            True if the EMA should advance this iteration.
        """
        if gspec.ema.update_when_phases is not None:
            return any(stepped.get(phase, False) for phase in gspec.ema.update_when_phases)

        ve_path = f"{gspec.module_path}.velocity_estimator"
        return any(stepped.get(pspec.name, False) and pspec.params.owns_module(ve_path) for pspec in self.spec.phases)

    def on_train_batch_end(
        self,
        outputs: T.Union[torch.Tensor, T.Mapping[str, T.Any], None],
        batch: T.Any,
        batch_idx: int,
    ):
        """Log one learning rate per phase, named by phase.

        Args:
            outputs: Unused (``training_step`` returns None).
            batch: The batch, for a batch size.
            batch_idx: Lightning's batch index.
        """
        if isinstance(batch, dict):
            batch_size = int(batch["point_xyz_w"].shape[0])
        elif isinstance(batch, (list, tuple)):
            batch_size = len(batch)
        else:
            batch_size = 1

        opts = self.optimizers()
        opts = list(opts) if isinstance(opts, (list, tuple)) else [opts]
        for pspec, optimizer in zip(self.spec.phases, opts):
            self.log(
                f"hparams/lr_{pspec.name}",
                optimizer.param_groups[0]["lr"],
                on_epoch=False,
                on_step=True,
                logger=True,
                prog_bar=False,
                rank_zero_only=True,
                batch_size=batch_size,
            )

    def on_train_epoch_start(self):
        """Reset the iterable dataset, matching ``LiToDiTTrainer``'s behavior."""
        super().on_train_epoch_start()
        try:
            self.trainer.train_dataloader.dataset.reset()
        except Exception:
            pass

    def _assert_ddp_finds_unused_parameters(self):
        """Assert DDP was actually built with ``find_unused_parameters=True``.

        Alternating optimization REQUIRES it: ``toggle_optimizer`` clears
        ``requires_grad`` on every other phase's parameters, so each backward legitimately
        leaves most of the model gradient-free and DDP's reducer raises without the flag.

        Checked here rather than trusted, because the config key can be set and still not
        reach DDP. ``scripts/train.py`` only passes it on the ``elif config["strategy"] ==
        "ddp"`` branch; with ``strategy: 'auto'`` (which the config comments suggest for
        debugging!) it falls through to ``strategy = config["strategy"]``, Lightning picks
        DDP itself, and ``DDPStrategy()`` gets its DEFAULT ``find_unused_parameters=False``.
        The resulting error tells you to enable a flag your YAML already enables, which is
        an expensive thing to debug on a multi-GPU job.

        Single-phase configs are exempt: one optimizer means every trainable parameter
        participates in the one backward, so the flag is unnecessary.

        Raises:
            AssertionError: On a multi-phase run whose DDP wrapper has the flag off.
        """
        if len(self.spec.phases) < 2:
            return
        # `strategy.model` is the DistributedDataParallel wrapper under DDP, and the
        # LightningModule itself otherwise -- so a missing attribute means "not DDP".
        wrapped = getattr(getattr(self.trainer, "strategy", None), "model", None)
        flag = getattr(wrapped, "find_unused_parameters", None)
        if flag is None:
            return
        assert flag, (
            f"this config declares {len(self.spec.phases)} phases, so alternating optimization needs DDP's "
            f"find_unused_parameters=True -- toggle_optimizer clears requires_grad on every other phase's "
            f"parameters, so each backward leaves most of the model gradient-free. DDP was built with it "
            f"OFF.\n"
            f"Setting `find_unused_parameters: true` in the YAML is not sufficient on its own: "
            f"scripts/train.py only forwards it when `strategy: 'ddp'`. With `strategy: 'auto'` (or "
            f"anything else) Lightning constructs DDPStrategy() with its own defaults and the key is "
            f"silently ignored. Set `strategy: 'ddp'`."
        )

    def on_train_start(self):
        """Handle finetune-vs-resume state that must be settled before step 0.

        Only ``train_iter`` needs handling today; a discriminator trunk re-sync and an
        optional EMA reset would belong here too.
        """
        super().on_train_start()
        self._assert_ddp_finds_unused_parameters()
        is_resume = getattr(self.trainer, "ckpt_path", None) is not None

        if not is_resume and self.optim_config.get("reset_train_iter_on_finetune", True):
            # `train_iter` is a registered buffer, so it lives in the state dict and
            # a same-class recipe-A -> recipe-B finetune would otherwise inherit a
            # COMPLETED warmup and start every phase immediately. On a genuine
            # resume Lightning sets ckpt_path and we keep the counter.
            if "train_iter" in self._loaded_state_dict_keys and self.global_rank == 0:
                print(
                    f"[multi] finetune detected: resetting train_iter from "
                    f"{int(self.train_iter.item())} to 0 so phase warmups start fresh "
                    f"(set optim_config.reset_train_iter_on_finetune=false to keep it)",
                    flush=True,
                )
            self.train_iter.zero_()

    def on_fit_start(self, *args, **kwargs):
        """Warm the FID gather's NCCL peer connections while the device is still empty.

        Runs BEFORE Lightning's sanity check and before ``restore_training_state``
        puts the Adam states back on the GPU, so this is the emptiest the device ever
        is after the weights load. See ``_warmup_fid_gather_connections`` for why that
        matters.
        """
        super().on_fit_start(*args, **kwargs)
        self._warmup_fid_gather_connections()

    def _valid_gather_batch_size(self) -> int:
        """Validation batch size, for sizing the gather warmup.

        Read off the datamodule rather than duplicated as a config key, so it cannot
        drift from what validation actually runs. Falls back to 1, which is what every
        multi-phase recipe uses today; an undersized warmup still connects every peer,
        it only risks warming fewer CHANNELS per peer (NCCL picks the channel count
        from the message size), which is a partial win rather than a wrong one.
        """
        override = self.optim_config.get("warmup_fid_gather_batch_size", None)
        if override is not None:
            return int(override)
        cfg = getattr(getattr(self.trainer, "datamodule", None), "valid_dataloader_config", None)
        if isinstance(cfg, (list, tuple)):
            cfg = cfg[0] if cfg else None
        if isinstance(cfg, dict):
            return int(cfg.get("batch_size", 1) or 1)
        return 1

    @torch.no_grad()
    def _warmup_fid_gather_connections(self):
        """Run one dummy ``dist.gather`` at the shape validation will gather at.

        WHY THIS EXISTS. ``gather_images_from_all_global_ranks`` is a
        ``(world_size - 1) -> 1`` ``dist.gather``, and NCCL builds one point-to-point
        connection per peer LAZILY, inside the first such call — 255 of them at 32x8.
        On a fresh run Lightning's sanity check pays that bill at startup on a nearly
        empty device, and every later validation reuses the cached connections (task
        ztseijz46d's first run: 255 connections during the sanity pass, then zero new
        ones across four validations). On a RESUME Lightning SKIPS the sanity check,
        so the bill lands at the first real validation instead, with the three trunks,
        six FD judges and the 7B HPS judge resident — where it goes from seconds to
        hours. That run got through 80 of 255 peers in 6h48m and never finished.

        NOTHING CATCHES THAT. The stall is inside NCCL's lazy connect, which runs on
        the calling thread BEFORE the ``WorkNCCL`` is handed to the watchdog, so
        ``ddp_timeout_min`` never fires. It hangs until someone cancels the job.

        Connections are cached per (peer, channel) on the communicator, so this is a
        one-time cost that makes every later validation gather connection-free. It is
        idempotent: on a fresh run the sanity check simply finds them already up.

        No-op without DDP, without validation samplers, or when
        ``optim_config.warmup_fid_gather`` is false.
        """
        if not self.optim_config.get("warmup_fid_gather", True):
            return
        if not dist.is_available() or not dist.is_initialized():
            return

        world_size = dist.get_world_size()
        if world_size < 2 or not self.spec.valid_samplers:
            return

        # Every sampler shares `view_indices` (a startup check enforces it) and the gt
        # bucket is gathered at that same shape, so one shape covers all three gathers
        # per batch. Sizes must match `gather_images_from_all_global_ranks`'s output.
        # `view_indices: null` means "every delivered view", which is not knowable
        # before the first batch — fall back to the override, since a SMALLER warmup
        # still connects every peer (it may just warm fewer channels each).
        view_indices = self.spec.valid_samplers[0].view_indices
        q = len(view_indices) if view_indices is not None else int(self.optim_config.get("warmup_fid_gather_views", 1))
        fid_h = int(self.optim_config.get("fid_height_px", 518))
        fid_w = int(self.optim_config.get("fid_width_px", 518))
        b = self._valid_gather_batch_size()

        # NOT a call to `gather_images_from_all_global_ranks`: that also `torch.cat`s
        # on rank 0, doubling peak memory for nothing here. The COLLECTIVE is
        # identical, and the collective is all the connection setup depends on.
        local = torch.zeros((b, q, fid_h, fid_w, 3), dtype=torch.uint8, device=self.device)  # (b, q, h, w, 3)
        gather_list = [torch.empty_like(local) for _ in range(world_size)] if self.global_rank == 0 else None

        t0 = time.time()
        dist.gather(local, gather_list=gather_list, dst=0)
        if self.device.type == "cuda":
            torch.cuda.synchronize()  # `gather` only enqueues; the connect cost is on the CPU side
        elapsed = time.time() - t0

        del gather_list, local
        if self.device.type == "cuda":
            torch.cuda.empty_cache()  # give the ~world_size * b * q * h * w * 3 bytes straight back

        if self.global_rank == 0:
            print(
                f"[multi] warmed the FID gather's {world_size - 1} NCCL peer connections in "
                f"{elapsed:.1f}s at ({b}, {q}, {fid_h}, {fid_w}, 3) uint8 "
                f"(set optim_config.warmup_fid_gather=false to skip)",
                flush=True,
            )

    # ------------------------------------------------------------------
    # FID / KID (copied from LiToDiTTrainer; that class is left untouched)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def gather_images_from_all_global_ranks(
        self,
        images: torch.Tensor,
        new_width_px: int,
        new_height_px: int,
    ) -> T.Optional[torch.Tensor]:
        """Resize to a common size, convert to uint8, and gather onto rank 0.

        Copied from ``LiToDiTTrainer``. FID needs one pooled sample set, and uint8
        keeps the accumulated buffers affordable across a whole validation epoch.

        Args:
            images: (b, q, h, w, 3) or (b, h, w, 3) in [0, 1]. SAME shape on all ranks
                — ``dist.gather`` requires it.
            new_width_px / new_height_px: Common size to resize to.

        Returns:
            (b * world_size, ..., 3) uint8 on rank 0, None elsewhere. Without DDP,
            the local tensor.
        """
        *b_shape, h, w, _3rgb = images.shape
        b = math.prod(b_shape)

        if h != new_height_px or w != new_width_px:
            images = torch.nn.functional.interpolate(
                input=images.reshape(b, h, w, 3).permute(0, 3, 1, 2),  # (b, 3, h, w)
                size=(new_height_px, new_width_px),
                mode="bilinear",
                align_corners=False,
            )
            images = images.permute(0, 2, 3, 1).reshape(*b_shape, new_height_px, new_width_px, 3)

        local_uint8 = (images.clamp(min=0, max=1) * 255).to(torch.uint8)
        local_uint8 = local_uint8.to(device=self.device, non_blocking=True).contiguous()

        if not dist.is_initialized():
            return local_uint8

        world_size = dist.get_world_size()
        gather_list = [torch.empty_like(local_uint8) for _ in range(world_size)] if self.global_rank == 0 else None
        dist.gather(local_uint8, gather_list=gather_list, dst=0)
        return torch.cat(gather_list, dim=0) if self.global_rank == 0 else None

    @torch.no_grad()
    def _compute_and_broadcast_fid(
        self,
        rgb_gt: T.Optional[torch.Tensor],
        rgb_est: T.Optional[torch.Tensor],
    ) -> T.Dict[str, float]:
        """Compute FID/KID on rank 0 and broadcast, so every rank can log it.

        Copied from ``LiToDiTTrainer``. The broadcast matters: ``self.log`` with
        ``sync_dist=False`` on a rank that has no value would otherwise disagree
        across ranks.

        Args:
            rgb_gt: (n, q, h, w, 3) uint8 on rank 0, None elsewhere.
            rgb_est: Same shape.

        Returns:
            ``{"fid": float, "kid": float}`` on every rank.
        """
        if self.global_rank == 0:
            _b, _q, h, w, _3 = rgb_gt.shape
            mdict = self.compute_gen_metrics_given_imgs(
                rgb_gt=rgb_gt.reshape(-1, h, w, 3),
                rgb_est=rgb_est.reshape(-1, h, w, 3),
            )
        else:
            mdict = dict()

        if dist.is_initialized():
            keys = ["fid", "kid"]
            if self.global_rank == 0:
                tensor = torch.tensor([mdict[k] for k in keys], dtype=torch.float, device=self.device)
            else:
                tensor = torch.zeros(len(keys), dtype=torch.float, device=self.device)
            dist.broadcast(tensor, src=0)
            mdict = {k: tensor[i].item() for i, k in enumerate(keys)}

        return mdict

    def compute_gen_metrics_given_imgs(
        self,
        *,
        rgb_gt: torch.Tensor,
        rgb_est: torch.Tensor,
    ) -> T.Dict[str, T.Union[float, int]]:
        """FID + KID via ``cleanfid``, which wants images on disk.

        Copied from ``LiToDiTTrainer``. Rank 0 only. Writes both sets to a temporary
        directory under the repo, runs ``cleanfid``, then removes it.

        Args:
            rgb_gt: (n, h, w, 3) uint8, premultiplied on black.
            rgb_est: (n, h, w, 3) uint8, premultiplied on black.

        Returns:
            dict with ``fid``, ``kid``, ``n_gt``, ``n_est``.
        """
        assert self.global_rank == 0, f"{self.global_rank=}"
        assert rgb_gt.ndim == 4 and rgb_gt.shape[3] == 3, f"{rgb_gt.shape=}"
        assert rgb_gt.dtype == torch.uint8 and rgb_est.dtype == torch.uint8

        repo_root = pathlib.Path(__file__).parent.parent
        run_dir = repo_root / f"multi_fid_step_{self.global_step}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        root_gt, root_est = run_dir / "gt", run_dir / "est"
        root_gt.mkdir(parents=True, exist_ok=True)
        root_est.mkdir(parents=True, exist_ok=True)

        for i, img in enumerate(rgb_gt.cpu().numpy()):
            PIL.Image.fromarray(img).save(root_gt / f"rank_{self.local_rank}_i_{i}.png")
        for i, img in enumerate(rgb_est.cpu().numpy()):
            PIL.Image.fromarray(img).save(root_est / f"rank_{self.local_rank}_i_{i}.png")

        n_gt = len(list(root_gt.glob("*.png")))
        n_est = len(list(root_est.glob("*.png")))

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # num_workers=0 is important: cleanfid would otherwise spawn dataloader
        # workers inside a Lightning validation loop.
        #
        # use_dataparallel=False is important for the same class of reason. This method is
        # RANK 0 ONLY, and cleanfid defaults to True, which wraps Inception in
        # `torch.nn.DataParallel` -- replicating it onto EVERY visible device. Under DDP that
        # means this one rank opens a CUDA context plus a model replica on the 7 GPUs the
        # OTHER ranks are training on. Measured on 8xB200: 1,732 MiB on each of them, 12.1 GB
        # across the node, and it does NOT go away when this call returns -- the context
        # outlives it, so every other rank loses that headroom for the rest of the run.
        # It buys nothing here either: the bucket is ~1k images and the other devices are
        # blocked waiting on this rank to finish.
        metric_fid = fid.compute_fid(
            fdir1=str(root_gt),
            fdir2=str(root_est),
            num_workers=0,
            batch_size=32,
            verbose=False,
            use_dataparallel=False,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        metric_kid = fid.compute_kid(
            fdir1=str(root_gt),
            fdir2=str(root_est),
            num_workers=0,
            batch_size=32,
            verbose=False,
            use_dataparallel=False,  # see compute_fid above
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if run_dir.exists():
            shutil.rmtree(run_dir)
        return dict(fid=metric_fid, kid=metric_kid, n_gt=n_gt, n_est=n_est)

    # ------------------------------------------------------------------
    # Checkpoint contract
    # ------------------------------------------------------------------
    def _remap_incoming_state_dict(self, state_dict: T.Mapping[str, T.Any]) -> T.Dict[str, T.Any]:
        """Prefix a bare ``LiToDiTTrainer`` state dict into ``generators.<main>.*``.

        Composition puts every generator behind a ``generators.<name>.`` prefix, so
        a checkpoint written by ``LiToDiTTrainer`` (or ``LiToDiTGanTrainer``) would
        otherwise miss on every key — and with ``strict=False`` that failure is
        completely silent. Detection is unambiguous: no key is already namespaced
        under ``generators.`` and some key names a known ``LiToDiTTrainer``
        submodule.

        Keys this class owns (``discriminators.*``, ``train_iter``) pass through
        untouched, so a checkpoint written by THIS class is left alone.

        Args:
            state_dict: The incoming state dict.

        Returns:
            A possibly-remapped copy.
        """
        keys = list(state_dict.keys())
        if any(k.startswith("generators.") for k in keys):
            return dict(state_dict)  # already our format

        def _is_generator_key(key: str) -> bool:
            """True if ``key`` names a submodule that lives inside a generator."""
            return any(key == p or key.startswith(p + ".") for p in _GENERATOR_STATE_DICT_PREFIXES)

        if not any(_is_generator_key(k) for k in keys):
            return dict(state_dict)  # not a LiToDiTTrainer checkpoint either; pass through

        prefix = f"generators.{self.spec.main_generator}."
        remapped = {(prefix + k if _is_generator_key(k) else k): v for k, v in state_dict.items()}
        if self.global_rank == 0:
            print(
                f"[multi] incoming state_dict looks like a bare LiToDiTTrainer checkpoint; "
                f"remapped {sum(1 for k in keys if _is_generator_key(k))} key(s) under {prefix!r}",
                flush=True,
            )
        return remapped

    def _assert_velocity_estimator_loaded(
        self,
        where: str,
        missing_keys: T.Sequence[str],
        state_dict_keys: T.Iterable[str],
        prefix: str,
    ):
        """Fail loudly when a load left the velocity estimator un-initialized.

        This is the single highest-value robustness check in the class. Today a
        typo'd ``finetune_checkpoint_url`` produces a ``strict=False`` load, a
        printed list of missing keys, and a run that trains from scratch while
        looking exactly like a finetune. Here it is an exception.

        Args:
            where: Human-readable load site, for the error message.
            missing_keys: ``missing_keys`` from ``load_state_dict``.
            state_dict_keys: Keys the incoming state dict actually had.
            prefix: Velocity-estimator key prefix to check, e.g.
                ``"generators.student.velocity_estimator."``.

        Raises:
            RuntimeError: If the incoming dict had no keys under ``prefix``, or if
                any expected key under ``prefix`` was missing.
        """
        supplied = [k for k in state_dict_keys if k.startswith(prefix)]
        if not supplied:
            raise RuntimeError(
                f"{where}: the checkpoint contains no {prefix!r} keys, so the velocity estimator would "
                f"train from random initialization while looking like a finetune. Check the checkpoint "
                f"URL and (for a bare LiToDiTTrainer checkpoint) that main_generator is correct."
            )
        missing_ve = sorted(k for k in missing_keys if k.startswith(prefix))
        if missing_ve:
            raise RuntimeError(
                f"{where}: {len(missing_ve)} {prefix!r} key(s) were NOT found in the checkpoint, so the "
                f"velocity estimator is only partially initialized. This usually means the architecture "
                f"config and the checkpoint disagree. First few: {missing_ve[:8]}"
            )

    def load_state_dict(self, state_dict, strict: bool = False, **kwargs):
        """Remap a foreign state dict, load it, then verify the generator loaded.

        Both load paths funnel through here: ``scripts/train.py``'s manual
        ``plm.load_state_dict(..., strict=False)`` finetune path, and Lightning's
        full-resume restore. On the resume path Lightning passes its own
        ``strict=self.strict_loading`` (default ``True``), NOT this method's own default --
        so this ``strict=False`` default only takes effect on the manual finetune call.
        ``on_load_checkpoint`` backfills the judge weights ``on_save_checkpoint`` stripped
        precisely so that resume's ``strict=True`` still has real, complete keys to check.

        ``strict`` defaults to False here because the optional stateful loss modules
        (LPIPS, FD/MIND feature queues) legitimately may be absent on the finetune path. The
        ``_assert_velocity_estimator_loaded`` check is what replaces the safety
        ``strict=True`` would have given there.

        Args:
            state_dict: Incoming state dict.
            strict: Passed to ``nn.Module.load_state_dict``.
            **kwargs: Passed through.

        Returns:
            The ``_IncompatibleKeys`` result from ``nn.Module.load_state_dict``.
        """
        remapped = self._remap_incoming_state_dict(state_dict)
        self._loaded_state_dict_keys = set(remapped.keys())
        result = super().load_state_dict(remapped, strict=strict, **kwargs)

        prefix = f"generators.{self.spec.main_generator}.velocity_estimator."
        self._assert_velocity_estimator_loaded(
            where="load_state_dict",
            missing_keys=result.missing_keys,
            state_dict_keys=remapped.keys(),
            prefix=prefix,
        )
        self._report_generator_load(state_dict_keys=remapped.keys())
        return result

    def _warn_generator_owned_fd_modules(self):
        """Warn when a generator built its own FD / MIND encoders, which nothing here can reach.

        ``LiToDiTTrainer.__init__`` constructs ``fd_loss_rgb_fns`` and friends whenever its
        ``mode`` is one of ``{"fd", "af+fd", "e2e"}`` AND the matching ``loss_weight_fd_*`` is
        nonzero. Both come from the generator's own config — which, under ``init_from``, is
        whatever checkpoint it was built from. So pointing a generator at an FD-run checkpoint
        silently instantiates a full frozen encoder set PER GENERATOR, several GB in a
        three-generator recipe, that no multi-trainer loss can ever call: FD here lives in
        ``judges``, on the trainer.

        A warning rather than an assert, because it is pure waste rather than a wrong result, and
        because the fix is a config line the user may reasonably not want yet.
        """
        if self.global_rank != 0:
            return
        attrs = ("fd_loss_rgb_fns", "fd_loss_alpha_fns", "mind_loss_rgb_fns", "mind_loss_alpha_fns")
        for name in self.spec.generators:
            gen = self.generators[name]
            built = {a: len(getattr(gen, a, [])) for a in attrs if len(getattr(gen, a, []))}
            if not built:
                continue
            n_bytes = sum(p.numel() * p.element_size() for a in built for p in getattr(gen, a).parameters())
            print(
                f"[multi] WARNING generators.{name} built its own FD/MIND encoders {built} "
                f"({n_bytes / 1e9:.2f} GB) because its config has mode={getattr(gen, 'mode', '?')!r} with a "
                f"nonzero loss_weight_fd_*. NOTHING IN THIS TRAINER CALLS THEM -- the `fd` loss type uses "
                f"the `judges:` block. Add `config_overrides: {{build_fd_losses: false}}` to this "
                f"generator to reclaim the memory.",
                flush=True,
            )

    def _report_conditioning(self):
        """Print each generator's conditioning resolution and views, once, on rank 0.

        Every generator's patch encoder resizes to its OWN target, so a multi-generator
        recipe can legitimately run its generators at different resolutions. Nothing
        used to say so anywhere: with `init_from` the value comes from each
        checkpoint's `plm_config`, so answering "what resolution is the teacher at?"
        meant opening three checkpoints. One line turns that into a fact you can read
        in the log next to the run.

        Reads the ENCODERS rather than the specs, so it reports what was actually
        built -- including values inherited from a checkpoint, which the spec leaves as
        None.

        Also the home for every conditioning WARNING, for the same reason: each one is
        about a value that either came from a checkpoint invisibly or is silently doing
        nothing, and this is where checkpoint-inherited conditioning becomes visible.
        """
        if self.global_rank != 0:
            return

        parts = []
        for name in self.spec.generators:
            gen = self.gen(name)
            encoder = getattr(gen, "patch_encoder", None)
            width = getattr(encoder, "width_px", None)
            height = getattr(encoder, "height_px", None)
            res = "asis" if width is None or height is None else f"{width}x{height}"
            if getattr(encoder, "resize_antialias", False):
                res += "+aa"
            views = self.spec.generators[name].cond_view_indices
            views = "first" if views is None else str(list(views))
            parts.append(f"{name}={res}(views {views}, camera={self._is_camera_conditioned(name)})")
        print(f"[multi] conditioning: {' '.join(parts)}", flush=True)

        rollout_parts = [
            f"{r.name}=views:{'gen' if r.num_cond_views is None else r.num_cond_views}"
            f",drop_cam:{r.prob_drop_cond_camera}"
            for r in self.spec.rollouts.values()
        ]
        if rollout_parts:
            print(f"[multi] rollout conditioning: {' '.join(rollout_parts)}", flush=True)

        self._warn_about_conditioning_config()

    def _is_camera_conditioned(self, generator: str) -> bool:
        """Whether a generator's architecture consumes camera-derived conditioning.

        A property of the built model rather than of the spec, so it cannot be validated
        in ``resolve_training_spec`` (which is torch-free and runs before construction).

        Args:
            generator: Generator name.

        Returns:
            True if any of the three camera-input flags is set.
        """
        gen = self.gen(generator)
        return bool(gen.cond_use_pixel_plucker or gen.cond_use_patch_origin or gen.cond_use_patch_plucker)

    def _warn_about_conditioning_config(self):
        """Warn about conditioning settings that are inert or probably not meant.

        All three are warnings rather than errors: each names a well-defined resolved
        behavior, just possibly not the intended one, and none can produce a wrong number
        silently once reported. Rank 0 only; called from ``_report_conditioning``.
        """
        for rspec in self.spec.rollouts.values():
            # `prob_drop_cond_camera` reaches an encoder that has no camera inputs to zero,
            # so it does nothing at all. Not checkable at startup in spec.py: the
            # cond_use_* flags arrive from the checkpoint.
            if rspec.prob_drop_cond_camera > 0.0 and not self._is_camera_conditioned(rspec.generator):
                print(
                    f"[multi] WARNING rollouts.{rspec.name}.prob_drop_cond_camera is "
                    f"{rspec.prob_drop_cond_camera} but generator {rspec.generator!r} consumes no "
                    f"camera-derived conditioning (cond_use_patch_origin / cond_use_patch_plucker / "
                    f"cond_use_pixel_plucker are all false), so nothing is dropped. Enable one of those "
                    f"on the generator, or drop the setting.",
                    flush=True,
                )
            # `num_cond_views` OVERRIDES an explicit list rather than narrowing it, so the
            # resolved selection is the first N and the list is ignored.
            gspec = self.spec.generators[rspec.generator]
            if rspec.num_cond_views is not None and gspec.cond_view_indices is not None:
                print(
                    f"[multi] WARNING rollouts.{rspec.name}.num_cond_views="
                    f"{rspec.num_cond_views} overrides generators.{rspec.generator}.cond_view_indices="
                    f"{list(gspec.cond_view_indices)}, so this rollout conditions on the FIRST "
                    f"{rspec.num_cond_views} delivered view(s) and the explicit list is ignored. Set one "
                    f"or the other.",
                    flush=True,
                )

        for name in self.spec.generators:
            # The value LiToDiTTrainer.training_step would have used. This trainer runs its
            # own step loop and takes the probability from the rollout instead, so a
            # checkpoint carrying one is inert -- and silently so without this.
            stale = float(self.gen(name).optim_config.get("prob_drop_cond_camera", 0.0))
            if stale > 0.0:
                print(
                    f"[multi] WARNING generator {name!r} was built with "
                    f"optim_config.prob_drop_cond_camera={stale} (from its checkpoint), which this trainer "
                    f"IGNORES: camera dropout is declared per rollout as "
                    f"`rollouts.<name>.prob_drop_cond_camera` so it is visible in the recipe and can differ "
                    f"between two rollouts of one generator. Set it there to keep the behavior.",
                    flush=True,
                )

    def _report_generator_load(self, state_dict_keys: T.Iterable[str]):
        """Print which generators the load actually supplied weights for.

        Makes the ``init_from``-then-outer-load precedence visible instead of
        inferred: if a frozen teacher was initialized from its own checkpoint and
        the outer checkpoint ALSO carries its weights, the outer ones won, and this
        line is where you find out.

        Args:
            state_dict_keys: Keys of the (already remapped) incoming state dict.
        """
        if self.global_rank != 0:
            return
        keys = list(state_dict_keys)
        for name in self.spec.generators:
            prefix = f"generators.{name}."
            n = sum(1 for k in keys if k.startswith(prefix))
            if n:
                print(f"[multi] load_state_dict supplied {n} key(s) for generator {name!r} (overrides init_from)")
        # A judge whose state is NOT rebuildable (an `FDLoss` queue pair) either came back or did
        # not, and the difference is a thousand iterations of a differently-scaled gradient with
        # no error and no obvious symptom. So report both directions -- the absence is the
        # interesting one, which is why this prints even when nothing was supplied.
        for name in self.spec.judges:
            prefixes = getattr(self.judges[name], "persistent_state_prefixes", ())
            if not prefixes:
                continue
            n = sum(1 for k in keys if k.startswith(tuple(f"judges.{name}.{p}" for p in prefixes)))
            print(
                f"[multi] load_state_dict supplied {n} key(s) of persistent state for judge {name!r}"
                + ("" if n else " -- STARTING COLD; its running statistics rebuild from scratch")
            )

    def on_save_checkpoint(self, checkpoint: T.Dict[str, T.Any]):
        """Record the phase names alongside the optimizer states.

        Lightning saves and restores optimizer states BY LIST INDEX. Reordering,
        adding, or removing a ``phases`` entry between the writing run and a resume
        would therefore silently restore the wrong Adam moments into the wrong
        optimizer. Recording the names makes that a startup error instead.

        Args:
            checkpoint: The checkpoint dict being written.
        """
        super().on_save_checkpoint(checkpoint)
        checkpoint["multi_phase_names"] = [p.name for p in self.spec.phases]
        checkpoint["multi_main_generator"] = self.spec.main_generator
        # See `_resolved_generator_configs`: makes this checkpoint self-describing per
        # generator, so scripts/export_generator_ckpt.py can produce a bare
        # LiToDiTTrainer checkpoint offline.
        checkpoint["multi_generator_configs"] = copy.deepcopy(self._resolved_generator_configs)
        # Frozen judges are rebuilt from the `judges:` block at construction, so writing their
        # weights only wastes bytes -- and a preference model like HPSv3 is 7B parameters, i.e.
        # tens of GB per checkpoint, on every save. `load_state_dict` is strict=False here, so a
        # checkpoint written without them loads unchanged. Done in this hook rather than by
        # overriding `state_dict()` so in-process introspection still sees the real module tree.
        #
        # EXCEPT what a judge declares as `persistent_state_prefixes`. `FDLoss` names its
        # `gen_queues` / `ref_queues`: those are the RUN's accumulated reference distribution, not
        # a pretrained download, so stripping them would restart the FD from a cold, rank-deficient
        # covariance after every preemption. Opt-in per judge, because the default has to stay
        # "strip everything" for the multi-GB judges the strip exists for.
        #
        # `.get` rather than `[...]`: this hook does not own `state_dict` and is called with
        # whatever the caller assembled, so requiring the key would make an unrelated caller
        # (or a test) fail here for a reason that has nothing to do with judges.
        state_dict = checkpoint.get("state_dict", None)
        if state_dict is not None:
            kept_bytes: T.Dict[str, int] = {}
            for name in self.spec.judges:
                prefix = f"judges.{name}."
                keep = tuple(prefix + p for p in getattr(self.judges[name], "persistent_state_prefixes", ()))
                for key in [k for k in state_dict if k.startswith(prefix)]:
                    if key.startswith(keep):
                        val = state_dict[key]
                        kept_bytes[name] = kept_bytes.get(name, 0) + (
                            val.numel() * val.element_size() if isinstance(val, torch.Tensor) else 0
                        )
                        continue
                    del state_dict[key]
            # Reported because it is the one thing about a judge that grows the checkpoint, and
            # `queue_mode: "buffer"` with a large `buffer_size` can make it hundreds of MB per
            # judge without any config line looking alarming.
            if kept_bytes and self.global_rank == 0 and not self._judge_state_bytes_reported:
                self._judge_state_bytes_reported = True
                summary = ", ".join(f"{n}={b / 1e6:.1f} MB" for n, b in sorted(kept_bytes.items()))
                print(f"[multi] checkpoint keeps judge state: {summary}", flush=True)

            # The generator half of the same idea, opt-in because unlike the judge strip it makes
            # the checkpoint no longer self-contained: what is dropped here comes back only if the
            # `init_from` URLs still resolve at load time. `_reconstructible_state_prefixes`
            # carries the argument for each prefix, and `_report_reconstructible_strip` has
            # already printed the byte count at startup -- so no per-save reporting here.
            #
            # Gated on the flag for SAVING only. `on_load_checkpoint` backfills unconditionally,
            # so a checkpoint written with this on still loads into a run with it off.
            if self.optim_config.get("strip_reconstructible_weights", False):
                stripped = self._reconstructible_state_prefixes()
                for name, rel in stripped.items():
                    drop = tuple(f"generators.{name}.{r}" for r in rel)
                    for key in [k for k in state_dict if k.startswith(drop)]:
                        del state_dict[key]
                # RECORDED, not just done. `multi/export.py` reads it to refuse exporting a
                # generator whose weights are not all here: a fully stripped one merely hits the
                # existing "no state-dict keys" error with a misleading message, but a trainable
                # one keeps its `velocity_estimator.*` and would export CLEAN while missing its
                # tokenizer and DINO trunk -- i.e. silently produce a partly random model.
                if stripped:
                    checkpoint["multi_stripped_state_prefixes"] = {n: list(r) for n, r in stripped.items()}

    def on_load_checkpoint(self, checkpoint: T.Dict[str, T.Any]):
        """Verify the phase names match what wrote the optimizer states.

        Only reached on a genuine Lightning resume (``trainer.fit(ckpt_path=...)``);
        the finetune path in ``scripts/train.py`` calls ``load_state_dict``
        directly and never gets here.

        Args:
            checkpoint: The checkpoint dict being restored.

        Raises:
            RuntimeError: If the phase names differ from the saved ones, or if the
                checkpoint was not written by this class at all.
        """
        super().on_load_checkpoint(checkpoint)
        # Undo the `on_save_checkpoint` strip: `judges.*` (minus each judge's
        # `persistent_state_prefixes`) is missing from `checkpoint["state_dict"]` by
        # construction, not because the checkpoint is broken. Backfilling here -- rather than
        # loosening `strict_loading` -- keeps `strict=True` doing its real job on every OTHER
        # key, so a genuinely missing generator key (a real architecture/checkpoint mismatch)
        # still raises instead of being silently tolerated along with the judges.
        state_dict = checkpoint.get("state_dict", None)
        if state_dict is not None:
            for name in self.spec.judges:
                prefix = f"judges.{name}."
                keep = tuple(prefix + p for p in getattr(self.judges[name], "persistent_state_prefixes", ()))
                for key, val in self.judges[name].state_dict().items():
                    full_key = prefix + key
                    # `startswith`, not `in`: `keep` holds PREFIXES (`judges.<n>.gen_queues`) while
                    # the real keys are leaves under them (`...gen_queues.0.mu`), so an exact
                    # membership test never matches and this process's COLD queues would overwrite
                    # the checkpoint's warm ones -- silently restarting every FD from a
                    # rank-deficient covariance on each preemption. Empty `keep` (a stateless
                    # judge) makes `startswith` False for everything, i.e. backfill it all.
                    if full_key.startswith(keep):
                        # Only when genuinely absent -- a checkpoint written before the judge
                        # declared this state, or before it existed. `_report_generator_load` then
                        # says "STARTING COLD"; supplying the key here is what keeps `strict=True`
                        # from turning that tolerated case into a load failure.
                        state_dict.setdefault(full_key, val)
                    else:
                        state_dict[full_key] = val

            # Same for whatever `strip_reconstructible_weights` omitted. Run UNCONDITIONALLY, not
            # under the flag: the flag describes what THIS run writes, and a run that turns it off
            # still has to be able to resume a checkpoint written with it on.
            #
            # `setdefault`, never overwrite -- the opposite of the judge branch above. A judge is
            # rebuilt from the `judges:` block and has no other source, so this process's copy is
            # the only candidate; a generator's weights have TWO sources (this process's
            # `init_from` and, on an unstripped checkpoint, the file itself) and the file is the
            # one Lightning's resume contract promises. Overwriting would silently reinstate
            # `init_from` over a checkpoint that legitimately carried different frozen weights.
            for name, rel in self._reconstructible_state_prefixes().items():
                prefix = f"generators.{name}."
                fill = tuple(prefix + r for r in rel)
                for key, val in self.generators[name].state_dict().items():
                    full_key = prefix + key
                    if full_key.startswith(fill):
                        state_dict.setdefault(full_key, val)
        saved = checkpoint.get("multi_phase_names", None)

        if saved is None:
            # A resume of a checkpoint written by a DIFFERENT trainer class (e.g.
            # LiToDiTTrainer). Refuse rather than limp on: Lightning would restore
            # optimizer state BY POSITION into our phase optimizers, and the source
            # optimizer was built from `self.parameters()` (all params, including
            # the EMA copies and the frozen tokenizer) while ours is a filtered
            # subset — so the per-parameter Adam moments would be silently
            # misassigned. Weight-only continuation is the correct mechanism and is
            # fully supported.
            raise RuntimeError(
                "resume checkpoint has no `multi_phase_names`, so it was not written by "
                "LiToDiTMultiTrainer. Cross-class RESUME is not supported: Lightning restores optimizer "
                "state by position, and the source optimizer's parameter list differs from this "
                "trainer's, so the Adam moments would be misassigned.\n"
                "To continue training from that checkpoint, load WEIGHTS ONLY (fresh optimizer) with "
                "either:\n"
                "  - generators.<name>.init_from: <url>   (recommended — also recovers the "
                "architecture config from the checkpoint), or\n"
                "  - the top-level finetune_checkpoint_url: <url>\n"
                "and remove resume_checkpoint_url."
            )

        current = [p.name for p in self.spec.phases]
        if list(saved) != current:
            raise RuntimeError(
                f"phase mismatch on resume: checkpoint was written with phases {list(saved)} but this "
                f"config declares {current}. Lightning restores optimizer state by LIST INDEX, so "
                f"resuming would load the wrong Adam moments into the wrong optimizer. Restore the "
                f"original phase order/names, or start a fresh run with finetune_checkpoint_url "
                f"(which loads weights only)."
            )


# ---------------------------------------------------------------------------
# Small module-level utilities
# ---------------------------------------------------------------------------


def _interleave_est_gt(est: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Lay estimates and ground truth out side by side, view by view.

    Produces one image per sample whose width runs

        [ est_view_0 | gt_view_0 | est_view_1 | gt_view_1 | ... ]

    Args:
        est: (b, q, h, w, 3) rendered images in [0, 1].
        gt:  (b, q, h, w, 3) ground truth in [0, 1], same shape.

    Returns:
        (b, h, 2 * q * w, 3) uint8.
    """
    assert est.shape == gt.shape, f"{est.shape=} != {gt.shape=}"
    b, q, h, w, c = est.shape
    # (b, q, 2, h, w, c) -> (b, h, q, 2, w, c) -> (b, h, q*2*w, c), so the width runs
    # view-major with est before gt inside each view.
    pair = torch.stack([est, gt], dim=2)  # (b, q, 2, h, w, c)
    pair = pair.permute(0, 3, 1, 2, 4, 5)  # (b, h, q, 2, w, c)
    strip = pair.reshape(b, h, q * 2 * w, c)  # (b, h, 2*q*w, c)
    return (strip.float().clamp(min=0, max=1) * 255).to(torch.uint8)


def _deep_merge(
    base: T.Mapping[str, T.Any],
    override: T.Mapping[str, T.Any],
) -> T.Dict[str, T.Any]:
    """Recursively merge ``override`` into a copy of ``base``.

    Used to apply ``config_overrides`` on top of the config recovered from a
    checkpoint. Nested dicts merge key-by-key; every other value is replaced
    outright (notably lists, which are replaced rather than concatenated, since a
    partially-merged list is never what anyone means).

    Args:
        base: The base mapping (not modified).
        override: Values to layer on top.

    Returns:
        A new merged dict.
    """
    out = dict(copy.deepcopy(dict(base)))
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key, None), dict):
            out[key] = _deep_merge(base=out[key], override=val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _get_submodule(
    root: nn.Module,
    path: str,
    missing_ok: bool = False,
) -> T.Optional[nn.Module]:
    """Resolve a dotted submodule path, tolerating ``ModuleDict`` keys.

    ``nn.Module.get_submodule`` would work for most paths but raises on a missing one,
    and ``missing_ok`` is load-bearing: ``_frozen_module_paths`` registers optional
    submodules (``pretrained_generator``, ``patch_encoder.dinov2_model``, the EMA slots)
    that are legitimately absent or ``None`` depending on the generator. So this walks by
    ``getattr`` / subscript instead.

    Args:
        root: Module to resolve from.
        path: Dotted path, e.g. ``"generators.student.patch_encoder"``.
        missing_ok: Return None instead of raising when the path does not resolve.

    Returns:
        The submodule, or None when ``missing_ok`` and it is absent/None.

    Raises:
        AttributeError: If the path does not resolve and ``missing_ok`` is False.
    """
    cur: T.Any = root
    for part in path.split("."):
        if isinstance(cur, (nn.ModuleDict, dict)) and part in cur:
            cur = cur[part]
            continue
        if not hasattr(cur, part):
            if missing_ok:
                return None
            raise AttributeError(f"cannot resolve {path!r}: {type(cur).__name__} has no attribute {part!r}")
        cur = getattr(cur, part)
        if cur is None:
            return None if missing_ok else cur
    return cur


#: Non-tensor attributes compared alongside the state dict by ``_same_state_diff``.
#:
#: A ``FeatureEncoder`` puts its normalization constants in registered buffers (``_mean`` /
#: ``_std``), so those ARE covered by a state-dict comparison — but ``target_size``, the pool
#: mode and the extracted layer indices are plain Python attributes and are not. Two encoders
#: could therefore hold identical weights and still disagree about what they compute.
_SAME_STATE_ATTRS: T.Tuple[str, ...] = ("name", "target_size", "feat_dim", "num_layers", "layers", "pool")


def _same_state_diff(a: nn.Module, b: nn.Module) -> T.Optional[str]:
    """Describe the first way two modules differ, or None if they are interchangeable.

    Sharing rebinds ``b`` to ``a``, so ``b``'s own weights are dropped. That is correct only if
    they were identical — and the identity keys used to decide sharing are cheap proxies (an
    encoder name, a checkpoint URL), not the weights themselves. Three ways the proxy can lie,
    none hypothetical:

      * **A different load path.** Two judges with one name can still load different files --
        a stale local cache next to a fresh download -- so same name, possibly a different
        revision.
      * **Weights from different checkpoints.** ``_share_one_frozen_module`` keys on a generator's
        ``patch_encoder_name`` / ``pretrained_model_checkpoint_url``, while what is IN the module
        came from that generator's own ``init_from``, already loaded by then.
      * **Anything initialized rather than loaded** is RNG, which would make results depend on
        declaration order.

    Cost is one extra pass over weights that were just written, with an early exit on the first
    mismatch — a fraction of the load it follows.

    NOT a guarantee for the module's whole life. The outer ``finetune_checkpoint_url`` / resume
    ``load_state_dict`` runs AFTER sharing and writes into the aliased object under every prefix
    naming it, last write winning — invisible to a construction-time comparison.

    Args:
        a: The donor module (kept).
        b: The recipient module (whose own state would be discarded).

    Returns:
        A one-line description of the first difference found, or None if there is none.
    """
    sa, sb = a.state_dict(), b.state_dict()
    only = sorted(set(sa) ^ set(sb))
    if only:
        return f"their state dicts differ in {len(only)} key(s) (first few: {only[:5]})"
    for key in sa:
        ta, tb = sa[key], sb[key]
        if ta.shape != tb.shape:
            return f"{key!r} has shape {tuple(ta.shape)} vs {tuple(tb.shape)}"
        if not torch.equal(ta, tb):
            return f"their weights differ at {key!r}"
    for attr in _SAME_STATE_ATTRS:
        va, vb = getattr(a, attr, None), getattr(b, attr, None)
        # SKIP anything that is itself a module or a tensor. Those are already covered by the
        # state-dict walk above, and comparing them here is not just redundant but WRONG:
        # `nn.Module.__eq__` is identity, so two distinct instances always "disagree", and a tensor
        # `!=` returns a tensor whose truth value raises for more than one element.
        #
        # `layers` is the live case, not a hypothetical. On a `FeatureEncoder` it is the tuple of
        # extracted layer INDICES, which is exactly what this loop is for; on any transformer
        # backbone -- an HPSv3 Qwen2-VL, say -- it is an `nn.ModuleList`. Without this guard such a
        # judge could never be shared, and the refusal would blame a load mismatch that never
        # happened while 16.6 GB was silently duplicated.
        if isinstance(va, (nn.Module, torch.Tensor)) or isinstance(vb, (nn.Module, torch.Tensor)):
            continue
        if va != vb:
            # Plain attributes, not state -- a state-dict comparison alone would have passed.
            return f"they disagree on {attr!r} ({va!r} vs {vb!r})"
    return None
