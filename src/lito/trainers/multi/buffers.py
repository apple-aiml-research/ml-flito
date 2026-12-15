#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Replay storage for rollout samples, for ``LiToDiTMultiTrainer``.
#
# WHY THIS EXISTS. A rollout is the expensive part of a DMD recipe: at 20 integrator
# steps, the ``opt_fake_score`` phase spends ~85% of its time sampling ``q`` and ~15%
# actually fitting the score net to that sample. And because that phase runs every
# iteration while the generator phase runs every tenth, it dominates the whole training
# budget. A replay buffer lets the score net train on samples the generator phase
# ALREADY paid for, so the expensive rollout is amortized across the ten cheap steps
# that follow it.
#
# WHAT AN ENTRY IS: a self-contained record of one sample's provenance.
#
#   x1                 the sample
#   rgbd               EVERY conditioning view the batch delivered -- rgb, alpha,
#                      H_c2w, intrinsic -- not just the ones the model was conditioned on
#   cond_view_indices  which of those formed the conditioning input
#   drop_camera        the per-sample camera-dropout draw that was in force
#   provenance         which generator / rollout / step count produced it
#
# "Self-contained" is the design constraint, and it is what the shape follows from.
# Re-deriving the conditioning at read time -- slicing by the READING generator's
# ``num_cond_views``, or redrawing the dropout mask -- would make one stored row mean
# different things depending on who reads it and what its checkpoint happened to say.
# The dataloader already permutes which views it delivers per sample
# (``obj_wdset.py``), so there is no stable external reference to recover.
#
# WHY THE CONDITIONING IS STORED AT ALL. ``dmd_fake_flow_matching`` fits
# ``s_fake ~ grad log q_t(z | y)`` -- a CONDITIONAL score. Pairing a buffered ``z`` with
# the CURRENT batch's ``y`` would fit ``s_fake(. | y_now)`` to samples drawn from
# ``q(. | y_old)``: not a stale conditional but the wrong one, and it would look healthy
# in the loss curve.
#
# WHY VIEWS AND NOT ENCODER TOKENS. At 1036px, ``get_image_conditioning`` returns
# 74*74 = 5476 tokens per view at ``dim_cond_token: 5120``, i.e. ~112 MB per view per
# sample. The views themselves are ~4.3 MB per view as uint8. A read therefore re-runs
# the encoder, which saves the ODE but not the conditioning forward -- at 20 steps still
# ~85% of the phase.
#
# WHY ALL VIEWS AND NOT JUST THE CONDITIONING ONES. Storing everything the batch
# delivered costs ~18 MB per sample against ~5 MB, which is nothing next to the host
# memory these jobs run with, and it buys two simplifications rather than one feature:
# a replayed sample can be RENDERED against its own ground truth for any view (so there
# is no "cannot decode a replayed sample" guard), and the reader never has to agree with
# the writer about view selection.
#
# THREE THINGS THIS DELIBERATELY DOES NOT DO:
#   * No autograd graph. Not a simplification being deferred -- it is forced. A value
#     that outlives one phase update cannot hold a graph, because ``optimizer.step()``
#     invalidates it and ``_StepContext`` is torn down per update. Same invariant as
#     ``_BatchCache``: detached values only.
#   * No cross-rank sync. DDP already averages gradients across ranks, so W local
#     buffers holding different history give the score net MORE sample diversity per
#     step than one synced pool would, at a fraction of the complexity. (The DECISION to
#     read is separately rank-synced; see ``RoleBinding.buffer_draw_synced``. Decision
#     synced, contents local.)
#   * No running statistics. ``lito.models.feature_queue.FeatureQueue`` is the reference
#     for the circular-buffer mechanics, but nearly all of its complexity -- fp64
#     accumulators, subtract-on-evict, periodic resync against drift -- exists to
#     maintain running (mu, Sigma). A replay buffer needs storage, a pointer, a count,
#     and random selection.
#
# See documentation/multi-trainer-design.md.

import typing as T

import torch

from lito.trainers.multi import spec as spec_mod

#: Keys of the conditioning-view bundle an entry stores, and their storage dtype. The
#: images go to uint8 (~4x smaller than fp32) and the cameras stay fp32, which is
#: kilobytes either way.
_RGBD_DTYPES: T.Mapping[str, torch.dtype] = {
    "rgb": torch.uint8,
    "alpha": torch.uint8,
    "H_c2w": torch.float32,
    "intrinsic": torch.float32,
}

#: Keys of the object->world similarity an entry stores. PER SAMPLE rather than per view,
#: which is why they are not in ``_RGBD_DTYPES``.
#:
#: NON-OPTIONAL, and that is the whole reason they are stored at all: a synthesized camera
#: composed in the OBJECT frame must use the transform of the object the latent came from. A
#: replayed row posed with the CURRENT batch's transform orbits the wrong axis at the wrong
#: scale -- it does not crash, and it does not show up in the loss curve. Same bug class the
#: stored ``rgbd`` exists to prevent.
_OBJ_DTYPES: T.Mapping[str, torch.dtype] = {
    "H_obj2world": torch.float32,
    "scale_obj2world": torch.float32,
}


def _to_uint8(x: torch.Tensor) -> torch.Tensor:
    """Quantize a ``[0, 1]`` float image to uint8 for storage.

    NOT guaranteed lossless. It is exact when the value came from an 8-bit source (a
    decoded PNG / JPEG divided by 255), which is the common case here, but the dataset
    applies lighting and exposure variation, so a view may carry values off the 8-bit
    lattice. The residual is bounded by 1/510 per channel, far below what a DINOv2
    encoding resolves -- but it does mean a buffered ``x1`` was produced from marginally
    different pixels than the tokens it is later paired with.

    Args:
        x: (..., c), float in [0, 1].

    Returns:
        (..., c), uint8.
    """
    return (x.detach().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)


def _from_uint8(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Dequantize stored uint8 back to a ``[0, 1]`` float image.

    Args:
        x: (..., c), uint8.
        dtype: Target float dtype.

    Returns:
        (..., c), float in [0, 1].
    """
    return x.to(dtype) / 255.0


class _RolloutBuffer:
    """Fixed-capacity FIFO of self-contained rollout records, on the host.

    One instance per ``(buffer name, split)`` pair -- ``BufferSpec.split: "both"``
    creates two, which is what keeps validation samples out of the training pool.

    Storage is allocated on the FIRST write, because the shapes come from the data
    rather than from config: ``nl`` / ``dl`` from the generator's latent, and the view
    resolution and count from the dataloader. Everything lives on the CPU by design --
    this is cold storage, and GPU memory is the binding resource in the recipes that
    want a buffer. A write is a device-to-host copy of ~18 MB and a read the reverse,
    which is noise against a 20-step rollout.

    Rows are SAMPLES. One row is one latent plus every conditioning view the batch
    delivered for it, so a write of a ``b``-sized batch advances the pointer by ``b``.
    Each row carries its OWN conditioning view selection, which may differ from any other
    row's in content and in length -- which is why a read serves one row at a time; see
    ``sample``.

    Attributes:
        spec: The declaring ``BufferSpec``.
        split: ``"train"`` or ``"valid"``; which instance this is.
    """

    def __init__(self, spec: spec_mod.BufferSpec, split: str):
        """
        Args:
            spec: The declaring ``BufferSpec``; ``capacity`` is read from it.
            split: ``"train"`` or ``"valid"``.
        """
        assert split in ("train", "valid"), f"split must be 'train' or 'valid', got {split!r}"
        self.spec = spec
        self.split = split

        #: field -> (capacity, ...) host storage, allocated lazily on first write.
        self._store: T.Dict[str, torch.Tensor] = {}
        #: One entry per slot: the per-row metadata that is not tensor-shaped.
        self._meta: T.List[T.Optional[T.Dict[str, T.Any]]] = []
        self._ptr = 0
        self._count = 0

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def capacity(self) -> int:
        """Maximum number of samples held."""
        return int(self.spec.capacity)

    def __len__(self) -> int:
        """Number of samples currently held; rises to ``capacity`` and stays."""
        return self._count

    @property
    def min_size(self) -> int:
        """Rows the pool must hold before it will serve anything."""
        return int(self.spec.min_size)

    def can_serve(self, rows: int) -> bool:
        """Whether a read of ``rows`` samples is possible right now.

        Two conditions, deliberately behind one predicate because the caller's decision is
        the same either way -- fall back to a live rollout:

        * enough rows to satisfy the draw, and
        * at least ``min_size`` rows held. Serving from a pool of one or two rows would
          hand the loss the same one or two samples over and over while looking like a
          successful replay, so this is where "wait for a real population" lives.

        That fallback is what makes warmup self-healing: a recipe whose writer phase has
        ``first_iter: 1000`` has an empty buffer for 1000 iterations and simply rolls out
        during them, then keeps rolling out until ``min_size`` is reached.

        Rank-uniform in practice without being synced: every rank writes at the same
        iterations, so their counts march together and they cross the threshold together.

        Args:
            rows: Samples wanted.

        Returns:
            True if the draw is possible and the pool has warmed up.
        """
        return rows <= self._count and self._count >= self.min_size

    def clear(self):
        """Drop every entry, keeping the allocated tensor storage.

        Used for ``BufferSpec.clear_every_epoch`` on a validation instance, so a
        validation pass starts cold rather than reading samples buffered during an
        earlier pass -- which would make the metric a function of training history
        rather than of the checkpoint.

        The metadata is dropped too, not just the pointer. Nothing would READ a stale
        entry -- new writes overwrite slots ``0..count`` before a draw can reach them --
        but ``_assert_matches_storage`` consults it, so leaving it would let a cleared
        pool reject a write over a view selection it no longer holds.
        """
        self._ptr = 0
        self._count = 0
        self._meta = [None] * self.capacity if self._store else []

    def nbytes(self) -> int:
        """Host bytes of tensor storage allocated, or 0 before the first write.

        Sized for the full ``capacity``, not for what is currently held. Excludes the
        per-row metadata, which is a handful of ints and strings.

        Returns:
            Total bytes across every stored field.
        """
        return sum(t.numel() * t.element_size() for t in self._store.values())

    def age_stats(self, train_iter: int) -> T.Dict[str, float]:
        """How stale the pool's contents are, in iterations.

        AGE rather than the stored ``train_iter`` itself, and that is the point of the
        method existing at all. Raw iteration numbers climb with training, so min / mean /
        max would be four near-parallel lines you have to read the gaps between; age is
        STATIONARY once the pool fills, so the number on the axis is the quantity you care
        about. With ``b`` rows written per iteration and capacity ``C``, ages spread over
        roughly ``[0, C/b)``, giving ``age_mean ~ C/(2b)`` and ``age_max ~ C/b``.

        WHY THIS IS WORTH LOGGING, beyond curiosity: ``size`` saturates at ``capacity`` and
        then reports nothing. A pool that has STOPPED being written -- its writer phase
        passed ``last_iter``, or someone dropped ``save_to_buffer`` -- looks identical to a
        healthy one on that curve, while the loss quietly trains on frozen samples.
        ``age_max`` growing without bound is the only signal that says so.

        Reads the per-row provenance rather than a dedicated tensor column: the value
        already has a home there, a second copy would invite drift, and the loop is
        ``count`` dict lookups once per step. Slots ``[0, count)`` are the populated ones,
        the same invariant ``sample`` draws against.

        Args:
            train_iter: The current iteration, i.e. what ages are measured against.

        Returns:
            dict with ``age_min`` / ``age_mean`` / ``age_std`` / ``age_max`` in iterations.
            All 0.0 when the pool is empty -- a defined value rather than None or NaN,
            because these are logged through ``self.log(sync_dist=True)``, which reduces per
            key: ranks that emitted different key sets would mismatch in that collective,
            and a NaN would poison the reduction.
        """
        if self._count == 0:
            return dict(age_min=0.0, age_mean=0.0, age_std=0.0, age_max=0.0)

        ages = torch.tensor(
            [train_iter - int(m["provenance"]["train_iter"]) for m in self._meta[: self._count]],
            dtype=torch.float64,
        )  # (count,)
        return dict(
            age_min=float(ages.min()),
            age_mean=float(ages.mean()),
            # POPULATION std: the unbiased estimator is undefined at n == 1 and returns
            # NaN, which would survive into the logged series.
            age_std=float(ages.std(unbiased=False)),
            age_max=float(ages.max()),
        )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def append(
        self,
        x1: torch.Tensor,
        rgbd: T.Mapping[str, torch.Tensor],
        obj2world: T.Optional[T.Mapping[str, torch.Tensor]],
        cond_view_indices: T.Sequence[int],
        drop_camera: T.Optional[torch.Tensor],
        provenance: T.Mapping[str, T.Any],
        text: T.Optional[T.Sequence[str]] = None,
    ):
        """Store one batch of records, evicting the oldest if full.

        Every tensor is detached and copied to the host, so the caller may pass a
        graph-carrying ``x1`` (``q_grad``'s output is exactly that) without pinning its
        graph.

        Args:
            x1:
                (b, nl, dl), sampled latent in NORMALIZED space.
            rgbd:
                ``rgb`` (b, q, h, w, 3) straight [0, 1], ``alpha`` (b, q, h, w, 1),
                ``H_c2w`` (b, q, 4, 4), ``intrinsic`` (b, q, 3, 3) -- EVERY conditioning
                view the batch delivered, unsliced.
            obj2world:
                ``H_obj2world`` (b, 4, 4) and ``scale_obj2world`` (b,) -- THIS object's
                transform into the world frame. See ``_OBJ_DTYPES`` for why storing it is
                not optional once the dataset supplies it. ``None`` for a dataset mode that
                does not emit it, and that choice must be CONSTANT for a buffer's lifetime
                (``_assert_matches_storage`` enforces it): a field present on some rows and
                not others would serve stale data on the rest.
            cond_view_indices:
                Which of those views formed the conditioning input. One value for the
                whole write, since it is a property of the writing generator -- but stored
                PER ROW, so a pool may hold rows written under different selections.
            drop_camera:
                (b,) bool camera-dropout mask that was in force, or None when the
                writing generator has no camera-derived conditioning. None is stored as
                all-False, which is exactly equivalent for every consumer.
            provenance:
                Which generator / rollout / step count produced these samples. One
                value for the whole write; stored per row because a pool may be written
                by more than one rollout.
            text:
                (b,) the caption each row was generated under, or None when the dataset
                delivers no captions. Stored PER ROW alongside ``cond`` and ``rgbd`` for
                exactly the reason those are: a replayed latent scored against the CURRENT
                batch's caption is the wrong conditional, not a stale one, and it neither
                crashes nor shows up in the loss curve.
        """
        rows = int(x1.shape[0])
        assert rows <= self.capacity, (
            f"buffer {self.spec.name!r} has capacity {self.capacity} but was handed {rows} samples at "
            f"once; a single write cannot exceed the capacity. Raise `capacity`."
        )
        for key in _RGBD_DTYPES:
            assert key in rgbd, f"buffer {self.spec.name!r}: rgbd is missing {key!r}"
            assert rgbd[key].shape[0] == rows, (
                f"buffer {self.spec.name!r}: x1 has {rows} rows but rgbd[{key!r}] has "
                f"{rgbd[key].shape[0]}. Each row is one sample plus the views it came from."
            )
        if obj2world is not None:
            for key in _OBJ_DTYPES:
                assert key in obj2world, f"buffer {self.spec.name!r}: obj2world is missing {key!r}"
                assert obj2world[key].shape[0] == rows, (
                    f"buffer {self.spec.name!r}: x1 has {rows} rows but obj2world[{key!r}] has "
                    f"{obj2world[key].shape[0]}. This transform is PER SAMPLE, so there is exactly one "
                    f"per row -- see _OBJ_DTYPES for why a mismatched one cannot be allowed through."
                )
        if drop_camera is not None:
            assert drop_camera.shape == (rows,) and drop_camera.dtype == torch.bool, (
                f"buffer {self.spec.name!r}: drop_camera must be (b,) bool, got "
                f"{tuple(drop_camera.shape)} {drop_camera.dtype}"
            )
        if text is not None:
            assert len(text) == rows, (
                f"buffer {self.spec.name!r}: x1 has {rows} rows but text has {len(text)} entries. One "
                f"caption per SAMPLE -- so a caller must not pass a (b*group_size,) list here."
            )

        indices = tuple(int(i) for i in cond_view_indices)
        incoming: T.Dict[str, torch.Tensor] = dict(
            x1=x1.detach().to(device="cpu", dtype=torch.float32),  # (b, nl, dl)
            # None means the writer had no camera conditioning at all; all-False means it
            # had some and dropped nothing. Downstream those are identical -- the encoder
            # only consults the mask where camera-derived inputs exist -- so collapsing
            # them keeps one storage shape instead of an optional field.
            drop_camera=(
                torch.zeros(rows, dtype=torch.bool)
                if drop_camera is None
                else drop_camera.detach().to(device="cpu", dtype=torch.bool)
            ),  # (b,)
        )
        for key, dtype in _RGBD_DTYPES.items():
            value = rgbd[key]
            incoming[key] = (
                _to_uint8(value).to("cpu") if dtype == torch.uint8 else value.detach().to(device="cpu", dtype=dtype)
            )
        for key, dtype in _OBJ_DTYPES.items():
            if obj2world is not None:
                incoming[key] = obj2world[key].detach().to(device="cpu", dtype=dtype)

        if not self._store:
            self._allocate(incoming=incoming)
        self._assert_matches_storage(incoming=incoming)

        # Ring write, split across the wrap boundary when needed.
        first = min(rows, self.capacity - self._ptr)
        for key, value in incoming.items():
            self._store[key][self._ptr : self._ptr + first] = value[:first]
            if first < rows:
                self._store[key][: rows - first] = value[first:]
        for offset in range(rows):
            self._meta[(self._ptr + offset) % self.capacity] = dict(
                cond_view_indices=indices,
                provenance=dict(provenance),
                # Text lives in `_meta` rather than `_store` because `_store` is tensor-only and
                # a caption is per-row non-tensor metadata -- the same place `cond_view_indices`
                # lives, and for the same reason.
                text=None if text is None else str(text[offset]),
            )

        self._ptr = (self._ptr + rows) % self.capacity
        self._count = min(self._count + rows, self.capacity)

    def _allocate(self, incoming: T.Mapping[str, torch.Tensor]):
        """Allocate host storage shaped after the first write.

        Args:
            incoming: The first batch, ``field -> (b, ...)``.
        """
        for key, value in incoming.items():
            self._store[key] = torch.zeros(
                (self.capacity,) + tuple(value.shape[1:]),
                dtype=value.dtype,
                device="cpu",
            )
        self._meta = [None] * self.capacity

    def _assert_matches_storage(self, incoming: T.Mapping[str, torch.Tensor]):
        """Reject a write that does not fit what the first write established.

        Storage is shaped by the first write, so a later batch at a different view
        resolution, DELIVERED view count or latent size cannot be stored. Failing here
        names the field; the alternative is a broadcasting error inside the ring write, or
        worse, a silent one.

        Note this constrains how many views the batch DELIVERED, not how many the
        conditioning used. The latter is per row and free to vary -- see ``sample``.

        Args:
            incoming: The batch about to be written, ``field -> (b, ...)``.

        Raises:
            AssertionError: On any per-sample shape or dtype mismatch, or on a write whose
                SET of fields differs from the first write's.
        """
        # Which fields exist must be constant too, not just their shapes. `obj2world` is
        # optional (a dataset mode may not emit it), and a field written on some rows but not
        # others is worse than a missing one: the ring write leaves whatever the evicted row
        # held, so `sample` would serve another object's transform. A KeyError from the loop
        # below would also be the only symptom of a NEW field, which names nothing.
        if set(incoming) != set(self._store):
            only_write = sorted(set(incoming) - set(self._store))
            only_store = sorted(set(self._store) - set(incoming))
            raise AssertionError(
                f"buffer {self.spec.name!r} was allocated for fields {sorted(self._store)} but this write "
                f"carries {sorted(incoming)} (extra: {only_write}, missing: {only_store}). Field presence "
                f"must be constant for a buffer's lifetime -- a field stored on only some rows would serve "
                f"stale data on the rest."
            )
        for key, value in incoming.items():
            stored = self._store[key]
            assert tuple(value.shape[1:]) == tuple(stored.shape[1:]) and value.dtype == stored.dtype, (
                f"buffer {self.spec.name!r} was allocated for {key} of per-sample shape "
                f"{tuple(stored.shape[1:])} ({stored.dtype}) but received {tuple(value.shape[1:])} "
                f"({value.dtype}). One buffer holds one shape; declare a second buffer."
            )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def sample(
        self,
        rows: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> T.Dict[str, T.Any]:
        """Draw records uniformly at random. ONE row for now -- see below.

        The selection is LOCAL and unsynced on purpose: contents differ per rank, and
        drawing a different row on each rank is the diversity that makes a local buffer
        worth more than a synced one. Only the decision to read at all is rank-synced.

        WHY ONE ROW. Each entry carries its own ``cond_view_indices``, and different
        entries may select a different NUMBER of views -- two rollouts of generators with
        different ``cond_view_indices``, say. A multi-row draw would then be ragged in the
        conditioning's view dimension, and after encoding ragged in the token dimension
        too (``m = q' * tokens_per_view``), which cannot be batched without padding and
        masking. Rather than forbid per-row selections to keep multi-row draws possible,
        this allows the selections and bounds the draw. Lifting it means padding plus an
        attention mask through the DiT's cross-attention, which is a real feature and not
        a loop.

        Args:
            rows: Samples to draw. Must be 1.
            device: Device to move the drawn tensors to.
            dtype: Float dtype for the dequantized views and the cameras.

        Returns:
            dict with:
                x1:
                    (1, nl, dl) fp32, detached.
                rgbd:
                    ``rgb`` (1, q, h, w, 3) and ``alpha`` (1, q, h, w, 1) as floats in
                    [0, 1], ``H_c2w`` (1, q, 4, 4), ``intrinsic`` (1, q, 3, 3) -- every
                    view stored, in the same shape a batch's ``rgbd_dict_cond`` has.
                obj2world:
                    ``H_obj2world`` (1, 4, 4) and ``scale_obj2world`` (1,) -- THIS row's
                    object transform, never the current batch's. None when the writing
                    dataset mode did not emit it.
                cond_view_indices:
                    THIS row's selection: which of those views formed the conditioning
                    input. Free to differ from any other row's, in content and in length.
                drop_camera:
                    (1,) bool, the mask that was in force.
                provenance:
                    A one-element list, for uniformity with the live path's per-row list.
                text:
                    A one-element list holding THIS row's caption, or None if the row was
                    written without one. Paired with the row's own ``x1``, which is the
                    whole point of storing it: scoring a replayed latent against the
                    reading batch's caption would be the wrong conditional.
        """
        assert rows == 1, (
            f"buffer {self.spec.name!r} can serve one row at a time, got {rows}. Entries carry their own "
            f"conditioning view selection and may differ in how many views they used, so a multi-row draw "
            f"would be ragged in the view dimension -- and after encoding, in the token dimension."
        )
        assert self.can_serve(rows=rows), (
            f"buffer {self.spec.name!r} holds {self._count} samples (min_size {self.min_size}), cannot serve "
            f"{rows}. Callers must check `can_serve` and fall back to a live rollout."
        )
        # Uniform over the POPULATED prefix. After the buffer fills, that is every slot,
        # and slot order carries no meaning to a uniform draw -- so there is no need to
        # reason about where the pointer happens to sit.
        idx = torch.randperm(self._count)[:rows]  # (rows,)
        meta = [self._meta[int(i)] for i in idx]

        return dict(
            x1=self._store["x1"][idx].to(device=device),  # (1, nl, dl)
            rgbd=dict(
                rgb=_from_uint8(self._store["rgb"][idx].to(device=device), dtype=dtype),
                alpha=_from_uint8(self._store["alpha"][idx].to(device=device), dtype=dtype),
                H_c2w=self._store["H_c2w"][idx].to(device=device, dtype=dtype),
                intrinsic=self._store["intrinsic"][idx].to(device=device, dtype=dtype),
            ),
            # THIS row's transform. Drawn from the same `idx` as `x1`, which is the whole point:
            # posing a replayed latent with the current batch's transform orbits the wrong axis at
            # the wrong scale, silently. See `_OBJ_DTYPES`. None when the writing dataset mode did
            # not emit it -- constant for the buffer's lifetime, so this cannot vary per draw.
            obj2world=(
                {key: self._store[key][idx].to(device=device, dtype=dtype) for key in _OBJ_DTYPES}
                if all(key in self._store for key in _OBJ_DTYPES)
                else None
            ),  # H_obj2world (1, 4, 4), scale_obj2world (1,)
            cond_view_indices=meta[0]["cond_view_indices"],
            drop_camera=self._store["drop_camera"][idx].to(device=device),  # (1,)
            provenance=[m["provenance"] for m in meta],
            # None only when the rows were written with no caption at all, so a consumer that
            # needs text can say "this pool has none" instead of silently reading a blank.
            text=None if meta[0]["text"] is None else [m["text"] for m in meta],
        )


def build_rollout_buffers(
    buffers: T.Mapping[str, spec_mod.BufferSpec],
) -> T.Dict[T.Tuple[str, str], _RolloutBuffer]:
    """Instantiate every declared buffer, one per ``(name, split)``.

    ``split: "both"`` yields two independent instances under one name. That separation
    is the mechanism, not a convention: a shared pool would let validation samples into
    the training stream.

    Args:
        buffers: The resolved ``buffers`` block.

    Returns:
        ``(buffer name, split) -> _RolloutBuffer``.
    """
    out: T.Dict[T.Tuple[str, str], _RolloutBuffer] = {}
    for name, bspec in buffers.items():
        for split in bspec.splits:
            out[(name, split)] = _RolloutBuffer(spec=bspec, split=split)
    return out
