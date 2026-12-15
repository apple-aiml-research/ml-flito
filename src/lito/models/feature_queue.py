#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Running mean and covariance of feature vectors with optional differentiable
# blending of the current batch, designed for FD-style training losses on top
# of frozen feature extractors (DINOv2, Inception, etc).
#
# Two modes:
#   - "ema":    Welford-EMA of (μ, Σ); soft exponential window. No buffer.
#   - "buffer": fixed-size circular buffer + cumulative running stats; hard
#               window over the last N samples. Periodically resyncs running
#               stats from the buffer to combat fp64 drift.
#
# Both share the same public API (stats_with_grad / update / current_stats)
# and use a *replicated* layout — every DDP rank holds the full state, the
# caller is expected to gather features across ranks via diff_all_gather
# before passing them to the queue.

import typing as T

import torch
from torch import nn
import torch.distributed as dist

# -----------------------------------------------------------------------------
# Differentiable all-gather across DDP ranks
# -----------------------------------------------------------------------------


class _DiffAllGather(torch.autograd.Function):
    """All-gather that preserves gradient on the local rank's slice only.

    Forward concatenates all ranks' tensors along dim 0. Backward returns this
    rank's chunk of the upstream gradient — i.e. the local rank can only
    update its own samples' contributions, not other ranks'. Other ranks'
    contributions are detached on this rank's autograd graph.
    """

    @staticmethod
    def forward(ctx, tensor: torch.Tensor) -> torch.Tensor:
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return tensor
        world_size = dist.get_world_size()
        ctx.rank = dist.get_rank()
        ctx.batch_size = tensor.shape[0]
        gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
        dist.all_gather(gathered, tensor.contiguous())
        gathered[ctx.rank] = tensor  # preserve local autograd graph
        return torch.cat(gathered, dim=0)  # (b * world_size, ...)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        if not hasattr(ctx, "rank"):
            return grad_output
        chunk = ctx.batch_size
        return grad_output[ctx.rank * chunk : (ctx.rank + 1) * chunk].contiguous()


def diff_all_gather(x: torch.Tensor) -> torch.Tensor:
    """Differentiable all-gather across DDP ranks.

    Forward concatenates all ranks' tensors along dim 0. Backward returns
    only the local rank's slice of the upstream gradient.

    No-op outside distributed mode (returns ``x`` unchanged).

    Args:
        x:
            (b, ...), this rank's local tensor. All ranks must pass tensors
            of the same shape on dim 0.

    Returns:
        (b * world_size, ...), the concatenated tensor across all ranks.
    """
    return _DiffAllGather.apply(x)


# -----------------------------------------------------------------------------
# FeatureQueue
# -----------------------------------------------------------------------------


class FeatureQueue(nn.Module):
    """Maintains running (μ, Σ) of feature vectors for FD-style losses.

    Two modes select via ``mode``:

      - ``"ema"``: Welford-EMA recursion on (μ, Σ). Soft exponential window
        with effective sample size ``≈ 1/(1 − ema_beta)``. No feature buffer.
      - ``"buffer"``: fixed-size circular buffer of detached features + running
        sufficient statistics ``(Σx, Σxxᵀ)`` updated by the cumulative trick
        (subtract evicted slot's contribution + add new). Hard finite window
        over the last ``buffer_size`` samples. Periodic resync against the
        authoritative buffer combats fp64 drift.

    Both modes:
      - Replicated DDP layout: caller passes globally-gathered features; every
        rank holds an identical copy of the running state.
      - fp64 accumulators (configurable via ``accum_dtype``); fp32 buffer in
        buffer mode.
      - Σ uses the unbiased ``1/(N−1)`` convention so that reference
        statistics computed via ``np.cov(rowvar=False)`` are directly
        comparable.

    DDP gradient compensation:
      Lightning DDP averages parameter gradients across ranks by ``1/W``,
      which is wrong for losses that are functions of global aggregates.
      Multiply the per-rank loss by ``ddp_loss_scale()`` (= ``world_size``)
      before backward to compensate.

    Caller idiom (FD with on-the-fly reference)::

        from lito.models.feature_queue import FeatureQueue, diff_all_gather
        from lito.models.frechet import compute_frechet_distance

        # ---- One-time setup (e.g. in trainer.__init__) ----
        # Two queues, one for the model's outputs, one for the GT outputs. Both
        # see the same camera / conditioning distribution as it appears at
        # training time, so FD measures only shape-quality differences (no risk
        # of camera-distribution drift between an offline ref and training).
        queue_gen = FeatureQueue(feat_dim=1024, mode="ema", ema_beta=0.999).cuda()
        queue_ref = FeatureQueue(feat_dim=1024, mode="ema", ema_beta=0.999).cuda()

        # ---- Per training step ----
        # 1. Forward: extract features from generated *and* GT renders via the
        #    same frozen judge. Only the gen side carries gradient; the ref
        #    side is detached (we don't backprop through GT).
        gen_local = judge(rendered_images)                 # (b_local, d), grad on
        ref_local = judge(gt_renders).detach()             # (b_local, d), no grad

        # 2. Gather across DDP ranks so every rank computes the same global
        #    stats. diff_all_gather keeps grad only on this rank's slice (only
        #    matters on the gen side; ref side is detached anyway).
        gen_global = diff_all_gather(gen_local)            # (b, d), grad on local slice
        ref_global = diff_all_gather(ref_local).detach()   # (b, d), no grad

        # 3. Blend each side's new batch with its queue's running stats. Same
        #    shape on both sides — symmetric. Gradient flows through gen only.
        #    Neither call mutates the queue; both return what (μ, Σ) would be
        #    after the next update().
        mu_gen, sigma_gen = queue_gen.stats_with_grad(gen_global)   # (d,), (d, d)
        mu_ref, sigma_ref = queue_ref.stats_with_grad(ref_global)   # (d,), (d, d)

        # 4. Compute the differentiable FD between the gen and ref distributions
        #    and form the loss. ddp_loss_scale() compensates for DDP gradient
        #    averaging (see "DDP gradient compensation" above).
        #
        #    Note: the eigvalsh fast path (sigma_ref_sqrt) is *not* applicable
        #    here — sigma_ref changes every step, so precomputing Σ_ref^{1/2}
        #    once doesn't make sense. Use the default (eigvals) path.
        fd = compute_frechet_distance(mu_ref, sigma_ref, mu_gen, sigma_gen)
        loss = queue_gen.ddp_loss_scale() * fd / (fd.detach() + eps)
        loss.backward()

        # 5. Advance both queues so the next step sees up-to-date stats. In
        #    buffer mode this also enqueues into the circular buffer and
        #    triggers periodic resync if due.
        queue_gen.update(gen_global)
        queue_ref.update(ref_global)

    For the alternative pattern with a *precomputed* global reference (load
    ``mu_ref, sigma_ref`` from a ``.npz`` once, use a single queue for the gen
    side, optionally use ``precompute_sigma_ref_sqrt`` for the eigvalsh fast
    path), drop the ``queue_ref`` and the ``ref_*`` lines and use the loaded
    tensors directly in ``compute_frechet_distance``.

    Args:
        feat_dim:
            ``d``, feature dimension. Must be positive.
        mode:
            ``"ema"`` or ``"buffer"``.
        ema_beta:
            EMA decay (used in ``"ema"`` mode). Must be in ``(0, 1)``.
            Effective sample size is ``≈ 1/(1 − beta)``.
        buffer_size:
            ``n``, circular-buffer capacity (used in ``"buffer"`` mode). Must
            be > 1.
        resync_every:
            Recompute the running sufficient statistics from the authoritative
            buffer every this many ``update`` calls (used in ``"buffer"`` mode).
        accum_dtype:
            dtype for internal stat accumulators. Default ``torch.float64``.
    """

    def __init__(
        self,
        feat_dim: int,
        mode: str = "ema",
        ema_beta: float = 0.999,
        buffer_size: int = 50_000,
        resync_every: int = 10_000,
        accum_dtype: torch.dtype = torch.float64,
    ):
        super().__init__()

        # ---- Validate args ----
        if feat_dim <= 0:
            raise ValueError(f"feat_dim must be positive, got {feat_dim}")
        if mode not in ("ema", "buffer"):
            raise ValueError(f"mode must be 'ema' or 'buffer', got {mode!r}")
        if mode == "ema" and not (0.0 < ema_beta < 1.0):
            raise ValueError(f"ema_beta must be in (0, 1), got {ema_beta}")
        if mode == "buffer" and buffer_size <= 1:
            raise ValueError(f"buffer_size must be > 1, got {buffer_size}")
        if mode == "buffer" and resync_every < 1:
            raise ValueError(f"resync_every must be >= 1, got {resync_every}")

        self.feat_dim = feat_dim
        self.mode = mode
        self.ema_beta = ema_beta
        self.buffer_size = buffer_size
        self.resync_every = resync_every
        self.accum_dtype = accum_dtype

        # ---- Common state ----
        # Running (μ, Σ). In ema mode these are the EMA moments themselves; in
        # buffer mode they are derived from feat_sum / feat_outer at the end of
        # each update() and stored here for cheap current_stats() reads.
        self.register_buffer("mu", torch.zeros(feat_dim, dtype=accum_dtype))  # (d,)
        self.register_buffer("sigma", torch.zeros(feat_dim, feat_dim, dtype=accum_dtype))  # (d, d)
        # Number of samples integrated so far; capped at buffer_size in buffer mode.
        self.register_buffer("count", torch.zeros((), dtype=torch.long))  # scalar

        # ---- Buffer-mode state ----
        if mode == "buffer":
            # Circular buffer of features (fp32 to halve memory vs accum_dtype).
            self.register_buffer("feats", torch.zeros(buffer_size, feat_dim, dtype=torch.float32))  # (n, d)
            # Next write position.
            self.register_buffer("ptr", torch.zeros((), dtype=torch.long))  # scalar
            # Running sufficient statistics over the current buffer contents.
            # Maintained via subtract-on-evict + add-on-enqueue (cumulative trick).
            self.register_buffer("feat_sum", torch.zeros(feat_dim, dtype=accum_dtype))  # (d,)
            self.register_buffer("feat_outer", torch.zeros(feat_dim, feat_dim, dtype=accum_dtype))  # (d, d)
            # Periodic-resync counter.
            self.register_buffer("steps_since_resync", torch.zeros((), dtype=torch.long))  # scalar

    # ------------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------------

    def stats_with_grad(
        self,
        global_feats: torch.Tensor,  # (b, d)
    ) -> T.Tuple[torch.Tensor, torch.Tensor]:
        """Compute (μ, Σ) blended with the current global batch.

        Gradients flow through ``global_feats``; stored running state is
        treated as a constant (detached). The returned (μ, Σ) is exactly what
        the queue's running stats *would* become after a subsequent
        ``update(global_feats)`` call — this invariant is testable.

        Notes:
            if global_feats is gathered by _DiffAllGather, only the local
            batch will have gradient flow through.

        On an uninitialized queue, returns the batch's own ``(μ_b, Σ_b)``
        with no blending.

        Args:
            global_feats:
                (b, d), the current global batch's features (already gathered
                across DDP ranks).

        Returns:
            mu: (d,), the blended running mean (``accum_dtype``).
            sigma: (d, d), the blended running covariance (``accum_dtype``,
                unbiased convention).
        """
        assert global_feats.ndim == 2 and global_feats.shape[-1] == self.feat_dim, (
            f"expected (b, {self.feat_dim}), got {tuple(global_feats.shape)}"
        )
        assert global_feats.shape[0] >= 1, "global_feats must have at least 1 sample"
        # Disable autocast for precision-critical statistics. Matmul on
        # fp32 inputs under autocast(bf16) is silently downcast to bf16
        # even when we explicitly cast to fp64 below — the explicit cast
        # is preserved on the input but the matmul output policy still
        # demotes to the autocast dtype on some PyTorch versions.
        with torch.autocast(device_type=global_feats.device.type, enabled=False):
            if self.mode == "ema":
                return self._stats_with_grad_ema(global_feats)
            return self._stats_with_grad_buffer(global_feats)

    def population_with_grad(
        self,
        global_feats: torch.Tensor,  # (b, d)
    ) -> torch.Tensor:
        """Return ``(n_filled + b, d)``: detached buffer rows + grad-on batch.

        Companion to ``stats_with_grad`` for sample-based distances (e.g. sliced
        Wasserstein / MIND) where the population is the literal feature set,
        not summary statistics. The returned tensor's first ``n_filled`` rows
        come from the circular buffer (detached, fp32-cast to the buffer's
        dtype); the last ``b`` rows are the batch passed in, with gradient
        preserved on whatever subset the caller had grad on (typically the
        local DDP slice after ``diff_all_gather``).

        Buffer mode only — EMA mode keeps no sample buffer to draw from.

        Args:
            global_feats:
                (b, d), the current global batch's features (already gathered
                across DDP ranks).

        Returns:
            (n_filled + b, d), in the buffer's dtype (fp32 by default). The
            first ``n_filled = min(count, buffer_size)`` rows are detached
            buffer contents; the last ``b`` rows carry the input's grad.
        """
        if self.mode != "buffer":
            raise RuntimeError(f"population_with_grad requires mode='buffer', got mode={self.mode!r}")
        assert global_feats.ndim == 2 and global_feats.shape[-1] == self.feat_dim, (
            f"expected (b, {self.feat_dim}), got {tuple(global_feats.shape)}"
        )
        n_filled = min(int(self.count.item()), self.buffer_size)
        # Match the buffer's dtype so torch.cat is type-uniform. .to() on
        # global_feats preserves grad flow; .detach() on feats is explicit
        # (the buffer is a leaf with no grad anyway).
        new_d = global_feats.to(self.feats.dtype)  # (b, d)
        buffered = self.feats[:n_filled].detach()  # (n_filled, d)
        return torch.cat([buffered, new_d], dim=0)  # (n_filled + b, d)

    @torch.no_grad()
    def update(
        self,
        global_feats: torch.Tensor,  # (b, d)
    ) -> None:
        """Integrate the (detached) global batch into the running stats.

        Call once per training step *after* ``loss.backward()`` so the queue
        advances to include this batch. In buffer mode also enqueues into the
        circular buffer and triggers a resync if the resync counter is due.

        Args:
            global_feats:
                (b, d), the current global batch's features (gathered).
        """
        assert global_feats.ndim == 2 and global_feats.shape[-1] == self.feat_dim, (
            f"expected (b, {self.feat_dim}), got {tuple(global_feats.shape)}"
        )
        assert global_feats.shape[0] >= 1, "global_feats must have at least 1 sample"
        # Same autocast-disabled context as ``stats_with_grad``: matmul on
        # cast-to-fp64 tensors must run in fp64, not bf16.
        with torch.autocast(device_type=global_feats.device.type, enabled=False):
            if self.mode == "ema":
                self._update_ema(global_feats)
            else:
                self._update_buffer(global_feats)

    def current_stats(self) -> T.Tuple[torch.Tensor, torch.Tensor]:
        """Return the running (μ, Σ) without blending in any new batch.

        Returns:
            mu: (d,), the running mean (zeros if not yet initialized).
            sigma: (d, d), the running covariance (zeros if not yet initialized).
        """
        return self.mu.clone(), self.sigma.clone()

    def is_initialized(self) -> bool:
        """True after at least one ``update()`` call has been made."""
        return int(self.count.item()) > 0

    def ddp_loss_scale(self) -> float:
        """Multiplier for the per-rank loss to compensate for DDP averaging.

        Lightning DDP averages parameter gradients across ranks by ``1/W``.
        For per-sample-mean losses this is correct (the local ``1/B_local``
        and DDP's ``1/W`` together give the global ``1/B_global``). For losses
        that are functions of *global aggregates* — like FD computed from
        gathered features — the global ``1/B_global`` is already inside the
        loss, so DDP's extra averaging shrinks the gradient by an erroneous
        factor of ``W``.

        Multiplying the per-rank loss by ``world_size`` before backward
        cancels the DDP averaging exactly.

        Returns:
            ``world_size`` if DDP is active, else ``1.0``.
        """
        if dist.is_available() and dist.is_initialized():
            return float(dist.get_world_size())
        return 1.0

    # ------------------------------------------------------------------------
    # EMA mode (Welford-EMA recursion for numerical stability)
    # ------------------------------------------------------------------------
    #
    # Welford-EMA recursion (vs. the naive E[xxᵀ] − μμᵀ form):
    #
    #   δ      = μ_b − μ_old
    #   μ_new  = β·μ_old + (1−β)·μ_b
    #   Σ_new  = β·Σ_old + (1−β)·Σ_b + β(1−β)·δδᵀ
    #
    # The β(1−β)·δδᵀ term accounts for the variance contribution of the mean
    # shift. Without it, the EMA Σ underestimates true Σ during transients.
    # The recursion is numerically stable for any ‖μ‖ — there is no
    # E[xxᵀ] − μμᵀ cancellation since Σ is stored directly.

    def _stats_with_grad_ema(
        self,
        global_feats: torch.Tensor,  # (b, d), grad-carrying
    ) -> T.Tuple[torch.Tensor, torch.Tensor]:
        mu_b, cov_b = self._batch_mean_cov(global_feats)  # (d,), (d, d)
        if not self.is_initialized():
            return mu_b, cov_b

        beta = self.ema_beta
        mu_old = self.mu.detach()  # (d,)
        sigma_old = self.sigma.detach()  # (d, d)
        delta = mu_b - mu_old  # (d,)
        mu = beta * mu_old + (1.0 - beta) * mu_b  # (d,)
        sigma = (
            beta * sigma_old + (1.0 - beta) * cov_b + beta * (1.0 - beta) * (delta.unsqueeze(1) * delta.unsqueeze(0))
        )  # (d, d)
        return mu, sigma

    @torch.no_grad()
    def _update_ema(
        self,
        global_feats: torch.Tensor,  # (b, d)
    ) -> None:
        mu_b, cov_b = self._batch_mean_cov(global_feats.detach())  # (d,), (d, d)
        b = global_feats.shape[0]
        if not self.is_initialized():
            # First batch: initialize directly. No previous EMA state to blend with.
            self.mu.copy_(mu_b)
            self.sigma.copy_(cov_b)
        else:
            beta = self.ema_beta
            delta = mu_b - self.mu  # (d,)
            new_mu = beta * self.mu + (1.0 - beta) * mu_b
            new_sigma = (
                beta * self.sigma
                + (1.0 - beta) * cov_b
                + beta * (1.0 - beta) * (delta.unsqueeze(1) * delta.unsqueeze(0))
            )
            self.mu.copy_(new_mu)
            self.sigma.copy_(new_sigma)
        self.count += b

    def _batch_mean_cov(
        self,
        batch: torch.Tensor,  # (b, d)
    ) -> T.Tuple[torch.Tensor, torch.Tensor]:
        """Two-pass sample mean and unbiased sample covariance, in fp64.

        The two-pass form is more numerically stable than the one-pass
        ``E[xxᵀ] − μμᵀ`` for the per-batch piece. For ``b == 1`` we fall
        back to a zero covariance (no variance from a single sample).
        """
        x = batch.to(self.accum_dtype)  # (b, d)
        b = x.shape[0]
        mu_b = x.mean(0)  # (d,)
        if b > 1:
            centered = x - mu_b  # (b, d)
            cov_b = centered.T @ centered / (b - 1)  # (d, d)
        else:
            cov_b = torch.zeros(self.feat_dim, self.feat_dim, dtype=self.accum_dtype, device=x.device)
        return mu_b, cov_b

    # ------------------------------------------------------------------------
    # Buffer mode (cumulative trick + periodic resync)
    # ------------------------------------------------------------------------
    #
    # Cumulative trick: instead of recomputing (μ, Σ) from the full N×D buffer
    # every step (O(N·D²)), maintain running sufficient statistics
    # ``feat_sum = Σ x_i`` and ``feat_outer = Σ x_i x_iᵀ`` and update them by:
    #
    #   feat_sum   ← feat_sum   − evicted.sum(0) + new.sum(0)
    #   feat_outer ← feat_outer − evictedᵀ @ evicted + newᵀ @ new
    #
    # In the fill phase, "evicted" is read from initially-zero slots, so the
    # subtraction is a no-op. In steady state, "evicted" is the soon-to-be-
    # overwritten slot at the circular pointer. Per-step cost is O(B·D²).
    #
    # The subtract-old / add-new recursion accumulates fp64 round-off over many
    # cycles. ``_resync_from_buffer()`` periodically (every ``resync_every``
    # updates) recomputes feat_sum / feat_outer directly from the buffer.

    def _stats_with_grad_buffer(
        self,
        global_feats: torch.Tensor,  # (b, d), grad-carrying
    ) -> T.Tuple[torch.Tensor, torch.Tensor]:
        new_d = global_feats.to(self.accum_dtype)  # (b, d), grad on
        b = new_d.shape[0]
        n_cap = self.buffer_size
        cur_count = int(self.count.item())
        cur_ptr = int(self.ptr.item())

        # Read soon-to-be-overwritten slots. In fill phase these are zeros (no-op);
        # in steady state they're the oldest features being evicted. Either way,
        # this gives the correct contribution to subtract.
        evicted_d = self._read_circular(cur_ptr, b).to(self.accum_dtype).detach()  # (b, d)

        # Cumulative update with grad through new_d only.
        sum_after = self.feat_sum.detach() + new_d.sum(0) - evicted_d.sum(0)  # (d,)
        outer_after = self.feat_outer.detach() + new_d.T @ new_d - evicted_d.T @ evicted_d  # (d, d)

        # Effective n: how many real features will be in the buffer after this batch.
        n_after = min(cur_count + b, n_cap)
        denom = max(1, n_after - 1)
        mu = sum_after / n_after  # (d,)
        # Σ = (Σxxᵀ − sum⊗sum/n) / (n−1), unbiased one-pass form. Numerically fine
        # here because feat_sum / feat_outer hold exact running sums (modulo fp64
        # round-off, which resync addresses).
        sigma = (outer_after - sum_after.unsqueeze(1) * sum_after.unsqueeze(0) / n_after) / denom  # (d, d)
        return mu, sigma

    @torch.no_grad()
    def _update_buffer(
        self,
        global_feats: torch.Tensor,  # (b, d)
    ) -> None:
        new_d = global_feats.detach().to(self.accum_dtype)  # (b, d) fp64
        new_f = global_feats.detach().to(torch.float32)  # (b, d) fp32 for buffer storage
        b = new_f.shape[0]
        n_cap = self.buffer_size
        assert b <= n_cap, f"batch size {b} must be <= buffer_size {n_cap}"
        cur_ptr = int(self.ptr.item())

        # Read soon-to-be-evicted slots (zeros in fill phase, real features in steady state).
        evicted_f = self._read_circular(cur_ptr, b)  # (b, d) fp32
        evicted_d = evicted_f.to(self.accum_dtype)  # (b, d) fp64

        # Cumulative update of running sufficient statistics.
        self.feat_sum.add_(new_d.sum(0) - evicted_d.sum(0))
        self.feat_outer.add_(new_d.T @ new_d - evicted_d.T @ evicted_d)

        # Write new features into the circular buffer.
        self._write_circular(cur_ptr, new_f)

        # Advance pointer and count.
        new_count = min(int(self.count.item()) + b, n_cap)
        self.count.fill_(new_count)
        self.ptr.fill_((cur_ptr + b) % n_cap)

        # Derive (μ, Σ) from the updated sufficient stats and store them.
        denom = max(1, new_count - 1)
        mu = self.feat_sum / new_count  # (d,)
        sigma = (
            self.feat_outer - self.feat_sum.unsqueeze(1) * self.feat_sum.unsqueeze(0) / new_count
        ) / denom  # (d, d)
        self.mu.copy_(mu)
        self.sigma.copy_(sigma)

        # Periodic resync to combat fp64 drift in feat_sum / feat_outer.
        self.steps_since_resync += 1
        if int(self.steps_since_resync.item()) >= self.resync_every:
            self._resync_from_buffer()
            self.steps_since_resync.zero_()

    @torch.no_grad()
    def _resync_from_buffer(self) -> None:
        """Recompute ``feat_sum`` and ``feat_outer`` from the authoritative buffer.

        Called periodically to combat fp64 drift accumulated by the
        subtract-on-evict / add-on-enqueue recursion. O(N·D²) cost; amortizes
        to seconds-per-hour with ``resync_every = 10_000``.

        Also re-derives ``self.mu`` / ``self.sigma`` from the resynced
        sufficient stats so ``current_stats()`` between this update and the
        next is consistent with the authoritative buffer (without this
        re-derivation, ``self.mu`` / ``self.sigma`` would briefly reflect
        the pre-resync drifted values).
        """
        n = int(self.count.item())
        if n == 0:
            return
        # In the fill phase, populated slots are [0, n). After the buffer fills
        # (n == buffer_size), all slots are populated regardless of order — and
        # since sums and outer-product sums are permutation-invariant, we can
        # just use the full buffer.
        valid = self.feats[:n].to(self.accum_dtype)  # (n, d)
        self.feat_sum.copy_(valid.sum(0))
        self.feat_outer.copy_(valid.T @ valid)

        # Re-derive (μ, Σ) from the resynced sufficient stats so
        # ``current_stats()`` stays consistent with the authoritative buffer.
        denom = max(1, n - 1)
        mu = self.feat_sum / n  # (d,)
        sigma = (self.feat_outer - self.feat_sum.unsqueeze(1) * self.feat_sum.unsqueeze(0) / n) / denom  # (d, d)
        self.mu.copy_(mu)
        self.sigma.copy_(sigma)

    # ------------------------------------------------------------------------
    # Circular buffer helpers
    # ------------------------------------------------------------------------

    def _read_circular(self, start: int, b: int) -> torch.Tensor:
        """Read ``b`` features from the circular buffer starting at index ``start``.

        Handles wraparound. Returned tensor is a view (or a fresh concat at the
        wrap boundary); callers should treat it as read-only.
        """
        n_cap = self.buffer_size
        if start + b <= n_cap:
            return self.feats[start : start + b]  # (b, d)
        first = n_cap - start
        return torch.cat([self.feats[start:], self.feats[: b - first]], dim=0)  # (b, d)

    def _write_circular(self, start: int, x: torch.Tensor) -> None:
        """Write ``x`` into the circular buffer starting at index ``start``.

        Handles wraparound. ``x`` must have shape ``(b, feat_dim)`` with
        ``b <= buffer_size``.
        """
        n_cap = self.buffer_size
        b = x.shape[0]
        if start + b <= n_cap:
            self.feats[start : start + b] = x
            return
        first = n_cap - start
        self.feats[start:] = x[:first]
        self.feats[: b - first] = x[first:]
