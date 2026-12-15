#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# The file implements improved meanflow https://arxiv.org/html/2512.02012v1

r"""
Things to implement:
    1. sample start and end times, t and r, with different distribution
    2. compute compound velocity V:  V = u + (t - r) * stopgrad(dudt)
    3. compute cfg target for velocity:  v_g = (e - x) + (1 - 1 / w) * (v_c - v_u)




    Notes:
        1. only supports linear path

        2. we use t=0 as the noise distribution and t=1 as the data distribution,
        following the convention of our repo.

        The main changes are:

        a. We parameterize u(z_r, r, t) = 1 / (t-r) \int_r^t v(z_tao, tao) dtao
        with the start point r

        b. We need to take derivative wrt to r instead of t

        c. The tangent of JVP is (v, 1, 0), instead of (v, 0, 1)

        d. The compound V(z_r, r) = u(z_r, r, t) - (t - r) jvp(u(z_r, r, t), dz=v(z_r, r), dr=1, dt=0))

        e. The CFG target for velocity v_g = (x - e) + (1 - 1 / w) * (v_c - v_u)


    Algorithm with CFG:

        # fn(z, r, t, w, c): predicts u⁺
        # x: training batch
        # c: condition batch

        r, t, w = sample_r_t_cfg()
        e = randn_like(x)

        z = (1 - r) * e + r * x      # z_r

        # cls cond and cls uncond diagonal velocities
        v_c = fn(z, r, r, w, c)
        v_u = fn(z, r, r, w, None)

        # CFG target under noise->data convention
        v_g = (x - e) + (1 - 1 / w) * (v_c - v_u)

        # use predicted v_c to compute d/dr u
        u, dudr = jvp(fn, (z, r, t, w, c),
                      (v_c, 1, 0, 0, 0))

        V = u - (t - r) * stopgrad(dudr)

        error = V - v_g
        loss = metric(error)


    what we need to compute the loss
        v_c = fn(zr, r, t=r, cfg_scale, cond), no_grad, conditioned instantaneous velocity at time t, for both v_g and jvp computation.
        v_u = fn(zr, r, t=r, cfg_scale, none), no_grad, unconditioned instantaneous velocity at time t, for v_g
        v_g = (x - e) + (1 - 1 / cfg_scale) * (v_c - v_u), no_grad, Guided instantaneous velocity at time t, as target for training.
        u = fn(zr, r, t, cfg_scale, cond), need grad for u, not jvp, for computing compound velocity  -- from jvp(fn, zr, r, t, cfg_scale, cond)

    note:
        1. u's time_end t can be random (ie, r <= t <= 1) => controlled by inst_mask
        2. we need additionally compute v_c and v_u
        3. we additionally need to drop random cond when computing u.  Ie, (u_u = fn(zr, r, t=r, cfg_scale, none))
           for dropped samples, their target is (x - e), otherwise v_g.
           This is to make sure v_u makes sense.

    => we need explicit control of which sample should drop cond (ie, cond_drop_mask)

    steps:
        1. with torch_no_grad():
               create v_c and v_u (either same batch or run twice) => compute v_g
        2. randomly select a few samples to drop cond => modify v_g' and cond'
        3. u, dudt = jvp(fn, (zr, r, t, cfg_scale, cond'), (v_c, 1, 0, 0, 0))
        3. V = u - (t - r) * stopgrad(dudt)
        4. loss = || V - v_g' ||^2

"""

import typing as T

import numpy as np

import torch


def sample_logit_normal(
    *b_shape,
    mean: torch.Tensor,  # (*b,)
    std: torch.Tensor,  # (*b,)
    device: torch.device = None,
) -> torch.Tensor:
    """Sample from a logit-normal distribution.

    Draws samples from a normal distribution with the given ``mean`` and
    ``std``, then applies the sigmoid function to map the samples to ``(0, 1)``.

    Args:
        *b_shape: Variable-length shape of the output sample. This should be
            broadcast-compatible with ``mean`` and ``std``.
        mean: Mean of the underlying normal distribution.
        std: Standard deviation of the underlying normal distribution.
        device: Device on which to create the samples. If ``None``, uses
            ``mean.device``.

    Returns:
        (*b,) torch.Tensor: Samples from the logit-normal distribution, with values
        in the open interval ``(0, 1)``.
    """
    if not isinstance(mean, torch.Tensor):
        mean = torch.tensor(mean)
    if not isinstance(std, torch.Tensor):
        std = torch.tensor(std)

    if device is None:
        device = mean.device

    r = torch.randn(*b_shape, dtype=torch.float, device=device) * std + mean  # (*b,)
    return r.sigmoid()


def sample_power_distribution(
    *b_shape: int,
    beta: T.Union[float, torch.Tensor],  # (*b) or broadcastable to (*b,)
    s_max: float = 7.0,
    device: torch.device = None,
) -> torch.Tensor:
    """Sample from a truncated power-law distribution using inverse-CDF sampling.

    This function samples values `s` on the interval `[1, 1 + s_max]`
    mathematically, and on `[1, 1 + s_max)` in practice because `torch.rand()`
    draws from `[0, 1)`.

    Let:
        `S = 1 + s_max`

    Then for `beta != 1`, this function samples from the truncated power-law
    distribution with probability density function (PDF)

        p(s) = ((1 - beta) / (S^(1 - beta) - 1)) * s^(-beta),    for 1 <= s <= S

    and cumulative distribution function (CDF)

        F(s) = (s^(1 - beta) - 1) / (S^(1 - beta) - 1),          for 1 <= s <= S

    For the special case `beta == 1`, this becomes the log-uniform / `1/s`
    distribution:

        p(s) = 1 / (s * log(S)),                                 for 1 <= s <= S
        F(s) = log(s) / log(S),                                  for 1 <= s <= S

    Intuition:
        - `beta = 0` gives a uniform distribution over `[1, S]`.
        - `beta = 1` gives a `1/s` distribution, which favors smaller values
          while still allowing occasional larger values.
        - Larger `beta` puts more probability mass near `s = 1`.
        - Smaller `beta` puts relatively more mass toward the upper end of
          the interval.
        - Negative `beta` makes larger values increasingly likely.

    Args:
        *b_shape: Shape of the sampled output tensor. The returned tensor always
            has exactly this shape.
        beta: Power-law exponent. May be:
            - A Python float or scalar tensor, in which case the same exponent
              is used for all sampled values.
            - A tensor with shape exactly `b_shape`.
            - A tensor with shape broadcastable to `b_shape`.
        s_max: Non-negative upper-offset parameter. The sample range is
            `[1, 1 + s_max]` mathematically and `[1, 1 + s_max)` in practice.
            For example, `s_max=7.0` gives samples in `[1, 8)`.

    Returns:
        torch.Tensor: Samples from the truncated power-law distribution with
        shape exactly `b_shape`. Values lie in `[1, 1 + s_max)` in practice.

    Raises:
        ValueError: If `s_max < 0`.
        RuntimeError: If `beta` is not broadcastable to `b_shape`.
    """
    if s_max < 0:
        raise ValueError(f"`s_max` must be >= 0, got {s_max}.")

    target_shape = torch.Size(b_shape)

    dtype = torch.float

    beta_tensor = torch.as_tensor(beta, dtype=dtype)
    if device is not None:
        beta_tensor = beta_tensor.to(device)
    smax_tensor = torch.as_tensor(s_max, dtype=dtype, device=beta_tensor.device)
    device = beta_tensor.device

    try:
        beta_tensor = torch.broadcast_to(beta_tensor, target_shape)
    except RuntimeError as e:
        raise RuntimeError(
            f"`beta` with shape {tuple(beta_tensor.shape)} is not broadcastable to sample shape {tuple(target_shape)}."
        ) from e

    u = torch.rand(target_shape, dtype=dtype, device=device)  # (*b,)

    one = torch.tensor(1.0, dtype=dtype, device=device)  # (,)
    s = torch.empty(target_shape, dtype=dtype, device=device)  # (*b,)

    is_one = torch.isclose(beta_tensor, one)  # (*b,) bool

    with torch.autocast(device_type="cuda", enabled=False):
        if is_one.any():
            s[is_one] = torch.exp(u[is_one] * torch.log1p(smax_tensor))

        if (~is_one).any():
            beta_other = beta_tensor[~is_one]  # (n,)
            u_other = u[~is_one]  # (n,)

            log_base = (1.0 - beta_other) * torch.log1p(smax_tensor)  # (n,)
            log_inner = torch.log1p(u_other * torch.expm1(log_base))  # (n,)
            s[~is_one] = torch.exp(log_inner / (1.0 - beta_other))

    return s  # (*b,) [1, 1 + s_max]


class IMeanFlowHelper:
    """Helper class for computing the improved mean-flow training loss with CFG."""

    def __init__(
        self,
        time_normal_mean: float = 0.4,
        time_normal_std: float = 1.0,
        time_instantaneous_ratio: float = 0.5,
        time_distribution: str = "logit_normal",  # "uniform_logit_normal"
        cfg_beta: float = 1.0,  # p(cfg) \prop 1/cfg
        cfg_max_scale: float = 1.0,
        cfg_distribution: str = "power",  # "none", "fixed"
        # alphaflow
        af_ks: float = 500_000,  # start schedule iteration
        af_ke: float = 1_000_000,  # end schedule iteration
        af_gamma: float = 25,  # temperature
        af_eps: float = 0.005,
        af_min_mf_start: int = None,  # if not None, only when global_step >= af_min_mf_start will it progress to mf
        #
        min_delta_time: float = None,  # if not None t_end and t_start is >= min_delta_time
    ):
        self.time_distribution = time_distribution
        self.time_normal_mean = time_normal_mean
        self.time_normal_std = time_normal_std
        self.time_instantaneous_ratio = time_instantaneous_ratio

        self.cfg_distribution = cfg_distribution
        self.cfg_beta = cfg_beta
        self.cfg_max_scale = cfg_max_scale  # >= 1

        self.af_ks = af_ks
        self.af_ke = af_ke
        self.af_gamma = af_gamma
        self.af_eps = af_eps

        self.af_min_mf_start = af_min_mf_start

        self.min_delta_time = min_delta_time

    @property
    def use_cfg(self):
        return not self.cfg_distribution == "none"

    ####
    # sample time, cfg_scale, used during training
    ####

    def sample_start_end_times(
        self,
        batch_size: int,
        device: torch.device = None,
    ):
        """
        Sample start and end time from logit-normal distribution.

        Returns:
            time_start:
                (b,) [0, 1]  0 is noise, 1 is data
            time_end:
                (b,) [0, 1]  0 is noise, 1 is data
            inst_mask:
                (b,)  bool, true if the sample is instantaneous time (ie, end = start)
        """
        if self.time_distribution == "logit_normal":
            rt = sample_logit_normal(
                batch_size,
                2,
                mean=self.time_normal_mean,
                std=self.time_normal_std,
                device=device,
            )  # (b, 2)
            rt = torch.sort(rt, dim=-1, descending=False)[0]  # (b, 2rt) small to large
            r = rt[..., 0]  # (b,)
            t = rt[..., 1]  # (b,)

        elif self.time_distribution == "uniform_logit_normal":
            r = torch.rand(batch_size, device=device)  # (b,) [0, 1]
            t = (
                sample_logit_normal(
                    batch_size,
                    mean=self.time_normal_mean,
                    std=self.time_normal_std,
                    device=device,
                )
                * (1 - r)
                + r
            )  # (b,)  [r, 1]

        elif self.time_distribution == "uniform_uniform":
            rt = torch.rand(batch_size, 2, device=device)  # (b, 2rt)
            rt = torch.sort(rt, dim=-1, descending=False)[0]  # (b, 2rt) small to large
            r = rt[..., 0]  # (b,)
            t = rt[..., 1]  # (b,)
        else:
            raise NotImplementedError

        inst_mask = torch.rand(batch_size, device=r.device) < self.time_instantaneous_ratio  # (b,) bool

        if self.min_delta_time is not None:
            inst_mask = torch.logical_or(
                inst_mask,  # (b,)
                (t - r).abs() <= self.min_delta_time,  # (b,)
            )  # (b,)

        # we use 0 noise, 1: data, and start point parameterization
        # so in the case of instantaneous, we replace t to r
        t = torch.where(inst_mask, r, t)

        return dict(
            time_start=r,  # (b,)
            time_end=t,  # (b,)
            inst_mask=inst_mask,  # (b,)  bool
        )

    def sample_cfg_scale(
        self,
        batch_size: int,
        device: torch.device = None,
    ):
        """
        Sample CFG scale omega from power distribution.
        """
        if self.cfg_distribution == "power":
            cfg_scale = sample_power_distribution(
                batch_size,
                beta=self.cfg_beta,
                s_max=self.cfg_max_scale - 1,
                device=device,
            )  # (b,) [1, self.cfg_max_scale]
        elif self.cfg_distribution == "fixed":
            cfg_scale = torch.ones(batch_size, device=device) * self.cfg_max_scale  # (b,)
        elif self.cfg_distribution == "none":
            cfg_scale = torch.ones(batch_size, device=device)  # (b,)
        else:
            raise NotImplementedError

        return cfg_scale  # (b,) [1, self.cfg_max_scale]

    def sample_cfg_interval(
        self,
        batch_size: int,
        mask_max_range: torch.Tensor = None,  # (b,) bool
        device: torch.device = None,
    ):
        """
        Sample CFG interval [t_min, t_max] from nonoverlapping uniform distribution.
        """

        if self.cfg_distribution == "none":
            t_min = torch.zeros(batch_size, device=device)
            t_max = torch.ones(batch_size, device=device)
        else:
            t_min = torch.rand(batch_size, device=device) * 0.5  # (b,) [0, 0.5]
            t_max = torch.rand(batch_size, device=device) * 0.5 + 0.5  # (b,) [0.5, 1]

            t_min = torch.where(mask_max_range, 0.0, t_min)
            t_max = torch.where(mask_max_range, 1.0, t_max)

        return dict(
            t_min=t_min,  # (b,)
            t_max=t_max,  # (b,)
        )

    def sample_r_xr_cfg(
        self,
        x: torch.Tensor,  # (b, *d)
        device: torch.device = None,
    ):
        b, *d_shape = x.shape
        if device is None:
            device = x.device

        # sample time
        tdict = self.sample_start_end_times(
            batch_size=b,
            device=device,
        )  # (b,)  some of them are instantaneous time
        t_start = tdict["time_start"]  # (b,)
        t_end = tdict["time_end"]  # (b,)
        inst_mask = tdict["inst_mask"]  # (b,) bool

        # sample xr
        noise = torch.randn(b, *d_shape, dtype=torch.float, device=device)  # (b, *d)
        xr = (1 - t_start.reshape(b, *([1] * len(d_shape)))) * noise + t_start.reshape(
            b, *([1] * len(d_shape))
        ) * x  # (b, *d), already account for inst_mask

        # target for instant velocity
        # v_inst_target = x - noise  # (b, *d)

        # sample cfg scale and interval
        cfg_scale = self.sample_cfg_scale(batch_size=b, device=device)  # (b,) [1, max_cfg_scale]
        cfg_tdict = self.sample_cfg_interval(
            batch_size=b,
            mask_max_range=inst_mask,  # (b,) bool, when r==t (inst velocity), we always use cfg (because v_c and v_u are in this case)
            device=device,
        )
        cfg_start_time = cfg_tdict["t_min"]  # (b,)
        cfg_end_time = cfg_tdict["t_max"]  # (b,)

        # what we need to compute the loss
        # v_c = fn(zr, r, t=r, cfg_scale, cond), no_grad, conditioned instantaneous velocity at time t, for both v_g and jvp computation.
        # v_u = fn(zr, r, t=r, cfg_scale, none), no_grad, unconditioned instantaneous velocity at time t, for v_g
        # v_g = (x - e) + (1 - 1 / cfg_scale) * (v_c - v_u), no_grad, Guided instantaneous velocity at time t, as target for training.
        # u = fn(zr, r, t, cfg_scale, cond), need grad for u, not jvp, for computing compound velocity  -- from jvp(fn, zr, r, t, cfg_scale, cond)

        # note:
        # 1. u's time_end t can be random (ie, r <= t <= 1) => controlled by inst_mask
        # 2. we need additionally compute v_c and v_u
        # 3. we additionally need to drop random cond when computing u.  Ie, (u_u = fn(zr, r, t=r, cfg_scale, none))
        #    for dropped samples, their target is (x - e), otherwise v_g.
        #    This is to make sure v_u makes sense.

        # => we need explicit control of which sample should drop cond (ie, cond_drop_mask)

        # steps:
        # 1. with torch_no_grad():
        #        create v_c and v_u (either same batch or run twice) => compute v_g
        # 2. randomly select a few samples to drop cond => modify v_g' and cond'
        # 3. u, dudt = jvp(fn, (zr, r, t, cfg_scale, cond'), (v_c, 1, 0, 0, 0))
        # 3. V = u - (t - r) * stopgrad(dudt)
        # 4. loss = || V - v_g' ||^2

        return dict(
            xr=xr,  # (b, *d)
            noise=noise,  # (b, *d)
            t_start=t_start,  # (b,)   r
            t_end=t_end,  # (b,)  t
            cfg_scale=cfg_scale,  # (b,)
            cfg_start_time=cfg_start_time,  # (b,)
            cfg_end_time=cfg_end_time,  # (b,)
            inst_mask=inst_mask,  # (b,) bool
        )

    def compute_alpha(
        self,
        global_step: int,
    ) -> float:
        """compute alpha for alpha flow."""
        scale = 1 / (self.af_ke - self.af_ks)
        offset = -(self.af_ke + self.af_ks) / 2 / (self.af_ke - self.af_ks)

        def sigmoid(x):
            return 1 / (1 + np.exp(-x))

        alpha = 1 - sigmoid((scale * global_step + offset) * self.af_gamma)
        alpha = 1 if alpha > (1 - self.af_eps) else (0 if alpha < self.af_eps else alpha)
        return alpha

    ####
    # convenient functions to compute compound velocity, cfg target, etc
    ####

    @staticmethod
    def compute_cfg_target_velocity(
        x: torch.Tensor,  # (b, *,)
        e: torch.Tensor,  # (b, *,)
        cfg_scale: torch.Tensor,  # (b,)
        v_conditional: torch.Tensor,  # (b, *)
        v_unconditional: torch.Tensor,  # (b, *)
    ):
        """
        Compute

            v_g = (x - e) + (1 - 1 / w) * (v_c - v_u)

        Args:
            cfg_scale:
                [1, inf].  1: no cfg is used
            v_conditional:
                (b, *) velocity when conditioning input is given,
                eg, v_c = fn(z, r, r, cfg_scale, c)
            v_unconditional:
                (b, *) velocity when conditioning input is dropped,
                eg, v_u = fn(z, r, r, cfg_scale, None)

        Returns:
            v_g:
                (b, *)

        Notes:
            t=0 is the noise (e), and t=1 is the data (x)
        """

        b, *d_shape = x.shape
        cfg_scale = torch.as_tensor(cfg_scale, dtype=x.dtype, device=x.device)
        cfg_scale = cfg_scale.reshape(b, *([1] * len(d_shape)))  # (b, *)

        v_g = (x - e) + (1 - 1 / torch.clamp(cfg_scale, min=1)) * (v_conditional - v_unconditional)  # (b, *)
        return v_g  # (b, *)

    @staticmethod
    def compute_compound_velocity(
        u_rt: torch.Tensor,  # (b, *d), u(z_r, r, t)
        jvp_du: torch.Tensor,  # (b, *d), du(z_r, r, t) @ [v_r, 1, 0]
        r: torch.Tensor,  # (b,)
        t: torch.Tensor,  # (b,)
        detach_jvp: bool = True,
    ):
        """
        Compute the compound velocity parameterized by mean velocity

        V(z_r, r) = u(z_r, r, t) - (t - r) jvp(u(z_r, r, t), dz=v(z_r, r), dr=1, dt=0))

        z_r = (1 - r) * e + r * x
        r: start time in [0, 1]
        t: end time in [0, 1]

        Returns:
            V:
                (b, *d)
        """

        b, *d_shape = u_rt.shape
        r = torch.as_tensor(r, dtype=u_rt.dtype, device=u_rt.device)
        r = r.reshape(b, *([1] * len(d_shape)))  # (b, *)
        t = torch.as_tensor(t, dtype=u_rt.dtype, device=u_rt.device)
        t = t.reshape(b, *([1] * len(d_shape)))  # (b, *)

        if detach_jvp:
            jvp_du = jvp_du.detach()

        V = u_rt - (t - r) * jvp_du  # (b, *d)

        return V  # (b, *d)

    ####
    # loss
    ####
