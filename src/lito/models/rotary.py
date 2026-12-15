#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# The file implements rotary positional encoding.

import typing as T

import torch


def _broadcast_1d(value, n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Coerce a scalar / sequence / 0-or-1-d tensor into a length-``n`` 1-d tensor via ``expand``."""
    t = torch.as_tensor(value, dtype=dtype, device=device)
    if t.dim() == 0:
        t = t.unsqueeze(0)
    assert t.dim() == 1 and t.shape[0] in (1, n), f"expected scalar or shape (1,) / ({n},), got {tuple(t.shape)}"
    return t.expand(n)


def apply_rope(
    x: torch.Tensor,  # (*, d),  feature vectors
    coord: torch.Tensor,  # (*, nc),  nc-dim coordinate of each feature vector
    freq_bases: T.Union[float, T.List[float], torch.Tensor] = 10000.0,  # (nc,) or scalar
    num_feature_dims: T.Optional[T.Union[int, T.List[int], torch.Tensor]] = None,  # (nc,) or scalar
) -> torch.Tensor:
    r"""
    Apply nc-dimensional rotary positional encoding. Each dimension is applied rope independently.

    Given the input feature is d dimension, and we allocate d0, d1, ...d_{nc-1} feature dimensions
    to each of the coordinate.  Note (d0 + d1 + ... + d_{nc-1}) * 2 <= d.
    Then the first (d0 + d1 + ... + d_{nc-1}) dimension are considered as real part,
    and the next (d0 + d1 + ... + d_{nc-1}) dimension are considered as imaginary part.

    The frequency of i-th coordinate goes from

        freq_bases[i] ** (-j / num_feature_dims[i]), where j goes from {0, ..., num_feature_dims[i] -1}

    Args:
        x:
            (*, d), Feature vectors to rotate.
        coord:
            (*, nc), nc-dim coordinate of each feature vector.
        freq_bases:
            (nc,) or scalar, Per-coordinate frequency base. A scalar broadcasts to all coords.
            Ex: usually, freq_bases = 10000 ** (1 / nc)
        num_feature_dims:
            (nc,) or scalar, Per-coordinate feature-dim allocation. A scalar broadcasts to all coords;
            ``None`` divides ``d // 2`` equally across the ``nc`` coords.

    Returns:
        (*, d), Rotated feature vectors, same shape and dtype as ``x``.
    """
    nc = coord.shape[-1]
    d = x.shape[-1]
    device = x.device

    if nc == 0:
        return x

    assert coord.device == device, f"coord.device {coord.device} must match x.device {device}"
    assert x.shape[:-1] == coord.shape[:-1], (
        f"x and coord must share leading shape, got {tuple(x.shape[:-1])} vs {tuple(coord.shape[:-1])}"
    )

    # Resolve num_feature_dims to a Python list of length nc, so that `total`, the equal-d
    # branch decision, and the per-coord slicing all stay on the host (no GPU sync per call).
    if num_feature_dims is None:
        # Default: divide d // 2 equally across coords; any leftover dims pass through unchanged.
        num_feature_dims = [(d // 2) // nc] * nc
    elif isinstance(num_feature_dims, int):
        num_feature_dims = [num_feature_dims] * nc
    elif isinstance(num_feature_dims, torch.Tensor):
        if num_feature_dims.dim() == 0:
            num_feature_dims = [int(num_feature_dims.item())] * nc
        else:
            num_feature_dims = [int(v) for v in num_feature_dims.tolist()]
            if len(num_feature_dims) == 1:
                num_feature_dims = num_feature_dims * nc
    else:
        num_feature_dims = [int(v) for v in num_feature_dims]

    assert len(num_feature_dims) == nc, f"num_feature_dims must have length {nc}, got {len(num_feature_dims)}"

    total = sum(num_feature_dims)  # d0 + d1 + ... + d_{nc-1}
    assert 2 * total <= d, f"need at most {d // 2} rope feature dims, got {total}"

    if total == 0:
        return x

    freq_bases = _broadcast_1d(freq_bases, nc, dtype=torch.float32, device=device).contiguous()  # (nc,)

    # Loop + cat is the simplest path and fast enough when nc is small (the typical case, nc <= 4).
    # Cost vs the vectorized variants kept below:
    #   - this loop:        ~3 * nc + 1 kernel launches for the angle construction
    #   - equal-d_i fast:   ~3 kernel launches (single broadcast multiply, view reshape)
    #   - general gather:   ~5 kernel launches + a gather op
    # In eager mode that's roughly an extra 50-100us per call on GPU/MPS for nc <= 4 -- fused away
    # by torch.compile. The bigger perf lever is caching freqs across calls (wrap in an nn.Module
    # with a buffer), not the choice between these branches.
    angles_list = []
    for i, d_i in enumerate(num_feature_dims):  # go through nc
        if d_i == 0:
            continue
        j = torch.arange(d_i, dtype=torch.float32, device=device)  # (d_i,)
        freqs_i = freq_bases[i] ** (-j / d_i)  # (d_i,)
        angles_list.append(coord[..., i : i + 1].to(torch.float32) * freqs_i)  # (*, d_i)
    angles = torch.cat(angles_list, dim=-1) if len(angles_list) > 1 else angles_list[0]  # (*, total)

    # --- Vectorized variants kept for reference ---
    # if max(num_feature_dims) == min(num_feature_dims):
    #     # Fast path: all coords share the same d_eq, so freqs is a clean (nc, d_eq) rectangle
    #     # and angles fall out of a broadcast multiply -- no gather, sequential memory.
    #     d_eq = num_feature_dims[0]
    #     j = torch.arange(d_eq, dtype=torch.float32, device=device)  # (d_eq,)
    #     freqs = freq_bases.unsqueeze(-1) ** (-j / d_eq)  # (nc, d_eq)
    #     angles = coord.unsqueeze(-1).to(torch.float32) * freqs  # (*, nc, d_eq)
    #     angles = angles.reshape(*coord.shape[:-1], total)  # (*, total)
    # else:
    #     # General path: flat (total,) freqs vector + gather coord per feature.
    #     nfd_t = torch.as_tensor(num_feature_dims, dtype=torch.long, device=device)  # (nc,)
    #     coord_idx = torch.repeat_interleave(torch.arange(nc, device=device), nfd_t)  # (total,)
    #     offsets = torch.cat([nfd_t.new_zeros(1), nfd_t.cumsum(0)[:-1]])  # (nc,) [0, d_0, d_0+d_1, ...]
    #     j_per_feature = (torch.arange(total, device=device) - offsets[coord_idx]).to(torch.float32)  # (total,)
    #     d_per_feature = nfd_t[coord_idx].to(torch.float32)  # (total,)
    #     freqs = freq_bases[coord_idx] ** (-j_per_feature / d_per_feature)  # (total,)
    #     angles = coord[..., coord_idx].to(torch.float32) * freqs  # (*, total)

    # fp32 rotation: avoids fp16 precision loss when |x| is large; cast back to x.dtype at the end.
    cos = torch.cos(angles)  # fp32 (*, total)
    sin = torch.sin(angles)  # fp32 (*, total)
    real = x[..., :total].to(torch.float32)  # fp32 (*, total)
    imag = x[..., total : 2 * total].to(torch.float32)  # fp32 (*, total)
    rest = x[..., 2 * total :]  # x.dtype (*, d - 2*total)

    real_out = (real * cos - imag * sin).to(x.dtype)  # (*, total)
    imag_out = (real * sin + imag * cos).to(x.dtype)  # (*, total)

    return torch.cat([real_out, imag_out, rest], dim=-1)
