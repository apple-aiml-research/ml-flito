#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Comparison demo: LiTo / FLiTo checkpoints vs SAM 3D Objects, TRELLIS and MDT-dist in one synced splat
viewer.

Package layout:
    - `slots`: one slot per ``--checkpoint_url`` entry (LiTo checkpoint or a baseline), loading and
      sampling.
    - `alignment`: the canonical conditioning camera, per-family alignment modes, normalization.
    - `session`: per-upload state (conditioning images, raw outputs, aligned caches, session.json).

Frame convention everywhere: LiTo's benchmark frame -- world z-up, the input camera at ``(r, 0, 0)``
looking at the origin, OpenCV camera axes (x right, y down, z forward).

Gaussian container (``gs_dict``) convention everywhere in this package::

    xyz_w (n, 3), scaling (n, 3) std, quaternion (n, 4wxyz), opacity (n, 1) in [0, 1],
    rgb_sh (n, (sh+1)^2, 3rgb) SH coefficients (degree 0 included: plain color = C0 * sh + 0.5)

``baselines.sam3d.align.make_gs_dict`` returns plain colors in ``rgb_sh``; `alignment` converts them to
SH coefficients on the way out so LiTo (degree 3) and the baselines (degree 0) share one layout.
"""
