#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Synthesizing camera poses for the ``cameras`` block.
#
# TWO MODULES, ONE CONTRACT, mirroring the losses exactly: ``spec.CAMERA_MODE_META`` declares each
# mode's parameters and stays torch-free so a whole config can be validated in milliseconds with no
# GPU, and this module holds the builders. ``register_camera_mode`` asserts the two never drift.
#
# WHAT A BUILDER RETURNS is only ``H_c2w`` and ``intrinsic`` -- deliberately NOT ground truth, which
# does not exist at a pose nobody rendered. ``_StepContext.render`` omits ``gt_rgb`` / ``gt_alpha``
# on this path so a consumer needing them fails loudly rather than comparing a synthesized view
# against some other view's pixels.
#
# THE FRAME DISCIPLINE lives in `convert_H_c2obj_to_H_c2w` / `convert_H_c2w_to_H_c2obj` and nowhere else.
# The object->world map is a SIMILARITY (a rotation, then a scalar applied to translations only), and
# folding that scalar into a 4x4 would scale the rotation block and silently return a non-orthonormal
# camera. Routing every mode through that one pair is what keeps the discipline in a single place
# with a single test.
#
# See documentation/reward-loss-design.md §4 (camera axes) for the design.

import math
import typing as T

import torch

from lito.trainers.multi import spec as spec_mod
from plibs import render as render_mod, rigid_motion

#: Signature every registered camera-mode builder satisfies.
#:
#: Takes the delivered cameras for one rollout plus the mode's resolved params, and returns the poses
#: to render. Kept explicit rather than passing a context, so a builder is directly unit-testable with
#: tensors and never reaches back into the trainer.
#:
#: THE INTRINSIC A BUILDER RETURNS IS AT THE DELIVERED RESOLUTION, not at the render size.
#: ``_StepContext.render_cameras`` rescales it, which is what lets ``orbit_cond_camera`` simply reuse
#: the reference camera's. A mode that INVENTS a pinhole distance has to build one instead, and
#: ``f = 0.5 * width_px / tan(fov / 2)`` needs a pixel width -- hence ``width_px_delivered`` /
#: ``height_px_delivered``, which the reusing modes ignore.
CameraFn = T.Callable[..., T.Dict[str, torch.Tensor]]

#: mode name -> builder. Populated by the ``register_camera_mode`` decorator.
CAMERA_REGISTRY: T.Dict[str, CameraFn] = {}


def register_camera_mode(name: str) -> T.Callable[[CameraFn], CameraFn]:
    """Register a camera-mode builder under ``name``.

    Also asserts that ``name`` has a ``spec.CAMERA_MODE_META`` entry, for the same reason
    ``loss_types.register`` does: the metadata and the implementation live in different modules so
    that config validation stays torch-free, and this check is what stops that split from drifting.

    Args:
        name: Camera mode name; must match a key in ``spec_mod.CAMERA_MODE_META``.

    Returns:
        A decorator that registers the function and returns it unchanged.

    Raises:
        AssertionError: If ``name`` has no metadata entry or is already registered.
    """

    def _wrap(fn: CameraFn) -> CameraFn:
        assert name in spec_mod.CAMERA_MODE_META, (
            f"camera mode {name!r} has no spec.CAMERA_MODE_META entry. Add one so _parse_cameras can "
            f"validate its params without importing torch."
        )
        assert name not in CAMERA_REGISTRY, f"camera mode {name!r} registered twice"
        CAMERA_REGISTRY[name] = fn
        return fn

    return _wrap


def get_camera_fn(name: str) -> CameraFn:
    """Look up a camera-mode builder.

    Args:
        name: Camera mode name.

    Returns:
        The registered builder.

    Raises:
        KeyError: If the mode has metadata but no implementation.
    """
    if name not in CAMERA_REGISTRY:
        raise KeyError(
            f"camera mode {name!r} is declared in spec.CAMERA_MODE_META but has no implementation in "
            f"multi/cameras.py. Known: {sorted(CAMERA_REGISTRY)}"
        )
    return CAMERA_REGISTRY[name]


def assert_camera_registry_complete():
    """Assert metadata and implementations cover the same camera modes.

    Called once from ``LiToDiTMultiTrainer.__init__``, beside
    ``loss_types.assert_registry_complete``, so a half-added mode fails at startup rather than at the
    first step of the phase that uses it.

    Raises:
        AssertionError: If any ``CAMERA_MODE_META`` entry lacks an implementation.
    """
    missing = sorted(set(spec_mod.CAMERA_MODE_META) - set(CAMERA_REGISTRY))
    assert not missing, (
        f"camera modes declared in spec.CAMERA_MODE_META but not implemented: {missing}. "
        f"Either implement them or remove the metadata entry."
    )


# ---------------------------------------------------------------------------
# The object <-> world similarity. THE one place this discipline lives.
# ---------------------------------------------------------------------------


def convert_H_c2obj_to_H_c2w(
    H_c2obj: torch.Tensor,
    H_obj2world: T.Optional[torch.Tensor] = None,
    scale_obj2world: T.Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Map camera-to-OBJECT poses into the WORLD frame -- the frame the Gaussians and training live in.

    TWO PARTS ON PURPOSE, NEVER ONE MATMUL. The object->world map is a SIMILARITY: a rotation
    ``R_obj2world`` with zero translation, followed by a scalar ``scale_obj2world`` applied to
    TRANSLATIONS ONLY (``obj_wdset.py``: `rgbd.coordinate_transform(H_w2n=H_w2b)` and then
    `H_c2w[..., :3, 3] *= scale`, as two steps). Writing it as
    ``diag(s, s, s, 1) @ H_obj2world @ H_c2obj`` would scale the ROTATION block too and return a
    camera whose basis is not orthonormal -- which does not raise anywhere, it just renders a subtly
    sheared view. So:

        R_cam2world = R_obj2world @ R_cam2obj                      # rotation: NOT scaled
        t_cam2world = scale_obj2world * (R_obj2world @ t_cam2obj)   # translation: rotated AND scaled

    NOTE THE CODE'S LETTERS ARE THE OPPOSITE OF THE INTUITIVE ONES. The dataset calls this transform
    ``H_w2b``, where its ``w`` is the ORIGINAL render frame (this function's "object", where the
    asset's up is +z) and its ``b`` is the frame training happens in (this function's "world"). So
    ``H_obj2world`` IS the dataset's ``H_w2b``. Wiring that backwards is silent, which is why these
    names are spelled out.

    WHY THE INTRINSIC NEEDS NO CORRECTION: a uniform similarity preserves angles, and an intrinsic
    depends only on field of view and pixel size. The object-extent / camera-distance ratio is
    preserved exactly, so framing is unchanged.

    Args:
        H_c2obj:
            (b, q, 4, 4), camera-to-object poses.
        H_obj2world:
            (b, 3, 3) or (b, 4, 4), the object->world ROTATION. ``None`` means the two frames are
            treated as the same one, i.e. ``compose_in_object_coord: false``, and this is the
            identity.
        scale_obj2world:
            (b,) or a scalar tensor. ``None`` means 1.

    Returns:
        (b, q, 4, 4), camera-to-world poses. Bit-identical to the input when both transform
        arguments are ``None``.
    """
    assert H_c2obj.shape[-2:] == (4, 4), f"{H_c2obj.shape=}"
    if H_obj2world is None and scale_obj2world is None:
        return H_c2obj  # (b, q, 4, 4)

    R_cam2obj = H_c2obj[..., :3, :3]  # (b, q, 3, 3)
    t_cam2obj = H_c2obj[..., :3, 3]  # (b, q, 3)

    if H_obj2world is not None:
        R_obj2world = H_obj2world[..., :3, :3].unsqueeze(1)  # (b, 1, 3, 3)
        R_cam2world = R_obj2world @ R_cam2obj  # (b, q, 3, 3)
        t_cam2world = (R_obj2world @ t_cam2obj.unsqueeze(-1)).squeeze(-1)  # (b, q, 3)
    else:
        R_cam2world, t_cam2world = R_cam2obj, t_cam2obj

    if scale_obj2world is not None:
        s = scale_obj2world.reshape(-1, 1, 1) if scale_obj2world.ndim else scale_obj2world  # (b,1,1) or ()
        t_cam2world = t_cam2world * s  # (b, q, 3)

    out = torch.zeros_like(H_c2obj)  # (b, q, 4, 4)
    out[..., :3, :3] = R_cam2world
    out[..., :3, 3] = t_cam2world
    out[..., 3, 3] = 1.0
    return out  # (b, q, 4, 4)


def convert_H_c2w_to_H_c2obj(
    H_c2w: torch.Tensor,
    H_obj2world: T.Optional[torch.Tensor] = None,
    scale_obj2world: T.Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Inverse of ``convert_H_c2obj_to_H_c2w``: lift a WORLD camera pose into the OBJECT frame.

    Used to take a DELIVERED camera (which the dataset gives in world coordinates) into the frame a
    mode composes in, so the mode's own constants mean what they meant at render time. Split the same
    two ways for the same reason -- see ``convert_H_c2obj_to_H_c2w`` for the full argument.

    Args:
        H_c2w:
            (b, q, 4, 4), camera-to-world poses.
        H_obj2world:
            (b, 3, 3) or (b, 4, 4), the object->world rotation, or ``None`` for the identity.
        scale_obj2world:
            (b,) or a scalar tensor, or ``None`` for 1.

    Returns:
        (b, q, 4, 4), camera-to-object poses. The round trip through ``convert_H_c2obj_to_H_c2w`` is the
        identity to floating-point precision, which is asserted in the tests.
    """
    assert H_c2w.shape[-2:] == (4, 4), f"{H_c2w.shape=}"
    if H_obj2world is None and scale_obj2world is None:
        return H_c2w  # (b, q, 4, 4)

    R_cam2world = H_c2w[..., :3, :3]  # (b, q, 3, 3)
    t_cam2world = H_c2w[..., :3, 3]  # (b, q, 3)

    if scale_obj2world is not None:
        s = scale_obj2world.reshape(-1, 1, 1) if scale_obj2world.ndim else scale_obj2world  # (b,1,1) or ()
        t_cam2world = t_cam2world / s  # (b, q, 3)

    if H_obj2world is not None:
        # A rotation's inverse is its transpose, so no solve is needed -- and using the transpose
        # rather than `inverse()` keeps this exact rather than merely close, which is what makes the
        # round-trip test meaningful.
        R_world2obj = H_obj2world[..., :3, :3].transpose(-1, -2).unsqueeze(1)  # (b, 1, 3, 3)
        R_cam2obj = R_world2obj @ R_cam2world  # (b, q, 3, 3)
        t_cam2obj = (R_world2obj @ t_cam2world.unsqueeze(-1)).squeeze(-1)  # (b, q, 3)
    else:
        R_cam2obj, t_cam2obj = R_cam2world, t_cam2world

    out = torch.zeros_like(H_c2w)  # (b, q, 4, 4)
    out[..., :3, :3] = R_cam2obj
    out[..., :3, 3] = t_cam2obj
    out[..., 3, 3] = 1.0
    return out  # (b, q, 4, 4)


def object_up_axis(
    H_obj2world: T.Optional[torch.Tensor],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    The axis to orbit about, per sample.

    With ``H_obj2world`` the asset's up axis is ``+z`` of the OBJECT frame, which in world
    coordinates is ``R_obj2world @ e_z`` -- the third COLUMN, not ``+z``. Without it (i.e.
    ``compose_in_object_coord: false``) the answer is world ``+z``, which under the dataset's
    ``z_up`` transformation is the CONDITIONING CAMERA's up rather than the object's; that is exactly
    the approximation that flag is making.

    Args:
        H_obj2world:
            (b, 3, 3) or (b, 4, 4), or ``None`` for world ``+z``.
        batch_size: b, used only to expand the ``None`` case.
        device / dtype: Of the returned tensor.

    Returns:
        (b, 3), unit up axis per sample, in WORLD coordinates.
    """
    if H_obj2world is None:
        axis = torch.zeros(batch_size, 3, device=device, dtype=dtype)  # (b, 3)
        axis[:, 2] = 1.0
        return axis  # (b, 3)
    # Third column: R @ e_z. The third ROW would be R^T @ e_z, a different axis, and picking the
    # wrong one produces a plausible-looking orbit about the wrong pole.
    return H_obj2world[..., :3, 2].to(device=device, dtype=dtype)  # (b, 3)


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


@register_camera_mode("orbit_cond_camera")
def build_orbit_cond_camera(
    H_c2w_delivered: torch.Tensor,
    intrinsic_delivered: torch.Tensor,
    params: T.Mapping[str, T.Any],
    generator: T.Optional[torch.Generator] = None,
    H_obj2world: T.Optional[torch.Tensor] = None,
    scale_obj2world: T.Optional[torch.Tensor] = None,
    width_px_delivered: T.Optional[int] = None,
    height_px_delivered: T.Optional[int] = None,
) -> T.Dict[str, torch.Tensor]:
    """
    Rigidly rotate a DELIVERED camera about an up axis through the origin, by a random azimuth.

    WHY THIS IS RIGID AND WHY THAT MATTERS. A rotation about an axis through the origin moves the
    whole camera, so the result still looks at the origin, at the SAME radius and the SAME angle to
    that axis. Radius, elevation and field of view therefore carry over from a real dataset camera
    with no pose decomposition (no asin/atan2 of the translation, no fov recovery from the intrinsic)
    and no new constants -- which is why the intrinsic is simply reused. Framing is in-distribution
    for the tokenizer and the judge by construction, so a low reward means "bad geometry" rather than
    "weird framing".

    ONE AZIMUTH DRAW PER SAMPLE PER VIEW, from the AMBIENT torch RNG. Safe under DDP, and worth
    stating why rather than leaving it to be rediscovered: ``num_views`` is a config constant, so the
    graph shape is identical on every rank whatever the drawn values are, and the trainer's
    ``generator_shared`` is a separate ``torch.Generator`` that an ambient draw cannot desync. The
    moment two losses must SHARE one draw, it moves into ``_draw_iteration_randoms`` keyed
    ``f"cameras::{name}"`` -- which is why the block is named now.

    Args:
        H_c2w_delivered:
            (b, q_avail, 4, 4), the delivered camera-to-WORLD poses for this rollout's sample.
        intrinsic_delivered:
            (b, q_avail, 3, 3), their intrinsics.
        params:
            The mode's resolved params; see ``spec.CAMERA_MODE_META["orbit_cond_camera"]``.
        generator:
            Optional ``torch.Generator`` for the azimuth / elevation draws, for reproducible tests.
        H_obj2world:
            (b, 3, 3) or (b, 4, 4) object->world rotation, or ``None`` under
            ``compose_in_object_coord: false``.
        scale_obj2world:
            (b,) scalar per sample, or ``None``.
        width_px_delivered / height_px_delivered:
            UNUSED here, and that is the point: a rigid rotation preserves the field of view, so this
            mode reuses the reference camera's intrinsic verbatim and never needs a pixel size. Part
            of ``CameraFn`` for the modes that build one.

    Returns:
        dict with:
            H_c2w:     (b, num_views, 4, 4) camera-to-WORLD poses to render.
            intrinsic: (b, num_views, 3, 3) reused from the reference camera, unchanged.
            azimuth_deg: (b, num_views) the draw, detached, for logging.

    Raises:
        AssertionError: On a bad ``ref_view_index``, an empty azimuth band, or a non-orthonormal
            result.
    """
    assert H_c2w_delivered.ndim == 4 and H_c2w_delivered.shape[-2:] == (4, 4), f"{H_c2w_delivered.shape=}"
    b, q_avail = H_c2w_delivered.shape[:2]
    device, dtype = H_c2w_delivered.device, H_c2w_delivered.dtype

    num_views = int(params["num_views"])
    assert num_views >= 1, f"num_views must be >= 1, got {num_views}"
    ref = int(params["ref_view_index"])
    assert 0 <= ref < q_avail, (
        f"ref_view_index={ref} is out of range: the sample delivers {q_avail} view(s). This is the "
        f"camera whose radius, elevation and fov the synthesized poses inherit, so it must exist."
    )
    lo, hi = float(params["azimuth_deg_min"]), float(params["azimuth_deg_max"])
    assert hi > lo, (
        f"azimuth_deg_max ({hi}) must exceed azimuth_deg_min ({lo}); an empty band would make every "
        f"synthesized pose identical to the reference view, which `img_recon` already supervises."
    )

    H_ref = H_c2w_delivered[:, ref]  # (b, 4, 4) camera-to-WORLD
    # Compose in whichever frame the flag selected. Under `false` both calls are the identity, so the
    # two arms share ONE code path rather than branching -- which is what kept `true` from being an
    # untested alternative while the transform was unplumbed, and now means the shipped arm is the
    # one every existing test already exercised.
    H_ref_obj = convert_H_c2w_to_H_c2obj(
        H_c2w=H_ref.unsqueeze(1),  # (b, 1, 4, 4)
        H_obj2world=H_obj2world,
        scale_obj2world=scale_obj2world,
    )  # (b, 1, 4, 4)

    # Azimuth about the up axis, then an OPTIONAL extra tilt. Drawn in the composition frame, where
    # the up axis is +z by construction.
    azim_deg = torch.rand(b, num_views, generator=generator, device=device, dtype=dtype) * (hi - lo) + lo
    up_obj = torch.zeros(b, num_views, 3, device=device, dtype=dtype)  # (b, num_views, 3)
    up_obj[..., 2] = 1.0
    R_azim = rigid_motion.homogeneous_rotations_about_axis(
        axis=up_obj,  # (b, num_views, 3)
        angles=azim_deg * (math.pi / 180.0),  # (b, num_views)
    )  # (b, num_views, 4, 4)

    H_obj = R_azim @ H_ref_obj  # (b, num_views, 4, 4) broadcast over the view axis

    elev_delta = float(params["elevation_deg_delta"])
    if elev_delta != 0.0:
        # Tilt about the axis perpendicular to BOTH the up axis and the camera's own view direction,
        # so the camera rises in its own vertical plane and keeps looking at the origin.
        #
        # THE ORDER OF THIS CROSS PRODUCT IS THE SIGN OF THE KNOB, and it is `pos x up`, NOT
        # `up x pos`. Verified numerically rather than reasoned: with up = +z and pos = r*x_hat,
        # rotating about `up x pos` = +y_hat sends x_hat -> x_hat cos - z_hat sin, i.e. the camera
        # goes DOWN, so a positive `elevation_deg_delta` would have LOWERED it -- the opposite of
        # what the name says, and invisible in any shape or norm check.
        pos = H_obj[..., :3, 3]  # (b, num_views, 3)
        tilt_axis = torch.cross(pos, up_obj, dim=-1)  # (b, num_views, 3)
        # Degenerate exactly at the poles, where the camera sits ON the up axis and "rise" is
        # undefined. `homogeneous_rotations_about_axis` clamps the norm so a zero axis yields the
        # identity rather than a NaN, but substitute anyway and then discard the result below, so the
        # behaviour does not depend on that clamp.
        degenerate = tilt_axis.norm(dim=-1, keepdim=True) < 1e-6  # (b, num_views, 1)
        tilt_axis = torch.where(degenerate, up_obj, tilt_axis)  # (b, num_views, 3)
        R_elev = rigid_motion.homogeneous_rotations_about_axis(
            axis=tilt_axis,
            angles=torch.full_like(azim_deg, elev_delta * (math.pi / 180.0)),
        )  # (b, num_views, 4, 4)
        H_obj = torch.where(degenerate.unsqueeze(-1), H_obj, R_elev @ H_obj)  # (b, num_views, 4, 4)

    H_c2w = convert_H_c2obj_to_H_c2w(
        H_c2obj=H_obj,  # (b, num_views, 4, 4)
        H_obj2world=H_obj2world,
        scale_obj2world=scale_obj2world,
    )  # (b, num_views, 4, 4)

    # The whole point of this mode is that it is a RIGID motion, so a non-orthonormal result means
    # the similarity was applied wrongly (§2.10's trap: folding the scale into a 4x4). Cheap, and it
    # catches the one error in here that would otherwise just render a subtly sheared view.
    R = H_c2w[..., :3, :3]  # (b, num_views, 3, 3)
    gram = R @ R.transpose(-1, -2)  # (b, num_views, 3, 3)
    eye = torch.eye(3, device=device, dtype=dtype).expand_as(gram)  # (b, num_views, 3, 3)
    assert torch.allclose(gram, eye, atol=1e-4), (
        f"synthesized camera rotations are not orthonormal (max |R R^T - I| = "
        f"{float((gram - eye).abs().max()):.3e}). A uniform scale must be applied to TRANSLATIONS "
        f"only -- see convert_H_c2obj_to_H_c2w."
    )

    return dict(
        H_c2w=H_c2w,  # (b, num_views, 4, 4)
        # Reused unchanged, which is exactly what makes this mode in-distribution: a rigid rotation
        # preserves radius and fov, so the reference camera's intrinsic still describes this pose.
        intrinsic=intrinsic_delivered[:, ref].unsqueeze(1).expand(b, num_views, 3, 3).contiguous(),
        azimuth_deg=azim_deg.detach(),  # (b, num_views)
    )


@register_camera_mode("random_lookat")
def build_random_lookat(
    H_c2w_delivered: torch.Tensor,
    intrinsic_delivered: torch.Tensor,
    params: T.Mapping[str, T.Any],
    generator: T.Optional[torch.Generator] = None,
    H_obj2world: T.Optional[torch.Tensor] = None,
    scale_obj2world: T.Optional[torch.Tensor] = None,
    width_px_delivered: T.Optional[int] = None,
    height_px_delivered: T.Optional[int] = None,
) -> T.Dict[str, torch.Tensor]:
    """
    Fresh poses on a spherical shell, looking at the origin. The A/B arm against ``orbit_cond_camera``.

    WHAT THIS BUYS OVER AN ORBIT: an orbit can only reach the circle of latitude the reference camera
    already sits on, so a judge scored on it never sees the object from above or below. This draws the
    whole zone ``|elevation| <= max_elevation_angle``, which is the coverage a "does this look right
    from anywhere" reward wants.

    WHAT IT COSTS: the pose is INVENTED, so nothing about the framing carries over from a real dataset
    camera. Radius and field of view have to be produced rather than inherited, and this mode is
    in-distribution only to the extent the two rules below are right. That is the whole reason
    ``orbit_cond_camera`` is the default -- on a first run a low reward there means "bad geometry",
    while here it could still mean "unfamiliar framing".

    THE RADIUS. ``pinhole_min_r`` / ``pinhole_max_r`` default to ``None``, which means "the reference
    camera's OWN radius", i.e. the same distance as the conditioning photograph -- per object, with no
    render-time constant to keep in sync. Give both floats only to deliberately widen the shell; the
    draw is then volume-uniform, matching ``plibs.uniformly_sample_a_shell``.

    THE FIELD OF VIEW IS DERIVED FROM THAT RADIUS, not drawn:

        fov_deg = 2 * atan2(half_width, r - r_buffer)

    which is exactly what the conditioning images were rendered with. It is a fixed-framing rule in
    disguise -- object fill varies only 1.12x over r in [1.8, 2.6], against 2.1x if ``r`` and ``fov``
    were drawn independently -- so reproducing it is what keeps the judge looking at familiar crops.
    ``derive_camera_intrinsics`` treats ``fov`` as HORIZONTAL, matching the ``atan2(half_width, .)``
    half-angle.

    BOTH RULES' CONSTANTS ARE OBJECT-FRAME QUANTITIES, calibrated against the object as it was when
    the conditioning images were rendered. Under ``compose_in_object_coord: true`` the uniform
    similarity preserves the object-extent / camera-distance ratio exactly, so they mean what they
    meant at render time. Under ``false`` they are applied to an object rescaled to extent 1, so the
    fill differs from the cond render by up to ``1 / scale_obj2world``. That is also the arm where
    ``max_elevation_angle`` measures elevation above the INPUT PHOTO's horizon rather than the
    object's -- well-defined, but not what the name says.

    UNLIKE THE ORBIT, THE SCALE DOES NOT CANCEL. An orbit divides the translation by
    ``scale_obj2world`` going into the object frame and multiplies it back coming out. Here the
    pinhole is invented IN the object frame, so the scale is applied once, on the way out -- which is
    what puts the camera at the right world distance from an object that was shrunk to fit the unit
    box. This is the first mode for which ``scale_obj2world`` is load-bearing rather than inert.

    Args:
        H_c2w_delivered:
            (b, q_avail, 4, 4), the delivered camera-to-WORLD poses for this rollout's sample.
        intrinsic_delivered:
            (b, q_avail, 3, 3), their intrinsics. UNUSED: this mode builds its own from the fov rule,
            because a new pinhole distance implies a new field of view.
        params:
            The mode's resolved params; see ``spec.CAMERA_MODE_META["random_lookat"]``.
        generator:
            Optional ``torch.Generator`` for the pose draws, for reproducible tests.
        H_obj2world:
            (b, 3, 3) or (b, 4, 4) object->world rotation, or ``None`` under
            ``compose_in_object_coord: false``.
        scale_obj2world:
            (b,) scalar per sample, or ``None``.
        width_px_delivered / height_px_delivered:
            The DELIVERED image size, in pixels. Required here: an intrinsic is in pixels, so
            ``f = 0.5 * width / tan(fov / 2)`` needs one, and returning the result at the delivered
            size is what lets ``render_cameras`` rescale it to the render size like every other
            mode's. See ``CameraFn``.

    Returns:
        dict with:
            H_c2w:     (b, num_views, 4, 4) camera-to-WORLD poses to render.
            intrinsic: (b, num_views, 3, 3) built from the fov rule, at the DELIVERED resolution.
            pinhole_r: (b, num_views) the drawn radius in the composition frame, detached, for logging.
            fov_deg:   (b, num_views) the derived horizontal fov, detached, for logging.

    Raises:
        AssertionError: On a bad ``ref_view_index``, a half-specified radius pair, a missing pixel
            size, a radius inside ``r_buffer``, or a non-orthonormal result.
    """
    assert H_c2w_delivered.ndim == 4 and H_c2w_delivered.shape[-2:] == (4, 4), f"{H_c2w_delivered.shape=}"
    b, q_avail = H_c2w_delivered.shape[:2]
    device, dtype = H_c2w_delivered.device, H_c2w_delivered.dtype

    num_views = int(params["num_views"])
    assert num_views >= 1, f"num_views must be >= 1, got {num_views}"
    ref = int(params["ref_view_index"])
    assert 0 <= ref < q_avail, (
        f"ref_view_index={ref} is out of range: the sample delivers {q_avail} view(s). This mode reads "
        f"it for the fallback radius, and under `compose_in_object_coord: true` for the frame the draw "
        f"happens in, so it must exist."
    )
    assert width_px_delivered is not None and height_px_delivered is not None, (
        "random_lookat needs the delivered image size to build an intrinsic (an intrinsic is in "
        "PIXELS). `_StepContext.render_cameras` passes it; a direct caller must too."
    )

    r_buffer = float(params["r_buffer"])
    half_width = float(params["half_width"])
    max_elev = params["max_elevation_angle"]

    # ---- the frame to compose in -------------------------------------------------------------
    # Same discipline as `orbit_cond_camera`: under `false` both conversions are the identity, so the
    # two arms share ONE code path.
    H_ref_obj = convert_H_c2w_to_H_c2obj(
        H_c2w=H_c2w_delivered[:, ref].unsqueeze(1),  # (b, 1, 4, 4)
        H_obj2world=H_obj2world,
        scale_obj2world=scale_obj2world,
    )  # (b, 1, 4, 4)
    # The reference camera's distance from the origin, IN THE COMPOSITION FRAME -- which is the frame
    # `half_width` / `r_buffer` were calibrated in, so it is the right thing to reuse as a radius.
    ref_r = H_ref_obj[:, 0, :3, 3].norm(dim=-1)  # (b,)

    # ---- the radius draw ---------------------------------------------------------------------
    r_min_cfg, r_max_cfg = params["pinhole_min_r"], params["pinhole_max_r"]
    assert (r_min_cfg is None) == (r_max_cfg is None), (
        f"pinhole_min_r={r_min_cfg!r} and pinhole_max_r={r_max_cfg!r}: set BOTH to widen the shell or "
        f"NEITHER to inherit the reference camera's own radius. One alone has no defined meaning -- "
        f"half a shell is not a shell."
    )
    if r_min_cfg is None:
        # The reference radius exactly, per sample. A degenerate shell (min == max) rather than a
        # special case, so the fov rule and every shape below are identical on both paths.
        radii = ref_r.unsqueeze(1).expand(b, num_views)  # (b, num_views)
        directions = rigid_motion.get_random_direction_on_sphere_torch(
            n=b * num_views,
            # `None` -> the whole sphere. `sin`, because the bound is on a unit vector's z COMPONENT.
            z_max=1.0 if max_elev is None else math.sin(math.radians(float(max_elev))),
            z_min=-1.0 if max_elev is None else -math.sin(math.radians(float(max_elev))),
            generator=generator,
            device=device,
            dtype=dtype,
        ).reshape(b, num_views, 3)  # (b, num_views, 3) unit norm
        pinhole_obj = radii.unsqueeze(-1) * directions  # (b, num_views, 3)
    else:
        r_min, r_max = float(r_min_cfg), float(r_max_cfg)
        assert r_max >= r_min > 0.0, f"need r_max >= r_min > 0, got ({r_min}, {r_max})"
        # Delegated rather than reimplemented: this is the same volume-uniform radius x banded
        # direction construction, and `generate_random_camera_poses_lookat` is where the
        # `up_method == "z"` guard for the band lives.
        H_flat = rigid_motion.generate_random_camera_poses_lookat(
            n=b * num_views,
            pinhole_min_r=r_min,
            pinhole_max_r=r_max,
            lookat_r=float(params["lookat_r"]),
            # +z in the COMPOSITION frame, which is the object's up under `true` and the input
            # photo's under `false`. Either way it is the axis `max_elevation_angle` bounds.
            up_method="z",
            invert_y=bool(params["invert_y"]),
            device=device,
            max_elevation_angle=None if max_elev is None else float(max_elev),
            generator=generator,
        )  # (b*num_views, 4, 4)
        pinhole_obj = H_flat.reshape(b, num_views, 4, 4)[..., :3, 3].to(dtype)  # (b, num_views, 3)
        radii = pinhole_obj.norm(dim=-1)  # (b, num_views)

    # ---- the look-at ------------------------------------------------------------------------
    # Drawn here rather than inside the helper on BOTH paths, so the inherited-radius path is not a
    # second implementation of it. `lookat_r: 0` -- the default -- makes this exactly the origin.
    lookat_r = float(params["lookat_r"])
    if lookat_r == 0.0:
        lookat_obj = torch.zeros_like(pinhole_obj)  # (b, num_views, 3)
    else:
        lookat_obj = (
            rigid_motion.uniformly_sample_a_shell(
                r_min=0.0,
                r_max=lookat_r,
                size=(b * num_views,),
                device=device,
                generator=generator,
            )
            .reshape(b, num_views, 3)
            .to(dtype)
        )  # (b, num_views, 3)

    up_obj = torch.zeros_like(pinhole_obj)  # (b, num_views, 3)
    up_obj[..., 2] = 1.0
    # Degenerate exactly at the poles, where the view direction is parallel to up and "up in the
    # image" is undefined. Only reachable at max_elevation_angle >= ~90 (or None), so nudge rather
    # than forbid: `construct_coord_frame` would otherwise return a non-orthonormal basis and the
    # assert at the end would fire on a legal config.
    view_dir = torch.nn.functional.normalize(lookat_obj - pinhole_obj, dim=-1)  # (b, num_views, 3)
    parallel = (view_dir * up_obj).sum(dim=-1).abs() > 0.999  # (b, num_views)
    up_obj[..., 0] = torch.where(parallel, torch.ones_like(up_obj[..., 0]) * 1e-2, up_obj[..., 0])

    H_obj = rigid_motion.get_H_c2w_lookat(
        pinhole_location_w=pinhole_obj,  # (b, num_views, 3)
        look_at_w=lookat_obj,  # (b, num_views, 3)
        up_w=up_obj,  # (b, num_views, 3)
        invert_y=bool(params["invert_y"]),
    ).to(dtype)  # (b, num_views, 4, 4)

    H_c2w = convert_H_c2obj_to_H_c2w(
        H_c2obj=H_obj,  # (b, num_views, 4, 4)
        H_obj2world=H_obj2world,
        scale_obj2world=scale_obj2world,
    )  # (b, num_views, 4, 4)

    # ---- the fov rule ------------------------------------------------------------------------
    # From the radius in the COMPOSITION frame, where the constants are meaningful -- NOT from the
    # world-frame radius, which the similarity has rescaled.
    assert bool((radii > r_buffer).all()), (
        f"every pinhole radius must exceed r_buffer={r_buffer} for the fov rule "
        f"2*atan2(half_width, r - r_buffer) to describe a camera looking outward, but the smallest "
        f"drawn radius is {float(radii.min()):.4f}. Raise the radius or lower r_buffer."
    )
    fov_deg = 2.0 * torch.rad2deg(torch.atan2(torch.full_like(radii, half_width), radii - r_buffer))  # (b, num_views)
    intrinsic = (
        render_mod.derive_camera_intrinsics(
            width_px=int(width_px_delivered),
            height_px=int(height_px_delivered),
            fov=fov_deg.reshape(-1),  # (b*num_views,) HORIZONTAL, matching the atan2 half-angle
        )
        .reshape(b, num_views, 3, 3)
        .to(device=device, dtype=dtype)
    )  # (b, num_views, 3, 3)

    # A look-at pose is rigid by construction, so a non-orthonormal result means the similarity was
    # applied wrongly -- the `diag(s,s,s,1)` trap of `convert_H_c2obj_to_H_c2w` -- or that the up
    # vector was parallel to the view direction. Same check the orbit mode makes, for the same reason.
    R = H_c2w[..., :3, :3]  # (b, num_views, 3, 3)
    gram = R @ R.transpose(-1, -2)  # (b, num_views, 3, 3)
    eye = torch.eye(3, device=device, dtype=dtype).expand_as(gram)  # (b, num_views, 3, 3)
    assert torch.allclose(gram, eye, atol=1e-4), (
        f"synthesized camera rotations are not orthonormal (max |R R^T - I| = "
        f"{float((gram - eye).abs().max()):.3e}). A uniform scale must be applied to TRANSLATIONS "
        f"only -- see convert_H_c2obj_to_H_c2w."
    )

    return dict(
        H_c2w=H_c2w,  # (b, num_views, 4, 4)
        intrinsic=intrinsic,  # (b, num_views, 3, 3) at the DELIVERED resolution
        pinhole_r=radii.detach(),  # (b, num_views)
        fov_deg=fov_deg.detach(),  # (b, num_views)
    )
