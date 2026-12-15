#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Render rgb / depth / normal / alpha of a multi-mesh scene with Open3D's Filament backend.

RGB is produced by Filament (the only Open3D path that renders multi-material PBR textures
correctly); depth, world-space normals and the coverage mask come from a CPU ``RaycastingScene``
driven by the SAME pinhole camera, so all four maps are pixel-aligned and identical across
platforms. Usage is two phases: :meth:`O3DFilamentRGBDRenderer.set_scene` configures appearance
once (uploads the model to Filament, sets lighting / shading / tone-mapping, builds the ray-cast
mesh); then :meth:`~O3DFilamentRGBDRenderer.render` / :meth:`~O3DFilamentRGBDRenderer.render_multi`
only move the camera -- so many views of a scene skip the (~10x) cost of re-uploading it.

Headless Linux: call :func:`plibs.xvfb_utils.start_xvfb_headless` before constructing the renderer
(this Open3D build links Filament's GLX backend, which needs an X display); no-op on macOS.

Example:
    from plibs.xvfb_utils import start_xvfb_headless

    start_xvfb_headless()  # headless Linux: start a virtual X server first (no-op on macOS)

    import open3d as o3d
    from plibs.o3d_filament_utils import O3DFilamentRGBDRenderer

    model = o3d.io.read_triangle_model("scene.glb")
    r = O3DFilamentRGBDRenderer(width=640, height=480)  # backend "auto": windowed on macOS, offscreen else
    r.set_scene(model, shading="pbr", lighting="studio")  # configure once
    maps = r.render(eye=[0, 1.5, 0], center=[0, 1.4, -2.5], up=[0, 1, 0], vfov=70.0)
    # maps: {"rgb": (h, w, 3) uint8, "depth": (h, w), "normal": (h, w, 3), "alpha": (h, w)}
"""

import os
import struct
import sys
import tempfile
import typing as T

import numpy as np
import open3d as o3d
from open3d.visualization import rendering

from plibs import render as plibs_render  # interp_surface_normal_from_ray_tracing_results
from plibs.xvfb_utils import is_xvfb_launched  # guard the interactive show() on headless boxes

# eye / center / up accept a plain 3-element sequence or an (3,) array.
Vec3 = T.Union[T.Sequence[float], np.ndarray]
# A light is a plain dict (yaml / OmegaConf friendly) with a "type" key; see set_lighting.
LightSpec = T.Dict[str, T.Any]

# Open3D's Filament backend has ONE process-global Engine that tolerates only a single live
# OffscreenRenderer. Creating a second one -- and later letting an old one be garbage-collected --
# corrupts the shared engine: a flood of "Trying to destroy nonexistent resource ..." then an FView
# "doesn't exist (double free?)" precondition -> hang or segfault. So O3DFilamentRGBDRenderer reuses
# ONE OffscreenRenderer per (w, h) from this module-level registry. As real module state (the module
# is imported once and cached in sys.modules) it survives re-importing and `%run notebook.ipynb`;
# only reloading THIS module (importlib.reload / %autoreload of plibs.o3d_filament_utils) resets it.
_OFFSCREEN: T.Dict[T.Tuple[int, int], T.Tuple["rendering.OffscreenRenderer", T.List[str]]] = {}


def _write_white_ibl_ktx(path: str, base: int = 16) -> None:
    """
    Write a uniform-white cubemap IBL as a Filament KTX1 file.

    Encodes an all-white environment: white prefiltered mips (white reflections at
    every roughness) plus DC-only white spherical-harmonics irradiance (flat, uniform
    ambient from every direction).

    Args:
        path:
            Output ``.ktx`` path (used for both the ``_ibl.ktx`` IBL and the ``_skybox.ktx``).
        base:
            Base cubemap face size in pixels. Small is fine since the map is uniform.
    """
    ident = bytes([0xAB, 0x4B, 0x54, 0x58, 0x20, 0x31, 0x31, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A])
    gl_half, gl_rgba, gl_rgba16f = 0x140B, 0x1908, 0x881A
    sizes, s = [], base
    while s >= 1:  # full mip chain, largest first
        sizes.append(s)
        s //= 2
    sh = [11.0, 11.0, 11.0] + [0.0] * 24  # DC-only white -> uniform irradiance (9 bands x 3)
    kv = b"sh\x00" + " ".join(f"{x:.6f}" for x in sh).encode() + b"\x00"
    kv_block = struct.pack("<I", len(kv)) + kv
    kv_block += b"\x00" * ((4 - len(kv_block) % 4) % 4)  # 4-byte align
    header = ident + struct.pack(
        "<13I", 0x04030201, gl_half, 2, gl_rgba, gl_rgba16f, gl_rgba, base, base, 0, 0, 6, len(sizes), len(kv_block)
    )
    body = b""
    for s in sizes:
        face = np.ones((s, s, 4), np.float16).tobytes()  # white RGBA16F face
        body += struct.pack("<I", len(face)) + face * 6  # imageSize (per face) + 6 faces
    with open(path, "wb") as f:
        f.write(header + kv_block + body)


def _white_ibl_stem() -> str:
    """
    Return the path stem of a cached uniform-white IBL, generating it once.

    Returns:
        Path stem (without the ``_ibl.ktx`` suffix) to pass to ``set_indirect_light``.
    """
    stem = os.path.join(tempfile.gettempdir(), "o3d_white_env")
    # set_indirect_light(stem) loads <stem>_ibl.ktx AND probes <stem>_skybox.ktx; write both
    # (same white cubemap) so the skybox probe doesn't log a warning. The skybox does not
    # override set_background(), so this only quiets the log.
    for suffix in ("_ibl.ktx", "_skybox.ktx"):
        if not os.path.exists(stem + suffix):
            _write_white_ibl_ktx(stem + suffix)
    return stem


class O3DFilamentRGBDRenderer:
    """Render rgb / depth / normal / alpha of a multi-mesh scene.

    Usage is two phases: ``set_scene(model, ...)`` configures appearance once
    (uploads the model to Filament, sets lighting / shading / tone-mapping, builds
    the ray-cast mesh); then ``render()`` / ``render_multi()`` only move the camera
    and render -- so many views of a scene skip the (~10x) cost of re-uploading it.

    RGB is produced by Filament (the only Open3D path that renders multi-material
    PBR textures correctly): ``OffscreenRenderer`` on Linux (headless, via Xvfb), a
    windowed ``Open3DScene`` on macOS. Depth, world-space normals and the alpha
    (coverage) mask come from a CPU ``RaycastingScene`` driven by the SAME camera,
    so all four maps are pixel-aligned and identical across platforms.

    Cameras: ``render()`` takes eye / center / up + vertical fov (one view);
    ``render_multi()`` takes ``H_c2w`` (q, 4, 4) + ``intrinsics`` (q, 3, 3) for a
    batch with per-view intrinsics (OpenCV convention: world->cam is the inverse of
    H_c2w; camera +z forward, +y down). ``show()`` opens an interactive window.
    """

    # tone-map name -> Filament operator (default = "filmic").
    _TONE_MAPPING = {
        "filmic": rendering.ColorGrading.ToneMapping.FILMIC,
        "linear": rendering.ColorGrading.ToneMapping.LINEAR,
        "aces": rendering.ColorGrading.ToneMapping.ACES,
        "aces_legacy": rendering.ColorGrading.ToneMapping.ACES_LEGACY,
        "reinhard": rendering.ColorGrading.ToneMapping.REINHARD,
        "uchimura": rendering.ColorGrading.ToneMapping.UCHIMURA,
    }
    _LIGHTING_MODES = ("sun", "studio", "outdoor", "ambient", "custom")

    def __init__(
        self,
        width: int,
        height: int,
        backend: str = "auto",
    ) -> None:
        """
        Create the renderer and its Filament backend.

        Args:
            width:
                Image width w, in pixels.
            height:
                Image height h, in pixels.
            backend:
                'offscreen' (Linux headless, via Xvfb), 'windowed' (macOS), or 'auto'
                to pick 'windowed' on macOS and 'offscreen' elsewhere.
        """
        self.W, self.H = int(width), int(height)
        if backend == "auto":
            backend = "windowed" if sys.platform == "darwin" else "offscreen"
        self.backend = backend
        if backend == "offscreen":
            key = (self.W, self.H)  # reuse ONE OffscreenRenderer per size for the whole process
            cached = _OFFSCREEN.get(key)  # process-global registry; survives %run (see module top)
            if cached is None:
                cached = (rendering.OffscreenRenderer(self.W, self.H), [])  # (renderer (w, h), light names)
                _OFFSCREEN[key] = cached
            self._r, self._light_names = cached  # _light_names shared across instances of this size
            self._scene = self._r.scene
        elif backend == "windowed":
            from open3d.visualization import gui

            self._gui = gui
            gui.Application.instance.initialize()
            self._win = gui.Application.instance.create_window("rgbd", self.W, self.H)  # (title, w, h)
            self._scene = rendering.Open3DScene(self._win.renderer)
            self._scene.set_view_size(self.W, self.H)  # (w, h)
            self._light_names = []  # per window (macOS): each window owns its own scene + lights
        else:
            raise ValueError(f"unknown backend {backend!r}")
        self._rc: T.Optional[o3d.t.geometry.RaycastingScene] = None
        self._auto_model = None  # the model the ray-cast mesh was derived from (rebuilt if it changes)
        # self._light_names (analytic lights on the scene) is set per-backend above: shared with the
        # cached renderer for offscreen, per-window otherwise.
        self._custom_spec: T.Optional[tuple] = None  # (lights, ibl_name, ibl_intensity) from set_lighting
        self._scene_ready = False  # True once set_scene() has configured the scene
        self._model = None  # model configured by set_scene (used by show())
        self._shading = "albedo"  # shading configured by set_scene (used by show())
        self._lighting = "studio"  # lighting configured by set_scene (used by show())
        self._bg: T.Sequence[float] = (1.0, 1.0, 1.0, 1.0)  # background configured by set_scene

    # ---- geometry (ray casting) -------------------------------------------
    def _ensure_raycast_mesh(self, model: rendering.TriangleMeshModel) -> None:
        """
        Build the ray-cast mesh from ``model`` (its sub-meshes combined); cached per model.

        depth / normal / alpha come from ray-casting this mesh, so it must match the model
        uploaded to Filament for RGB. Built once and rebuilt only when a different model is set.

        Args:
            model:
                Scene model whose sub-meshes are concatenated into the ray-cast mesh.
        """
        if self._rc is not None and self._auto_model is model:
            return
        mesh = o3d.geometry.TriangleMesh()
        for mi in model.meshes:
            mesh += mi.mesh  # concatenate sub-meshes into one (keeps vertex normals)
        self._mesh = mesh  # kept for the smooth-normal path (plibs_render needs the mesh)
        self._rc = o3d.t.geometry.RaycastingScene()
        self._rc.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        self._auto_model = model

    # ---- lighting rig (Filament) ------------------------------------------
    def set_lighting(
        self,
        lights: T.Sequence[LightSpec] = (),
        ibl_name: T.Optional[str] = None,
        ibl_intensity: float = 0.0,
    ) -> None:
        """
        Define the custom lighting rig, applied when set_scene(lighting="custom").

        Only stores the rig; it is applied by the next set_scene() call. Call before
        set_scene().

        Args:
            lights:
                Sequence of light dicts. Each has a "type" key and its params
                (vectors accept list / tuple / ndarray; angles in degrees):
                  - directional: {type, direction(3), intensity, color(3), cast_shadows}
                  - point:       {type, position(3), intensity, color(3), falloff, cast_shadows}
                  - spot:        {type, position(3), direction(3), intensity, color(3),
                                  falloff, inner_cone_deg, outer_cone_deg, cast_shadows}
                Intensity units differ by type: directional is lux (~1e5), point/spot
                are candela (different scale).
            ibl_name:
                Environment map: None (no IBL), "white" (uniform-white, generated),
                an Open3D built-in name (e.g. "crossroads", "park"), or a `.ktx` path stem.
            ibl_intensity:
                IBL strength; 0 disables the environment.
        """
        self._custom_spec = (list(lights), ibl_name, float(ibl_intensity))

    def _preset_spec(self, mode: str) -> tuple:
        """
        Return the (lights, ibl_name, ibl_intensity) spec for a named preset.

        Args:
            mode:
                One of 'sun', 'studio', 'outdoor', 'ambient'.

        Returns:
            (lights, ibl_name, ibl_intensity), as consumed by _apply_lighting_spec.
        """
        if mode == "sun":  # single directional, no fill -> crisp, view-consistent diffuse
            return ([{"type": "directional", "direction": (-0.5, -0.8, -0.4), "intensity": 3.0e5}], None, 0.0)
        if mode == "studio":  # key + fill directionals + soft white ambient
            return (
                [
                    {"type": "directional", "direction": (-0.4, -0.7, -0.5), "intensity": 7.0e4},
                    {"type": "directional", "direction": (0.5, -0.2, 0.4), "intensity": 2.5e4},
                ],
                "white",
                8.0e3,
            )
        if mode == "outdoor":  # strong sun with cast shadows + white sky fill
            return (
                [{"type": "directional", "direction": (-0.4, -0.85, -0.3), "intensity": 1.2e5, "cast_shadows": True}],
                "white",
                1.0e4,
            )
        if mode == "ambient":  # flat, uniform white fill (no directional) -> shape-free
            return ([], "white", 1.5e4)
        raise ValueError(f"unknown lighting mode {mode!r}; choose from {self._LIGHTING_MODES}")

    def _apply_lighting(self, mode: str, scene: T.Optional[rendering.Open3DScene] = None) -> None:
        """
        Apply lighting ``mode`` ('custom' uses the set_lighting() rig) to ``scene``.

        Args:
            mode:
                A preset name, or 'custom' to use the last set_lighting() rig.
            scene:
                Target Open3DScene; defaults to this renderer's scene.
        """
        if mode == "custom":
            if self._custom_spec is None:
                raise ValueError("lighting='custom' requires a prior set_lighting(...) call")
            spec = self._custom_spec
        else:
            spec = self._preset_spec(mode)
        self._apply_lighting_spec(spec, scene)

    def _apply_lighting_spec(self, spec: tuple, scene: T.Optional[rendering.Open3DScene] = None) -> None:
        """
        Clear all lights and rebuild the rig from ``spec`` on ``scene``.

        Args:
            spec:
                (lights, ibl_name, ibl_intensity) from _preset_spec / set_lighting.
            scene:
                Target Open3DScene; defaults to this renderer's scene. (show() passes
                the interactive viewer's scene so the preview matches.)
        """
        lights, ibl_name, ibl_intensity = spec
        scene = self._scene if scene is None else scene
        sc = scene.scene
        sc.enable_sun_light(False)  # we manage lights explicitly via add_*_light
        for name in self._light_names:
            sc.remove_light(name)
        self._light_names.clear()  # in-place: keep the list object shared with the cached renderer
        for i, spec_i in enumerate(lights):
            self._add_light(sc, f"lit_{i}", spec_i)
        if ibl_name is None or ibl_intensity <= 0.0:
            sc.enable_indirect_light(False)
        else:
            stem = _white_ibl_stem() if ibl_name == "white" else self._resolve_ibl_stem(ibl_name)
            sc.set_indirect_light(stem)  # loads <stem>_ibl.ktx + _skybox.ktx (both white)
            sc.enable_indirect_light(True)
            sc.set_indirect_light_intensity(float(ibl_intensity))

    def _resolve_ibl_stem(self, ibl_name: str) -> str:
        """
        Resolve an IBL name to a path stem (Open3D built-in name, or a path as-is).

        Args:
            ibl_name:
                Built-in environment name (e.g. "crossroads") or a `.ktx` path stem.

        Returns:
            Path stem to pass to ``set_indirect_light``.
        """
        builtin = os.path.join(os.path.dirname(o3d.__file__), "resources", ibl_name)
        return builtin if os.path.exists(builtin + "_ibl.ktx") else ibl_name

    def _add_light(self, sc: rendering.Scene, name: str, spec: LightSpec) -> None:
        """
        Add one analytic light to a scene from a light dict.

        Args:
            sc:
                The low-level ``rendering.Scene`` to add the light to.
            name:
                Unique light name (for later removal).
            spec:
                Light dict with a "type" of 'directional' | 'point' | 'spot' (see
                set_lighting for the per-type keys).
        """
        t = spec.get("type")
        color = np.asarray(spec.get("color", (1.0, 1.0, 1.0)), np.float32)  # (3,)
        intensity = float(spec.get("intensity", 1.0e5))
        cast = bool(spec.get("cast_shadows", False))
        if t == "directional":
            sc.add_directional_light(name, color, np.asarray(spec["direction"], np.float32), intensity, cast)
        elif t == "point":
            sc.add_point_light(
                name, color, np.asarray(spec["position"], np.float32), intensity, float(spec.get("falloff", 10.0)), cast
            )
        elif t == "spot":
            sc.add_spot_light(
                name,
                color,
                np.asarray(spec["position"], np.float32),  # (3,)
                np.asarray(spec["direction"], np.float32),  # (3,)
                intensity,
                float(spec.get("falloff", 10.0)),
                np.radians(float(spec.get("inner_cone_deg", 20.0))),
                np.radians(float(spec.get("outer_cone_deg", 30.0))),
                cast,
            )
        else:
            raise ValueError(f"unknown light type {t!r}; use 'directional' | 'point' | 'spot'")
        self._light_names.append(name)

    # ---- scene setup (once) -----------------------------------------------
    def set_scene(
        self,
        model: rendering.TriangleMeshModel,
        shading: str = "albedo",
        lighting: str = "studio",
        tone_mapping: str = "filmic",
        bg: T.Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    ) -> None:
        """
        Configure the scene once (appearance + geometry); call before render().

        Uploads the model to Filament, sets shading / lighting / tone-mapping /
        background, and builds the ray-cast mesh. Subsequent render() / render_multi()
        calls only move the camera, so re-rendering many views is ~10x cheaper than
        re-uploading the model each time. Re-call set_scene() to change any of these.

        Args:
            model:
                Scene model from ``o3d.io.read_triangle_model`` (Filament RGB; the
                ray-cast mesh for depth/normal/alpha is auto-derived from its sub-meshes).
            shading:
                'albedo' (flat texture, shader 'defaultUnlit', ignores lights) or
                'pbr' (Filament lit).
            lighting:
                Rig used when shading == 'pbr': 'sun' | 'studio' | 'outdoor' |
                'ambient' | 'custom' (uses set_lighting()). Ignored for 'albedo'.
            tone_mapping:
                Color tone-map: 'filmic' (default), 'linear', 'aces', 'aces_legacy',
                'reinhard', 'uchimura'. Output is 8-bit and sRGB-encoded even for
                'linear'; to recover linear radiance, sRGB-decode:
                    c = rgb / 255.0
                    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
            bg:
                (4,), Background color RGBA in [0, 1].
        """
        if shading not in ("albedo", "pbr"):
            raise ValueError(f"unknown shading {shading!r}; use 'albedo' | 'pbr'")
        tm = self._TONE_MAPPING.get(tone_mapping)
        if tm is None:
            raise ValueError(f"unknown tone_mapping {tone_mapping!r}; choose from {sorted(self._TONE_MAPPING)}")
        self._ensure_raycast_mesh(model)
        self._scene.clear_geometry()
        self._scene.set_background(list(bg))
        if shading == "pbr":
            self._apply_lighting(lighting)
        saved: T.Optional[T.List[str]] = None  # original shaders, restored after add_model
        if shading == "albedo":
            saved = [m.shader for m in model.materials]
            for m in model.materials:
                m.shader = "defaultUnlit"  # flat albedo, ignores lights
        self._scene.add_model("model", model)  # uploaded to Filament ONCE (the expensive step)
        if saved is not None:
            for m, s in zip(model.materials, saved):
                m.shader = s
        self._scene.view.set_color_grading(rendering.ColorGrading(rendering.ColorGrading.Quality.MEDIUM, tm))
        self._model, self._shading, self._lighting, self._bg = model, shading, lighting, tuple(bg)
        self._scene_ready = True

    # ---- rays (two camera parameterizations) ------------------------------
    def _rays_eye(self, eye: Vec3, center: Vec3, up: Vec3, vfov: float) -> tuple:
        """
        Per-pixel rays for a centered pinhole from eye / center / up + vertical fov.

        Args:
            eye:
                (3,), Camera position in world space.
            center:
                (3,), World point the camera looks at.
            up:
                (3,), World up direction.
            vfov:
                Vertical field of view, in degrees.

        Returns:
            (rays (h,w,6), dirs (h,w,3), fwd (3,)) -- world-space origins+unit dirs,
            unit dirs, and the unit camera forward axis.
        """
        eye_a = np.asarray(eye, np.float64)  # (3,)
        fwd = np.asarray(center, np.float64) - eye_a  # (3,)
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.asarray(up, np.float64))  # (3,)
        right /= np.linalg.norm(right)
        tup = np.cross(right, fwd)  # (3,) true up
        tan_v = np.tan(np.radians(vfov) / 2)
        tan_h = tan_v * (self.W / self.H)
        js, is_ = np.meshgrid(np.arange(self.H), np.arange(self.W), indexing="ij")  # (h, w), (h, w)
        ndc_x = (2 * (is_ + 0.5) / self.W - 1) * tan_h  # (h, w)
        ndc_y = (1 - 2 * (js + 0.5) / self.H) * tan_v  # (h, w)
        dirs = fwd + ndc_x[..., None] * right + ndc_y[..., None] * tup  # (h, w, 3)
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        origins = np.broadcast_to(eye_a.astype(np.float32), dirs.shape)  # (h, w, 3)
        rays = np.concatenate([origins, dirs], axis=-1).astype(np.float32)  # (h, w, 6)
        return rays, dirs, fwd

    def _rays_K(self, K: np.ndarray, Hc2w: np.ndarray) -> tuple:
        """
        Per-pixel rays from an intrinsic matrix + camera-to-world pose (OpenCV).

        Args:
            K:
                (3, 3), Pinhole intrinsics [[fx,0,cx],[0,fy,cy],[0,0,1]].
            Hc2w:
                (4, 4), Camera-to-world pose. OpenCV camera axes: +x right, +y down,
                +z forward (pixel (u,v) from top-left).

        Returns:
            (rays (h,w,6), dirs (h,w,3), fwd (3,)) -- world-space origins+unit dirs,
            unit dirs, and the unit camera forward (+z) axis in world.
        """
        R, tvec = Hc2w[:3, :3], Hc2w[:3, 3]  # (3,3), (3,)
        js, is_ = np.meshgrid(np.arange(self.H), np.arange(self.W), indexing="ij")  # (h, w), (h, w)
        dc = np.stack(
            [(is_ + 0.5 - K[0, 2]) / K[0, 0], (js + 0.5 - K[1, 2]) / K[1, 1], np.ones_like(is_, float)], -1
        )  # (h, w, 3) ray dirs in camera space
        dirs = dc @ R.T  # (h, w, 3) world-space dirs
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        origins = np.broadcast_to(tvec.astype(np.float32), dirs.shape)  # (h, w, 3)
        rays = np.concatenate([origins, dirs], axis=-1).astype(np.float32)  # (h, w, 6)
        return rays, dirs, R[:, 2]  # fwd = camera +z axis in world

    def _geom_from_rays(
        self, rays: np.ndarray, dirs: np.ndarray, fwd: np.ndarray, smooth_normals: bool
    ) -> T.Dict[str, np.ndarray]:
        """
        Ray-cast the registered mesh for metric depth, world normals and coverage.

        Works for any leading batch dims (single view (h,w,...) or batched (q,h,w,...)).

        Args:
            rays:
                (..., h, w, 6), Per-pixel [origin(3), unit dir(3)] in world space.
            dirs:
                (..., h, w, 3), Unit ray directions in world space.
            fwd:
                (..., 3) broadcastable to dirs, Unit camera forward axis(es) in world.
            smooth_normals:
                If True, interpolate per-vertex normals (smooth); else per-face normals.

        Returns:
            Dict with:
                depth:
                    (..., h, w), View-space z (metres); 0 where a ray misses.
                normal:
                    (..., h, w, 3), Unit world normals toward camera; 0 where a ray misses.
                alpha:
                    (..., h, w), Coverage mask in {0, 1}.
        """
        ans = self._rc.cast_rays(o3d.core.Tensor(rays))
        t = ans["t_hit"].numpy()  # (..., h, w) ray distance; inf = miss
        hit = np.isfinite(t)
        depth = np.where(hit, t * np.sum(dirs * fwd, axis=-1), 0.0).astype(np.float32)  # view-space z
        if smooth_normals:
            normal = plibs_render.interp_surface_normal_from_ray_tracing_results(
                mesh=self._mesh, raycast_results=ans
            ).astype(np.float32)  # (..., h, w, 3) smooth per-vertex
        else:
            normal = ans["primitive_normals"].numpy().astype(np.float32)  # (..., h, w, 3) per-face
        ln = np.linalg.norm(normal, axis=-1, keepdims=True)
        normal = np.where(ln > 1e-9, normal / np.clip(ln, 1e-9, None), 0.0)  # unit
        normal *= -np.sign(np.sum(normal * dirs, axis=-1, keepdims=True))  # orient toward camera
        normal[~hit] = 0.0
        return {"depth": depth, "normal": normal.astype(np.float32), "alpha": hit.astype(np.float32)}

    # ---- Filament camera setup --------------------------------------------
    def _set_cam_eye(self, eye: Vec3, center: Vec3, up: Vec3, vfov: float, near: float, far: float) -> None:
        """Point the Filament camera via eye / center / up + vertical fov."""
        if self.backend == "offscreen":
            self._r.setup_camera(
                float(vfov), np.asarray(center, np.float32), np.asarray(eye, np.float32), np.asarray(up, np.float32)
            )
        else:
            self._scene.camera.set_projection(
                float(vfov), self.W / self.H, float(near), float(far), rendering.Camera.FovType.Vertical
            )
            self._scene.camera.look_at(center, eye, up)  # look_at(center, eye, up)

    def _set_cam_K(self, K: np.ndarray, Hc2w: np.ndarray, near: float, far: float) -> None:
        """
        Point the Filament camera via intrinsics + camera-to-world pose (OpenCV).

        Offscreen uses ``setup_camera(PinholeCameraIntrinsic, extrinsic=inv(Hc2w))``;
        windowed builds the (possibly off-center) frustum from K and orients with
        look_at using the pose's forward / down axes.
        """
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        if self.backend == "offscreen":
            intr = o3d.camera.PinholeCameraIntrinsic(self.W, self.H, fx, fy, cx, cy)
            self._r.setup_camera(intr, np.linalg.inv(Hc2w))  # extrinsic = world -> cam
        else:
            n = float(near)
            left, right = -n * cx / fx, n * (self.W - cx) / fx
            top, bottom = n * cy / fy, -n * (self.H - cy) / fy
            self._scene.camera.set_projection(
                rendering.Camera.Projection.Perspective, left, right, bottom, top, n, float(far)
            )
            e, fwd, down = Hc2w[:3, 3], Hc2w[:3, 2], Hc2w[:3, 1]
            self._scene.camera.look_at(e + fwd, e, -down)  # up = -down reproduces the pose (incl. roll)

    def _render_view(self, set_camera: T.Callable[[], None]) -> np.ndarray:
        """
        Point the camera and read back one Filament color frame (scene already set).

        Args:
            set_camera:
                Callback that points the Filament camera for this view.

        Returns:
            (h, w, 3), uint8 RGB image (owns its data).
        """
        if not self._scene_ready:
            raise RuntimeError("call set_scene(model, ...) before rendering")
        set_camera()
        if self.backend == "offscreen":
            img = self._r.render_to_image()
        else:
            img = self._gui.Application.instance.render_to_image(self._scene, self.W, self.H)
        # Filament's 8-bit color buffer -> uint8; np.asarray is a *view* into the Image's
        # memory, hence .copy() to return an array that owns its data.
        rgb = np.asarray(img)  # (h, w, 3+) uint8
        assert rgb.dtype == np.uint8, f"expected uint8 color, got {rgb.dtype}"
        return rgb[..., :3].copy()  # (h, w, 3) uint8

    # ---- public API (render only; call set_scene first) -------------------
    def render(
        self,
        eye: Vec3,
        center: Vec3,
        up: Vec3,
        vfov: float = 60.0,
        near: float = 0.05,
        far: float = 50.0,
        smooth_normals: bool = False,
    ) -> T.Dict[str, np.ndarray]:
        """
        Render all four maps from one eye / center / up pose (after set_scene).

        Args:
            eye:
                (3,), Camera position in world space.
            center:
                (3,), World point the camera looks at.
            up:
                (3,), World up direction.
            vfov:
                Vertical field of view, in degrees.
            near:
                Near clip plane, in metres (windowed backend only).
            far:
                Far clip plane, in metres (windowed backend only).
            smooth_normals:
                If True, smooth per-vertex normals; else per-face normals (default).

        Returns:
            Dict with rgb (h, w, 3) uint8; depth (h, w); normal (h, w, 3); alpha (h, w).
        """
        rgb = self._render_view(lambda: self._set_cam_eye(eye, center, up, vfov, near, far))  # (h, w, 3)
        rays, dirs, fwd = self._rays_eye(eye, center, up, vfov)
        geom = self._geom_from_rays(rays, dirs, fwd, smooth_normals)  # depth/normal/alpha
        return {"rgb": rgb, **geom}

    def render_multi(
        self,
        H_c2w: np.ndarray,
        intrinsics: np.ndarray,
        near: float = 0.05,
        far: float = 50.0,
        smooth_normals: bool = False,
    ) -> T.Dict[str, np.ndarray]:
        """
        Render a batch of q views with per-view intrinsics (after set_scene).

        RGB is rendered per view (Filament); depth/normal/alpha are ray-cast in one
        batched call. All views share the fixed image size (W, H); differing fov /
        principal point come from each view's intrinsics.

        Args:
            H_c2w:
                (q, 4, 4) or (4, 4), Camera-to-world poses. OpenCV camera axes:
                +x right, +y down, +z forward (world->cam is its inverse).
            intrinsics:
                (q, 3, 3) or (3, 3), Per-view pinhole intrinsics
                [[fx,0,cx],[0,fy,cy],[0,0,1]]. A single (3,3) / (4,4) is broadcast.
            near:
                Near clip plane, in metres (windowed backend only).
            far:
                Far clip plane, in metres (windowed backend only).
            smooth_normals:
                If True, smooth per-vertex normals; else per-face normals (default).

        Returns:
            Dict with rgb (q, h, w, 3) uint8; depth (q, h, w); normal (q, h, w, 3);
            alpha (q, h, w).
        """
        if not self._scene_ready:
            raise RuntimeError("call set_scene(model, ...) before rendering")
        H = np.asarray(H_c2w, np.float64).reshape(-1, 4, 4)  # (q, 4, 4)
        K = np.asarray(intrinsics, np.float64).reshape(-1, 3, 3)  # (q, 3, 3)
        q = max(len(H), len(K))
        if len(H) == 1:
            H = np.broadcast_to(H, (q, 4, 4))
        if len(K) == 1:
            K = np.broadcast_to(K, (q, 3, 3))
        assert len(H) == len(K) == q, "H_c2w and intrinsics must have the same q"
        rgbs, all_rays, all_dirs, all_fwd = [], [], [], []
        for i in range(q):
            rgbs.append(self._render_view(lambda i=i: self._set_cam_K(K[i], H[i], near, far)))  # (h, w, 3)
            rays, dirs, fwd = self._rays_K(K[i], H[i])
            all_rays.append(rays)
            all_dirs.append(dirs)
            all_fwd.append(fwd)
        rays = np.stack(all_rays)  # (q, h, w, 6)
        dirs = np.stack(all_dirs)  # (q, h, w, 3)
        fwd = np.stack(all_fwd)[:, None, None, :]  # (q, 1, 1, 3) -> broadcasts over h, w
        geom = self._geom_from_rays(rays, dirs, fwd, smooth_normals)  # (q, h, w, ...)
        return {"rgb": np.stack(rgbs), **geom}  # rgb (q, h, w, 3)

    def show(
        self,
        eye: T.Optional[Vec3] = None,
        center: T.Optional[Vec3] = None,
        up: T.Optional[Vec3] = None,
        vfov: float = 60.0,
    ) -> None:
        """
        Open an interactive Filament window of the set scene (orbit / fly), then block.

        Uses ``o3d.visualization.draw`` (not the offscreen path) with the model /
        shading / lighting / background from the last set_scene(). Needs a display /
        GUI session; blocks until the window is closed.

        Args:
            eye:
                (3,), Initial camera position (list / tuple / ndarray). If eye /
                center / up are not all given, the camera auto-frames the model.
            center:
                (3,), Initial look-at point (optional).
            up:
                (3,), World up direction (optional).
            vfov:
                Vertical field of view, in degrees.
        """
        if not self._scene_ready:
            raise RuntimeError("call set_scene(model, ...) before show()")
        # If we started a virtual Xvfb display for offscreen rendering, there is no interactive
        # session -- draw() would just block on a window nobody can see or close. Skip it.
        if is_xvfb_launched():
            print(
                "show(): running on a virtual Xvfb display -- skipping the interactive window; "
                "use render() / render_multi() to save maps instead."
            )
            return
        model = self._model
        saved: T.Optional[T.List[str]] = None
        if self._shading == "albedo":
            saved = [m.shader for m in model.materials]
            for m in model.materials:
                m.shader = "defaultUnlit"
        spec = None
        if self._shading == "pbr":
            spec = self._custom_spec if self._lighting == "custom" else self._preset_spec(self._lighting)

        def on_init(vis):
            if spec is not None:
                self._apply_lighting_spec(spec, scene=vis.scene)

        o3d.visualization.draw(
            model,
            title="scene",
            eye=None if eye is None else np.asarray(eye, np.float32),  # (3,)
            lookat=None if center is None else np.asarray(center, np.float32),  # (3,)
            up=None if up is None else np.asarray(up, np.float32),  # (3,)
            field_of_view=float(vfov),
            bg_color=tuple(self._bg),
            show_skybox=False,
            on_init=on_init,
        )
        if saved is not None:
            for m, s in zip(model.materials, saved):
                m.shader = s
