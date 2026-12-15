#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Per-upload session state: conditioning images, raw outputs, alignment caches, session.json.

On-disk layout (``<session_root>/<session_id>/``)::

    input.png                 upload as received (EXIF-transposed)
    cond_full_rgba.png        straight RGB + mask as alpha, upload size (SAM3D / MDT input)
    cond_lito_rgba.png        LiTo crop, (r, r)                          (LiTo input, fit target)
    raw/<slot>.pt             baseline local gaussians (+ SAM3D pose), for re-alignment
    gs/<slot>__<mode>.pt      world-frame gs_dict after alignment, before normalization / rotation
    assets/<slot>__g<N>__<mode>__<normalize>.spz   what the viewer loads (N = the slot's generation)
    renders/<rNN[_name]>/<slot>_<name>.png   one folder per "Render current view"
    videos/<vNN[_name]>/<slot>_<name>.mp4    one folder per "Render 360 video"
    session.json              per-slot settings + a record (camera, frozen slot states, files) per render / video

Gaussians are kept on the CPU between requests; alignment moves them to the slot's GPU.
"""

import collections
from datetime import datetime
import glob
import json
import os
import threading
import typing as T
import uuid

import numpy as np
from PIL import Image

import torch

from compare_demo import alignment, figure, slots


class SlotState:
    """What one session knows about one slot.

    Attributes:
        family: `alignment.FAMILY_*`.
        params: resolved sampling params of the last generation.
        gen_time: seconds the last generation took.
        world: LiTo only, the world-frame gs_dict (CPU).
        raw: baselines only, `alignment.raw_to_cpu` output.
        aligned: mode -> (gs_dict (CPU), info), filled lazily.
        align_mode / normalize: what the viewer currently shows.
        rotation: manual rotation ``{yaw, pitch, roll}`` in degrees (applied client-side for display).
        manual_scale: manual uniform scale about the pivot (1 = as aligned / normalized).
        manual_translation: manual translation ``[x, y, z]`` in world units, applied last.
    """

    def __init__(self, family: str, align_mode: str, normalize: str):
        self.family = family
        self.params: T.Dict[str, T.Any] = {}
        self.gen_time: T.Optional[float] = None
        self.world: T.Optional[T.Dict[str, torch.Tensor]] = None
        self.raw: T.Optional[T.Dict[str, T.Any]] = None
        self.aligned: T.Dict[str, T.Tuple[T.Dict[str, torch.Tensor], T.Dict[str, T.Any]]] = {}
        self.align_mode = align_mode
        self.normalize = normalize
        self.rotation = dict(yaw=0.0, pitch=0.0, roll=0.0)
        self.manual_scale = 1.0
        self.manual_translation = [0.0, 0.0, 0.0]
        self.view: T.Dict[str, T.Any] = {}  # last `view_asset` result
        # Bumped by every generation and part of the SPZ name: a re-generate (new seed / steps) must
        # never be served the previous generation's file, from disk or from the browser cache.
        self.generation = 0

    @property
    def generated(self) -> bool:
        return self.world is not None or self.raw is not None


def _to_cpu(gs_dict: T.Dict[str, torch.Tensor]) -> T.Dict[str, torch.Tensor]:
    return {k: v.detach().float().cpu() for k, v in gs_dict.items()}


class CompareSession:
    """One upload, shared by every slot.

    Args:
        root:
            str, Session root directory.
        camera:
            alignment.CondCamera, The canonical conditioning camera (fit modes' target camera).
        input_image:
            PIL.Image, The upload as received (after EXIF transpose).
        cond_full_rgba:
            (h, w, 4rgba) uint8, straight RGB + mask as alpha.
        cond_lito_rgba:
            (r, r, 4rgba) [0, 1] float, straight RGB, the LiTo crop.
        preprocess:
            dict, Preprocessing settings + mask source, recorded in session.json.
        slot_table:
            dict of str -> CompareSlot, The loaded slots, for session.json.
    """

    def __init__(
        self,
        root: str,
        slot_table: T.Dict[str, slots.CompareSlot],
        camera: alignment.CondCamera,
        input_image: Image.Image,
        cond_full_rgba: np.ndarray,
        cond_lito_rgba: torch.Tensor,
        preprocess: T.Dict[str, T.Any],
    ):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id = f"{stamp}_{uuid.uuid4().hex[:8]}"
        self.dir = os.path.join(root, self.session_id)
        for sub in ("raw", "gs", "assets"):
            os.makedirs(os.path.join(self.dir, sub), exist_ok=True)
        self.camera = camera
        self.cond_full_rgba = cond_full_rgba  # (h, w, 4) uint8
        self.cond_lito_rgba = cond_lito_rgba  # (r, r, 4) float [0, 1]
        # The same crop at other LiTo checkpoints' resolutions, filled by fastapi_compare_demo.lito_input.
        self.cond_lito_rgba_by_px: T.Dict[int, torch.Tensor] = {}
        self.preprocess = preprocess
        self.created = stamp
        self.slot_states: T.Dict[str, SlotState] = {}
        self.renders: T.List[T.Dict[str, T.Any]] = []  # one record per "Render current view"
        self._next_render = 1
        self.videos: T.List[T.Dict[str, T.Any]] = []  # one record per "Render 360 video"
        self._next_video = 1
        self._slot_table = slot_table
        self._lock = threading.Lock()

        # Record-only images: generation uses the in-memory arrays and renders read gs/, so nothing
        # waits on these. Full-resolution PNG encoding took ~7 s for a 4096x2160 upload in-line.
        lito_uint8 = (cond_lito_rgba.numpy() * 255).round().astype(np.uint8)
        self._image_writer = threading.Thread(
            target=self._write_images,
            args=(input_image, cond_full_rgba, lito_uint8),
            daemon=True,
        )
        self._image_writer.start()

    def _write_images(self, input_image: Image.Image, full_rgba: np.ndarray, lito_rgba: np.ndarray) -> None:
        """Write the conditioning images; ``compress_level=1`` keeps a 4K PNG to a fraction of the default."""
        try:
            input_image.save(os.path.join(self.dir, "input.png"), compress_level=1)
            Image.fromarray(full_rgba).save(os.path.join(self.dir, "cond_full_rgba.png"), compress_level=1)
            Image.fromarray(lito_rgba).save(os.path.join(self.dir, "cond_lito_rgba.png"))
        except Exception as e:  # noqa: BLE001 - a record file must not take the session down
            print(f"[session {self.session_id}] could not write conditioning images: {e}")

    # ------------------------------------------------------------------ state

    def state(self, slot: slots.CompareSlot, normalize: str) -> SlotState:
        with self._lock:
            if slot.slot_id not in self.slot_states:
                self.slot_states[slot.slot_id] = SlotState(slot.family, slot.align_mode, normalize)
            return self.slot_states[slot.slot_id]

    def set_generation(self, slot: slots.CompareSlot, result: T.Dict[str, T.Any], normalize: str) -> SlotState:
        """Record a `slots.generate` result, dropping every cache of the previous generation."""
        state = self.state(slot, normalize)
        state.generation += 1
        for stale in glob.glob(os.path.join(self.dir, "assets", f"{slot.slot_id}__*.spz")):
            os.remove(stale)
        state.params = result["params"]
        state.gen_time = result["time"]
        state.aligned = {}
        state.view = {}
        state.rotation = dict(yaw=0.0, pitch=0.0, roll=0.0)
        state.manual_scale = 1.0
        state.manual_translation = [0.0, 0.0, 0.0]
        if slot.family == alignment.FAMILY_LITO:
            state.world = _to_cpu(result["gs_dict"])
            state.raw = None
        else:
            state.raw = result["raw"]
            state.world = None
            torch.save(result["raw"], os.path.join(self.dir, "raw", f"{slot.slot_id}.pt"))
        return state

    def clear_generation(self, slot: slots.CompareSlot) -> None:
        """Forget a slot's result after a failed generation, so neither the viewer nor ``/render``
        keeps showing the previous object as if it were the new one."""
        state = self.slot_states.get(slot.slot_id)
        if state is None:
            return
        state.world, state.raw, state.aligned, state.view, state.params = None, None, {}, {}, {}
        state.rotation = dict(yaw=0.0, pitch=0.0, roll=0.0)
        state.manual_scale = 1.0
        state.manual_translation = [0.0, 0.0, 0.0]
        self.write_json()

    # -------------------------------------------------------------- alignment

    def aligned(
        self,
        slot: slots.CompareSlot,
        mode: str,
    ) -> T.Tuple[T.Dict[str, torch.Tensor], T.Dict[str, T.Any]]:
        """World-frame gaussians of ``slot`` under alignment ``mode`` (cached), CPU."""
        state = self.slot_states.get(slot.slot_id)
        if state is None or not state.generated:
            raise KeyError(f"slot {slot.slot_id} has not generated for session {self.session_id}")
        if mode not in alignment.ALIGN_MODES[slot.family]:
            raise ValueError(f"{slot.family} has no align mode {mode!r}; one of {alignment.ALIGN_MODES[slot.family]}")
        if mode in state.aligned:
            gs_dict, info = state.aligned[mode]
            return gs_dict, dict(info, cached=True)  # `align_time` is the original solve's

        if slot.family == alignment.FAMILY_LITO and mode == "none":
            gs_dict, info = state.world, dict(align_mode=mode, align_time=0.0)
        elif slot.family == alignment.FAMILY_LITO:
            with slot.lock:
                gs_dict, info = alignment.fit_lito(state.world, self.camera, self.cond_lito_rgba, slot.device)
            gs_dict = _to_cpu(gs_dict)
        else:
            with slot.lock:
                gs_dict, info = alignment.align_raw(
                    family=slot.family,
                    raw_cpu=state.raw,
                    mode=mode,
                    camera=self.camera,
                    cond_rgba=self.cond_lito_rgba,
                    device=slot.device,
                )
            gs_dict = _to_cpu(gs_dict)
        torch.save(gs_dict, os.path.join(self.dir, "gs", f"{slot.slot_id}__{mode}.pt"))
        state.aligned[mode] = (gs_dict, info)
        return gs_dict, info

    def view_asset(self, slot: slots.CompareSlot, mode: str, normalize: str) -> T.Dict[str, T.Any]:
        """Aligned + normalized gaussians for the viewer, written as ``.spz`` (cached by name).

        Returns:
            ``{spz_url, align_mode, normalize, align_info, normalize_info, pivot, num_gaussians}``;
            ``pivot`` (3,) is the manual-rotation center in world coordinates.
        """
        assert normalize in alignment.NORMALIZE_MODES, f"{normalize=}"
        gs_dict, align_info = self.aligned(slot, mode)
        view_gs, norm_info = alignment.normalize_gs_dict(gs_dict, normalize)
        filename = f"{slot.slot_id}__g{self.slot_states[slot.slot_id].generation}__{mode}__{normalize}.spz"
        path = os.path.join(self.dir, "assets", filename)
        if not os.path.exists(path):
            alignment.to_plibs_gaussians(view_gs).save_spz(filename=path, antialiased=True)
        state = self.slot_states[slot.slot_id]
        state.align_mode, state.normalize = mode, normalize
        state.view = dict(
            spz_url=f"./sessions/{self.session_id}/assets/{filename}",
            spz_size_bytes=os.path.getsize(path),
            align_mode=mode,
            normalize=normalize,
            align_info=align_info,
            normalize_info=norm_info,
            pivot=alignment.pivot_of(view_gs),
            num_gaussians=int(view_gs["xyz_w"].shape[0]),
        )
        self.write_json()
        return state.view

    def set_rotation(
        self,
        slot_id: str,
        yaw: float,
        pitch: float,
        roll: float,
        scale: float = 1.0,
        translation: T.Sequence[float] = (0.0, 0.0, 0.0),
    ) -> T.Dict[str, T.Any]:
        """Store a slot's manual rotation (degrees), uniform scale and translation (see
        `alignment.ROTATION_CONVENTION`)."""
        state = self.slot_states.get(slot_id)
        if state is None or not state.generated:
            raise KeyError(f"slot {slot_id} has not generated for session {self.session_id}")
        if not float(scale) > 0:
            raise ValueError(f"manual scale must be > 0, got {scale}")
        state.rotation = dict(yaw=float(yaw), pitch=float(pitch), roll=float(roll))
        if len(translation) != 3:
            raise ValueError(f"manual translation needs 3 values, got {list(translation)}")
        state.manual_scale = float(scale)
        state.manual_translation = [float(x) for x in translation]
        self.write_json()
        return dict(state.rotation, scale=state.manual_scale, translation=state.manual_translation)

    # ---------------------------------------------------------------- renders

    def render_current_view(
        self,
        camera: T.Dict[str, T.Any],
        width: int,
        height: int,
        name: str = "",
        devices: T.Optional[T.Dict[str, torch.device]] = None,
    ) -> T.Dict[str, T.Any]:
        """Render every generated slot from ``camera`` as the panels show it now, and log the snapshot.

        The record (camera + each slot's frozen state + files) goes to session.json ``renders``, so
        `figure.rerender_session` can reproduce it later at another size.

        Args:
            camera:
                dict, `figure.snapshot_camera` output.
            width / height:
                int, Render size.
            name:
                str, Optional label, appended to the snapshot's folder name.
            devices:
                dict of slot_id -> device, Where each slot renders.

        Returns:
            The record: ``{render_id, name, folder, width, height, camera, slots, files}``.
        """
        with self._lock:
            slot_states = figure.slot_render_states(self.to_json())
            if not slot_states:
                raise ValueError("nothing to render: no slot has a result in this session yet")
            render_id = f"r{self._next_render:02d}"  # only a render that happens gets an id
            self._next_render += 1
        folder = render_id + (f"_{figure._slug(name)}" if name else "")
        files = figure.render_snapshot(
            session_dir=self.dir,
            camera=camera,
            slot_states=slot_states,
            width=width,
            height=height,
            out_rel_dir=os.path.join("renders", folder),
            devices=devices,
        )
        record = dict(
            render_id=render_id,
            name=name or render_id,
            folder=folder,
            width=int(width),
            height=int(height),
            camera=camera,
            slots=slot_states,
            files=files,
        )
        self.renders.append(record)
        self.write_json()
        return record

    def render_orbit_video(
        self,
        camera: T.Dict[str, T.Any],
        width: int,
        height: int,
        num_frames: int,
        fps: float,
        clockwise: bool = False,
        background: T.Sequence[int] = (255, 255, 255),
        name: str = "",
        devices: T.Optional[T.Dict[str, torch.device]] = None,
    ) -> T.Dict[str, T.Any]:
        """`render_current_view` for a 360 video: every generated slot along one orbit, logged in ``videos``.

        Args:
            camera:
                dict, `figure.snapshot_orbit` output (start camera + orbit center).
            num_frames / fps / clockwise / background:
                See `figure.render_orbit_video`.

        Returns:
            The record: ``{video_id, name, folder, width, height, num_frames, fps, clockwise, background,
            camera, slots, files}``.
        """
        with self._lock:
            slot_states = figure.slot_render_states(self.to_json())
            if not slot_states:
                raise ValueError("nothing to render: no slot has a result in this session yet")
            video_id = f"v{self._next_video:02d}"  # only a video that happens gets an id
            self._next_video += 1
        folder = video_id + (f"_{figure._slug(name)}" if name else "")
        background = [int(c) for c in background]
        files = figure.render_orbit_video(
            session_dir=self.dir,
            camera=camera,
            slot_states=slot_states,
            width=width,
            height=height,
            num_frames=num_frames,
            fps=fps,
            out_rel_dir=os.path.join("videos", folder),
            clockwise=clockwise,
            background=background,
            devices=devices,
        )
        record = dict(
            video_id=video_id,
            name=name or video_id,
            folder=folder,
            width=int(width),
            height=int(height),
            num_frames=int(num_frames),
            fps=float(fps),
            clockwise=bool(clockwise),
            background=background,
            camera=camera,
            slots=slot_states,
            files=files,
        )
        self.videos.append(record)
        self.write_json()
        return record

    # ------------------------------------------------------------------- json

    def to_json(self) -> T.Dict[str, T.Any]:
        slot_table = self._slot_table
        return dict(
            session_id=self.session_id,
            created=self.created,
            preprocess=self.preprocess,
            camera=self.camera.to_json(),
            rotation_convention=alignment.ROTATION_CONVENTION,
            slots={
                sid: dict(
                    **{k: v for k, v in slot_table[sid].to_json().items() if k not in ("align_modes",)},
                    params=st.params,
                    gen_time=st.gen_time,
                    view_align_mode=st.align_mode,
                    view_normalize=st.normalize,
                    rotation=st.rotation,
                    manual_scale=st.manual_scale,
                    manual_translation=st.manual_translation,
                    rotation_matrix=alignment.user_rotation_matrix(**st.rotation).tolist(),
                    view=st.view,
                    num_voxels=(st.raw or {}).get("num_voxels"),
                )
                for sid, st in self.slot_states.items()
                if sid in slot_table
            },
            renders=self.renders,
            videos=self.videos,
        )

    def write_json(self) -> None:
        """Rewrite session.json (atomically)."""
        with self._lock:
            payload = self.to_json()
            tmp = os.path.join(self.dir, "session.json.tmp")
            with open(tmp, "w") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp, os.path.join(self.dir, "session.json"))


class SessionStore:
    """In-memory sessions, most recent ``max_sessions`` kept (older ones stay on disk only).

    Args:
        root:
            str, Session root directory.
        slot_table:
            dict of str -> CompareSlot, The loaded slots (bound into every session's json).
        max_sessions:
            int, How many sessions keep their gaussians in RAM.
    """

    def __init__(self, root: str, slot_table: T.Dict[str, slots.CompareSlot], max_sessions: int = 8):
        self.root = root
        self.slot_table = slot_table
        self.max_sessions = max_sessions
        self._sessions: "collections.OrderedDict[str, CompareSession]" = collections.OrderedDict()
        self._lock = threading.Lock()
        os.makedirs(root, exist_ok=True)

    def create(self, **kwargs) -> CompareSession:
        session = CompareSession(root=self.root, slot_table=self.slot_table, **kwargs)
        session.write_json()
        with self._lock:
            self._sessions[session.session_id] = session
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
        return session

    def get(self, session_id: str) -> CompareSession:
        with self._lock:
            if session_id not in self._sessions:
                raise KeyError(f"unknown or expired session {session_id!r}; re-upload the image")
            self._sessions.move_to_end(session_id)
            return self._sessions[session_id]
