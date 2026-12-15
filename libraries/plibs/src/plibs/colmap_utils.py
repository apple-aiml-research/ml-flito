#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Ref: https://github.com/colmap/colmap/blob/e117f9c1ab2d60a8a9c40145d0ca86fb1e8583b6/scripts/python/read_write_model.py

# Copyright (c), ETH Zurich and UNC Chapel Hill.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
#     * Redistributions of source code must retain the above copyright
#       notice, this list of conditions and the following disclaimer.
#
#     * Redistributions in binary form must reproduce the above copyright
#       notice, this list of conditions and the following disclaimer in the
#       documentation and/or other materials provided with the distribution.
#
#     * Neither the name of ETH Zurich and UNC Chapel Hill nor the names of
#       its contributors may be used to endorse or promote products derived
#       from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""Read and write COLMAP sparse reconstruction models (cameras, images, points3D).

A COLMAP model lives in a folder holding three files — ``cameras{ext}``,
``images{ext}`` and ``points3D{ext}`` — in either binary (``.bin``) or text
(``.txt``) form. The top-level entry points are :func:`read_model` and
:func:`write_model`, which move a whole model to/from three id-keyed dicts
bundled in a :class:`ColmapModel`.

The data records are the namedtuples :class:`Camera`, :class:`Image` and
:class:`Point3D` (documented on each class). The conventions below match COLMAP
exactly and are the easy things to get wrong:

Conventions:
    Pose (``Image.qvec``, ``Image.tvec``):
        Encodes the **world-to-camera** rigid transform ``H_w2c``. With
        ``R = qvec2rotmat(qvec)``, a world point maps into the camera frame by
        ``x_cam = R @ x_world + tvec``. The camera center in world coordinates
        is ``C = -R.T @ tvec`` and the camera-to-world rotation is ``R.T`` — i.e.
        this is *not* ``H_c2w``.
    Quaternion order:
        ``qvec`` is a unit quaternion in scalar-first ``(qw, qx, qy, qz)`` order.
    Camera axes:
        OpenCV convention — ``+x`` right, ``+y`` down, ``+z`` forward (into the
        scene). Only points with positive depth project into the image.
    Pixel coordinates (``Image.xys``, ``Camera`` ``cx``/``cy``):
        Origin ``(0, 0)`` is the upper-left image corner and ``(width, height)``
        the lower-right corner, so the center of the top-left pixel is
        ``(0.5, 0.5)``.
    Normalized image coordinates (NIC), ``u_nic`` / ``v_nic``:
        The inverse-intrinsics image of a pixel — ``u_nic = (x_px - cx) / fx`` and
        ``v_nic = (y_px - cy) / fy`` — unitless (NOT pixels), with the optical axis at the
        origin and the image plane at ``z = 1``. Distinct from the pixel ``u`` / ``v``
        used elsewhere in plibs (which run ``0..w`` / ``0..h``). The distortion model maps
        ideal NIC to distorted NIC; see :func:`distort_nic`.

Identity vs. file lookup:
    ``camera_id`` and ``image_id`` are independent. ``image_id`` keys one photo;
    ``camera_id`` keys one intrinsic calibration, and many images may share a
    ``camera_id`` (``Image.camera_id`` is the link). To load the actual pixels,
    use ``Image.name`` (the on-disk filename / relative path), never the numeric
    ids: RGB at ``image_root/name`` and, by COLMAP's mask convention, mask at
    ``mask_root/{name}.png``.

Camera ``params`` layouts by model name (and parameter count):
    SIMPLE_PINHOLE (3):         f, cx, cy
    PINHOLE (4):                fx, fy, cx, cy
    SIMPLE_RADIAL (4):          f, cx, cy, k
    RADIAL (5):                 f, cx, cy, k1, k2
    OPENCV (8):                 fx, fy, cx, cy, k1, k2, p1, p2
    OPENCV_FISHEYE (8):         fx, fy, cx, cy, k1, k2, k3, k4
    FULL_OPENCV (12):           fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6
    FOV (5):                    fx, fy, cx, cy, omega
    SIMPLE_RADIAL_FISHEYE (4):  f, cx, cy, k
    RADIAL_FISHEYE (5):         f, cx, cy, k1, k2
    THIN_PRISM_FISHEYE (12):    fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1
    RAD_TAN_THIN_PRISM_FISHEYE (16): fx, fy, cx, cy, k0, k1, k2, k3, k4, k5, p0, p1, s0, s1, s2, s3
                                (a.k.a. "FISHEYE624"; tangential + thin-prism act after radial)

    Note that the extra parameters for distortion (k, k1, k2, p1, p2)
    are in normalized image coordinate and are not affected by
    resizing or cropping of image.

Notes:
    The distortion_params tell us how a ray from
    the outside of the camera would be bent
    when passing through the lens and
    landing on the pixel array. so to
    undistort an image, we mimic the rays
    from outside to inside that will hit the
    pixel centers of a pinhole camera.
    since we form an image, we just need the
    irradiance, and we have that
    information in the distorted image, so
    we bend the rays and read from the
    values from the distorted image.    For
    generate_camera_ray to work, you have a
    pixel array, each shoot a ray toward the
    pinhole, landed on uv1 (nic). Currently
    it is the same as perfect pinhole. Then
    when passing through the lens, the ray
    is distorted. but since
    distortion_params only tells us
    outside->inside bend, we need to solve
    for its inverse with Gauss-Newton.
"""

import argparse
import collections
import os
import struct
import typing as T
import warnings

import numpy as np

import torch

from plibs import linalg_utils
from plibs.utils import uv_sampling

CameraModel = collections.namedtuple("CameraModel", ["model_id", "model_name", "num_params"])
Camera = collections.namedtuple("Camera", ["id", "model", "width", "height", "params"])
BaseImage = collections.namedtuple("Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"])
Point3D = collections.namedtuple("Point3D", ["id", "xyz", "rgb", "error", "image_ids", "point2D_idxs"])

CameraModel.__doc__ = """A COLMAP camera-model descriptor (a static table entry, not a per-camera record).

Fields:
    model_id (int): Numeric id used in the binary format.
    model_name (str): Human-readable name, e.g. ``"PINHOLE"``.
    num_params (int): Number of intrinsic parameters this model expects.
"""

Camera.__doc__ = """A single physical camera and its intrinsics.

Fields:
    id (int): Unique camera id; referenced by ``Image.camera_id``. Several images
        may share one camera id (shared intrinsics); independent of ``image_id``.
    model (str): Camera-model name (see the module docstring for ``params`` layouts).
    width (int): Image width in pixels.
    height (int): Image height in pixels.
    params (np.ndarray): ``(num_params,)`` float64 intrinsics whose layout depends
        on ``model``. ``cx, cy`` (when present) are the principal point in pixels.
"""

Point3D.__doc__ = """A single triangulated 3D point and its observation track.

Fields:
    id (int): Unique 3D point id.
    xyz (np.ndarray): ``(3,)`` float64 position in world coordinates.
    rgb (np.ndarray): ``(3,)`` uint8-range color in ``[0, 255]``.
    error (float): Mean reprojection error in pixels.
    image_ids (np.ndarray): ``(track_length,)`` int64 ids of images observing this point.
    point2D_idxs (np.ndarray): ``(track_length,)`` int64, index-aligned with
        ``image_ids``; each value indexes into that image's ``xys`` / ``point3D_ids``.
        Thus ``images[image_ids[k]].xys[point2D_idxs[k]]`` is the k-th 2D observation
        of this point.
"""


class Image(BaseImage):
    """A single registered image: its world-to-camera pose and 2D keypoints.

    Fields:
        id (int): Unique image id (one per photo). Independent of ``camera_id``.
        qvec (np.ndarray): ``(4,)`` float64 unit quaternion in ``(qw, qx, qy, qz)``
            order — the rotation of the world-to-camera transform (see the module
            docstring). Convert to a 3x3 matrix with :meth:`qvec2rotmat`.
        tvec (np.ndarray): ``(3,)`` float64 translation of the world-to-camera transform.
        camera_id (int): Key into the ``cameras`` dict for this image's intrinsics.
        name (str): On-disk image filename / relative path, exactly as registered in
            COLMAP (e.g. ``"frame_0001.png"`` or ``"cam0/frame_0001.png"``). This —
            not ``id`` or ``camera_id`` — is how you locate the RGB file
            (``image_root/name``) and, by COLMAP's mask convention, the mask
            (``mask_root/{name}.png``).
        xys (np.ndarray): ``(num_points2D, 2)`` float64 keypoint locations in pixels.
        point3D_ids (np.ndarray): ``(num_points2D,)`` int64; for each keypoint, the
            corresponding ``Point3D.id`` or ``-1`` if none. Index-aligned with ``xys``.
    """

    def qvec2rotmat(self) -> np.ndarray:
        """Return the ``(3, 3)`` world-to-camera rotation matrix for this image's ``qvec``."""
        return qvec2rotmat(self.qvec)


class ColmapModel(T.TypedDict):
    """A full COLMAP sparse model, returned by :func:`read_model` / :func:`write_model`.

    Keys:
        cameras (dict[int, Camera]): Maps ``camera_id`` -> :class:`Camera`.
        images (dict[int, Image]): Maps ``image_id`` -> :class:`Image`.
        points3D (dict[int, Point3D]): Maps ``point3D_id`` -> :class:`Point3D`.
    """

    cameras: T.Dict[int, Camera]
    images: T.Dict[int, Image]
    points3D: T.Dict[int, Point3D]


class UndistortUvMap(T.TypedDict):
    """Per-pixel undistortion map.

    :func:`compute_undistort_uv_map` (COLMAP, single camera) returns the unbatched
    ``(h, w, …)`` form below as ``torch.Tensor``; :func:`compute_undistort_uv_map_from_intrinsics`
    returns the batched ``(b, *, …)`` form (shaped by the probes) in the inferred backend (torch or numpy).

    Keys:
        uv: ``(h, w, 2)`` (COLMAP wrapper) / ``(b, *, 2)`` (batched core) float, indexed by the probe
            grid in the undistorted (pinhole) frame — ``(b, height_px, width_px, 2)`` for the default
            pixel grid. ``uv[..., :]`` is the source (distorted) image pixel ``(u_px, v_px)`` to
            sample from (``u_px`` = column/x, ``v_px`` = row/y; origin top-left, centers at
            ``*.5``). Pixels, not NIC; NOT clamped (out-of-source entries fall outside
            ``[0, w] x [0, h]``).
        valid_mask: ``(h, w)`` / ``(b, *)`` bool, True where ``uv`` lands inside the source.
    """

    uv: T.Union[np.ndarray, torch.Tensor]
    valid_mask: T.Union[np.ndarray, torch.Tensor]


class UndistortedImage(T.TypedDict):
    """Result of :func:`undistort_to_pinhole` (unbatched) / :func:`undistort_to_pinhole_from_intrinsics` (batched).

    Keys:
        image: undistorted image(s), same backend / shape / dtype as the input
            (``(h, w[, c])`` for the COLMAP wrapper, ``(b, h, w[, c])`` for the batched core).
        valid_mask: ``(h, w)`` / ``(b, h, w)`` bool coverage mask, same backend as the input.
    """

    image: T.Union[np.ndarray, torch.Tensor]
    valid_mask: T.Union[np.ndarray, torch.Tensor]


if T.TYPE_CHECKING:
    from plibs.structures import Camera as PlibsCamera


class PlibsCameraResult(T.TypedDict):
    """Result of :func:`read_as_plibs_camera`.

    Keys:
        camera (plibs.structures.Camera): batch-shape ``(1, q)`` plibs camera.
        image_ids (list[int]): length ``q``, ascending COLMAP image ids.
        image_filenames (list[str]): length ``q``, ``Image.name`` per view.
        colmap_cameras (list[Camera]): length ``q``, the raw COLMAP camera per view.
        points2d_uv: per-view ``(m_i, 2)`` keypoints, or ``None``.
        points2d_point3D_ids: per-view ``(m_i,)`` point3D ids, or ``None``.
        points3D: ``{"xyz", "rgb", "ids"}`` arrays, or ``None``.
        H_b2w (np.ndarray): ``(4, 4)`` float64 transform from the original ("b") world frame
            to the returned world frame (``x_w = H_b2w @ x_b``); identity for ``"raw"``.
    """

    camera: "PlibsCamera"
    image_ids: T.List[int]
    image_filenames: T.List[str]
    colmap_cameras: T.List[Camera]
    points2d_uv: T.Optional[T.List[np.ndarray]]
    points2d_point3D_ids: T.Optional[T.List[np.ndarray]]
    points3D: T.Optional[dict]
    H_b2w: np.ndarray


CAMERA_MODELS = {
    CameraModel(model_id=0, model_name="SIMPLE_PINHOLE", num_params=3),
    CameraModel(model_id=1, model_name="PINHOLE", num_params=4),
    CameraModel(model_id=2, model_name="SIMPLE_RADIAL", num_params=4),
    CameraModel(model_id=3, model_name="RADIAL", num_params=5),
    CameraModel(model_id=4, model_name="OPENCV", num_params=8),
    CameraModel(model_id=5, model_name="OPENCV_FISHEYE", num_params=8),
    CameraModel(model_id=6, model_name="FULL_OPENCV", num_params=12),
    CameraModel(model_id=7, model_name="FOV", num_params=5),
    CameraModel(model_id=8, model_name="SIMPLE_RADIAL_FISHEYE", num_params=4),
    CameraModel(model_id=9, model_name="RADIAL_FISHEYE", num_params=5),
    CameraModel(model_id=10, model_name="THIN_PRISM_FISHEYE", num_params=12),
    CameraModel(model_id=11, model_name="RAD_TAN_THIN_PRISM_FISHEYE", num_params=16),
}
CAMERA_MODEL_IDS = dict([(camera_model.model_id, camera_model) for camera_model in CAMERA_MODELS])
CAMERA_MODEL_NAMES = dict([(camera_model.model_name, camera_model) for camera_model in CAMERA_MODELS])


def read_next_bytes(
    fid: T.BinaryIO,
    num_bytes: int,
    format_char_sequence: str,
    endian_character: str = "<",
) -> T.Tuple:
    """Read and unpack the next bytes from a binary file.

    Args:
        fid: Open binary file handle to read from.
        num_bytes: Number of bytes to read; a sum of {2, 4, 8}, e.g. 2, 6, 16, 30.
        format_char_sequence: ``struct`` format chars from {c, e, f, d, h, H, i, I, l, L, q, Q}.
        endian_character: Byte order, any of {@, =, <, >, !}.

    Returns:
        Tuple of the read and unpacked values.
    """
    data = fid.read(num_bytes)
    return struct.unpack(endian_character + format_char_sequence, data)


def write_next_bytes(
    fid: T.BinaryIO,
    data: T.Any,
    format_char_sequence: str,
    endian_character: str = "<",
) -> None:
    """Pack and write the given values to a binary file.

    Args:
        fid: Open binary file handle to write to.
        data: Value(s) to write; multiple values must be wrapped in a list or tuple.
        format_char_sequence: ``struct`` format chars from {c, e, f, d, h, H, i, I, l, L, q, Q};
            must have the same length as ``data`` when ``data`` is a list/tuple.
        endian_character: Byte order, any of {@, =, <, >, !}.
    """
    if isinstance(data, (list, tuple)):
        bytes = struct.pack(endian_character + format_char_sequence, *data)
    else:
        bytes = struct.pack(endian_character + format_char_sequence, data)
    fid.write(bytes)


def read_cameras_text(path: str) -> T.Dict[int, Camera]:
    """Read cameras from a COLMAP ``cameras.txt`` file.

    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::WriteCamerasText(const std::string& path)
        void Reconstruction::ReadCamerasText(const std::string& path)

    Args:
        path: Path to the ``cameras.txt`` file.

    Returns:
        Maps ``camera_id`` -> :class:`Camera`.
    """
    cameras = {}
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                elems = line.split()
                camera_id = int(elems[0])
                model = elems[1]
                width = int(elems[2])
                height = int(elems[3])
                params = np.array(tuple(map(float, elems[4:])))
                cameras[camera_id] = Camera(
                    id=camera_id,
                    model=model,
                    width=width,
                    height=height,
                    params=params,
                )
    return cameras


def read_cameras_binary(path_to_model_file: str) -> T.Dict[int, Camera]:
    """Read cameras from a COLMAP ``cameras.bin`` file.

    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::WriteCamerasBinary(const std::string& path)
        void Reconstruction::ReadCamerasBinary(const std::string& path)

    Args:
        path_to_model_file: Path to the ``cameras.bin`` file.

    Returns:
        Maps ``camera_id`` -> :class:`Camera`.
    """
    cameras = {}
    with open(path_to_model_file, "rb") as fid:
        num_cameras = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_cameras):
            camera_properties = read_next_bytes(fid, num_bytes=24, format_char_sequence="iiQQ")
            camera_id = camera_properties[0]
            model_id = camera_properties[1]
            model_name = CAMERA_MODEL_IDS[camera_properties[1]].model_name
            width = camera_properties[2]
            height = camera_properties[3]
            num_params = CAMERA_MODEL_IDS[model_id].num_params
            params = read_next_bytes(
                fid,
                num_bytes=8 * num_params,
                format_char_sequence="d" * num_params,
            )
            cameras[camera_id] = Camera(
                id=camera_id,
                model=model_name,
                width=width,
                height=height,
                params=np.array(params),
            )
        assert len(cameras) == num_cameras
    return cameras


def write_cameras_text(cameras: T.Dict[int, Camera], path: str) -> None:
    """Write cameras to a COLMAP ``cameras.txt`` file.

    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::WriteCamerasText(const std::string& path)
        void Reconstruction::ReadCamerasText(const std::string& path)

    Args:
        cameras: Maps ``camera_id`` -> :class:`Camera`.
        path: Output path for the ``cameras.txt`` file.
    """
    HEADER = (
        "# Camera list with one line of data per camera:\n"
        + "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        + "# Number of cameras: {}\n".format(len(cameras))
    )
    with open(path, "w") as fid:
        fid.write(HEADER)
        for _, cam in cameras.items():
            to_write = [cam.id, cam.model, cam.width, cam.height, *cam.params]
            line = " ".join([str(elem) for elem in to_write])
            fid.write(line + "\n")


def write_cameras_binary(cameras: T.Dict[int, Camera], path_to_model_file: str) -> T.Dict[int, Camera]:
    """Write cameras to a COLMAP ``cameras.bin`` file.

    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::WriteCamerasBinary(const std::string& path)
        void Reconstruction::ReadCamerasBinary(const std::string& path)

    Args:
        cameras: Maps ``camera_id`` -> :class:`Camera`.
        path_to_model_file: Output path for the ``cameras.bin`` file.

    Returns:
        The ``cameras`` dict, unchanged.
    """
    with open(path_to_model_file, "wb") as fid:
        write_next_bytes(fid, len(cameras), "Q")
        for _, cam in cameras.items():
            model_id = CAMERA_MODEL_NAMES[cam.model].model_id
            camera_properties = [cam.id, model_id, cam.width, cam.height]
            write_next_bytes(fid, camera_properties, "iiQQ")
            for p in cam.params:
                write_next_bytes(fid, float(p), "d")
    return cameras


def read_images_text(path: str) -> T.Dict[int, Image]:
    """Read images (poses + 2D keypoints) from a COLMAP ``images.txt`` file.

    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::ReadImagesText(const std::string& path)
        void Reconstruction::WriteImagesText(const std::string& path)

    Args:
        path: Path to the ``images.txt`` file.

    Returns:
        Maps ``image_id`` -> :class:`Image`.
    """
    images = {}
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                elems = line.split()
                image_id = int(elems[0])
                qvec = np.array(tuple(map(float, elems[1:5])))
                tvec = np.array(tuple(map(float, elems[5:8])))
                camera_id = int(elems[8])
                image_name = elems[9]
                elems = fid.readline().split()
                xys = np.column_stack(
                    [
                        tuple(map(float, elems[0::3])),
                        tuple(map(float, elems[1::3])),
                    ]
                )
                point3D_ids = np.array(tuple(map(int, elems[2::3])))
                images[image_id] = Image(
                    id=image_id,
                    qvec=qvec,
                    tvec=tvec,
                    camera_id=camera_id,
                    name=image_name,
                    xys=xys,
                    point3D_ids=point3D_ids,
                )
    return images


def read_images_binary(path_to_model_file: str) -> T.Dict[int, Image]:
    """Read images (poses + 2D keypoints) from a COLMAP ``images.bin`` file.

    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::ReadImagesBinary(const std::string& path)
        void Reconstruction::WriteImagesBinary(const std::string& path)

    Args:
        path_to_model_file: Path to the ``images.bin`` file.

    Returns:
        Maps ``image_id`` -> :class:`Image`.
    """
    images = {}
    with open(path_to_model_file, "rb") as fid:
        num_reg_images = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_reg_images):
            binary_image_properties = read_next_bytes(fid, num_bytes=64, format_char_sequence="idddddddi")
            image_id = binary_image_properties[0]
            qvec = np.array(binary_image_properties[1:5])
            tvec = np.array(binary_image_properties[5:8])
            camera_id = binary_image_properties[8]
            binary_image_name = b""
            current_char = read_next_bytes(fid, 1, "c")[0]
            while current_char != b"\x00":  # look for the ASCII 0 entry
                binary_image_name += current_char
                current_char = read_next_bytes(fid, 1, "c")[0]
            image_name = binary_image_name.decode("utf-8")
            num_points2D = read_next_bytes(fid, num_bytes=8, format_char_sequence="Q")[0]
            x_y_id_s = read_next_bytes(
                fid,
                num_bytes=24 * num_points2D,
                format_char_sequence="ddq" * num_points2D,
            )
            xys = np.column_stack(
                [
                    tuple(map(float, x_y_id_s[0::3])),
                    tuple(map(float, x_y_id_s[1::3])),
                ]
            )
            point3D_ids = np.array(tuple(map(int, x_y_id_s[2::3])))
            images[image_id] = Image(
                id=image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera_id,
                name=image_name,
                xys=xys,
                point3D_ids=point3D_ids,
            )
    return images


def write_images_text(images: T.Dict[int, Image], path: str) -> None:
    """Write images (poses + 2D keypoints) to a COLMAP ``images.txt`` file.

    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::ReadImagesText(const std::string& path)
        void Reconstruction::WriteImagesText(const std::string& path)

    Args:
        images: Maps ``image_id`` -> :class:`Image`.
        path: Output path for the ``images.txt`` file.
    """
    if len(images) == 0:
        mean_observations = 0
    else:
        mean_observations = sum((len(img.point3D_ids) for _, img in images.items())) / len(images)
    HEADER = (
        "# Image list with two lines of data per image:\n"
        + "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
        + "#   POINTS2D[] as (X, Y, POINT3D_ID)\n"
        + "# Number of images: {}, mean observations per image: {}\n".format(len(images), mean_observations)
    )

    with open(path, "w") as fid:
        fid.write(HEADER)
        for _, img in images.items():
            image_header = [
                img.id,
                *img.qvec,
                *img.tvec,
                img.camera_id,
                img.name,
            ]
            first_line = " ".join(map(str, image_header))
            fid.write(first_line + "\n")

            points_strings = []
            for xy, point3D_id in zip(img.xys, img.point3D_ids):
                points_strings.append(" ".join(map(str, [*xy, point3D_id])))
            fid.write(" ".join(points_strings) + "\n")


def write_images_binary(images: T.Dict[int, Image], path_to_model_file: str) -> None:
    """Write images (poses + 2D keypoints) to a COLMAP ``images.bin`` file.

    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::ReadImagesBinary(const std::string& path)
        void Reconstruction::WriteImagesBinary(const std::string& path)

    Args:
        images: Maps ``image_id`` -> :class:`Image`.
        path_to_model_file: Output path for the ``images.bin`` file.
    """
    with open(path_to_model_file, "wb") as fid:
        write_next_bytes(fid, len(images), "Q")
        for _, img in images.items():
            write_next_bytes(fid, img.id, "i")
            write_next_bytes(fid, img.qvec.tolist(), "dddd")
            write_next_bytes(fid, img.tvec.tolist(), "ddd")
            write_next_bytes(fid, img.camera_id, "i")
            for char in img.name:
                write_next_bytes(fid, char.encode("utf-8"), "c")
            write_next_bytes(fid, b"\x00", "c")
            write_next_bytes(fid, len(img.point3D_ids), "Q")
            for xy, p3d_id in zip(img.xys, img.point3D_ids):
                write_next_bytes(fid, [*xy, p3d_id], "ddq")


def read_points3D_text(path: str) -> T.Dict[int, Point3D]:
    """Read 3D points (and their tracks) from a COLMAP ``points3D.txt`` file.

    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::ReadPoints3DText(const std::string& path)
        void Reconstruction::WritePoints3DText(const std::string& path)

    Args:
        path: Path to the ``points3D.txt`` file.

    Returns:
        Maps ``point3D_id`` -> :class:`Point3D`.
    """
    points3D = {}
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if len(line) > 0 and line[0] != "#":
                elems = line.split()
                point3D_id = int(elems[0])
                xyz = np.array(tuple(map(float, elems[1:4])))
                rgb = np.array(tuple(map(int, elems[4:7])))
                error = float(elems[7])
                image_ids = np.array(tuple(map(int, elems[8::2])))
                point2D_idxs = np.array(tuple(map(int, elems[9::2])))
                points3D[point3D_id] = Point3D(
                    id=point3D_id,
                    xyz=xyz,
                    rgb=rgb,
                    error=error,
                    image_ids=image_ids,
                    point2D_idxs=point2D_idxs,
                )
    return points3D


def read_points3D_binary(path_to_model_file: str) -> T.Dict[int, Point3D]:
    """Read 3D points (and their tracks) from a COLMAP ``points3D.bin`` file.

    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::ReadPoints3DBinary(const std::string& path)
        void Reconstruction::WritePoints3DBinary(const std::string& path)

    Args:
        path_to_model_file: Path to the ``points3D.bin`` file.

    Returns:
        Maps ``point3D_id`` -> :class:`Point3D`.
    """
    points3D = {}
    with open(path_to_model_file, "rb") as fid:
        num_points = read_next_bytes(fid, 8, "Q")[0]
        for _ in range(num_points):
            binary_point_line_properties = read_next_bytes(fid, num_bytes=43, format_char_sequence="QdddBBBd")
            point3D_id = binary_point_line_properties[0]
            xyz = np.array(binary_point_line_properties[1:4])
            rgb = np.array(binary_point_line_properties[4:7])
            error = np.array(binary_point_line_properties[7])
            track_length = read_next_bytes(fid, num_bytes=8, format_char_sequence="Q")[0]
            track_elems = read_next_bytes(
                fid,
                num_bytes=8 * track_length,
                format_char_sequence="ii" * track_length,
            )
            image_ids = np.array(tuple(map(int, track_elems[0::2])))
            point2D_idxs = np.array(tuple(map(int, track_elems[1::2])))
            points3D[point3D_id] = Point3D(
                id=point3D_id,
                xyz=xyz,
                rgb=rgb,
                error=error,
                image_ids=image_ids,
                point2D_idxs=point2D_idxs,
            )
    return points3D


def write_points3D_text(points3D: T.Dict[int, Point3D], path: str) -> None:
    """Write 3D points (and their tracks) to a COLMAP ``points3D.txt`` file.

    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::ReadPoints3DText(const std::string& path)
        void Reconstruction::WritePoints3DText(const std::string& path)

    Args:
        points3D: Maps ``point3D_id`` -> :class:`Point3D`.
        path: Output path for the ``points3D.txt`` file.
    """
    if len(points3D) == 0:
        mean_track_length = 0
    else:
        mean_track_length = sum((len(pt.image_ids) for _, pt in points3D.items())) / len(points3D)
    HEADER = (
        "# 3D point list with one line of data per point:\n"
        + "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        + "# Number of points: {}, mean track length: {}\n".format(len(points3D), mean_track_length)
    )

    with open(path, "w") as fid:
        fid.write(HEADER)
        for _, pt in points3D.items():
            point_header = [pt.id, *pt.xyz, *pt.rgb, pt.error]
            fid.write(" ".join(map(str, point_header)) + " ")
            track_strings = []
            for image_id, point2D in zip(pt.image_ids, pt.point2D_idxs):
                track_strings.append(" ".join(map(str, [image_id, point2D])))
            fid.write(" ".join(track_strings) + "\n")


def write_points3D_binary(points3D: T.Dict[int, Point3D], path_to_model_file: str) -> None:
    """Write 3D points (and their tracks) to a COLMAP ``points3D.bin`` file.

    see: src/colmap/scene/reconstruction.cc
        void Reconstruction::ReadPoints3DBinary(const std::string& path)
        void Reconstruction::WritePoints3DBinary(const std::string& path)

    Args:
        points3D: Maps ``point3D_id`` -> :class:`Point3D`.
        path_to_model_file: Output path for the ``points3D.bin`` file.
    """
    with open(path_to_model_file, "wb") as fid:
        write_next_bytes(fid, len(points3D), "Q")
        for _, pt in points3D.items():
            write_next_bytes(fid, pt.id, "Q")
            write_next_bytes(fid, pt.xyz.tolist(), "ddd")
            write_next_bytes(fid, pt.rgb.tolist(), "BBB")
            write_next_bytes(fid, pt.error, "d")
            track_length = pt.image_ids.shape[0]
            write_next_bytes(fid, track_length, "Q")
            for image_id, point2D_id in zip(pt.image_ids, pt.point2D_idxs):
                write_next_bytes(fid, [image_id, point2D_id], "ii")


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert a quaternion to a rotation matrix.

    Args:
        qvec: ``(4,)`` unit quaternion in ``(qw, qx, qy, qz)`` order.

    Returns:
        ``(3, 3)`` rotation matrix (world-to-camera, per COLMAP's pose convention).
    """
    return np.array(
        [
            [
                1 - 2 * qvec[2] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
                2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2],
            ],
            [
                2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[3] ** 2,
                2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1],
            ],
            [
                2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
                2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
                1 - 2 * qvec[1] ** 2 - 2 * qvec[2] ** 2,
            ],
        ]
    )


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to a quaternion.

    Args:
        R: ``(3, 3)`` rotation matrix.

    Returns:
        ``(4,)`` unit quaternion in ``(qw, qx, qy, qz)`` order (with ``qw >= 0``).
    """
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = (
        np.array(
            [
                [Rxx - Ryy - Rzz, 0, 0, 0],
                [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
                [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
                [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
            ]
        )
        / 3.0
    )
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def detect_model_format(path: str, ext: str) -> bool:
    """Check whether a folder contains a COLMAP model with the given extension.

    Args:
        path: Directory expected to hold the model files.
        ext: File extension to test, e.g. ``".bin"`` or ``".txt"``.

    Returns:
        True iff ``cameras{ext}``, ``images{ext}`` and ``points3D{ext}`` all exist.
    """
    if (
        os.path.isfile(os.path.join(path, "cameras" + ext))
        and os.path.isfile(os.path.join(path, "images" + ext))
        and os.path.isfile(os.path.join(path, "points3D" + ext))
    ):
        # print("Detected model format: '" + ext + "'")
        return True

    return False


def read_model(path: str, ext: str = "") -> ColmapModel:
    """Read a COLMAP sparse model (cameras, images, points3D) from a folder.

    Args:
        path:
            Directory containing ``cameras{ext}``, ``images{ext}`` and
            ``points3D{ext}``.
        ext:
            File format. One of ``".bin"``, ``".txt"``, or ``""`` to auto-detect
            (tries ``.bin`` first, then ``.txt``).

    Returns:
        A :class:`ColmapModel` dict with keys:
            - ``"cameras"`` (dict[int, Camera]): keyed by ``camera_id``.
            - ``"images"`` (dict[int, Image]): keyed by ``image_id``.
            - ``"points3D"`` (dict[int, Point3D]): keyed by ``point3D_id``.
        See :class:`Camera`, :class:`Image`, :class:`Point3D` and the module
        docstring for the fields, shapes and coordinate conventions of each value.

    Raises:
        ValueError: If ``ext == ""`` and neither a ``.bin`` nor ``.txt`` model is
            found in ``path``.
    """
    # try to detect the extension automatically
    if ext == "":
        if detect_model_format(path, ".bin"):
            ext = ".bin"
        elif detect_model_format(path, ".txt"):
            ext = ".txt"
        else:
            raise ValueError(f"Could not detect a COLMAP model in '{path}'; provide ext='.bin' or '.txt'.")

    if ext == ".txt":
        cameras = read_cameras_text(os.path.join(path, "cameras" + ext))
        images = read_images_text(os.path.join(path, "images" + ext))
        points3D = read_points3D_text(os.path.join(path, "points3D") + ext)
    else:
        cameras = read_cameras_binary(os.path.join(path, "cameras" + ext))
        images = read_images_binary(os.path.join(path, "images" + ext))
        points3D = read_points3D_binary(os.path.join(path, "points3D") + ext)
    return {"cameras": cameras, "images": images, "points3D": points3D}


def write_model(
    cameras: T.Dict[int, Camera],
    images: T.Dict[int, Image],
    points3D: T.Dict[int, Point3D],
    path: str,
    ext: str = ".bin",
) -> ColmapModel:
    """Write a COLMAP sparse model (cameras, images, points3D) to a folder.

    ``path`` must already exist; the three model files are created inside it.

    Args:
        cameras:
            Maps ``camera_id`` -> :class:`Camera`.
        images:
            Maps ``image_id`` -> :class:`Image`.
        points3D:
            Maps ``point3D_id`` -> :class:`Point3D`.
        path:
            Existing output directory.
        ext:
            Output format, either ``".bin"`` (default) or ``".txt"``.

    Returns:
        A :class:`ColmapModel` dict echoing the inputs under the keys
        ``"cameras"``, ``"images"`` and ``"points3D"``.
    """
    if ext == ".txt":
        write_cameras_text(cameras, os.path.join(path, "cameras" + ext))
        write_images_text(images, os.path.join(path, "images" + ext))
        write_points3D_text(points3D, os.path.join(path, "points3D") + ext)
    else:
        write_cameras_binary(cameras, os.path.join(path, "cameras" + ext))
        write_images_binary(images, os.path.join(path, "images" + ext))
        write_points3D_binary(points3D, os.path.join(path, "points3D") + ext)
    return {"cameras": cameras, "images": images, "points3D": points3D}


# Pinhole models map exactly onto a distortion-free pinhole intrinsic. SIMPLE_PINHOLE
# has fx == fy == f.
_PINHOLE_MODELS = ("PINHOLE", "SIMPLE_PINHOLE")
# Models whose params begin with a single shared focal length: (f, cx, cy, ...).
_SINGLE_FOCAL_MODELS = ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE")
# Fisheye (equidistant, theta = atan(r)) models: distortion acts in angle space.
_FISHEYE_MODELS = (
    "OPENCV_FISHEYE",
    "SIMPLE_RADIAL_FISHEYE",
    "RADIAL_FISHEYE",
    "THIN_PRISM_FISHEYE",
    "RAD_TAN_THIN_PRISM_FISHEYE",
)
# Alternate model spellings mapped to the canonical COLMAP name. "FISHEYE624" is Aria's name for
# COLMAP's RAD_TAN_THIN_PRISM_FISHEYE (6 radial + 2 tangential + 4 thin-prism coeffs).
_MODEL_NAME_ALIASES = {"FISHEYE624": "RAD_TAN_THIN_PRISM_FISHEYE"}


def _normalize_model_name(model: str) -> str:
    """Canonicalize a camera-model name to COLMAP's uppercase spelling.

    Model names are accepted case-insensitively (e.g. ``"opencv"`` -> ``"OPENCV"``); the
    canonical uppercase form is what every ``_MODELS`` table and ``model ==`` branch keys on.
    Known aliases resolve to their canonical name (e.g. ``"FISHEYE624"`` -> ``"RAD_TAN_THIN_PRISM_FISHEYE"``).
    """
    name = model.upper()
    return _MODEL_NAME_ALIASES.get(name, name)


def _pinhole_intrinsic_params(camera_colmap: Camera) -> T.Tuple[float, float, float, float]:
    """Extract the pinhole intrinsics ``(fx, fy, cx, cy)`` from any COLMAP camera.

    Every COLMAP model begins with either ``(f, cx, cy, ...)`` or ``(fx, fy, cx, cy, ...)``;
    this returns that pinhole part and ignores the distortion coefficients. For a
    distorted camera the result is only a *true* pinhole after the image has been
    undistorted to it (see :func:`undistort_to_pinhole`).

    Args:
        camera_colmap: COLMAP :class:`Camera`.

    Returns:
        ``(fx, fy, cx, cy)`` in pixels.

    Raises:
        ValueError: If ``camera_colmap.model`` is unknown.
    """
    p = camera_colmap.params
    model = _normalize_model_name(camera_colmap.model)
    if model in _SINGLE_FOCAL_MODELS:  # f, cx, cy, [extra...]
        return float(p[0]), float(p[0]), float(p[1]), float(p[2])
    if model in (
        "PINHOLE",
        "OPENCV",
        "FULL_OPENCV",
        "FOV",
        "OPENCV_FISHEYE",
        "THIN_PRISM_FISHEYE",
        "RAD_TAN_THIN_PRISM_FISHEYE",
    ):
        return float(p[0]), float(p[1]), float(p[2]), float(p[3])  # fx, fy, cx, cy, [extra...]
    raise ValueError(f"Unknown COLMAP camera model '{model}'.")


def get_distortion_params(model: str, colmap_params: np.ndarray) -> np.ndarray:
    """Distortion-only coeffs: the COLMAP ``params`` after the focal/principal block.

    ``model`` is case-insensitive. The returned ``(k,)`` array is what :func:`distort_nic`
    and the ``*_from_intrinsics`` helpers take as ``distortion_params`` (the pinhole
    ``fx, fy, cx, cy`` are carried separately, e.g. in a 3x3 intrinsic).
    """
    model = _normalize_model_name(model)
    return colmap_params[3:] if model in _SINGLE_FOCAL_MODELS else colmap_params[4:]


def distort_nic(
    model: str,
    distortion_params: torch.Tensor,  # (b, k)  distortion coeffs only (NOT full COLMAP params)
    u_nic: torch.Tensor,  # (b, *)
    v_nic: torch.Tensor,  # (b, *)
) -> T.Tuple[T.Union[np.ndarray, torch.Tensor], T.Union[np.ndarray, torch.Tensor]]:
    """Apply a camera's distortion in normalized image coordinates (NIC), batched.

    This is to map from world to camera rays, ie, the forward projection below:

    forward projection:
        3D point in camera frame
          -> divide by z
          -> ideal normalized coordinate on z=1
          -> apply lens distortion in normalized coords (this function)
          -> apply fx, fy, cx, cy
          -> distorted image pixel

    inverse / ray casting:
        pixel
          -> remove intrinsics
          -> distorted normalized coordinate
          -> invert distortion
          -> undistorted normalized ray (u, v, 1)

    NIC is the coordinate on the ideal camera's image plane, with the camera center at the
    origin and the image plane at z = 1.

    Maps *ideal* (pinhole, distortion-free) NIC ``(u_nic, v_nic)`` to the *distorted* NIC
    ``(u_nic_distorted, v_nic_distorted)`` that ``model`` actually produces. The observed
    pixel of a ray is then ``(fx*u_nic_distorted + cx, fy*v_nic_distorted + cy)``. This is the
    single source of truth shared by :func:`compute_max_distortion_diff` and
    :func:`compute_undistort_uv_map_from_intrinsics`.

    What are ``u_nic`` and ``v_nic``?
        They are a camera ray's direction divided by its depth: for a point ``(X, Y, Z)``
        in the camera frame (OpenCV axes: +x right, +y down, +z forward), ``u_nic = X / Z``
        and ``v_nic = Y / Z``. Equivalently, the inverse-intrinsics image of an *ideal*
        pixel: ``u_nic = (x_px - cx) / fx`` and ``v_nic = (y_px - cy) / fy``. They are
        **unitless** — NOT pixels (unlike the pixel ``u`` / ``v`` used elsewhere in plibs).
        A ray pointing straight ahead is ``(0, 0)``; a ray ``alpha`` off-axis has radius
        ``sqrt(u_nic**2 + v_nic**2) = tan(alpha)`` (so the corner of a 90-degree-FOV image
        sits near ``|u_nic|, |v_nic| ~ 1``).

    Mapping per model family (the distortion coeffs are ``get_distortion_params`` output,
    i.e. the COLMAP ``params`` after the focal/principal block):
        - Pinhole (PINHOLE, SIMPLE_PINHOLE): identity (``k = 0``).
        - Perspective (SIMPLE_RADIAL k; RADIAL k1,k2; OPENCV k1,k2,p1,p2;
          FULL_OPENCV k1,k2,p1,p2,k3,k4,k5,k6): Brown-Conrady in the ``(u_nic, v_nic)`` plane.
        - Fisheye (SIMPLE_RADIAL_FISHEYE k; RADIAL_FISHEYE k1,k2; OPENCV_FISHEYE k1..k4;
          THIN_PRISM_FISHEYE k1,k2,p1,p2,k3,k4,sx1,sy1;
          RAD_TAN_THIN_PRISM_FISHEYE k0..k5,p0,p1,s0..s3): map to equidistant angle space via
          ``theta = atan(r)``, distort there, return the distorted angle-space coords. For
          RAD_TAN_THIN_PRISM_FISHEYE (a.k.a. FISHEYE624) the tangential + thin-prism terms act on the
          radially-distorted coords (unlike THIN_PRISM_FISHEYE, which applies them pre-radial).
        - FOV (omega): scale ``(u_nic, v_nic)`` by the omega field-of-view factor.

    Backend / batching / broadcasting:
        The math runs in torch. ``u_nic`` / ``v_nic`` may be ``np.ndarray`` (detected and
        converted to torch float64 on entry, converted back on exit) or ``torch.Tensor``
        (computed on its device/dtype, autograd-safe). ``distortion_params`` is ``(b, k)``;
        it is moved to ``u_nic``'s device/dtype. The leading batch ``b`` of
        ``distortion_params`` must match ``u_nic`` / ``v_nic`` (which share shape ``(b, *)``)
        or be ``1`` to broadcast one coeff set over the whole batch. Each coeff
        ``distortion_params[:, i]`` is reshaped to ``(b, 1, ..., 1)`` to broadcast over the
        trailing ``*`` dims.

    Args:
        model: Camera-model name, case-insensitive (e.g. ``"SIMPLE_RADIAL"``,
            ``"opencv_fisheye"``).
        distortion_params: ``(b, k)`` distortion-only coeffs (``b`` or ``1``).
        u_nic:
            ``(b, *)`` ideal NIC x coords; ``np.ndarray`` or ``torch.Tensor``, floating.
            for example (b, h, w)
        v_nic:
            ``(b, *)`` ideal NIC y coords; same backend / shape as ``u_nic``.
            for example (b, h, w)
    Returns:
        ``(u_nic_distorted, v_nic_distorted)``, each ``(b, *)``, same backend as ``u_nic``.

    Raises:
        ValueError: If ``model`` is unknown, ``distortion_params`` is not 2-D, or it has
            fewer than the coeffs ``model`` needs.
    """
    model = _normalize_model_name(model)
    was_numpy = not (isinstance(u_nic, torch.Tensor) or isinstance(v_nic, torch.Tensor))

    u_nic = u_nic if isinstance(u_nic, torch.Tensor) else torch.as_tensor(np.asarray(u_nic, dtype=np.float64))
    v_nic = v_nic if isinstance(v_nic, torch.Tensor) else torch.as_tensor(np.asarray(v_nic, dtype=np.float64))
    dp = (
        distortion_params
        if isinstance(distortion_params, torch.Tensor)
        else torch.as_tensor(np.asarray(distortion_params, dtype=np.float64))
    )
    dp = dp.to(device=u_nic.device, dtype=u_nic.dtype)

    def _ret(u_out, v_out):
        if was_numpy:
            return u_out.detach().cpu().numpy(), v_out.detach().cpu().numpy()
        return u_out, v_out

    if model not in CAMERA_MODEL_NAMES:
        raise ValueError(f"Unknown COLMAP camera model '{model}'.")
    if dp.ndim != 2:
        raise ValueError(f"distortion_params must be (b, k), got shape {tuple(dp.shape)}.")
    if model in _PINHOLE_MODELS:
        return _ret(u_nic, v_nic)

    n_pinhole = 3 if model in _SINGLE_FOCAL_MODELS else 4
    n_needed = CAMERA_MODEL_NAMES[model].num_params - n_pinhole
    if dp.shape[-1] < n_needed:
        raise ValueError(f"model '{model}' needs >= {n_needed} distortion params, got {dp.shape[-1]}.")

    # Reshape coeff i, (b,), to (b, 1, ..., 1) so it broadcasts over u_nic's trailing dims.
    coeff_shape = (dp.shape[0],) + (1,) * (u_nic.ndim - 1)

    def col(i: int) -> torch.Tensor:
        return dp[:, i].reshape(coeff_shape)

    eps = 1e-8

    if model == "FOV":  # omega
        omega = col(0)
        r = torch.sqrt(u_nic * u_nic + v_nic * v_nic)
        t = 2.0 * torch.tan(omega / 2.0)
        r_safe = torch.where(r > eps, r, torch.ones_like(r))
        omega_safe = torch.where(omega.abs() > eps, omega, torch.ones_like(omega))
        # factor maps r -> atan(r * t) / (r * omega); the limit at r -> 0 is t / omega.
        factor = torch.where(r > eps, torch.atan(r * t) / (r_safe * omega_safe), t / omega_safe)
        # omega ~ 0 is the identity map (factor -> 1); guard the per-batch degenerate case.
        factor = torch.where(omega.abs() > eps, factor, torch.ones_like(factor))
        return _ret(u_nic * factor, v_nic * factor)

    if model in _FISHEYE_MODELS:
        # Ideal NIC -> equidistant fisheye angle-space coords (|(u_theta, v_theta)| = theta).
        r = torch.sqrt(u_nic * u_nic + v_nic * v_nic)
        theta = torch.atan(r)
        r_safe = torch.where(r > eps, r, torch.ones_like(r))
        scale = torch.where(r > eps, theta / r_safe, torch.ones_like(r))
        u_theta, v_theta = u_nic * scale, v_nic * scale
        t2 = u_theta * u_theta + v_theta * v_theta
        if model == "SIMPLE_RADIAL_FISHEYE":  # k
            radial = col(0) * t2
            return _ret(u_theta + u_theta * radial, v_theta + v_theta * radial)
        if model == "RADIAL_FISHEYE":  # k1, k2
            radial = col(0) * t2 + col(1) * t2**2
            return _ret(u_theta + u_theta * radial, v_theta + v_theta * radial)
        if model == "OPENCV_FISHEYE":  # k1, k2, k3, k4
            radial = col(0) * t2 + col(1) * t2**2 + col(2) * t2**3 + col(3) * t2**4
            return _ret(u_theta + u_theta * radial, v_theta + v_theta * radial)
        if model == "RAD_TAN_THIN_PRISM_FISHEYE":  # k0..k5, p0, p1, s0..s3 (a.k.a. FISHEYE624)
            # Radial (6 coeffs) in angle space: u_r = theta * (1 + k0 t2 + ... + k5 t2**6) * cos(phi).
            radial = col(0) * t2 + col(1) * t2**2 + col(2) * t2**3 + col(3) * t2**4 + col(4) * t2**5 + col(5) * t2**6
            u_r, v_r = u_theta + u_theta * radial, v_theta + v_theta * radial  # r(theta) * (cos, sin)
            rho2 = u_r * u_r + v_r * v_r  # = r(theta)**2
            p0, p1 = col(6), col(7)
            s0, s1, s2, s3 = col(8), col(9), col(10), col(11)
            # Tangential + thin prism act on the radially-distorted (u_r, v_r) (Aria / COLMAP convention).
            du = p0 * (rho2 + 2.0 * u_r * u_r) + 2.0 * p1 * u_r * v_r + s0 * rho2 + s1 * rho2 * rho2
            dv = p1 * (rho2 + 2.0 * v_r * v_r) + 2.0 * p0 * u_r * v_r + s2 * rho2 + s3 * rho2 * rho2
            return _ret(u_r + du, v_r + dv)
        # THIN_PRISM_FISHEYE: k1, k2, p1, p2, k3, k4, sx1, sy1
        k1, k2, p1, p2 = col(0), col(1), col(2), col(3)
        k3, k4, sx1, sy1 = col(4), col(5), col(6), col(7)
        radial = k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4
        uv_theta = u_theta * v_theta
        du_theta = u_theta * radial + 2.0 * p1 * uv_theta + p2 * (t2 + 2.0 * u_theta * u_theta) + sx1 * t2
        dv_theta = v_theta * radial + 2.0 * p2 * uv_theta + p1 * (t2 + 2.0 * v_theta * v_theta) + sy1 * t2
        return _ret(u_theta + du_theta, v_theta + dv_theta)

    # Perspective Brown-Conrady distortion in the (u_nic, v_nic) plane.
    u2, v2 = u_nic * u_nic, v_nic * v_nic
    r2 = u2 + v2
    if model == "SIMPLE_RADIAL":  # k
        radial = col(0) * r2
        return _ret(u_nic + u_nic * radial, v_nic + v_nic * radial)
    if model == "RADIAL":  # k1, k2
        radial = col(0) * r2 + col(1) * r2 * r2
        return _ret(u_nic + u_nic * radial, v_nic + v_nic * radial)
    if model == "OPENCV":  # k1, k2, p1, p2
        k1, k2, p1, p2 = col(0), col(1), col(2), col(3)
        radial = k1 * r2 + k2 * r2 * r2
        du = u_nic * radial + 2.0 * p1 * u_nic * v_nic + p2 * (r2 + 2.0 * u2)
        dv = v_nic * radial + p1 * (r2 + 2.0 * v2) + 2.0 * p2 * u_nic * v_nic
        return _ret(u_nic + du, v_nic + dv)
    # FULL_OPENCV: k1, k2, p1, p2, k3, k4, k5, k6
    k1, k2, p1, p2 = col(0), col(1), col(2), col(3)
    k3, k4, k5, k6 = col(4), col(5), col(6), col(7)
    num = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    den = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6))
    radial = num / den - 1.0
    du = u_nic * radial + 2.0 * p1 * u_nic * v_nic + p2 * (r2 + 2.0 * u2)
    dv = v_nic * radial + p1 * (r2 + 2.0 * v2) + 2.0 * p2 * u_nic * v_nic
    return _ret(u_nic + du, v_nic + dv)


def compute_max_distortion_diff(camera_colmap: Camera, num_grid: int = 50) -> float:
    """Max pixel error incurred by treating a COLMAP camera as a pure pinhole.

    Over a grid of locations spanning the image, compares the ideal pinhole projection
    (distortion dropped) with COLMAP's full projection (distortion applied) and returns
    the largest displacement, in pixels. This is the worst-case reprojection error of
    approximating the camera as distortion-free; pinhole models return ``0.0``. Works for
    every model (perspective and fisheye); a fisheye's value is large, as expected.

    The error at ideal NIC ``(u_nic, v_nic)`` is
    ``sqrt((fx*(u_nic_d - u_nic))**2 + (fy*(v_nic_d - v_nic))**2)`` where ``(u_nic_d, v_nic_d)``
    are the distorted NIC (see :func:`distort_nic`); the maximum is searched on a
    ``num_grid x num_grid`` grid over ``[0, width] x [0, height]`` (the endpoints include
    the image corners, where distortion peaks).

    Args:
        camera_colmap: COLMAP :class:`Camera`.
        num_grid: Number of samples per axis used to search for the maximum.

    Returns:
        Maximum distortion displacement in pixels.

    Raises:
        ValueError: If ``camera_colmap.model`` is unknown.
    """
    fx, fy, cx, cy = _pinhole_intrinsic_params(camera_colmap)
    if _normalize_model_name(camera_colmap.model) in _PINHOLE_MODELS:
        return 0.0
    xs = np.linspace(0.0, float(camera_colmap.width), num_grid)  # (num_grid,)
    ys = np.linspace(0.0, float(camera_colmap.height), num_grid)  # (num_grid,)
    xx, yy = np.meshgrid(xs, ys)  # (num_grid, num_grid), ideal pixel coords
    u_nic_ideal = (xx - cx) / fx  # (num_grid, num_grid)
    v_nic_ideal = (yy - cy) / fy
    extra = get_distortion_params(camera_colmap.model, camera_colmap.params)  # (k,)
    u_nic_distorted, v_nic_distorted = distort_nic(
        camera_colmap.model, extra[None], u_nic_ideal[None], v_nic_ideal[None]
    )  # (1, num_grid, num_grid)
    u_nic_distorted, v_nic_distorted = u_nic_distorted[0], v_nic_distorted[0]
    diff_px = np.sqrt(
        (fx * (u_nic_distorted - u_nic_ideal)) ** 2 + (fy * (v_nic_distorted - v_nic_ideal)) ** 2
    )  # (num_grid, num_grid)
    return float(np.nanmax(diff_px))


def _fisheye_thetad_radial(model: str, extra: torch.Tensor, theta: float) -> torch.Tensor:
    """Radial part of the fisheye angle mapping: ``theta_d = theta * (1 + radial(theta**2))``.

    ``extra`` is a ``(b, k)`` (or ``(k,)``) torch tensor of distortion coeffs; the trailing axis
    holds the coeffs, so the result is ``(b,)`` (or scalar) torch.
    """
    model = _normalize_model_name(model)
    t2 = theta * theta
    if model == "SIMPLE_RADIAL_FISHEYE":
        radial = extra[..., 0] * t2
    elif model == "RADIAL_FISHEYE":
        radial = extra[..., 0] * t2 + extra[..., 1] * t2 * t2
    elif model == "RAD_TAN_THIN_PRISM_FISHEYE":  # k0..k5 radial (tangential/thin-prism handled by distort_nic)
        radial = extra[..., 0] * t2 + extra[..., 1] * t2**2 + extra[..., 2] * t2**3
        radial = radial + extra[..., 3] * t2**4 + extra[..., 4] * t2**5 + extra[..., 5] * t2**6
    else:  # OPENCV_FISHEYE / THIN_PRISM_FISHEYE radial coefficients
        k1, k2 = extra[..., 0], extra[..., 1]
        k3, k4 = (extra[..., 2], extra[..., 3]) if model == "OPENCV_FISHEYE" else (extra[..., 4], extra[..., 5])
        radial = k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4
    return theta * (1.0 + radial)


def _assert_fov_below_180(
    model: str,
    extra: torch.Tensor,  # (b, k)
    u_nic_ideal: torch.Tensor,  # (b, *) ideal pinhole NIC at the probed rays
    v_nic_ideal: torch.Tensor,  # (b, *)
):
    """Raise if any probed ray reaches >= 90 degrees off-axis (a >= 180 degree FOV no pinhole can hold).

    The ideal NIC radius ``rho = sqrt(u_nic**2 + v_nic**2)`` equals ``tan(alpha)`` for a ray ``alpha``
    off the optical axis, so the widest probe sets the field of view. Perspective/pinhole models
    always have FOV < 180 degrees and pass trivially (no device sync). ``model`` is case-insensitive.
    Torch-native and vectorized over ``b`` cameras: ``extra`` is ``(b, k)`` and ``u_nic`` / ``v_nic``
    are ``(b, *)`` torch; broadcasting resolves the batch.
    """
    model = _normalize_model_name(model)
    if model not in _FISHEYE_MODELS and model != "FOV":
        return
    rho = torch.sqrt(u_nic_ideal**2 + v_nic_ideal**2)  # (b, *) = tan(alpha) of each probed ray
    rho_max = rho.reshape(rho.shape[0], -1).amax(dim=1)  # (b,) widest probed ray
    if model == "FOV":
        omega = extra[:, 0].abs()  # (b,)
        omega_safe = torch.where(omega > 1e-8, omega, torch.ones_like(omega))
        rho_at_90 = torch.where(omega > 1e-8, (np.pi / 2.0) / omega_safe, torch.full_like(omega, float("inf")))  # (b,)
    else:
        rho_at_90 = torch.atleast_1d(_fisheye_thetad_radial(model, extra, np.pi / 2.0 - 1e-6))  # (b,)
    over = rho_max >= rho_at_90  # (b,) (broadcast if one side is length 1)
    if bool(over.any()):  # one host sync, only for fisheye/FOV models
        idx = int(over.to(torch.uint8).argmax())
        raise ValueError(
            f"Camera (model '{model}', batch index {idx}) spans >= 180 degrees field of view, which no "
            f"pinhole can represent; cannot undistort to a pinhole."
        )


class _ResampleCam(T.NamedTuple):
    """One camera's torch-side intrinsics for the probe -> source resample core.

    Fields:
        model (str): canonical camera-model name.
        fx, fy, cx, cy (torch.Tensor): ``(b, 1, ...)`` intrinsics, broadcastable over the probe grid.
        dp (torch.Tensor): ``(b, k)`` distortion-only coeffs (``(1, 0)`` for a pinhole model).
    """

    model: str
    fx: torch.Tensor
    fy: torch.Tensor
    cx: torch.Tensor
    cy: torch.Tensor
    dp: torch.Tensor


def _resample_probe_setup(
    source_model: str,
    source_fx,
    source_fy,
    source_cx,
    source_cy,
    source_distortion_params,
    source_width_px: int,
    source_height_px: int,
    target_model: str,
    target_fx,
    target_fy,
    target_cx,
    target_cy,
    target_distortion_params,
    target_width_px: int,
    target_height_px: int,
    device: T.Optional[torch.device],
    dtype: T.Optional[torch.dtype],
    probe_u: T.Optional[T.Union[np.ndarray, torch.Tensor]],
    probe_v: T.Optional[T.Union[np.ndarray, torch.Tensor]],
):
    """Shared setup for the probe-based resample cores (``compute_resample_uv_map_from_intrinsics``
    and ``compute_effective_resolution_resample_from_intrinsics``).

    Resolves the torch backend / placement, builds or normalizes the probe coordinates to ``(b, *)``
    in the **target** pixel frame defined by ``(target_fx, target_fy, target_cx, target_cy)``, reshapes
    both cameras' intrinsics to broadcast over the probe's trailing dims, packs each
    ``distortion_params`` to ``(b, k)``, and — **only when the target is a pinhole** — runs the
    >= 180 degree FOV guard on the probed rays (a distorted target images a wide field of view by
    design, so it relies on ``valid_mask`` instead). When ``probe_u`` / ``probe_v`` are ``None`` they
    default to the ``(1, target_height_px, target_width_px)`` pixel-center grid.

    Returns:
        ``(source_width, source_height, use_torch, pu, pv, source_cam, target_cam)`` — ``source_width`` /
        ``source_height`` ints (the validity bound), ``use_torch`` bool, ``pu`` / ``pv`` ``(b, *)`` probe
        pixels in the target frame, and two :class:`_ResampleCam` bundles on the resolved ``(device, dtype)``.
    """
    source_model = _normalize_model_name(source_model)
    target_model = _normalize_model_name(target_model)
    source_width, source_height = int(source_width_px), int(source_height_px)
    target_width, target_height = int(target_width_px), int(target_height_px)

    tensor_inputs = (
        source_fx,
        source_fy,
        source_cx,
        source_cy,
        source_distortion_params,
        target_fx,
        target_fy,
        target_cx,
        target_cy,
        target_distortion_params,
        probe_u,
        probe_v,
    )
    use_torch = any(isinstance(x, torch.Tensor) for x in tensor_inputs)
    if use_torch:
        ref = next(x for x in tensor_inputs if isinstance(x, torch.Tensor))
        dev = ref.device if device is None else device
    else:
        dev = torch.device("cpu") if device is None else device
    dt = torch.float64 if dtype is None else dtype
    dt = torch.promote_types(dt, torch.float32)  # compute uv in >= float32 (upcast any fp16 / bf16 inputs)

    if probe_u is None or probe_v is None:
        # Default: resample in place -> pixel-center grid over the TARGET (plibs/COLMAP convention:
        # pixel (col, row) center at col+0.5, row+0.5). Leading (1, ...) broadcasts over the batch.
        xs = torch.arange(target_width, device=dev, dtype=dt) + 0.5  # (target_w,)
        ys = torch.arange(target_height, device=dev, dtype=dt) + 0.5  # (target_h,)
        xx, yy = torch.meshgrid(xs, ys, indexing="xy")  # (target_h, target_w)
        pu, pv = xx[None], yy[None]  # (1, target_h, target_w)
    else:
        pu = torch.as_tensor(probe_u, device=dev, dtype=dt)  # (b, *)
        pv = torch.as_tensor(probe_v, device=dev, dtype=dt)
        if pu.shape != pv.shape or pu.ndim < 1:
            raise ValueError(
                f"probe_u and probe_v must share a shape (b, *) with a leading batch dim, got "
                f"{tuple(pu.shape)} and {tuple(pv.shape)}."
            )

    trailing = pu.ndim - 1  # dims after the batch -> how many trailing 1s the intrinsics need

    def _b(v) -> torch.Tensor:  # scalar or (b,) -> (b, 1, ..., 1) matching the probe's trailing dims
        return torch.as_tensor(v, device=dev, dtype=dt).reshape((-1,) + (1,) * trailing)

    def _dp(v) -> torch.Tensor:  # distortion coeffs -> (b, k) (or (1, 0) when None / pinhole)
        if v is None:
            return torch.zeros((1, 0), device=dev, dtype=dt)
        return torch.atleast_2d(torch.as_tensor(v, device=dev, dtype=dt))

    source_cam = _ResampleCam(
        source_model, _b(source_fx), _b(source_fy), _b(source_cx), _b(source_cy), _dp(source_distortion_params)
    )
    target_cam = _ResampleCam(
        target_model, _b(target_fx), _b(target_fy), _b(target_cx), _b(target_cy), _dp(target_distortion_params)
    )

    # Only a pinhole target is field-of-view limited (a >= 180 degree cone has no finite pinhole image);
    # guard the source model against the probed rays exactly as the pinhole-undistort path always did. A
    # distorted target images a wide FOV by design -> rely on valid_mask instead.
    if target_model in _PINHOLE_MODELS:
        _assert_fov_below_180(
            source_model, source_cam.dp, (pu - target_cam.cx) / target_cam.fx, (pv - target_cam.cy) / target_cam.fy
        )
    return source_width, source_height, use_torch, pu, pv, source_cam, target_cam


def _probe_to_source_px(
    source_cam: "_ResampleCam",
    target_cam: "_ResampleCam",
    pu: torch.Tensor,  # (b, *) probe pixels in the target frame
    pv: torch.Tensor,
) -> T.Tuple[torch.Tensor, torch.Tensor]:
    """Target-frame probe pixels ``(b, *)`` -> source pixels ``(b, *)`` each.

    Both cameras share the optical center + orientation, so a pixel maps through the common ideal ray
    (NIC on ``z = 1``): the **target** model unprojects the probe pixel to that ray (``target K^-1`` then
    invert the target distortion), and the **source** model projects it back (distort then ``source K``).
    A pinhole target short-circuits the inverse to a bare ``K^-1`` — no solver, no ``unproject_utils``
    import; only a distorted target pays for the iterative ``undistort_nic``.
    """
    u_nic = (pu - target_cam.cx) / target_cam.fx  # target K^-1 -> distorted NIC (== ideal NIC if pinhole)
    v_nic = (pv - target_cam.cy) / target_cam.fy
    if target_cam.model not in _PINHOLE_MODELS:
        # Invert the target distortion to the ideal ray. Lazy import: unproject_utils imports this module.
        from plibs.unproject_utils import undistort_nic

        u_nic, v_nic = undistort_nic(target_cam.model, target_cam.dp, u_nic, v_nic)  # (b, *) ideal NIC
        u_nic = u_nic.to(device=pu.device, dtype=pu.dtype)
        v_nic = v_nic.to(device=pv.device, dtype=pv.dtype)
    u_nic_d, v_nic_d = distort_nic(source_cam.model, source_cam.dp, u_nic, v_nic)  # source: ideal -> distorted NIC
    return source_cam.fx * u_nic_d + source_cam.cx, source_cam.fy * v_nic_d + source_cam.cy  # source pixel x, y


@linalg_utils.disable_tf32_and_autocast()
def compute_resample_uv_map_from_intrinsics(
    source_model: str,
    source_fx: T.Union[float, np.ndarray, torch.Tensor],  # scalar or (b,)
    source_fy: T.Union[float, np.ndarray, torch.Tensor],
    source_cx: T.Union[float, np.ndarray, torch.Tensor],
    source_cy: T.Union[float, np.ndarray, torch.Tensor],
    source_distortion_params: T.Optional[T.Union[np.ndarray, torch.Tensor]],  # (b, k) | (k,) | None
    source_width_px: int,
    source_height_px: int,
    target_model: str,
    target_fx: T.Union[float, np.ndarray, torch.Tensor],  # scalar or (b,)
    target_fy: T.Union[float, np.ndarray, torch.Tensor],
    target_cx: T.Union[float, np.ndarray, torch.Tensor],
    target_cy: T.Union[float, np.ndarray, torch.Tensor],
    target_distortion_params: T.Optional[T.Union[np.ndarray, torch.Tensor]],  # (b, k) | (k,) | None
    target_width_px: int,
    target_height_px: int,
    device: T.Optional[torch.device] = None,
    dtype: T.Optional[torch.dtype] = None,
    probe_u: T.Optional[T.Union[np.ndarray, torch.Tensor]] = None,  # (b, *) | None
    probe_v: T.Optional[T.Union[np.ndarray, torch.Tensor]] = None,  # (b, *) | None
) -> "UndistortUvMap":
    """Batched resample map from a source camera to an arbitrary **target** camera, keyed by raw intrinsics.

    Generalizes :func:`compute_undistort_uv_map_from_intrinsics` (whose target is a pinhole) to any target
    model: for each **target** pixel it gives the **source** pixel to sample, so an image taken with the
    source camera can be resampled to look as if taken with the target camera. Both cameras are assumed to
    share the optical center and orientation (a pure intrinsic/distortion remap of the same view — **no
    relative rotation**): each target pixel becomes the common ideal viewing ray via the target model
    (``target K^-1`` then invert the target distortion) and is projected by the source model (distort then
    ``source K``); ``valid_mask`` flags target pixels whose source pixel lands inside the source image
    ``(source_width_px, source_height_px)``.

    Only a **pinhole** target triggers the >= 180 degree FOV guard (no pinhole images a >= 180 degree cone);
    a distorted target represents a wide field of view by design and relies on ``valid_mask``. A distorted
    target pays for an iterative ``undistort_nic`` per probe; a pinhole target is a bare ``K^-1`` (as before).

    The math runs in torch (batched + broadcasting). Backend / precision / probe conventions match
    :func:`compute_undistort_uv_map_from_intrinsics`: if any intrinsic, distortion or probe is a
    ``torch.Tensor`` the maps come back as torch (on that tensor's device, or ``device`` / ``dtype`` if
    given); otherwise numpy. The map is not autograd-tracked. Output convention (source pixel coords, in
    pixels, **not** clamped) is documented on :class:`UndistortUvMap`.

    Args:
        source_model: Source camera-model name, case-insensitive.
        source_fx, source_fy, source_cx, source_cy: Source pinhole intrinsics in pixels, each scalar or ``(b,)``.
        source_distortion_params: ``(b, k)`` (or ``(k,)`` / ``None``) source distortion-only coeffs. A leading
            dim of ``1`` broadcasts one coeff set over the batch.
        source_width_px, source_height_px: **Source** image resolution in pixels (the validity bound).
        target_model: Target camera-model name, case-insensitive (``"PINHOLE"`` reproduces undistortion).
        target_fx, target_fy, target_cx, target_cy: Target pinhole intrinsics in pixels, each scalar or ``(b,)``.
        target_distortion_params: ``(b, k)`` (or ``(k,)`` / ``None``) target distortion-only coeffs.
        target_width_px, target_height_px: **Target** resolution in pixels (the default probe grid when
            ``probe_u`` / ``probe_v`` are ``None``).
        device, dtype: Optional torch placement for the returned maps.
        probe_u, probe_v: ``(b, *)`` sample locations in the **target** pixel frame, same shape; ``None``
            (default) uses the ``(1, target_height_px, target_width_px)`` pixel-center grid. Pass ``(1, *)``
            to share one probe set across the batch.

    Returns:
        :class:`UndistortUvMap` ``{"uv": (b, *, 2), "valid_mask": (b, *)}`` in the inferred backend (``*`` is
        the probe's trailing shape, ``(target_height_px, target_width_px)`` for the default grid); ``uv`` is
        in the *source* pixel frame.

    Raises:
        ValueError: If a model is unknown, the probes mismatch in shape, or (pinhole target only) a probed
            ray reaches >= 90 degrees off-axis (a >= 180 degree FOV no pinhole can represent).
    """
    source_width, source_height, use_torch, pu, pv, source_cam, target_cam = _resample_probe_setup(
        source_model,
        source_fx,
        source_fy,
        source_cx,
        source_cy,
        source_distortion_params,
        source_width_px,
        source_height_px,
        target_model,
        target_fx,
        target_fy,
        target_cx,
        target_cy,
        target_distortion_params,
        target_width_px,
        target_height_px,
        device,
        dtype,
        probe_u,
        probe_v,
    )
    src_x, src_y = _probe_to_source_px(source_cam, target_cam, pu, pv)  # (b, *) each
    valid = (src_x >= 0.0) & (src_x <= source_width) & (src_y >= 0.0) & (src_y <= source_height)  # (b, *)
    uv = torch.stack([src_x, src_y], dim=-1)  # (b, *, 2) in the source pixel frame
    if use_torch:
        return {"uv": uv, "valid_mask": valid}
    return {"uv": uv.cpu().numpy(), "valid_mask": valid.cpu().numpy()}


def compute_undistort_uv_map_from_intrinsics(
    model: str,
    fx: T.Union[float, np.ndarray, torch.Tensor],  # scalar or (b,)
    fy: T.Union[float, np.ndarray, torch.Tensor],
    cx: T.Union[float, np.ndarray, torch.Tensor],
    cy: T.Union[float, np.ndarray, torch.Tensor],
    distortion_params: T.Optional[T.Union[np.ndarray, torch.Tensor]],  # (b, k) | (k,) | None
    width_px: int,
    height_px: int,
    device: T.Optional[torch.device] = None,
    dtype: T.Optional[torch.dtype] = None,
    probe_u: T.Optional[T.Union[np.ndarray, torch.Tensor]] = None,  # (b, *) | None
    probe_v: T.Optional[T.Union[np.ndarray, torch.Tensor]] = None,  # (b, *) | None
) -> "UndistortUvMap":
    """Dual-backend, batched core of :func:`compute_undistort_uv_map`, keyed by raw intrinsics.

    For a batch of ``b`` cameras sharing one ``model``, builds the source-coordinate map +
    validity mask that undistorts images to a pinhole. Each probe pixel (a point in the
    **undistorted** pinhole frame defined by ``(fx, fy, cx, cy)``) becomes an ideal NIC via that
    ``K``, is distorted by ``model``, and is mapped back to a **source** pixel via the same ``K``
    (``K^-1 -> distort_nic -> K``); ``valid_mask`` flags probes whose source pixel lands inside the
    source image ``(width_px, height_px)``.

    Where to sample is set by ``probe_u`` / ``probe_v`` (default: the pixel-center grid over
    ``(width_px, height_px)`` -> undistort in place). Probes are in the undistorted pixel frame, so
    values outside ``[0, width_px] x [0, height_px]`` sample rays *beyond* the captured image — that
    is how you analyze / produce a wider field of view (``valid_mask`` flags whichever land outside
    the source after distortion). ``width_px`` / ``height_px`` are the **source** extent (the
    validity bound and the default probe grid).

    The math runs in torch (batched + broadcasting). Backend follows the inputs: if any intrinsic,
    ``distortion_params`` or probe is a ``torch.Tensor`` the maps come back as torch (on that
    tensor's device, or ``device`` / ``dtype`` if given); otherwise numpy. The map is not
    autograd-tracked. Output convention (source pixel coords, in pixels, **not** clamped) is
    documented on :class:`UndistortUvMap`.

    Args:
        model: Camera-model name, case-insensitive.
        fx, fy, cx, cy: The camera's pinhole intrinsics in pixels, each scalar or ``(b,)`` — used
            both to turn a probe pixel into a ray and to place the distorted ray back into the source.
        distortion_params: ``(b, k)`` (or ``(k,)`` / ``None``) distortion-only coeffs. A leading
            dim of ``1`` broadcasts one coeff set over the batch.
        width_px, height_px: **Source** image resolution in pixels (validity bound; also the default
            probe grid when ``probe_u`` / ``probe_v`` are ``None``).
        device, dtype: Optional torch placement for the returned maps.
        probe_u, probe_v: ``(b, *)`` sample locations in the undistorted pixel frame, same shape;
            ``None`` (default) uses the ``(1, height_px, width_px)`` pixel-center grid. Pass ``(1, *)``
            to share one probe set across the batch.

    Returns:
        :class:`UndistortUvMap` ``{"uv": (b, *, 2), "valid_mask": (b, *)}`` in the inferred backend
        (``*`` is the probe's trailing shape, ``(height_px, width_px)`` for the default grid); ``uv``
        is in the *source* pixel frame.

    Raises:
        ValueError: If ``model`` is unknown, the probes mismatch in shape, or a probed ray reaches
            >= 90 degrees off-axis (a >= 180 degree FOV no pinhole can represent).
    """
    # Undistortion is the pinhole-target special case of compute_resample_uv_map_from_intrinsics:
    # target = pinhole with the same K and resolution as the source's pinhole part.
    return compute_resample_uv_map_from_intrinsics(
        source_model=model,
        source_fx=fx,
        source_fy=fy,
        source_cx=cx,
        source_cy=cy,
        source_distortion_params=distortion_params,
        source_width_px=width_px,
        source_height_px=height_px,
        target_model="PINHOLE",
        target_fx=fx,
        target_fy=fy,
        target_cx=cx,
        target_cy=cy,
        target_distortion_params=None,
        target_width_px=width_px,
        target_height_px=height_px,
        device=device,
        dtype=dtype,
        probe_u=probe_u,
        probe_v=probe_v,
    )


def compute_undistort_uv_map_colmap(
    camera_colmap: Camera,
    width_px: T.Optional[int] = None,
    height_px: T.Optional[int] = None,
) -> "UndistortUvMap":
    """Build the per-pixel source-coordinate map that undistorts a camera's images to pinhole.

    For every pixel of the undistorted (pinhole) output, computes the source (distorted)
    pixel coordinate to sample from, plus a validity mask. The map depends only on the
    camera (and output resolution), so compute it once and reuse it across every image
    taken with that camera.

    The output pinhole uses ``K = _pinhole_intrinsic_params(camera_colmap)`` (the same
    intrinsics :func:`read_as_plibs_camera` builds as its undistortion target), so an
    undistorted image is consistent with the loaded plibs Camera. Coordinates follow the
    plibs/COLMAP convention (origin top-left, pixel centers at ``*.5``), ready for
    :func:`plibs.utils.uv_sampling` with ``uv_normalized=False``.

    Args:
        camera_colmap: The raw COLMAP :class:`Camera`.
        width_px: Output width. Defaults to the camera's native ``width``. If different,
            the intrinsics are scaled (the distortion is resolution-independent), which
            supports building the map for a resized image.
        height_px: Output height. Defaults to the camera's native ``height``.

    Returns:
        A dict (:class:`UndistortUvMap`) with keys:
            - ``"uv"`` (torch.Tensor): ``(h, w, 2)`` float64, indexed by the **output**
              (undistorted/pinhole) pixel grid where ``h = height_px`` and ``w = width_px``.
              ``uv[row, col]`` is the **source (distorted) image** pixel ``(u_px, v_px)`` to
              sample from — ``u_px`` the column (x) coord, ``v_px`` the row (y) coord — in the
              source pixel frame (origin top-left, pixel centers at ``*.5``). Units are
              **pixels, not NIC**. In-image coords lie in ``[0, w] x [0, h]``, but they are
              **not clamped**: an output pixel that maps outside the source gives ``u_px`` /
              ``v_px`` beyond that range (possibly negative) — exactly the entries
              ``valid_mask`` flags False. Feed directly to :func:`plibs.utils.uv_sampling`
              with ``uv_normalized=False``.
            - ``"valid_mask"`` (torch.Tensor): ``(h, w)`` bool, True where ``uv`` lands
              inside the source image (``0 <= u_px <= w`` and ``0 <= v_px <= h``).

    Raises:
        ValueError: If the camera model is unknown, or a fisheye/FOV camera spans
            >= 180 degrees.
    """
    native_w, native_h = int(camera_colmap.width), int(camera_colmap.height)
    width = native_w if width_px is None else int(width_px)
    height = native_h if height_px is None else int(height_px)

    fx, fy, cx, cy = _pinhole_intrinsic_params(camera_colmap)
    # Scale the intrinsics if the requested resolution differs from the COLMAP-native one.
    sx, sy = width / native_w, height / native_h
    fx, cx = fx * sx, cx * sx
    fy, cy = fy * sy, cy * sy

    extra = get_distortion_params(camera_colmap.model, camera_colmap.params)  # (k,) numpy -> numpy maps
    maps = compute_undistort_uv_map_from_intrinsics(
        model=camera_colmap.model, fx=fx, fy=fy, cx=cx, cy=cy, distortion_params=extra, width_px=width, height_px=height
    )
    # The batched core returns (1, h, w, ...) numpy for this single camera; squeeze the batch
    # and return torch — this COLMAP entry point has always returned (h, w, 2) torch tensors.
    return {
        "uv": torch.from_numpy(maps["uv"][0]),  # (h, w, 2) [0, w] [0, h]
        "valid_mask": torch.from_numpy(maps["valid_mask"][0]),  # (h, w) bool
    }


class EffectiveResolutionMap(T.TypedDict):
    """Per-probe effective resolution of an undistortion, from the ``compute_effective_resolution_*``.

    Keys:
        ori_pixel_area: ``(b, *)`` / ``(h, w)`` float (``(b, height_px, width_px)`` for the default
            grid), the **source**-image area (in source px^2) sampled by one **undistorted** probe
            pixel = ``|det J|`` with ``J = d(src_px)/d(probe_px)``. ``1`` = no resolution change;
            ``< 1`` = the source is magnified into the output (effective-resolution loss / interpolation
            blur); ``> 1`` = the source is downsampled (detail discarded).
        valid: ``(b, *)`` / ``(h, w)`` bool, True where the probe maps inside the source image AND the
            map preserves orientation (``det J > 0``); the orientation test drops the barrel fold-over,
            where strong negative radial ``k`` re-maps out-of-cone rays back in-frame.
    """

    ori_pixel_area: T.Union[np.ndarray, torch.Tensor]
    valid: T.Union[np.ndarray, torch.Tensor]


@linalg_utils.disable_tf32_and_autocast()
def compute_effective_resolution_resample_from_intrinsics(
    source_model: str,
    source_fx: T.Union[float, np.ndarray, torch.Tensor],  # scalar or (b,)
    source_fy: T.Union[float, np.ndarray, torch.Tensor],
    source_cx: T.Union[float, np.ndarray, torch.Tensor],
    source_cy: T.Union[float, np.ndarray, torch.Tensor],
    source_distortion_params: T.Optional[T.Union[np.ndarray, torch.Tensor]],  # (b, k) | (k,) | None
    source_width_px: int,
    source_height_px: int,
    target_model: str,
    target_fx: T.Union[float, np.ndarray, torch.Tensor],  # scalar or (b,)
    target_fy: T.Union[float, np.ndarray, torch.Tensor],
    target_cx: T.Union[float, np.ndarray, torch.Tensor],
    target_cy: T.Union[float, np.ndarray, torch.Tensor],
    target_distortion_params: T.Optional[T.Union[np.ndarray, torch.Tensor]],  # (b, k) | (k,) | None
    target_width_px: int,
    target_height_px: int,
    device: T.Optional[torch.device] = None,
    dtype: T.Optional[torch.dtype] = None,
    step_px: float = 1.0,
    probe_u: T.Optional[T.Union[np.ndarray, torch.Tensor]] = None,  # (b, *) | None
    probe_v: T.Optional[T.Union[np.ndarray, torch.Tensor]] = None,  # (b, *) | None
) -> "EffectiveResolutionMap":
    """Effective resolution of resampling a source camera's images to an arbitrary **target** camera.

    General core of :func:`compute_effective_resolution_from_intrinsics` (whose target is a pinhole): for
    each **target** probe pixel, measures how much **source** image area it samples — the local area scale
    ``ori_pixel_area = |det J|`` of the same probe -> source-pixel map that
    :func:`compute_resample_uv_map_from_intrinsics` builds, with ``J = d(src_px)/d(target_px)`` by a forward
    finite difference at ``step_px`` (in target pixels). ``< 1`` = source magnified into the target
    (interpolation blur); ``> 1`` = source subsampled (detail discarded / aliasing). Cameras, probes,
    backend / batching / broadcasting, the ``*_width_px`` semantics, and the pinhole-only FOV guard are all
    exactly as in :func:`compute_resample_uv_map_from_intrinsics`.

    Args:
        source_model, source_fx, source_fy, source_cx, source_cy, source_distortion_params,
        source_width_px, source_height_px, target_model, target_fx, target_fy, target_cx, target_cy,
        target_distortion_params, target_width_px, target_height_px, device, dtype, probe_u, probe_v:
            As in :func:`compute_resample_uv_map_from_intrinsics`.
        step_px: Forward-difference step in **target** pixels (default ``1.0``).

    Returns:
        :class:`EffectiveResolutionMap` ``{"ori_pixel_area": (b, *), "valid": (b, *)}`` in the inferred
        backend (source px^2 per target px; ``valid`` = source pixel in-bounds AND orientation preserved,
        i.e. ``det J > 0`` — excludes the barrel fold-over).

    Raises:
        ValueError: As in :func:`compute_resample_uv_map_from_intrinsics`.
    """
    source_width, source_height, use_torch, pu, pv, source_cam, target_cam = _resample_probe_setup(
        source_model,
        source_fx,
        source_fy,
        source_cx,
        source_cy,
        source_distortion_params,
        source_width_px,
        source_height_px,
        target_model,
        target_fx,
        target_fy,
        target_cx,
        target_cy,
        target_distortion_params,
        target_width_px,
        target_height_px,
        device,
        dtype,
        probe_u,
        probe_v,
    )

    def P(px: torch.Tensor, py: torch.Tensor):
        """Target-frame probe px (b, *) -> source px (b, *) each."""
        return _probe_to_source_px(source_cam, target_cam, px, py)

    s = float(step_px)
    src_x0, src_y0 = P(pu, pv)  # P(x, y)            (b, *)
    src_x1, src_y1 = P(pu + s, pv)  # P(x + step, y)
    src_x2, src_y2 = P(pu, pv + s)  # P(x, y + step)
    # J = d(src_px)/d(target_px) by forward difference; its columns are the source displacement to the
    # probe step_px further in x / y. ori_pixel_area = |det J| = |cross(d/dx, d/dy)| = source px^2 / px.
    dxdx, dydx = (src_x1 - src_x0) / s, (src_y1 - src_y0) / s  # d src_x / d x, d src_y / d x
    dxdy, dydy = (src_x2 - src_x0) / s, (src_y2 - src_y0) / s  # d src_x / d y, d src_y / d y
    det = dxdx * dydy - dxdy * dydx  # signed (b, *); +1 for the identity map
    ori_pixel_area = det.abs()  # (b, *)
    in_src = (src_x0 >= 0.0) & (src_x0 <= source_width) & (src_y0 >= 0.0) & (src_y0 <= source_height)  # (b, *)
    valid = in_src & (det > 0.0)  # orientation test drops the barrel fold-over (det flips sign there)

    if use_torch:
        return {"ori_pixel_area": ori_pixel_area, "valid": valid}
    return {"ori_pixel_area": ori_pixel_area.cpu().numpy(), "valid": valid.cpu().numpy()}


def compute_effective_resolution_from_intrinsics(
    model: str,
    fx: T.Union[float, np.ndarray, torch.Tensor],  # scalar or (b,)
    fy: T.Union[float, np.ndarray, torch.Tensor],
    cx: T.Union[float, np.ndarray, torch.Tensor],
    cy: T.Union[float, np.ndarray, torch.Tensor],
    distortion_params: T.Optional[T.Union[np.ndarray, torch.Tensor]],  # (b, k) | (k,) | None
    width_px: int,
    height_px: int,
    device: T.Optional[torch.device] = None,
    dtype: T.Optional[torch.dtype] = None,
    step_px: float = 1.0,
    probe_u: T.Optional[T.Union[np.ndarray, torch.Tensor]] = None,  # (b, *) | None
    probe_v: T.Optional[T.Union[np.ndarray, torch.Tensor]] = None,  # (b, *) | None
) -> "EffectiveResolutionMap":
    """Effective resolution of undistorting images to a pinhole, per probed pixel, batched.

    For each probe (a pixel in the **undistorted** / pinhole frame defined by ``(fx, fy, cx, cy)``),
    measures how much **source** (distorted) image area it samples — the local area scale of the same
    probe -> source-pixel map ``P`` that :func:`compute_undistort_uv_map_from_intrinsics` builds. With
    ``J = d(src_px)/d(probe_px)``, the result is ``ori_pixel_area = |det J|`` (source px^2 per
    undistorted px):

        - ``== 1``:
            no resolution change (the pixel is neither stretched nor shrinked).
        - ``< 1``:
            the source is **magnified** into the output
            -> effective-resolution loss (interpolation blur)
            -> no missing information at the pixel
        - ``> 1``: the source is **subsampled**
            -> source detail discarded.
            -> might have aliasing (since we subsample).

    Because ``K`` is shared (undistort in place at native focal), the optical-axis probe has
    ``ori_pixel_area == 1`` exactly — no rescale needed.

    Finite difference, not an analytic Jacobian:
        ``J`` is taken by a **forward finite difference at ``step_px``** (default 1 native pixel) — the
        source displacement to the probe ``step_px`` further in x and in y — and ``ori_pixel_area`` is
        the cross product of those two displacements. The step is independent of probe spacing, so a
        sparse / subsampled probe set yields the true *local* resolution at each point (identical to a
        full grid at matching points), not a coarsened average.

    Probes, intrinsics, ``width_px`` / ``height_px`` (the source extent), backend, batching and
    broadcasting are all exactly as in :func:`compute_undistort_uv_map_from_intrinsics`.

    Args:
        model: Camera-model name, case-insensitive.
        fx, fy, cx, cy: The camera's pinhole intrinsics in pixels, each scalar or ``(b,)``.
        distortion_params: ``(b, k)`` (or ``(k,)`` / ``None``) distortion-only coeffs
            (:func:`get_distortion_params` output); a leading dim of ``1`` broadcasts over the batch.
        width_px, height_px: **Source** image resolution in pixels (validity bound; also the default
            probe grid when ``probe_u`` / ``probe_v`` are ``None``).
        device, dtype: Optional torch placement for the computation / returned maps.
        step_px: Forward-difference step in (undistorted) pixels (default ``1.0`` = one native pixel).
        probe_u, probe_v: ``(b, *)`` sample locations in the undistorted pixel frame, same shape;
            ``None`` (default) uses the ``(1, height_px, width_px)`` pixel-center grid. Pass ``(1, *)``
            to share one probe set across the batch.

    Returns:
        :class:`EffectiveResolutionMap` ``{"ori_pixel_area": (b, *), "valid": (b, *)}`` in the
        inferred backend (``*`` is the probe's trailing shape, ``(height_px, width_px)`` for the
        default grid; torch if any input is a ``torch.Tensor``, else numpy).

    Raises:
        ValueError: If ``model`` is unknown, the probes mismatch in shape, or a probed ray reaches
            >= 90 degrees off-axis (a >= 180 degree FOV no pinhole can represent).
    """
    # Pinhole-target special case of compute_effective_resolution_resample_from_intrinsics:
    # target = pinhole with the same K and resolution as the source's pinhole part.
    return compute_effective_resolution_resample_from_intrinsics(
        source_model=model,
        source_fx=fx,
        source_fy=fy,
        source_cx=cx,
        source_cy=cy,
        source_distortion_params=distortion_params,
        source_width_px=width_px,
        source_height_px=height_px,
        target_model="PINHOLE",
        target_fx=fx,
        target_fy=fy,
        target_cx=cx,
        target_cy=cy,
        target_distortion_params=None,
        target_width_px=width_px,
        target_height_px=height_px,
        device=device,
        dtype=dtype,
        step_px=step_px,
        probe_u=probe_u,
        probe_v=probe_v,
    )


def compute_effective_resolution_colmap(
    camera_colmap: Camera,
    width_px: T.Optional[int] = None,
    height_px: T.Optional[int] = None,
    step_px: float = 1.0,
) -> "EffectiveResolutionMap":
    """Effective resolution of undistorting a COLMAP camera's images to pinhole, per output pixel.

    COLMAP wrapper around :func:`compute_effective_resolution_from_intrinsics`, paralleling
    :func:`compute_undistort_uv_map_colmap`: the output pinhole uses
    ``K = _pinhole_intrinsic_params(camera_colmap)`` (scaled if ``width_px`` / ``height_px`` differ from
    the native resolution), and undistorts in place (source = output). See
    :func:`compute_effective_resolution_from_intrinsics` for the metric and conventions.

    Args:
        camera_colmap: The raw COLMAP :class:`Camera`.
        width_px: Output width. Defaults to the camera's native ``width`` (intrinsics scaled if different).
        height_px: Output height. Defaults to the camera's native ``height``.
        step_px: Forward-difference step in output pixels (default ``1.0``).

    Returns:
        A dict (:class:`EffectiveResolutionMap`) with keys:
            - ``"ori_pixel_area"`` (torch.Tensor): ``(h, w)`` float64, source px^2 sampled per output
              pixel (``< 1`` = magnification / effective-resolution loss).
            - ``"valid"`` (torch.Tensor): ``(h, w)`` bool, True where the output pixel maps inside the
              source image and orientation is preserved (excludes the barrel fold-over).

    Raises:
        ValueError: If the camera model is unknown, or a fisheye/FOV camera spans >= 180 degrees.
    """
    native_w, native_h = int(camera_colmap.width), int(camera_colmap.height)
    width = native_w if width_px is None else int(width_px)
    height = native_h if height_px is None else int(height_px)

    fx, fy, cx, cy = _pinhole_intrinsic_params(camera_colmap)
    # Scale the intrinsics if the requested resolution differs from the COLMAP-native one.
    sx, sy = width / native_w, height / native_h
    fx, cx = fx * sx, cx * sx
    fy, cy = fy * sy, cy * sy

    extra = get_distortion_params(camera_colmap.model, camera_colmap.params)  # (k,) numpy -> numpy maps
    res = compute_effective_resolution_from_intrinsics(
        model=camera_colmap.model,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        distortion_params=extra,
        width_px=width,
        height_px=height,
        step_px=step_px,
    )
    # The batched core returns (1, h, w) numpy for this single camera; squeeze the batch and return torch.
    return {
        "ori_pixel_area": torch.from_numpy(res["ori_pixel_area"][0]),  # (h, w)
        "valid": torch.from_numpy(res["valid"][0]),  # (h, w) bool
    }


def undistort_to_pinhole_from_intrinsics(
    image: T.Union[np.ndarray, torch.Tensor],  # (b, h, w, c) | (b, h, w)
    model: str,
    intrinsic: T.Union[np.ndarray, torch.Tensor],  # (b, 3, 3) | (3, 3)
    distortion_params: T.Optional[T.Union[np.ndarray, torch.Tensor]],  # (b, k) | (k,) | None
    interpolation_mode: str = "bilinear",
    padding_mode: str = "zeros",
) -> "UndistortedImage":
    """Undistort a batch of images to the pinhole defined by their 3x3 intrinsics.

    Batched, intrinsics-keyed core shared by the COLMAP :func:`undistort_to_pinhole` wrapper
    and the plibs ``Camera`` path. Resamples each ``image[i]`` (taken with the camera
    ``intrinsic[i]`` + ``distortion_params[i]`` of the given ``model``) so it matches the
    distortion-free pinhole with the same ``intrinsic[i]``. The undistort map comes from
    :func:`compute_undistort_uv_map_from_intrinsics` and is applied with
    :func:`plibs.utils.uv_sampling` (``grid_sample``), so the pixel convention matches
    plibs/COLMAP (centers at ``*.5``). Expect black borders where the output samples outside
    the source — flagged by ``valid_mask``.

    The math runs in torch. ``image`` may be ``np.ndarray`` (detected and converted, restored
    on exit) or ``torch.Tensor``. All images in the batch share one ``model`` and resolution
    ``(h, w)``; an ``intrinsic`` / ``distortion_params`` with a leading dim of ``1`` broadcasts
    over the image batch. ``intrinsic`` is assumed to be at the image resolution.

    Args:
        image: ``(b, h, w, c)`` or ``(b, h, w)`` distorted images.
        model: Camera-model name, case-insensitive.
        intrinsic: ``(b, 3, 3)`` (or ``(3, 3)``) pinhole intrinsics at the image resolution.
        distortion_params: ``(b, k)`` (or ``(k,)`` / ``None`` pinhole) distortion-only coeffs
            (:func:`get_distortion_params` output).
        interpolation_mode: ``uv_sampling`` mode, ``"bilinear"`` (RGB) or ``"nearest"`` (labels).
        padding_mode: ``uv_sampling`` out-of-image fill, ``"zeros"`` / ``"border"`` / ``"reflection"``.

    Returns:
        A dict with keys:
            - ``"image"``: undistorted images, same backend / shape / dtype as the input.
            - ``"valid_mask"``: ``(b, h, w)`` bool (same backend) — True where the output pixel
              sampled from inside the source image.

    Raises:
        ValueError: If the model is unknown, or any camera spans >= 180 degrees.
    """
    model = _normalize_model_name(model)
    was_numpy = isinstance(image, np.ndarray)
    img_t = torch.as_tensor(np.asarray(image)) if was_numpy else image
    b, h, w = int(img_t.shape[0]), int(img_t.shape[1]), int(img_t.shape[2])

    # Pinhole: identity (skip resampling/interp error). Return a copy + an all-valid mask.
    if model in _PINHOLE_MODELS:
        out_img = image.copy() if was_numpy else image.clone()
        valid = (
            np.ones((b, h, w), dtype=bool)
            if was_numpy
            else torch.ones((b, h, w), dtype=torch.bool, device=img_t.device)
        )
        return {"image": out_img, "valid_mask": valid}

    # Normalize to a torch float feature map (b, h, w, c), remembering how to restore it.
    orig_dtype = img_t.dtype
    squeeze_channel = img_t.ndim == 3
    if squeeze_channel:
        img_t = img_t[..., None]  # (b, h, w, 1)
    feature_map = img_t.to(dtype=torch.float32)  # (b, h, w, c)

    K = intrinsic if isinstance(intrinsic, torch.Tensor) else torch.as_tensor(np.asarray(intrinsic, dtype=np.float64))
    fx, fy, cx, cy = K[..., 0, 0], K[..., 1, 1], K[..., 0, 2], K[..., 1, 2]  # (b,) or scalar
    maps = compute_undistort_uv_map_from_intrinsics(
        model,
        fx,
        fy,
        cx,
        cy,
        distortion_params,
        width_px=w,
        height_px=h,
        device=feature_map.device,
        dtype=feature_map.dtype,
    )
    uv = maps["uv"]  # (B, h, w, 2) torch
    valid = maps["valid_mask"]  # (B, h, w)
    if uv.shape[0] == 1 and b > 1:  # broadcast a single camera's map over the image batch
        uv = uv.expand(b, -1, -1, -1)
        valid = valid.expand(b, -1, -1)

    out = uv_sampling(
        uv=uv, feature_map=feature_map, mode=interpolation_mode, padding_mode=padding_mode, uv_normalized=False
    )  # (b, h, w, c)

    # Restore dtype + original channel layout.
    if orig_dtype != torch.float32:
        if not orig_dtype.is_floating_point:
            info = torch.iinfo(orig_dtype)
            out = out.round().clamp_(min=info.min, max=info.max)
        out = out.to(dtype=orig_dtype)
    if squeeze_channel:
        out = out[..., 0]  # (b, h, w)

    valid = valid.to(device=out.device)
    if was_numpy:
        out = out.cpu().numpy()
        valid = valid.cpu().numpy()
    return {"image": out, "valid_mask": valid}


def undistort_to_pinhole_colmap(
    image: T.Union[np.ndarray, torch.Tensor],
    camera_colmap: Camera,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
) -> "UndistortedImage":
    """Undistort an image to the pinhole defined by the camera's intrinsics.

    Resamples ``image`` (taken with ``camera_colmap``) so it matches the distortion-free
    pinhole ``K = _pinhole_intrinsic_params(camera_colmap)`` — the same intrinsics
    :func:`read_as_plibs_camera` builds as its undistortion target. After undistortion,
    projecting a 3D point with that pinhole ``K`` lands on the correct pixel, so the
    undistorted image matches the loaded plibs Camera's pinhole ``intrinsic`` exactly (the
    Camera also carries the distortion model + coeffs as metadata).

    Output keeps ``image``'s resolution and the (resolution-scaled) ``K``. Resampling uses
    :func:`plibs.utils.uv_sampling` (``grid_sample``), so the pixel convention matches
    COLMAP/plibs (centers at ``*.5``) with no offset bookkeeping. Expect black borders
    where the output maps outside the source — those are flagged by ``valid_mask``.

    Args:
        image: ``(h, w)`` or ``(h, w, c)`` distorted image, ``np.ndarray`` or
            ``torch.Tensor``. May be a (uniformly) resized version of the COLMAP image.
        camera_colmap: The raw COLMAP :class:`Camera` the image was taken with.
        mode: ``uv_sampling`` interpolation, ``"bilinear"`` (RGB) or ``"nearest"`` (masks/labels).
        padding_mode: ``uv_sampling`` out-of-image fill, ``"zeros"`` / ``"border"`` / ``"reflection"``.

    Returns:
        A dict with keys:
            - ``"image"``: undistorted image, same type / shape / dtype as the input.
            - ``"valid_mask"``: ``(h, w)`` bool (numpy if input is numpy, else torch) — True
              where the output pixel sampled from inside the source image.

    Raises:
        ValueError: If the model is unknown, or a fisheye/FOV camera spans >= 180 degrees.
    """
    h_img, w_img = int(image.shape[0]), int(image.shape[1])
    native_w, native_h = int(camera_colmap.width), int(camera_colmap.height)
    fx, fy, cx, cy = _pinhole_intrinsic_params(camera_colmap)
    # Scale K to the image resolution (distortion coeffs are resolution-independent).
    sx, sy = w_img / native_w, h_img / native_h
    intrinsic = np.array([[fx * sx, 0.0, cx * sx], [0.0, fy * sy, cy * sy], [0.0, 0.0, 1.0]])  # (3, 3)
    dp = get_distortion_params(camera_colmap.model, camera_colmap.params)  # (k,)
    # Delegate to the batched core with a batch of 1, then drop the batch dim.
    out = undistort_to_pinhole_from_intrinsics(
        image[None], camera_colmap.model, intrinsic[None], dp[None], interpolation_mode=mode, padding_mode=padding_mode
    )
    return {"image": out["image"][0], "valid_mask": out["valid_mask"][0]}


def read_as_plibs_camera(
    camera_dir: str,
    max_distortion_diff_px: float = 1.0,
    ext: T.Optional[str] = None,
    load_interest_points: bool = False,
    world_coord_mode: str = "raw",
    dtype: T.Optional[torch.dtype] = None,
) -> "PlibsCameraResult":
    """Read a COLMAP model and convert it into a :class:`plibs.structures.Camera`.

    Each COLMAP registered image becomes one view (``q``-index) of the returned
    plibs camera, combining that image's pose with the intrinsics of the COLMAP
    camera it references. Views are ordered by ascending COLMAP ``image_id``, and
    the returned ``image_ids`` / ``image_filenames`` lists are aligned to that
    order so you can locate the RGB/mask file for each view.

    Convention handling (see the module docstring for the full conventions):
        Pose: COLMAP stores the **world-to-camera** pose ``H_w2c`` while plibs stores
        the **camera-to-world** pose ``H_c2w``, so the pose is inverted via
        :func:`plibs.rigid_motion.inv_homogeneous_tensors`. Both use the OpenCV
        camera axes (+x right, +y down, +z forward), so **no axis flip** is applied.

        Pixel coordinates (``uv``): COLMAP and plibs share the same pixel convention,
        so keypoint locations transfer unchanged and ``cx, cy`` need **no shift**. In
        both, ``uv`` has its origin at the **top-left of the image**, increments by 1
        per pixel, places **pixel centers at ``*.5``** (the top-left pixel center is
        ``(0.5, 0.5)``), with **``u`` pointing right** and **``v`` pointing down**.

    Args:
        camera_dir:
            Folder of the COLMAP model (same as ``path`` for :func:`read_model`);
            contains ``cameras{ext}``, ``images{ext}`` and ``points3D{ext}``.
        ext:
            Model format. ``None`` (default) auto-detects (``.bin`` then ``.txt``);
            otherwise ``".bin"`` or ``".txt"``.
        max_distortion_diff_px:
            Tolerance (in pixels) gating whether a distorted camera is accepted. A camera is
            accepted only if its worst-case distortion displacement over the image
            (:func:`compute_max_distortion_diff`) is ``<= max_distortion_diff_px``; otherwise
            a ``ValueError`` is raised. Pinhole models are always accepted (zero distortion).
            The distortion is not discarded: the returned Camera carries the model + coeffs as
            metadata and its ``intrinsic`` is the pinhole undistortion target.
            Set ``< 0`` to skip the check entirely and load any camera regardless of model or distortion —
            intended for when you will undistort the images yourself (see
            :func:`undistort_to_pinhole`). Default ``1.0``.
        load_interest_points:
            If True, also read and return the 2D keypoints per view and the 3D
            structure (``points3D.{ext}``). If False (default), ``points3D`` is not
            read at all and the interest-point entries are ``None``.
        world_coord_mode:
            How to define the world frame.
            - ``"raw"`` (default) keeps COLMAP's arbitrary world frame (``H_b2w`` is identity).
            - ``"first_frame"`` re-bases the world so the first view (smallest ``image_id``)
            sits at the origin with camera-x -> world +x, camera-y (down) -> world -z and
            camera-z (forward) -> world +y; the camera poses, ie (z-up)
            and ``points3D`` are transformed consistently and ``H_b2w`` is the transform used.
        dtype:
            Torch dtype of the camera tensors; defaults to ``torch.float32``. The
            camera is always built on CPU.

    Returns:
        A dict with keys:
            camera (:class:`plibs.structures.Camera`): batch shape ``(1, q)``;
                ``H_c2w`` is ``(1, q, 4, 4)``, ``intrinsic`` is ``(1, q, 3, 3)``,
                shared ``width_px`` / ``height_px``, on CPU. Also carries the COLMAP ``model``
                and ``(1, q, k)`` ``distortion_params``; a distortion-free model yields a
                pinhole camera with ``distortion_params=None``.
            image_ids (list[int]): length ``q``, ascending COLMAP image ids.
            image_filenames (list[str]): length ``q``, ``Image.name`` per
                view, aligned with ``image_ids``.
            colmap_cameras (list[Camera]): length ``q``, the raw COLMAP
                :class:`Camera` (intrinsics + distortion) for each view, aligned with
                ``image_ids``; pass one to :func:`undistort_to_pinhole` to undistort that view.
            points2d_uv (list[np.ndarray] | None): length ``q``; entry ``i`` is
                ``(m_i, 2)`` float64 keypoint pixel locations ``(u, v)`` for that view
                (convention above). ``None`` unless ``load_interest_points``.
            points2d_point3D_ids (list[np.ndarray] | None): length ``q``; entry
                ``i`` is ``(m_i,)`` int64, the COLMAP ``point3D_id`` each keypoint maps
                to (``-1`` if none). Index-aligned with ``points2d_uv``. ``None`` unless
                ``load_interest_points``.
            points3D (dict | None): the triangulated structure, or ``None``
                unless ``load_interest_points``. Keys:
                - ``"xyz"`` (np.ndarray): ``(n, 3)`` float64 world coords.
                - ``"rgb"`` (np.ndarray): ``(n, 3)`` uint8 color.
                - ``"ids"`` (np.ndarray): ``(n,)`` int64 COLMAP point3D ids; the
                  link target for ``points2d_point3D_ids``.
            H_b2w (np.ndarray): ``(4, 4)`` float64 transform from the original ("b")
                world frame to the returned world frame (``x_w = H_b2w @ x_b``); identity when
                ``world_coord_mode="raw"``. ``camera`` and ``points3D`` are already in the new frame.

    Raises:
        ValueError: If the format cannot be detected, the model has no registered images,
            a camera's distortion exceeds ``max_distortion_diff_px`` (unless it is ``< 0``),
            or the referenced cameras do not all share a single ``(width, height)`` resolution
            and a single camera model.
    """
    from plibs import rigid_motion
    from plibs.structures import Camera as PlibsCamera

    if dtype is None:
        dtype = torch.float32
    if world_coord_mode not in ("raw", "first_frame"):
        raise ValueError(f"world_coord_mode must be 'raw' or 'first_frame', got '{world_coord_mode}'.")

    # Resolve the model format (mirrors read_model's auto-detection).
    resolved_ext = "" if ext is None else ext
    if resolved_ext == "":
        if detect_model_format(camera_dir, ".bin"):
            resolved_ext = ".bin"
        elif detect_model_format(camera_dir, ".txt"):
            resolved_ext = ".txt"
        else:
            raise ValueError(f"Could not detect a COLMAP model in '{camera_dir}'; provide ext='.bin' or '.txt'.")

    # Read cameras + images; skip points3D unless interest points are requested
    # (points3D.{bin,txt} can be very large).
    if resolved_ext == ".txt":
        cameras = read_cameras_text(os.path.join(camera_dir, "cameras.txt"))
        images = read_images_text(os.path.join(camera_dir, "images.txt"))
        points3D = read_points3D_text(os.path.join(camera_dir, "points3D.txt")) if load_interest_points else None
    else:
        cameras = read_cameras_binary(os.path.join(camera_dir, "cameras.bin"))
        images = read_images_binary(os.path.join(camera_dir, "images.bin"))
        points3D = read_points3D_binary(os.path.join(camera_dir, "points3D.bin")) if load_interest_points else None

    if len(images) == 0:
        raise ValueError(f"COLMAP model in '{camera_dir}' has no registered images.")

    # Deterministic view order: ascending COLMAP image_id.
    image_ids = [int(i) for i in sorted(images.keys())]
    ordered_images = [images[i] for i in image_ids]

    # Validate each referenced camera: distortion within tolerance (unless the check is
    # disabled with max_distortion_diff_px < 0), a single shared resolution, and a single
    # camera model (plibs.Camera has one width/height and one model for all views). The
    # distortion is retained on the plibs Camera as metadata (model + coeffs) while the
    # intrinsic is the pinhole undistortion target, so for distorted cameras the images must
    # still be undistorted to that intrinsic before pinhole geometry is valid (see
    # undistort_to_pinhole).
    skip_distortion_check = max_distortion_diff_px < 0
    models, widths, heights = set(), set(), set()
    checked_camera_ids = set()
    for img in ordered_images:
        if img.camera_id not in cameras:
            raise ValueError(f"Image '{img.name}' references unknown camera_id {img.camera_id}.")
        cam = cameras[img.camera_id]
        widths.add(int(cam.width))
        heights.add(int(cam.height))
        models.add(cam.model.lower())
        if cam.id in checked_camera_ids:
            continue
        checked_camera_ids.add(cam.id)
        max_diff = 0.0 if _normalize_model_name(cam.model) in _PINHOLE_MODELS else compute_max_distortion_diff(cam)
        if not skip_distortion_check and max_diff > max_distortion_diff_px:
            raise ValueError(
                f"camera_id {cam.id} (e.g. image '{img.name}') model '{cam.model}' has max distortion "
                f"{max_diff:.2f}px > max_distortion_diff_px={max_distortion_diff_px}px. Undistort the images "
                f"(undistort_to_pinhole / `colmap image_undistorter`), raise max_distortion_diff_px, or set it "
                f"< 0 to load regardless."
            )
        if max_diff > 0.0 and max_distortion_diff_px > 1e-8:
            warnings.warn(
                f"camera_id {cam.id} ('{cam.model}', max {max_diff:.2f}px) is distorted; its distortion is "
                f"retained on the plibs Camera as metadata and the pinhole intrinsic is the undistortion "
                f"target. Undistort the images to that intrinsic (undistort_to_pinhole) before using pinhole "
                f"geometry.",
                stacklevel=2,
            )
    if len(widths) != 1 or len(heights) != 1:
        raise ValueError(
            f"plibs Camera requires a single shared resolution, but the model uses multiple: "
            f"widths={sorted(widths)}, heights={sorted(heights)}."
        )
    if len(models) != 1:
        raise ValueError(
            f"plibs Camera requires a single camera model, but the model uses multiple: models={sorted(models)}."
        )
    width_px = widths.pop()
    height_px = heights.pop()
    model = models.pop()

    # Build per-view intrinsics (3x3 K) and world-to-camera poses.
    q = len(ordered_images)
    intrinsic = np.zeros((q, 3, 3), dtype=np.float64)  # (q, 3, 3)
    H_w2c = np.zeros((q, 4, 4), dtype=np.float64)  # (q, 4, 4)
    distortion_params_list = []  # list of (k,) per view
    for i, img in enumerate(ordered_images):
        cam = cameras[img.camera_id]
        fx, fy, cx, cy = _pinhole_intrinsic_params(cam)  # pinhole part only; distortion kept below
        intrinsic[i, 0, 0] = fx
        intrinsic[i, 1, 1] = fy
        intrinsic[i, 0, 2] = cx
        intrinsic[i, 1, 2] = cy
        intrinsic[i, 2, 2] = 1.0

        H_w2c[i, :3, :3] = qvec2rotmat(img.qvec)  # (3, 3) world-to-camera rotation
        H_w2c[i, :3, 3] = img.tvec  # (3,) world-to-camera translation
        H_w2c[i, 3, 3] = 1.0

        view_distortion = get_distortion_params(model=cam.model.lower(), colmap_params=cam.params)  # (k,)
        distortion_params_list.append(view_distortion)
    distortion_params_np = np.stack(distortion_params_list, axis=0)  # (q, k)

    # COLMAP stores H_w2c; plibs Camera stores H_c2w -> invert (no axis flip needed).
    H_w2c_t = torch.from_numpy(H_w2c).to(dtype=dtype)  # (q, 4, 4)
    H_c2w_t = rigid_motion.inv_homogeneous_tensors(H_w2c_t)  # (q, 4, 4)
    intrinsic_t = torch.from_numpy(intrinsic).to(dtype=dtype)  # (q, 3, 3)
    distortion_params_t = torch.from_numpy(distortion_params_np).to(dtype=dtype)  # (q, k)

    camera = PlibsCamera(
        H_c2w=H_c2w_t.unsqueeze(0).float(),  # (1, q, 4, 4)
        intrinsic=intrinsic_t.unsqueeze(0).float(),  # (1, q, 3, 3)
        width_px=width_px,
        height_px=height_px,
        model=model,
        distortion_params=distortion_params_t.unsqueeze(0).float(),  # (1, q, k)
    )

    # Optionally collect 2D keypoints (uv, per view) and the 3D structure.
    points2d_uv = None
    points2d_point3D_ids = None
    points3D_out = None
    if load_interest_points:
        assert points3D is not None  # always read above when load_interest_points is True
        points2d_uv = [np.asarray(img.xys, dtype=np.float64) for img in ordered_images]  # list of (m_i, 2)
        points2d_point3D_ids = [np.asarray(img.point3D_ids, dtype=np.int64) for img in ordered_images]  # (m_i,)

        p3d_ids = sorted(points3D.keys())
        if len(p3d_ids) > 0:
            xyz = np.stack([points3D[j].xyz for j in p3d_ids], axis=0).astype(np.float64)  # (n, 3)
            rgb = np.stack([points3D[j].rgb for j in p3d_ids], axis=0).astype(np.uint8)  # (n, 3)
        else:
            xyz = np.zeros((0, 3), dtype=np.float64)
            rgb = np.zeros((0, 3), dtype=np.uint8)
        points3D_out = {
            "xyz": xyz,  # (n, 3)
            "rgb": rgb,  # (n, 3)
            "ids": np.asarray(p3d_ids, dtype=np.int64),  # (n,)
        }

    # Optionally re-express the world coordinate frame. H_b2w maps a point from the original
    # ("b") frame to the new world ("w") frame: x_w = H_b2w @ x_b. "raw" leaves it identity.
    H_b2w = np.eye(4, dtype=np.float64)  # (4, 4)
    if world_coord_mode == "raw":
        pass
    elif world_coord_mode == "first_frame":
        # Target pose of the first view: camera-x -> world +x, camera-y (down) -> world -z,
        # camera-z (forward) -> world +y, with the camera center at the world origin.
        H_c2w_target = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )  # (4, 4)
        H_c2w_first = camera.H_c2w[0, 0].numpy().astype(np.float64)  # (4, 4), first view in the raw frame
        # Solve H_b2w from  H_c2w_target = H_b2w @ H_c2w_first.
        H_b2w = H_c2w_target @ np.linalg.inv(H_c2w_first)  # (4, 4)
        # Rebase every camera (Camera.coordinate_transform does H_c2w <- H_w2n @ H_c2w).
        camera = camera.coordinate_transform(torch.from_numpy(H_b2w).reshape(1, 4, 4))
        # Move the 3D points into the new world frame too (uv and intrinsics are unaffected).
        if points3D_out is not None:
            xyz = points3D_out["xyz"]  # (n, 3)
            points3D_out["xyz"] = xyz @ H_b2w[:3, :3].T + H_b2w[:3, 3]  # (n, 3)
    else:
        raise NotImplementedError(world_coord_mode)

    return {
        "camera": camera,
        "image_ids": image_ids,
        "image_filenames": [img.name for img in ordered_images],
        "colmap_cameras": [cameras[img.camera_id] for img in ordered_images],  # images in colmap term are extrinsics
        "points2d_uv": points2d_uv,
        "points2d_point3D_ids": points2d_point3D_ids,
        "points3D": points3D_out,
        "H_b2w": H_b2w,  # (4, 4) original-frame -> returned-world-frame
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Read and write COLMAP binary and text models")
    parser.add_argument("--input_model", help="path to input model folder")
    parser.add_argument(
        "--input_format",
        choices=[".bin", ".txt"],
        help="input model format",
        default="",
    )
    parser.add_argument("--output_model", help="path to output model folder")
    parser.add_argument(
        "--output_format",
        choices=[".bin", ".txt"],
        help="output model format",
        default=".txt",
    )
    args = parser.parse_args()

    model = read_model(path=args.input_model, ext=args.input_format)
    cameras, images, points3D = model["cameras"], model["images"], model["points3D"]

    print("num_cameras:", len(cameras))
    print("num_images:", len(images))
    print("num_points3D:", len(points3D))

    if args.output_model is not None:
        write_model(
            cameras,
            images,
            points3D,
            path=args.output_model,
            ext=args.output_format,
        )


if __name__ == "__main__":
    main()
