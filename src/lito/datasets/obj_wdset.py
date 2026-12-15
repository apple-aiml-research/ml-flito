#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# The file implememts webdataset loader of prechunked tars.

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).parent.parent.parent.parent
sys.path.append(str(REPO_ROOT))

from functools import partial
import json
import os
import pathlib
import re
import time
from timeit import default_timer as timer
import traceback
import typing as T

import numpy as np
import webdataset as wds  # noqa

import torch
from torch.utils.data import IterableDataset

from lito.datasets import base
from lito.datasets.occupancy import compute_occupancy_grid, expand_occ_grid_for_mesh
from plibs import byte_dict_utils, data_utils, linalg_utils, o3d_utils, structures, utils, wds_utils


def load_json(url: str) -> T.Any:
    """
    Read a JSON file (e.g. a split dict) from a local path or an ``http(s)://`` URL.

    Args:
        url:
            str, Local path or ``http(s)://`` URL.

    Returns:
        The parsed JSON value.
    """
    if url.startswith(("http://", "https://")):
        import urllib.request  # noqa: PLC0415

        with urllib.request.urlopen(url, timeout=60) as f:
            return json.load(f)
    with open(url, "r") as f:
        return json.load(f)


def convert_camera_wrt_cond_img_space(
    *,
    dtype: torch.dtype,
    device: torch.device,
    H_c2w: T.Optional[torch.Tensor],
    H_c2w_for_cond_img: torch.Tensor,
    img_cond_ldm_cam_transformation: str = "z_up",
):
    """
    When rendering with given H_c2w for the generated Gaussians, we should transform those H_c2w to the world space
    defined by the H_c2w corresponding to the conditioning image.

    Args:
        H_c2w:
            (b, 4, 4), camera-to-world transformation
        H_c2w_for_cond_im:
            (4, 4), ground-truth c2w for the conditioning image.
        img_cond_ldm_cam_transformation:
            str, the strategy we used for transforming the conditioning image's camera pose.
    """
    if H_c2w is not None:
        bs = H_c2w.shape[0]
        assert H_c2w.shape == (bs, 4, 4), f"{H_c2w.shape=}, {bs=}"

    assert H_c2w_for_cond_img.shape == (4, 4), f"{H_c2w_for_cond_img.shape=}"

    if img_cond_ldm_cam_transformation == "y_up":
        # rotate the world coordinate so that the conditioning camera's camera pose
        # is at diag([1, -1, -1]), ie, the world is y-up
        R_w2c = H_c2w_for_cond_img[:3, :3].t()  # (3, 3)
        R_c2b = torch.tensor(
            [
                [1, 0, 0],
                [0, -1, 0],
                [0, 0, -1],
            ],
            dtype=dtype,
            device=device,
        )  # (3, 3)
        R_w2b = R_c2b @ R_w2c
        H_w2b = torch.eye(4, device=device)  # (4, 4)
        H_w2b[:3, :3] = R_w2b
    elif img_cond_ldm_cam_transformation == "z_up":
        # rotate the world coordinate so that the conditioning camera's camera pose
        # is below and the pinhole is at (r, 0, 0), ie, the world is z-up
        R_w2c = H_c2w_for_cond_img[:3, :3].t()  # (3, 3)
        R_c2b = torch.tensor(
            [
                [0, 0, -1],
                [1, 0, 0],
                [0, -1, 0],
            ],
            dtype=dtype,
            device=device,
        )  # (3, 3)
        R_w2b = R_c2b @ R_w2c
        H_w2b = torch.eye(4, device=device)  # (4, 4)
        H_w2b[:3, :3] = R_w2b
    elif img_cond_ldm_cam_transformation == "identity_rotation":
        # rotate the world coordinate so that the conditioning camera's oriention aligns with the world.
        # The pinhole is at (0, 0, -r)
        R_w2c = H_c2w_for_cond_img[:3, :3].t()  # (3, 3)
        R_c2b = torch.eye(3)  # (3, 3)
        R_w2b = R_c2b @ R_w2c
        H_w2b = torch.eye(4, device=device)  # (4, 4)
        H_w2b[:3, :3] = R_w2b
    else:
        raise ValueError(f"{img_cond_ldm_cam_transformation=}")

    if H_c2w is not None:
        H_c2w = H_w2b @ H_c2w

    ret_dict = dict(
        R_w2b=R_w2b,
        H_w2b=H_w2b,
        H_c2w=H_c2w,
    )
    return ret_dict


def extract_sample_from_byte_dict(
    byte_dict: T.Dict[str, T.Any],
    load_point: bool,
    load_rgbd_random: bool,
    load_rgbd_sphere: bool,
    load_rgbd_cond: bool,
    num_random_views: int,
    num_sphere_views: int,
    num_cond_views: int,
    max_num_voxels: int,
    printout: bool = False,
    forbidden_list: T.List = tuple(),
    min_num_points: int = -1,
    min_num_voxels: int = -1,
    target_width_px: int = None,
    target_height_px: int = None,
):
    """
    Args:
        byte_dict:
            sample_index.json
                'ori_uid': str
                'new_uid': str
                'num_points': int
                "num_rgbd_random_views": int
                "num_rgbd_sphere_views": int

                'point_info':
                    'xyz_w': 'point.xyz_w.npy'  [-1, 1]
                    'rgb': 'point.rgb.npy'   [0, 1]
                    "ray_origin_w": "point.ray_origin_w.npy",
                    "ray_direction_w": "point.ray_direction_w.npy"
                    "pinhole_idx": "point.pinhole_idx.npy",  (n, 1) uint8, index to "pinhole_w_for_points"
                    "pinhole_w_for_points": "pinhole_w_for_points.npy"  # (q, 3xyz_w)
                "rgbd_random_info":
                    "index": "rgbd_random.index.json",
                    "name": "rgbd_random",
                    "b": 1,
                    "q": 16,
                    "h": 518,
                    "w": 518
                "rgbd_sphere_info":
                    "index": "rgbd_sphere.index.json",
                    "name": "rgbd_sphere",
                    "b": 1,
                    "q": 16,
                    "h": 518,
                    "w": 518
            # rgbd random
            rgbd_random.index.json
            rgbd_random.camera.npz
            rgbd_random.{ib}-rgb_{iq}.png
            rgbd_random.{ib}-alpha_{iq}.png
            rgbd_random.{ib}-depth_{iq}.png
            rgbd_random.{ib}-normal_w_{iq}.png
            rgbd_random.{ib}-hit_map_{iq}.png
            # rgbd sphere
            rgbd_sphere.index.json
            rgbd_sphere.camera.npz
            rgbd_sphere.{ib}-rgb_{iq}.png
            rgbd_sphere.{ib}-alpha_{iq}.png
            rgbd_sphere.{ib}-depth_{iq}.png
            rgbd_sphere.{ib}-normal_w_{iq}.png
            rgbd_sphere.{ib}-hit_map_{iq}.png

    Returns:
        A dictionary containing extracted sample data with the following keys:
            uid:
                Unique identifier from byte_dict["__key__"]
            point_xyz_w:
                (n, 3) the point xyz_w
            point_rgb:
                (n, 3) or -1, the point rgb [0, 1]
            point_albedo:
                (n, 3) or -1, the point albedo [0, 1]
            point_alpha:
                (n, 1) or -1, the point albedo [0, 1]
            point_roughness_metallic:
                (n, 1) or -1, the point albedo [0, 1]
            point_ray_o:
                (n, xyz_w)
            point_ray_d:
                (n, 3xyz_w)

            rgbd_random (structures.RGBDImage, optional):
                (b=1, q, h, w) Multi-view RGBD data (if load_rgbd_random=True)
            rgbd_sphere (structures.RGBDImage, optional):
                (b=1, q, h, w) Fixed-view RGBD data (if load_rgbd_sphere=True)
            rgbd_cond (structures.RGBDImage, optional):
                (b=1, q, h, w) Fixed-view RGBD data (if load_rgbd_cond=True)
    """

    stime = timer()

    uid = byte_dict["__key__"]  # "./{uid}_{xxx}_{ooo}"

    if not uid.startswith("./"):
        uid = "./" + uid

    # print(f"url: {url}, uid: {uid}")
    # print(f"  {re.split(r'[/_]', uid)[1]}")
    # print(f" byte_dict.keys(): {byte_dict.keys()} ")

    assert re.split(r"[/_]", uid)[1] not in forbidden_list, f"{uid=}, {forbidden_list=}"

    assert "sample_index.json" in byte_dict, f"sample_index.json not found in {uid}, {byte_dict['__url__']}"
    index_dict = data_utils.load_file_from_byte_dict(
        byte_dict=byte_dict,
        filename="sample_index.json",
        start_path=None,
    )

    # print(f"loading {url}, {uid}: {index_dict=}", flush=True)

    out_dict = dict(
        uid=uid,
        shard_url=byte_dict.get("__url__", ""),
    )

    # load point
    if load_point:
        assert index_dict.get("point_info", None) is not None
        point_info = index_dict["point_info"]

        for key in [
            "xyz_w",
            "rgb",
            "normal_w",
            "ray_origin_w",
            "ray_direction_w",
            "alpha",
            "albedo",
            "roughness_metallic",
        ]:
            if key not in point_info:
                continue

            arr = torch.from_numpy(
                byte_dict_utils.load_file_from_byte_dict(
                    byte_dict=byte_dict,
                    filename=point_info[key],
                )
            )  # (n, d)
            if key == "normal_w":
                assert arr.dtype != torch.uint8, "not implemented yet"

            point_key = f"point_{key}"
            if arr.dtype == torch.uint8:
                out_dict[point_key] = arr.float() / 255  # [0, 1]
            else:
                out_dict[point_key] = arr.float()

        # check hit_map
        if min_num_points > 0:
            point_xyz_w = out_dict["point_xyz_w"]  # (n, 3)
            assert point_xyz_w.size(0) >= min_num_points, (
                f"{uid}, {out_dict['shard_url']}, only has {point_xyz_w.size(0)} points, skipped"
            )
            num_test_points = 16384
            _xyz_w = point_xyz_w[:num_test_points]  # (m, 3)
            _unique_xyz_w = torch.unique(_xyz_w, dim=0)  # (mm, 3)
            assert _unique_xyz_w.size(0) == _xyz_w.size(0), (
                f"{uid}, {out_dict['shard_url']}, {_unique_xyz_w.size(0)} points != {num_test_points}"
            )

        if "pinhole_idx" in point_info and "pinhole_w_for_points" in point_info:
            point_pinhole_qidx = torch.from_numpy(
                byte_dict_utils.load_file_from_byte_dict(
                    byte_dict=byte_dict,
                    filename=point_info["pinhole_idx"],
                )
            ).squeeze(-1)  # (n,) uint8

            pinhole_w_for_points = torch.from_numpy(
                byte_dict_utils.load_file_from_byte_dict(
                    byte_dict=byte_dict,
                    filename=point_info["pinhole_w_for_points"],
                )
            ).float()  # (q, 3xyz_w)

            if point_pinhole_qidx.dtype == torch.uint8:
                assert pinhole_w_for_points.size(0) <= 255, f"{pinhole_w_for_points.size(0)}"

            point_ray_origin_w = pinhole_w_for_points[point_pinhole_qidx.long()]  # (n, 3xyz_w)
            assert out_dict.get("point_xyz_w") is not None
            assert out_dict["point_xyz_w"].shape == point_ray_origin_w.shape, f""
            # from pinhole to point (lito convention)
            point_ray_direction_w = out_dict["point_xyz_w"] - point_ray_origin_w  # (n, 3xyz_w)
            point_ray_direction_w = torch.nn.functional.normalize(
                point_ray_direction_w,
                dim=-1,
            )  # (n, 3xyz_w)

            out_dict["point_ray_origin_direction_w"] = torch.cat(
                [
                    point_ray_origin_w,
                    point_ray_direction_w,
                ],
                dim=-1,
            )  # (n, 6)

        if (max_num_voxels is not None and max_num_voxels > 0) or (min_num_voxels is not None and min_num_voxels > 0):
            # compute number of voxels
            num_point_to_use = 100_000
            min_xyz_w = -1
            max_xyz_w = 1
            grid_size = 64
            cell_width = (max_xyz_w - min_xyz_w) / grid_size
            _xyz_w = out_dict["point_xyz_w"][:num_point_to_use]  # (nn, 3)
            occ_ijk = torch.floor((_xyz_w - min_xyz_w) / cell_width).long()  # (nn, 3ijk)
            occ_ijk = occ_ijk.clamp(min=0, max=grid_size - 1)
            occ_grid = torch.zeros(grid_size, grid_size, grid_size, dtype=torch.bool)  # (gz, gy, gx)
            occ_grid[occ_ijk[:, 2], occ_ijk[:, 1], occ_ijk[:, 0]] = True
            num_occ_cells = occ_grid.sum()
            if (max_num_voxels is not None and max_num_voxels > 0) and num_occ_cells > max_num_voxels:
                raise RuntimeError(
                    f"too many voxels {num_occ_cells}, skipped, uid: {out_dict['uid']}, url: {out_dict['shard_url']}"
                )
            if (min_num_voxels is not None and min_num_voxels > 0) and num_occ_cells < min_num_voxels:
                raise RuntimeError(
                    f"too few voxels {num_occ_cells}, skipped, uid: {out_dict['uid']}, url: {out_dict['shard_url']}"
                )

    # load rgbd_random
    if load_rgbd_random:
        multiview_info = index_dict.get("rgbd_random_info", None)
        if multiview_info is not None:
            max_q = multiview_info["q"]
            assert max_q > 0, f"{max_q=}"
            if num_random_views is None or num_random_views < 0:
                qidxs = None
            else:
                # load num_random_views
                qidxs = np.random.permutation(max_q)[:num_random_views]
                qidxs = qidxs.tolist()

            rgbd_random = structures.RGBDImage.load_from_byte_dict(
                byte_dict=byte_dict,
                prefix=multiview_info["name"],
                qidxs=qidxs,
            )

            _b, _q, _h, _w = rgbd_random.shape
            if target_height_px is None:
                target_height_px = _h
            if target_width_px is None:
                target_width_px = _w
            if target_height_px != _h or target_width_px != _w:
                rgbd_random = rgbd_random.resize(
                    new_width_px=target_width_px,
                    new_height_px=target_height_px,
                    make_hit_map_bool=True,
                    interpolation_mode="bilinear",
                )

            out_dict["rgbd_random"] = rgbd_random  # (b=1, q_random, h, w)

    # load rgbd_sphere
    if load_rgbd_sphere:
        fixedview_info = index_dict.get("rgbd_sphere_info", None)
        if fixedview_info is not None:
            max_q = fixedview_info["q"]
            assert max_q > 0, f"{max_q=}"
            if num_sphere_views is None or num_sphere_views < 0:
                qidxs = None
            else:
                # load num_random_views
                qidxs = np.random.permutation(max_q)[:num_sphere_views]
                qidxs = qidxs.tolist()

            rgbd_sphere = structures.RGBDImage.load_from_byte_dict(
                byte_dict=byte_dict,
                prefix=fixedview_info["name"],
                qidxs=qidxs,
            )

            _b, _q, _h, _w = rgbd_sphere.shape
            if target_height_px is None:
                target_height_px = _h
            if target_width_px is None:
                target_width_px = _w
            if target_height_px != _h or target_width_px != _w:
                rgbd_sphere = rgbd_sphere.resize(
                    new_width_px=target_width_px,
                    new_height_px=target_height_px,
                    make_hit_map_bool=True,
                    interpolation_mode="bilinear",
                )

            out_dict["rgbd_sphere"] = rgbd_sphere  # (b=1, q_sphere, h, w)

    # load rgbd_cond
    if load_rgbd_cond:
        cond_view_info = index_dict.get("rgbd_cond_info", None)
        if cond_view_info is not None:
            max_q = cond_view_info["q"]
            assert max_q > 0, f"{max_q=}"
            if num_cond_views is None or num_cond_views < 0:
                qidxs = None
            else:
                # load num_cond_views
                qidxs = np.random.permutation(max_q)[:num_cond_views]
                qidxs = qidxs.tolist()

            rgbd_cond = structures.RGBDImage.load_from_byte_dict(
                byte_dict=byte_dict,
                prefix=cond_view_info["name"],
                qidxs=qidxs,
            )

            _b, _q, _h, _w = rgbd_cond.shape
            if target_height_px is None:
                target_height_px = _h
            if target_width_px is None:
                target_width_px = _w
            if target_height_px != _h or target_width_px != _w:
                rgbd_cond = rgbd_cond.resize(
                    new_width_px=target_width_px,
                    new_height_px=target_height_px,
                    make_hit_map_bool=True,
                    interpolation_mode="bilinear",
                )

            out_dict["rgbd_cond"] = rgbd_cond  # (b=1, q_sphere, h, w)

    ttime = timer() - stime
    out_dict["total_decoding_time"] = ttime  # secs

    return out_dict


def extract_sample_from_vpg_byte_dict(
    byte_dict: T.Dict[str, T.Any],
    num_random_views: int,
    num_sphere_views: int,
    min_num_points: int = -1,
):
    """
    Args:
        byte_dict:
            {uid}.index.json
            {uid}.camera.npz
            {uid}.{ib}-rgb_{iq}.png
            {uid}.{ib}-alpha_{iq}.png
            {uid}.{ib}-depth_{iq}.png
            {uid}.{ib}-normal_w_{iq}.png
            {uid}.{ib}-hit_map_{iq}.png

    Returns:
        A dictionary containing extracted sample data with the following keys:
            uid:
                Unique identifier from byte_dict["__key__"]

            rgbd_random (structures.RGBDImage, optional):
                (b=1, q, h, w) Multi-view RGBD data (if load_rgbd_random=True)
            rgbd_sphere (structures.RGBDImage, optional):
                (b=1, q, h, w) Fixed-view RGBD data (if load_rgbd_sphere=True)
    """

    url = byte_dict.get("__url__", "")
    uid = byte_dict["__key__"]  # "./{uid}_{xxx}_{ooo}"

    if not uid.startswith("./"):
        uid = "./" + uid

    # print(f"url: {url}, uid: {uid}")
    # print(f"  {re.split(r'[/_]', uid)[1]}")
    # print(f" byte_dict.keys(): {byte_dict.keys()} ")

    assert "index.json" in byte_dict, f"index.json not found in {uid}, {byte_dict['__url__']}"
    index_dict = data_utils.load_file_from_byte_dict(
        byte_dict=byte_dict,
        filename="index.json",
        start_path=None,
    )
    max_q = index_dict["q"]
    # print(f"uid: {uid}, max_q: {max_q}")

    assert num_sphere_views >= 0, "do not support -1"
    assert num_random_views >= 0, "do not support -1"

    total_views = num_random_views + num_sphere_views
    qidxs = np.random.permutation(max_q)[:total_views]
    qidxs = qidxs.tolist()

    qidxs_sphere = qidxs[:num_sphere_views]
    qidxs_random = qidxs[num_sphere_views : num_sphere_views + num_random_views]
    rgbd_sphere = structures.RGBDImage.load_from_byte_dict(
        byte_dict=byte_dict,
        prefix=None,
        qidxs=qidxs_sphere,
    )  # (b=1, num_sphere_views, h, w)
    # print(f"rgbd_sphere: {rgbd_sphere.rgb.shape}")

    # check hit_map
    if min_num_points > 0:
        total_points = rgbd_sphere.hit_map.sum()
        assert total_points >= min_num_points, f"{uid} only has {total_points} points, skipped"

    rgbd_random = structures.RGBDImage.load_from_byte_dict(
        byte_dict=byte_dict,
        prefix=None,
        qidxs=qidxs_random,
    )  # (b=1, num_random_views, h, w)
    # print(f"rgbd_random: {rgbd_random.rgb.shape}")

    out_dict = dict(
        uid=uid,
        shard_url=url,
        rgbd_sphere=rgbd_sphere,
        rgbd_random=rgbd_random,  # (b=1, q_random, h, w)
    )
    return out_dict


def repeat_sample(
    data: T.Iterator,
    num_repeat: int,
):
    for d in data:
        for i in range(num_repeat):
            yield d


def _seeded_shuffle(
    data: T.Iterator,
    base_seed: int,
    max_life: int,
    bufsize: int,
    initial: int,
):
    """
    Shuffle buffer whose RNG is reproducible across JOBS, not merely across ranks.

    Both underlying shufflers fall back to `random.Random(pid + time.time())` when given neither
    `rng` nor `seed` (`wds_utils.shuffle_with_life`, `webdataset/filters.py::_shuffle`), so two
    runs of one config never draw the same sample order. Passing a `base_seed` removes that.

    This runs in the DATALOADER WORKER -- `create_webdataset` only composes it, in the parent,
    where `pytorch_worker_seed()` would still report worker 0 -- so mixing the worker seed in
    here is what keeps every (rank, worker) on its own stream while leaving the whole thing a
    pure function of `base_seed`.

    Args:
        data:
            Iterator of raw samples (byte dicts), i.e. pre-decode.
        base_seed:
            Run-level seed. None -> the legacy wall-clock behaviour, i.e. not reproducible.
        max_life:
            Times a sample may be re-emitted from the buffer. <= 1 -> a plain shuffle.
        bufsize:
            Shuffle buffer size, in samples.
        initial:
            Samples buffered before the first yield.

    Yields:
        Shuffled samples, one at a time.
    """
    # `make_seed` folds its args through `hash()`, which is randomized per process for str but is
    # the identity for int -- so both of these MUST stay ints or reproducibility silently dies.
    seed = None if base_seed is None else wds.utils.make_seed(int(base_seed), wds.utils.pytorch_worker_seed())
    if max_life <= 1:
        yield from wds.filters.shuffle(bufsize, initial=initial, seed=seed)(data)
    else:
        yield from wds_utils.shuffle_with_life(
            data,
            max_life=max_life,
            bufsize=bufsize,
            initial=initial,
            seed=seed,
        )


def url_to_cache_name(url: str):
    """
    Flat cache filename for a shard URL, e.g. ``https://host/a/b.tar`` -> ``host_a_b.tar``.

    A ``pipe:`` command (e.g. ``pipe:curl -s https://host/a/b.tar``) is named after the first URL in it.
    """
    for part in url.split(" "):
        match = re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://(.+)$", part)
        if match is not None:
            return match.group(1).replace("/", "_")
    return url


class ObjIterableDataset(IterableDataset):
    """
    This is an iterable dataset implemented based on webdataset.

    My understanding of the webdataset:
    1. When resampled = True, different dataloader workers on different nodes sample different shards randomly, and
    they use different local random seeds inside webdataset (based on worker id, rank, and epoch)
    2. The global random seed for each dataloader worker is controlled by pytorch and still need to be set by us to make
    sure they are different.
    3. Webdataaset reads each tar file sequentially and put the data into the shuffle buffer.
    4. The data from shuffle buffer is read out in random order (different for each worker and rank)
    5. We can use persistent worker = True

    """

    def __init__(
        self,
        shard_blobby_urls: T.List[str],  # local paths, http(s) URLs or `pipe:` commands of the tar shards
        batch_size: int,
        mode: str,
        mode_config_dict: T.Dict[str, T.Any] = None,
        nsamples: int = -1,  # 10000 (-1, unlimited),
        num_random_views: int = -1,
        num_sphere_views: int = -1,
        num_cond_views: int = 0,
        target_height_px: int = None,
        target_width_px: int = None,
        min_num_voxels: int = -1,
        max_num_voxels: int = -1,
        printout: bool = False,
        max_num_shards_to_use: int = None,
        wds_buffer_size: int = 64,  # say 1 sample take 50MB, 200 samples take 10GB, per gpu, per worker
        wds_cache_size_tb: int = 10,  # for a100, -1: unlimited
        wds_use_cache: bool = False,
        wds_cache_dir: str = "artifacts/wds_cache",
        forbidden_uid_list: T.List[str] = tuple(),
        img_cond_ldm_cam_transformation: str | None = None,
        img_cond_ldm_scene_renormalize_scale_threshold: float | None = None,
        # for mesh-related occupancy processing
        for_mesh_occ_num_points_to_use: int = 65536,
        for_mesh_occ_grid_res: int = 64,
        for_mesh_occ_method: str = "torch",
        for_mesh_overfit: bool = False,
        for_mesh_min_num_occ_to_add: int = 0,
        for_mesh_max_num_occ_to_add: int = 0,
        for_mesh_occ_expand_type: T.Optional[str] = None,
        # other
        debug_num_repeat: int = 1,
        debug_byte_dict_repeat: int = 1,
        min_num_points: int = -1,
        wds_sample_life: int = 1,
        wds_seed: int = None,
    ):
        """
        Args:
            shard_blobby_urls:
                list of the tar shards: local paths, http(s) URLs, or webdataset `pipe:` commands
            num_random_views:
                number of rgbd_random images to load. -1: load all available
            num_sphere_views:
                number of rgbd_sphere images to load. -1: load all available
            batch_size:
                It is recommended to batch in dataset when using iterable dataset.
                This is helpful when using streaming datasets. For example, if
                batch inside dataloader, the dataloader may be waiting for
                the dataset to download new shard and idles (causing entire problem
                to wait if it is the turn of the dataloading worker to emit batch).
            wds_use_cache:
                whether to use save shard locally and resue
            wds_cache_dir:
                if not None, will save tar files into the dir. The tar files will only be used
                when fully downloaded
                https://github.com/webdataset/webdataset/blob/main/FAQ.md?plain=1#L1168
            mode_config_dict:
                per-mode extras.
            forbidden_uid_list:
                list of str, containing the uid that should not be used (eg, specific test case we
                want to preserve for testing).
            img_cond_ldm_cam_transformation:
                this specifies how we want to rotate the camera pose corresponding to the conditioning images.
                It is important to make the camera pose the same across data
                to ease the job of generative model training.
            img_cond_ldm_scene_renormalize_scale_threshold:
                if not None, this specifies the minimum rescaling factor that we will bear when training for generative
                model after aligning the conditioning view's corresponding camera pose.
            for_mesh_overfit:
                if True, we will always use a fixed set of xyz_w instead of randomly sampling.
            wds_seed:
                Run-level seed making the SAMPLE STREAM reproducible across JOBS, so two runs of
                the same config see the same objects in the same order. None (default) -> the
                legacy behaviour, which is not reproducible: both the shard draw and the shuffle
                buffer seed themselves from the wall clock and the pid. See `create_webdataset`
                for what it pins and `_seeded_shuffle` for how it is mixed per (rank, worker).
                It does NOT by itself give two jobs the same batch at the same iteration -- the
                dataloader must also run `in_order=True`, see `lito.datasets.base._get_dataloader`.
        """
        self.shard_blobby_urls = shard_blobby_urls
        self.batch_size = batch_size
        self.nsamples = nsamples
        self.num_random_views = num_random_views
        self.num_sphere_views = num_sphere_views
        self.num_cond_views = num_cond_views
        self.target_height_px = target_height_px
        self.target_width_px = target_width_px
        self.min_num_voxels = min_num_voxels
        self.max_num_voxels = max_num_voxels
        self.printout = printout
        self.wds_buffer_size = wds_buffer_size
        self.wds_cache_size_tb = wds_cache_size_tb
        self.wds_cache_dir = wds_cache_dir
        self.wds_use_cache = wds_use_cache
        self.wds_sample_life = wds_sample_life
        self.wds_seed = wds_seed
        self.mode = mode
        self.mode_config_dict = mode_config_dict if mode_config_dict is not None else dict()
        self.forbidden_uid_list = forbidden_uid_list
        self.img_cond_ldm_cam_transformation = img_cond_ldm_cam_transformation
        self.img_cond_ldm_scene_renormalize_scale_threshold = img_cond_ldm_scene_renormalize_scale_threshold
        self.debug_num_repeat = max(1, debug_num_repeat)
        self.debug_byte_dict_repeat = max(1, debug_byte_dict_repeat)
        self.min_num_points = min_num_points
        if self.mode == "all":
            self.load_point = True
            self.load_rgbd_random = True
            self.load_rgbd_sphere = True
            self.load_rgbd_cond = True
        elif self.mode == "tokenizer":
            self.load_point = True
            self.load_rgbd_random = True
            self.load_rgbd_sphere = False
            self.load_rgbd_cond = False
        elif self.mode == "lito_tokenizer":
            self.load_point = True
            self.load_rgbd_random = True
            self.load_rgbd_sphere = False
            self.load_rgbd_cond = False
        elif self.mode == "flexible_tokenizer":
            # construct points by backprojecting rgbd_sphere to support more points
            self.load_point = False
            self.load_rgbd_random = True
            self.load_rgbd_sphere = True
            self.load_rgbd_cond = False
        elif self.mode == "vpg_tokenizer":
            assert self.num_sphere_views + self.num_random_views <= 150
        elif self.mode == "vpg_preprocess_tokenizer":
            assert self.num_sphere_views + self.num_random_views <= 150
        elif self.mode == "vpg_tokenizer_with_pcd":
            self.load_point = True
            self.load_rgbd_random = True
            self.load_rgbd_sphere = False
            self.load_rgbd_cond = False
        elif self.mode == "vpg_generator_with_pcd_with_cond":
            self.load_point = True
            self.load_rgbd_random = False
            self.load_rgbd_sphere = False
            self.load_rgbd_cond = True
        elif self.mode == "voxel":
            self.load_point = True
            self.load_rgbd_random = False
            self.load_rgbd_sphere = False
            self.load_rgbd_cond = False
        elif self.mode == "mesh":
            self.load_point = True
            self.load_rgbd_random = True
            self.load_rgbd_sphere = False
            self.load_rgbd_cond = False
        elif self.mode == "img_cond_ldm":
            self.load_point = True
            self.load_rgbd_random = False
            self.load_rgbd_sphere = True
            self.load_rgbd_cond = False
        elif self.mode == "img_cond_ldm_with_rgbd_cond":
            self.load_point = True
            self.load_rgbd_random = False
            self.load_rgbd_sphere = False
            self.load_rgbd_cond = True
        elif self.mode == "img_cond_ldm_with_rgbd_cond_or_sphere":
            self.load_point = True
            self.load_rgbd_random = False
            self.load_rgbd_sphere = True
            self.load_rgbd_cond = True
        elif self.mode == "lito_img_cond_ldm_with_rgbd_cond_or_sphere":
            self.load_point = True
            self.load_rgbd_random = False
            self.load_rgbd_sphere = True
            self.load_rgbd_cond = True
        elif self.mode == "mvimgnet":
            self.load_point = False
            self.load_rgbd_random = True
            self.load_rgbd_sphere = False
            self.load_rgbd_cond = False
        else:
            raise NotImplementedError

        if max_num_shards_to_use is not None and max_num_shards_to_use > 0:
            self.shard_blobby_urls = self.shard_blobby_urls[:max_num_shards_to_use]

        self.for_mesh_occ_num_points_to_use = for_mesh_occ_num_points_to_use
        self.for_mesh_occ_grid_res = for_mesh_occ_grid_res
        self.for_mesh_occ_method = for_mesh_occ_method
        self.for_mesh_overfit = for_mesh_overfit
        self.for_mesh_min_num_occ_to_add = for_mesh_min_num_occ_to_add
        self.for_mesh_max_num_occ_to_add = for_mesh_max_num_occ_to_add
        self.for_mesh_occ_expand_type = for_mesh_occ_expand_type

        # create webdataset
        self.create_webdataset()

        self.rng = np.random.default_rng()

    def create_webdataset(self):
        """create webdataset (an iterable dataset)."""

        # decode byte to data
        if self.mode in ["vpg_tokenizer", "vpg_preprocess_tokenizer"]:
            extract_func = partial(
                extract_sample_from_vpg_byte_dict,
                # byte_dict=byte_dict,
                num_random_views=self.num_random_views,
                num_sphere_views=self.num_sphere_views,
                min_num_points=self.min_num_points,
            )
        else:
            extract_func = partial(
                extract_sample_from_byte_dict,
                # byte_dict=byte_dict,
                load_point=self.load_point,
                load_rgbd_random=self.load_rgbd_random,
                load_rgbd_sphere=self.load_rgbd_sphere,
                load_rgbd_cond=self.load_rgbd_cond,
                num_random_views=self.num_random_views,
                num_sphere_views=self.num_sphere_views,
                num_cond_views=self.num_cond_views,
                min_num_voxels=self.min_num_voxels,
                max_num_voxels=self.max_num_voxels,
                printout=False,
                forbidden_list=self.forbidden_uid_list,
                min_num_points=self.min_num_points,
                target_width_px=self.target_width_px,
                target_height_px=self.target_height_px,
            )

        if self.wds_cache_dir is not None and self.wds_use_cache:
            os.makedirs(self.wds_cache_dir, exist_ok=True)

        self.webdataset = wds.WebDataset(
            list(self.shard_blobby_urls),  # local paths, http(s) URLs or `pipe:` commands (webdataset's gopen)
            handler=wds.handlers.warn_and_continue,  # wds.handlers.warn_and_continue, # wds.handlers.reraise_exception
            resampled=True,  # create endless stream of samples (different samples for different workers and nodes), see `ResampledShardList`
            shardshuffle=False,  # since we set resampled=True, no need to shuffle shards
            cache_size=int(self.wds_cache_size_tb * (1024**4)),
            cache_dir=self.wds_cache_dir if self.wds_use_cache else None,
            url_to_name=url_to_cache_name,  # wdset has bug that at v1.0.2, it does not used the function
            nodesplitter=wds.split_by_node,
            workersplitter=wds.split_by_worker,
        )

        # ---- PIN THE SHARD DRAW ------------------------------------------------------------
        # `resampled=True` makes `wds.WebDataset` append `ResampledShardList(urls)` with NO seed
        # arguments (webdataset/compat.py), so it takes the `deterministic=False` default and
        # mixes os.getpid(), time.time_ns() and os.urandom(4) into its seed
        # (webdataset/shardlists.py). Two jobs therefore never draw the same shard sequence, and
        # no value in the config can change that -- `wds.WebDataset` forwards neither `seed` nor
        # `deterministic`. `ResampledShards.__iter__` reads both attributes at ITERATION time, so
        # setting them after construction is enough, and it still folds in `worker_seed()`
        # (= rank * 1000 + worker) and its own `epoch`: every (rank, worker) keeps a distinct
        # stream and re-iteration still advances it. Only the run-to-run randomness is removed.
        if self.wds_seed is not None:
            shard_stage = self.webdataset.pipeline[0]
            assert isinstance(shard_stage, wds.ResampledShards), f"{type(shard_stage)=}"
            shard_stage.deterministic = True
            shard_stage.seed = int(self.wds_seed)

        # shuffle pool size (should be large to ensure mixing/randomness)
        # we put shuffle before map, so this means we buffer the raw data (which should usually be more compact)
        if self.wds_buffer_size > 0:
            if self.wds_sample_life > 1:
                print(f"using shuffle_with_{self.wds_sample_life}_lives")
            # One wrapper for both branches so the seed is derived in the WORKER; see
            # `_seeded_shuffle`. `wds_seed=None` reproduces the old wall-clock behaviour exactly.
            shuffle_func = partial(
                _seeded_shuffle,
                # iter
                base_seed=self.wds_seed,
                max_life=self.wds_sample_life,
                bufsize=self.wds_buffer_size,
                # the default initial=100 causes problem when using pytorch dataloader + multiworker without shuffle buffer.
                initial=0,
            )
            self.webdataset = self.webdataset.compose(shuffle_func)

        if self.debug_byte_dict_repeat > 1:
            repeat_func = partial(
                repeat_sample,
                # iter
                num_repeat=self.debug_byte_dict_repeat,
            )
            self.webdataset = self.webdataset.compose(repeat_func)

        # decode byte into data (e.g., tensor)
        self.webdataset = self.webdataset.map(
            extract_func,
            handler=wds.handlers.warn_and_continue,  # wds.handlers.warn_and_continue  # wds.handlers.reraise_exception
        )

        # make sure we have at least `batch_size` number of samples available
        # when yielding one sample
        self.webdataset = self.webdataset.listed(
            batchsize=self.batch_size,
            partial=False,
        )

        if self.nsamples is not None and self.nsamples > 0:
            self.webdataset = self.webdataset.with_epoch(self.nsamples)  # controls how many samples form an epoch

    def reset(self):
        """Should be called before every epoch (before dataloader creates new threads)."""
        worker_info = torch.utils.data.get_worker_info()
        assert worker_info is None

    def process_for_all(self, sample_dict: T.Dict[str, T.Any]):
        return sample_dict

    def process_for_voxel(self, sample_dict: T.Dict[str, T.Any]):
        """
        Args:
            sample_dict:
                uid (str):
                    Unique identifier from byte_dict["__key__"]

        Returns:
            # point
            point_xyz_w (torch.Tensor):
                (n, 3), Point coordinates in world space, [-1, 1]
            point_rgb (torch.Tensor, optional):
                (n, 3) or -1, Point RGB colors, [0, 1]
            point_normal_w (torch.Tensor, optional):
                (n, 3) or -1, Point normals in world space
        """
        # compute point
        point_xyz_w = sample_dict["point_xyz_w"]  # (n, 3)
        point_rgb = sample_dict["point_rgb"] * 2 - 1  # (n, 3) [-1, 1]
        point_ray_o = sample_dict["point_ray_origin_w"]  # (n, 3)
        point_ray_d = sample_dict["point_ray_direction_w"]  # (n, 3)
        point_plucker = utils.get_plucker_representation(
            ray_origin=point_ray_o,  # (n, 3)
            ray_direction=point_ray_d,  # (n, 3)
        )  # (n, 6)

        # compile out_dict
        out_dict = dict(
            dset_type="tokenizer",
            uid=sample_dict["uid"],
            shard_url=sample_dict["shard_url"],
            # point
            point_xyz_w=point_xyz_w,  # (n, 3xyz_w)  [-1, 1]
            point_rgb=point_rgb,  # (n, 3rgb)  [0, 1] or -1
            point_normal_w=-1,
            point_ray_o=point_ray_o,  # (n, 3xyz_w)
            point_ray_d=point_ray_d,  # (n, 3xyz_w)
            point_plucker=point_plucker,  # (n, 6)
        )

        return out_dict

    def process_for_tokenizer(self, sample_dict: T.Dict[str, T.Any]):
        """
        Args:
            sample_dict:
                uid (str):
                    Unique identifier from byte_dict["__key__"]
                point_xyz_w (torch.Tensor):
                    (n, 3) Point coordinates in world space, [-1, 1]
                point_rgb (torch.Tensor, optional):
                    (n, 3) Point RGB colors, [0, 1]
                point_normal_w (torch.Tensor, optional):
                    (n, 3) Point normals in world space
                point_ray_origin_w (torch.Tensor, optional):
                    (n, 3)
                point_ray_direction_w (torch.Tensor, optional):
                    (n, 3)
                rgbd_random (structures.RGBDImage, optional):
                    (b=1, q, h, w) Multi-view RGBD data
        Returns:
            # point
            point_xyz_w (torch.Tensor):
                (n, 3), Point coordinates in world space, [-1, 1]
            point_rgb (torch.Tensor, optional):
                (n, 3) or -1, Point RGB colors, [-1, 1]
            point_normal_w (torch.Tensor, optional):
                (num_frames, n, 3) or -1, Point normals in world space
            point_plucker:
                (n, 6)
            point_ray_o:
                (n, xyz_w)
            point_ray_d:
                (n, 3xyz_w)

            # rgbd random
            rgb_ori:
                (q, 3rgb, h, w) or -1, [0, 1] the loaded views
            H_c2w:
                (q, 4, 4) or -1, camera pose of the loaded views
            intrinsic:
                (q, 3, 3) or -1, camera intrinsics of the loaded views
            rgb_mask:
                (q, 1, h, w) float, [0, 1]  alpha map
            hit_mask:
                (q, 1, h, w) bool, hit map
            normal_w:
                (q, 3xyz, h, w) or -1, [-1, 1] the loaded views
            z_c:
                (q, 1, h, w)
            keep_ray_t_z_c_bug:
                always False
        """

        # compute point
        point_xyz_w = sample_dict["point_xyz_w"]  # (n, 3)
        point_rgb = sample_dict["point_rgb"] * 2 - 1  # (n, 3) [-1, 1]
        point_ray_o = sample_dict["point_ray_origin_w"]  # (n, 3)
        point_ray_d = sample_dict["point_ray_direction_w"]  # (n, 3)
        point_plucker = utils.get_plucker_representation(
            ray_origin=point_ray_o,  # (n, 3)
            ray_direction=point_ray_d,  # (n, 3)
        )  # (n, 6)

        # gather rgbd random
        rgbd: structures.RGBDImage = sample_dict["rgbd_random"]  # (b=1, num_views, h, w)
        _, q, h, w = rgbd.shape
        rgbd_dict = dict(
            rgb_ori=rgbd.rgb.squeeze(0).permute(0, 3, 1, 2),  # (num_views, 3rgb, h, w) [0, 1]
            z_c=rgbd.depth.reshape(q, 1, h, w),  # (num_views, 1, h, w)
            normal_w=rgbd.normal_w.squeeze(0).permute(0, 3, 1, 2),  # num_views, 3xyz, h, w)
            hit_mask=rgbd.hit_map.bool().reshape(q, 1, h, w),  #  (num_views, 1, h, w) bool
            rgb_mask=rgbd.other_maps["alpha"].reshape(q, 1, h, w),  #  (num_views, 1, h, w) bool
            H_c2w=rgbd.camera.H_c2w.squeeze(0),  # (num_views, 4, 4)
            intrinsic=rgbd.camera.intrinsic.squeeze(0),  # (num_views, 3, 3)
            keep_ray_t_z_c_bug=False,
        )

        # compile out_dict
        out_dict = dict(
            dset_type="tokenizer",
            uid=sample_dict["uid"],
            shard_url=sample_dict["shard_url"],
            # point
            point_xyz_w=point_xyz_w,  # (n, 3xyz_w)  [-1, 1]
            point_rgb=point_rgb,  # (n, 3rgb)  [0, 1] or -1
            point_normal_w=-1,
            point_ray_o=point_ray_o,  # (n, 3xyz_w)
            point_ray_d=point_ray_d,  # (n, 3xyz_w)
            point_plucker=point_plucker,  # (n, 6)
            point_ray_origin_direction_w=torch.cat([point_ray_o, point_ray_d], dim=-1),  # (n, 6)
            # rgbd random
            **rgbd_dict,
        )

        return out_dict

    def process_for_lito_tokenizer(self, sample_dict: T.Dict[str, T.Any]):
        """
        Args:
            sample_dict:
                uid (str):
                    Unique identifier from byte_dict["__key__"]
                point_xyz_w (torch.Tensor):
                    (n, 3) Point coordinates in world space, [-1, 1]
                point_rgb (torch.Tensor, optional):
                    (n, 3) Point RGB colors, [0, 1]
                point_normal_w (torch.Tensor, optional):
                    (n, 3) Point normals in world space
                point_ray_origin_w (torch.Tensor, optional):
                    (n, 3)
                point_ray_direction_w (torch.Tensor, optional):
                    (n, 3)
                rgbd_random (structures.RGBDImage, optional):
                    (b=1, q, h, w) Multi-view RGBD data
        Returns:
            # point
            point_xyz_w (torch.Tensor):
                (n, 3), Point coordinates in world space, [0, 1]
            point_rgb (torch.Tensor, optional):
                (n, 3) or -1, Point RGB colors, [0, 1]
            point_ray_origin_direction_w (torch.Tensor, optional):
                (n, 6) or -1, first 3 dimension is ray origin, the next 3 dimension is ray direction

            rgbd_dict_random:
                rgb:
                    (q, h, w, 3rgb) [0, 1], straight
                depth:
                    (q, h, w)
                normal_w:
                    (q, h, w, 3xyz_w) in world coordinate
                hit_map:
                    (q, h, w) bool
                alpha:
                    (q, h, w, 1) [0, 1]
                other_maps:
                    dict, each value is (q, h, w, d)

                H_c2w:
                    (1, q, 4, 4)  camera pose
                intrinsic:
                    (1, q, 3, 3)  camera intrinsics
        """

        # compute point
        pdict = dict(
            point_xyz_w=sample_dict["point_xyz_w"],  # (n, 3xyz_w)  [-1, 1]
            point_rgb=sample_dict.get("point_rgb"),  # (n, 3rgb) [0, 1]
            point_normal_w=sample_dict.get("point_normal_w"),  # (n, 3xyz_w)
            point_alpha=sample_dict.get("point_alpha"),  # (n, 1) [0, 1]
            point_albedo=sample_dict.get("point_albedo"),  # (n, 3rgb) [0, 1]
            point_roughness_metallic=sample_dict.get("point_roughness_metallic"),  # (n, 2) [0, 1]
            point_ray_origin_direction_w=sample_dict.get("point_ray_origin_direction_w"),  # (n, 6)
        )
        if pdict["point_ray_origin_direction_w"] is None:
            point_ray_o = sample_dict["point_ray_origin_w"]  # (n, 3)
            point_ray_d = sample_dict["point_ray_direction_w"]  # (n, 3)
            assert point_ray_o is not None and point_ray_d is not None
            point_ray_origin_direction_w = torch.cat([point_ray_o, point_ray_d], dim=-1)
            pdict["point_ray_origin_direction_w"] = point_ray_origin_direction_w

        # gather rgbd random
        rgbd: structures.RGBDImage = sample_dict["rgbd_random"]  # (b=1, num_views, h, w)
        rgbd_dict_random = dict(
            rgb=rgbd.rgb,  # (1, num_views, h, w, 3rgb) [0, 1] straight
            depth=rgbd.depth,  # (1, num_views, h, w)
            normal_w=rgbd.normal_w,
            hit_map=rgbd.hit_map,
            alpha=rgbd.other_maps.get("alpha", None),  # (1, num_views, h, w, 1) [0, 1]
            albedo=rgbd.other_maps.get("albedo", None),  # (1, num_views, h, w, 3) [0, 1]
            roughness_metallic=rgbd.other_maps.get("roughness_metallic", None),  # (1, num_views, h, w, 2) [0, 1]
            H_c2w=rgbd.camera.H_c2w,  # (1, num_views, 4, 4)
            intrinsic=rgbd.camera.intrinsic,  # (1, num_views, 3, 3)
        )

        for key in pdict:
            if pdict[key] is None:
                pdict[key] = -1

        for key in rgbd_dict_random:
            if rgbd_dict_random[key] is None:
                rgbd_dict_random[key] = -1
            if isinstance(rgbd_dict_random[key], torch.Tensor):
                rgbd_dict_random[key] = rgbd_dict_random[key].squeeze(0)

        # compile out_dict
        out_dict = dict(
            dset_type="lito_tokenizer",
            uid=sample_dict["uid"],
            shard_url=sample_dict["shard_url"],
            # point
            **pdict,
            #
            rgbd_dict_random=rgbd_dict_random,  # (q, h, w)
            total_decoding_time=sample_dict["total_decoding_time"],  # float, secs
        )

        return out_dict

    def process_for_flexible_tokenizer(self, sample_dict: T.Dict[str, T.Any]):
        """
        Args:
            sample_dict:
                uid (str):
                    Unique identifier from byte_dict["__key__"]
                rgbd_random (structures.RGBDImage):
                    (b=1, q, h, w) Multi-view RGBD data
                rgbd_sphere (structures.RGBDImage):
                    (b=1, q, h, w) Multi-view RGBD data
        Returns:
            rgbd_dict_random:
                rgb:
                    (1, q, h, w, 3rgb) [0, 1], straight
                depth:
                    (1, q, h, w)
                normal_w:
                    (1, q, h, w, 3xyz_w) in world coordinate
                hit_map:
                    (1, q, h, w) bool
                alpha:
                    (1, q, h, w, 1) [0, 1]

                H_c2w:
                    (1, q, 4, 4)  camera pose
                intrinsic:
                    (1, q, 3, 3)  camera intrinsics

            rgbd_dict_sphere:
        """
        # gather rgbd random
        rgbd: structures.RGBDImage = sample_dict["rgbd_random"]  # (b=1, num_views, h, w)
        rgbd_dict_random = dict(
            rgb=rgbd.rgb,  # (1, num_views, h, w, 3rgb) [0, 1] straight
            depth=rgbd.depth,  # (1, num_views, h, w)
            normal_w=rgbd.normal_w,
            hit_map=rgbd.hit_map,
            alpha=rgbd.other_maps.get("alpha", None),  # (1, num_views, h, w, 1) [0, 1]
            H_c2w=rgbd.camera.H_c2w,  # (1, num_views, 4, 4)
            intrinsic=rgbd.camera.intrinsic,  # (1, num_views, 3, 3)
            keep_ray_t_z_c_bug=False,
        )
        for key in rgbd_dict_random:
            if rgbd_dict_random[key] is None:
                rgbd_dict_random[key] = -1

        # gather rgbd random
        rgbd: structures.RGBDImage = sample_dict["rgbd_sphere"]  # (b=1, num_views, h, w)
        rgbd_dict_sphere = dict(
            rgb=rgbd.rgb,  # (1, num_views, h, w, 3rgb) [0, 1] straight
            depth=rgbd.depth,  # (1, num_views, h, w)
            normal_w=rgbd.normal_w,
            hit_map=rgbd.hit_map,
            alpha=rgbd.other_maps.get("alpha", None),  # (1, num_views, h, w, 1) [0, 1]
            H_c2w=rgbd.camera.H_c2w,  # (1, num_views, 4, 4)
            intrinsic=rgbd.camera.intrinsic,  # (1, num_views, 3, 3)
            keep_ray_t_z_c_bug=False,
        )
        for key in rgbd_dict_sphere:
            if rgbd_dict_sphere[key] is None:
                rgbd_dict_sphere[key] = -1

        # compile out_dict
        out_dict = dict(
            dset_type="flexible_tokenizer",
            uid=sample_dict["uid"],
            shard_url=sample_dict["shard_url"],
            rgbd_dict_random=rgbd_dict_random,  # (1, q, h, w)
            rgbd_dict_sphere=rgbd_dict_sphere,  # (1, q, h, w)
        )

        return out_dict

    def process_for_vpg_tokenizer(self, sample_dict: T.Dict[str, T.Any]):
        """
        Args:
            sample_dict:
                uid (str):
                    Unique identifier from byte_dict["__key__"]
                rgbd_random (structures.RGBDImage):
                    (b=1, q, h, w) Multi-view RGBD data
                rgbd_sphere (structures.RGBDImage):
                    (b=1, q, h, w) Multi-view RGBD data
        Returns:
            rgbd_dict_random:
                rgb:
                    (q, h, w, 3rgb) [0, 1], straight
                depth:
                    (q, h, w)
                normal_w:
                    (q, h, w, 3xyz_w) in world coordinate
                hit_map:
                    (q, h, w) bool
                alpha:
                    (q, h, w, 1) [0, 1]
                other_maps:
                    dict, each value is (q, h, w, d)

                H_c2w:
                    (1, q, 4, 4)  camera pose
                intrinsic:
                    (1, q, 3, 3)  camera intrinsics

            rgbd_dict_sphere:
        """
        # gather rgbd random
        rgbd: structures.RGBDImage = sample_dict["rgbd_random"]  # (b=1, num_views, h, w)
        rgbd = rgbd.contiguous()
        # print(f"rgbd_random.shape = {rgbd.rgb.shape}")
        rgbd_dict_random = dict(
            rgb=rgbd.rgb,  # (1, num_views, h, w, 3rgb) [0, 1] straight
            depth=rgbd.depth,  # (1, num_views, h, w)
            normal_w=rgbd.normal_w,
            hit_map=rgbd.hit_map,
            alpha=rgbd.other_maps.get("alpha", None),  # (1, num_views, h, w, 1) [0, 1]
            albedo=rgbd.other_maps.get("albedo", None),  # (1, num_views, h, w, 3) [0, 1]
            roughness_metallic=rgbd.other_maps.get("roughness_metallic", None),  # (1, num_views, h, w, 2) [0, 1]
            H_c2w=rgbd.camera.H_c2w,  # (1, num_views, 4, 4)
            intrinsic=rgbd.camera.intrinsic,  # (1, num_views, 3, 3)
        )
        for key in rgbd_dict_random:
            if rgbd_dict_random[key] is None:
                rgbd_dict_random[key] = -1
            if isinstance(rgbd_dict_random[key], torch.Tensor):
                rgbd_dict_random[key] = rgbd_dict_random[key].squeeze(0)

        # gather rgbd random
        rgbd: structures.RGBDImage = sample_dict["rgbd_sphere"]  # (b=1, num_views, h, w)
        rgbd = rgbd.contiguous()
        # print(f"rgbd_sphere.shape = {rgbd.rgb.shape}")
        rgbd_dict_sphere = dict(
            rgb=rgbd.rgb,  # (1, num_views, h, w, 3rgb) [0, 1] straight
            depth=rgbd.depth,  # (1, num_views, h, w)
            normal_w=rgbd.normal_w,
            hit_map=rgbd.hit_map,
            alpha=rgbd.other_maps.get("alpha", None),  # (1, num_views, h, w, 1) [0, 1]
            albedo=rgbd.other_maps.get("albedo", None),  # (1, num_views, h, w, 3) [0, 1]
            roughness_metallic=rgbd.other_maps.get("roughness_metallic", None),  # (1, num_views, h, w, 2) [0, 1]
            H_c2w=rgbd.camera.H_c2w,  # (1, num_views, 4, 4)
            intrinsic=rgbd.camera.intrinsic,  # (1, num_views, 3, 3)
        )
        for key in rgbd_dict_sphere:
            if rgbd_dict_sphere[key] is None:
                rgbd_dict_sphere[key] = -1
            if isinstance(rgbd_dict_sphere[key], torch.Tensor):
                rgbd_dict_sphere[key] = rgbd_dict_sphere[key].squeeze(0)

        # compile out_dict
        out_dict = dict(
            dset_type="vpg_tokenizer",
            uid=sample_dict["uid"],
            shard_url=sample_dict["shard_url"],
            rgbd_dict_random=rgbd_dict_random,  # (q, h, w)
            rgbd_dict_sphere=rgbd_dict_sphere,  # (q, h, w)
        )

        return out_dict

    def process_for_vpg_preprocess_tokenizer(self, sample_dict: T.Dict[str, T.Any]):
        """
        Args:
            sample_dict:
                uid (str):
                    Unique identifier from byte_dict["__key__"]
                rgbd_random (structures.RGBDImage):
                    (b=1, q, h, w) Multi-view RGBD data
                rgbd_sphere (structures.RGBDImage):
                    (b=1, q, h, w) Multi-view RGBD data
        Returns:
            rgbd_dict_random:
                rgb:
                    (q, h, w, 3rgb) [0, 1], straight
                depth:
                    (q, h, w)
                normal_w:
                    (q, h, w, 3xyz_w) in world coordinate
                hit_map:
                    (q, h, w) bool
                alpha:
                    (q, h, w, 1) [0, 1]
                other_maps:
                    dict, each value is (q, h, w, d)

                H_c2w:
                    (1, q, 4, 4)  camera pose
                intrinsic:
                    (1, q, 3, 3)  camera intrinsics

            rgbd_dict_sphere:
        """
        # gather rgbd random
        rgbd: structures.RGBDImage = sample_dict["rgbd_random"]  # (b=1, num_views, h, w)
        rgbd = rgbd.contiguous()
        # print(f"rgbd_random.shape = {rgbd.rgb.shape}")
        rgbd_dict_random = dict(
            rgb=rgbd.rgb,  # (1, num_views, h, w, 3rgb) [0, 1] straight
            depth=rgbd.depth,  # (1, num_views, h, w)
            normal_w=rgbd.normal_w,
            hit_map=rgbd.hit_map,
            alpha=rgbd.other_maps.get("alpha", None),  # (1, num_views, h, w, 1) [0, 1]
            albedo=rgbd.other_maps.get("albedo", None),  # (1, num_views, h, w, 3) [0, 1]
            roughness_metallic=rgbd.other_maps.get("roughness_metallic", None),  # (1, num_views, h, w, 2) [0, 1]
            H_c2w=rgbd.camera.H_c2w,  # (1, num_views, 4, 4)
            intrinsic=rgbd.camera.intrinsic,  # (1, num_views, 3, 3)
        )

        # extract points from rgbd sphere
        rgbd: structures.RGBDImage = sample_dict["rgbd_sphere"]  # (b=1, num_views, h, w)
        num_points = 3_000_000
        with torch.autocast(device_type="cpu", enabled=False):
            odict = utils.compute_xyz_w_and_select_random_points(
                z_map=rgbd.depth,  # (b, q, h, w)
                hit_map=torch.logical_and(rgbd.hit_map, rgbd.other_maps["alpha"].squeeze(-1) > 0.999)
                if rgbd.other_maps is not None and rgbd.other_maps.get("alpha", None) is not None
                else rgbd.hit_map,  # (b, q, h, w)
                intrinsic=rgbd.camera.intrinsic,  # (b, q, 3, 3)
                H_c2w=rgbd.camera.H_c2w,
                num_points=num_points,
                other_maps=[
                    rgbd.rgb,
                    rgbd.normal_w,
                    rgbd.other_maps.get("albedo", None),
                    rgbd.other_maps.get("roughness_metallic", None),
                ],
                return_pinhole_w=True,
            )
            point_xyz_w = odict["xyz_w"]  # (b, n, 3xyz_w)
            point_rgb = odict["other_maps"][0]  # (b, n, 3rgb) [0, 1] or None
            point_normal_w = odict["other_maps"][1]  # (b, n, 3xyz_w) or None
            point_albedo = odict["other_maps"][2]  # (b, n, 3rgb) [0, 1]
            point_roughness_metallic = odict["other_maps"][3]  # (b, n, 2) [0, 1]

            point_ray_direction_w = torch.nn.functional.normalize(
                point_xyz_w - odict["pinhole_w"],
                dim=-1,
            )  # (b, n, 3xyz_w)

            point_ray_origin_direction_w = torch.cat(
                [
                    odict["pinhole_w"],
                    point_ray_direction_w,
                ],
                dim=-1,
            )  # (b, n, 6)

            pdict = dict(
                point_xyz_w=point_xyz_w,  # (b=1, n, 3xyz_w)
                point_rgb=point_rgb,  # (b=1, n, 3rgb) [0, 1] or None
                point_normal_w=point_normal_w,  # (b=1, n, 3xyz_w) or None
                point_albedo=point_albedo,  # (b=1, n, 3rgb) [0, 1]
                point_roughness_metallic=point_roughness_metallic,  # (b=1, n, 2) [0, 1]
                point_ray_origin_direction_w=point_ray_origin_direction_w,  # (b=1, n, 6)
            )

        for key in pdict:
            if pdict[key] is None:
                pdict[key] = -1
            if isinstance(pdict[key], torch.Tensor):
                pdict[key] = pdict[key].squeeze(0)

        for key in rgbd_dict_random:
            if rgbd_dict_random[key] is None:
                rgbd_dict_random[key] = -1
            if isinstance(rgbd_dict_random[key], torch.Tensor):
                rgbd_dict_random[key] = rgbd_dict_random[key].squeeze(0)

        # compile out_dict
        out_dict = dict(
            dset_type="vpg_preprocess_tokenizer",
            uid=sample_dict["uid"],
            shard_url=sample_dict["shard_url"],
            **pdict,
            rgbd_dict_random=rgbd_dict_random,  # (q, h, w)
        )

        return out_dict

    def process_for_vpg_tokenizer_with_pcd(self, sample_dict: T.Dict[str, T.Any]):
        """
        Args:
            sample_dict:
                uid (str):
                    Unique identifier from byte_dict["__key__"]
                point_xyz_w (torch.Tensor):
                    (n, 3) Point coordinates in world space, [-1, 1]
                point_rgb (torch.Tensor, optional):
                    (n, 3) Point RGB colors, [0, 1]
                point_normal_w (torch.Tensor, optional):
                    (n, 3) Point normals in world space
                point_ray_origin_w (torch.Tensor, optional):
                    (n, 3)
                point_ray_direction_w (torch.Tensor, optional):
                    (n, 3)
                rgbd_random (structures.RGBDImage, optional):
                    (b=1, q, h, w) Multi-view RGBD data
        Returns:
            # point
            point_xyz_w (torch.Tensor):
                (n, 3), Point coordinates in world space, [0, 1]
            point_rgb (torch.Tensor, optional):
                (n, 3) or -1, Point RGB colors, [0, 1]
            point_normal_w (torch.Tensor, optional):
                (num_frames, n, 3) or -1, Point normals in world space

            rgbd_dict_random:
                rgb:
                    (q, h, w, 3rgb) [0, 1], straight
                depth:
                    (q, h, w)
                normal_w:
                    (q, h, w, 3xyz_w) in world coordinate
                hit_map:
                    (q, h, w) bool
                alpha:
                    (q, h, w, 1) [0, 1]
                other_maps:
                    dict, each value is (q, h, w, d)

                H_c2w:
                    (1, q, 4, 4)  camera pose
                intrinsic:
                    (1, q, 3, 3)  camera intrinsics

        Notes:
            vpg data is scale by [-0.5, 0.5]. We will convert it to [-1, 1].

        """

        # convert [-0.5, 0.5] to [-1, 1]
        with torch.autocast(device_type=sample_dict["point_xyz_w"].device.type, enabled=False):
            sample_dict["point_ray_origin_w"] = sample_dict["point_ray_origin_w"] * 2
            sample_dict["point_xyz_w"] = sample_dict["point_xyz_w"] * 2
            sample_dict["rgbd_random"].depth = sample_dict["rgbd_random"].depth * 2
            sample_dict["rgbd_random"].camera.H_c2w[..., :3, 3] = (
                sample_dict["rgbd_random"].camera.H_c2w[..., :3, 3] * 2
            )

        # get point
        if sample_dict.get("point_ray_origin_w") is not None and sample_dict.get("point_ray_direction_w") is not None:
            point_ray_origin_direction_w = torch.cat(
                [
                    sample_dict["point_ray_origin_w"],  # (n, 3)  [-1, 1]
                    sample_dict["point_ray_direction_w"],  # (n, 3)
                ],
                dim=-1,
            )  # (n, 6)
        else:
            point_ray_origin_direction_w = None

        pdict = dict(
            point_xyz_w=sample_dict["point_xyz_w"],  # (n, 3xyz_w)  [-1, 1]
            point_rgb=sample_dict.get("point_rgb"),  # (n, 3rgb) [0, 1]
            point_normal_w=sample_dict.get("point_normal_w"),  # (n, 3xyz_w)
            point_alpha=sample_dict.get("point_alpha"),  # (n, 1) [0, 1]
            point_albedo=sample_dict.get("point_albedo"),  # (n, 3rgb) [0, 1]
            point_roughness_metallic=sample_dict.get("point_roughness_metallic"),  # (n, 2) [0, 1]
            point_ray_origin_direction_w=point_ray_origin_direction_w,  # (n, 6)
        )

        # sometimes point normal is nan
        point_valid_mask = None
        for key, arr in pdict.items():
            if arr is None:
                continue
            if point_valid_mask is None:
                point_valid_mask = arr.isfinite().all(dim=-1)  # (n,)
            else:
                point_valid_mask = torch.logical_and(point_valid_mask, arr.isfinite().all(dim=-1))  # (n,)
        if point_valid_mask is not None:
            for key, arr in pdict.items():
                if arr is None:
                    continue
                pdict[key] = arr[point_valid_mask]  # (n, d)

        if self.min_num_points > 0 and pdict["point_xyz_w"].size(0) < self.min_num_points:
            assert print(
                f"{sample_dict['uid']}, {sample_dict['shard_url']}, only has {pdict['point_xyz_w'].size(0)} valid points"
            )

        # gather rgbd random
        rgbd: structures.RGBDImage = sample_dict["rgbd_random"]  # (b=1, num_views, h, w)
        rgbd_dict_random = dict(
            rgb=rgbd.rgb,  # (1, num_views, h, w, 3rgb) [0, 1] straight
            depth=rgbd.depth,  # (1, num_views, h, w)
            normal_w=rgbd.normal_w,
            hit_map=rgbd.hit_map,
            alpha=rgbd.other_maps.get("alpha", None),  # (1, num_views, h, w, 1) [0, 1]
            albedo=rgbd.other_maps.get("albedo", None),  # (1, num_views, h, w, 3) [0, 1]
            roughness_metallic=rgbd.other_maps.get("roughness_metallic", None),  # (1, num_views, h, w, 2) [0, 1]
            H_c2w=rgbd.camera.H_c2w,  # (1, num_views, 4, 4)
            intrinsic=rgbd.camera.intrinsic,  # (1, num_views, 3, 3)
        )

        for key in pdict:
            if pdict[key] is None:
                pdict[key] = -1

        for key in rgbd_dict_random:
            if rgbd_dict_random[key] is None:
                rgbd_dict_random[key] = -1
            if isinstance(rgbd_dict_random[key], torch.Tensor):
                rgbd_dict_random[key] = rgbd_dict_random[key].squeeze(0)

        # compile out_dict
        out_dict = dict(
            dset_type="vpg_tokenizer_with_pcd",
            uid=sample_dict["uid"],
            shard_url=sample_dict["shard_url"],
            **pdict,
            rgbd_dict_random=rgbd_dict_random,  # (q, h, w)
            total_decoding_time=sample_dict["total_decoding_time"],  # float, secs
        )

        return out_dict

    def process_for_vpg_generator_with_pcd_with_cond(self, sample_dict: T.Dict[str, T.Any]):
        """
        Args:
            sample_dict:
                uid (str):
                    Unique identifier from byte_dict["__key__"]
                point_xyz_w (torch.Tensor):
                    (n, 3) Point coordinates in world space, [-1, 1]
                point_rgb (torch.Tensor, optional):
                    (n, 3) Point RGB colors, [0, 1]
                point_normal_w (torch.Tensor, optional):
                    (n, 3) Point normals in world space
                point_ray_origin_w (torch.Tensor, optional):
                    (n, 3)
                point_ray_direction_w (torch.Tensor, optional):
                    (n, 3)
                rgbd_random (structures.RGBDImage, optional):
                    (b=1, q, h, w) Multi-view RGBD data
                rgbd_cond (structures.RGBDImage, optional):
                    (b=1, q, h, w) Multi-view RGBD data
        Returns:
            # point
            point_xyz_w (torch.Tensor):
                (n, 3), Point coordinates in world space, [0, 1]
            point_rgb (torch.Tensor, optional):
                (n, 3) or -1, Point RGB colors, [0, 1]
            point_normal_w (torch.Tensor, optional):
                (num_frames, n, 3) or -1, Point normals in world space

            rgbd_dict_random:
                rgb:
                    (q, h, w, 3rgb) [0, 1], straight
                depth:
                    (q, h, w)
                normal_w:
                    (q, h, w, 3xyz_w) in world coordinate
                hit_map:
                    (q, h, w) bool
                alpha:
                    (q, h, w, 1) [0, 1]
                other_maps:
                    dict, each value is (q, h, w, d)

                H_c2w:
                    (1, q, 4, 4)  camera pose
                intrinsic:
                    (1, q, 3, 3)  camera intrinsics

            rgbd_dict_cond:
                rgb:
                    (q, h, w, 3rgb) [0, 1], straight
                alpha:
                    (q, h, w, 1) [0, 1]
                H_c2w:
                    (1, q, 4, 4)  camera pose
                intrinsic:
                    (1, q, 3, 3)  camera intrinsics

        Notes:
            1. vpg data is scale by [-0.5, 0.5]. We will convert it to [-1, 1].

            2. We use the first cond image in rgbd_cond as the input view.
            Ie, we assume the order of rgbd_cond is already randomized ---
            don't use `num_cond_views` = -1.

        """

        # convert [-0.5, 0.5] to [-1, 1]
        with torch.autocast(device_type=sample_dict["point_xyz_w"].device.type, enabled=False):
            sample_dict["point_ray_origin_w"] = sample_dict["point_ray_origin_w"] * 2
            sample_dict["point_xyz_w"] = sample_dict["point_xyz_w"] * 2
            if sample_dict.get("rgbd_random", None) is not None:
                sample_dict["rgbd_random"].depth = sample_dict["rgbd_random"].depth * 2
                sample_dict["rgbd_random"].camera.H_c2w[..., :3, 3] = (
                    sample_dict["rgbd_random"].camera.H_c2w[..., :3, 3] * 2
                )
            if sample_dict["rgbd_cond"].depth is not None:
                sample_dict["rgbd_cond"].depth = sample_dict["rgbd_cond"].depth * 2
            sample_dict["rgbd_cond"].camera.H_c2w[..., :3, 3] = sample_dict["rgbd_cond"].camera.H_c2w[..., :3, 3] * 2

        ## rotate the coordinate so the input conditioning is at (r, 0, 0) z-up
        _H_c2w = sample_dict["rgbd_cond"].camera.H_c2w[0, 0]  # (4, 4)
        R_w2c = _H_c2w[:3, :3].t()  # (3, 3)
        # b-coordinate is the new world coordinate
        R_c2b = torch.tensor(
            [
                [0, 0, -1],
                [1, 0, 0],
                [0, -1, 0],
            ],
            dtype=torch.float,
            device=_H_c2w.device,
        )  # (3, 3), ie, new camera x is (0, 1, 0), y is (0, 0, -1), z is (-1, 0, 0)
        R_w2b = R_c2b @ R_w2c

        # rotate point_xyz_w first
        arr = sample_dict["point_xyz_w"]
        arr = linalg_utils.matmul(
            R_w2b,  # (3, 3)
            arr.unsqueeze(-1),  # (n, 3, 1)
        ).squeeze(-1)  # (n, 3)
        sample_dict["point_xyz_w"] = arr  # (n, 3)

        # After rotation, xyz_w could be out of bounding box of [-1, 1].
        # If that happens, we need to scale it.
        point_xyz_w_max_abs = torch.abs(sample_dict["point_xyz_w"]).max()
        if point_xyz_w_max_abs <= 1.0:
            scene_renormalize_scale = 1.0
            should_renormalize = False
        else:
            scene_renormalize_scale = 1.0 / point_xyz_w_max_abs
            should_renormalize = True

        if self.img_cond_ldm_scene_renormalize_scale_threshold is not None:
            # NOTE: since this is a IterableDataset and we have `try...except...` in the __iter__ function.
            # So we can safely raise Error here.
            assert scene_renormalize_scale >= self.img_cond_ldm_scene_renormalize_scale_threshold, (
                f"We ignore data that will be shrinked too much as {scene_renormalize_scale=} "
                f"with {self.img_cond_ldm_scene_renormalize_scale_threshold=}."
            )

        if should_renormalize:
            sample_dict["point_xyz_w"] = sample_dict["point_xyz_w"] * scene_renormalize_scale  # (n, 3)

        # rotate points -> scale
        for key, is_position in [
            # "point_xyz_w",  # handled above
            ["point_normal_w", False],
            ["point_ray_origin_w", True],
            ["point_ray_direction_w", True],
        ]:
            arr = sample_dict.get(key, None)
            if arr is None:
                continue

            arr = linalg_utils.matmul(
                R_w2b,  # (3, 3)
                arr.unsqueeze(-1),  # (n, 3, 1)
            ).squeeze(-1)  # (n, 3)

            if should_renormalize and is_position:
                arr = arr * scene_renormalize_scale
            sample_dict[key] = arr  # (n, 3)

        # rotate -> scale rgbd
        H_w2b = torch.eye(4, device=_H_c2w.device)  # (4, 4)
        H_w2b[:3, :3] = R_w2b
        # rgbd_cond
        rgbd: structures.RGBDImage = sample_dict["rgbd_cond"]
        rgbd.coordinate_transform(H_w2n=H_w2b.unsqueeze(0))  # in-place
        if should_renormalize:
            if rgbd.depth is not None:
                rgbd.depth = rgbd.depth * scene_renormalize_scale
            rgbd.camera.H_c2w[..., :3, 3] = rgbd.camera.H_c2w[..., :3, 3] * scene_renormalize_scale

        # rgbd_random
        if sample_dict.get("rgbd_random", None) is not None:
            rgbd: structures.RGBDImage = sample_dict["rgbd_random"]
            rgbd.coordinate_transform(H_w2n=H_w2b.unsqueeze(0))  # in-place
            if should_renormalize:
                if rgbd.depth is not None:
                    rgbd.depth = rgbd.depth * scene_renormalize_scale
                rgbd.camera.H_c2w[..., :3, 3] = rgbd.camera.H_c2w[..., :3, 3] * scene_renormalize_scale

        # make sure conditioning pose is as expected
        assert torch.allclose(
            linalg_utils.matmul(
                sample_dict["rgbd_cond"].camera.H_c2w[0, 0, :3, :3],  # (3, 3)
                R_c2b.t(),  # (3, 3)
            ),
            torch.eye(3),
            rtol=1e-4,
            atol=1e-4,
        ), f"{sample_dict['rgbd_cond'].camera.H_c2w[0, 0]}"

        # get point
        if sample_dict.get("point_ray_origin_w") is not None and sample_dict.get("point_ray_direction_w") is not None:
            point_ray_origin_direction_w = torch.cat(
                [
                    sample_dict["point_ray_origin_w"],  # (n, 3)  [-1, 1]
                    sample_dict["point_ray_direction_w"],  # (n, 3)
                ],
                dim=-1,
            )  # (n, 6)
        else:
            point_ray_origin_direction_w = None

        pdict = dict(
            point_xyz_w=sample_dict["point_xyz_w"],  # (n, 3xyz_w)  [-1, 1]
            point_rgb=sample_dict.get("point_rgb"),  # (n, 3rgb) [0, 1]
            point_normal_w=sample_dict.get("point_normal_w"),  # (n, 3xyz_w)
            point_alpha=sample_dict.get("point_alpha"),  # (n, 1) [0, 1]
            point_albedo=sample_dict.get("point_albedo"),  # (n, 3rgb) [0, 1]
            point_roughness_metallic=sample_dict.get("point_roughness_metallic"),  # (n, 2) [0, 1]
            point_ray_origin_direction_w=point_ray_origin_direction_w,  # (n, 6)
        )

        # sometimes point normal is nan
        point_valid_mask = None
        for key, arr in pdict.items():
            if arr is None:
                continue
            if point_valid_mask is None:
                point_valid_mask = arr.isfinite().all(dim=-1)  # (n,)
            else:
                point_valid_mask = torch.logical_and(point_valid_mask, arr.isfinite().all(dim=-1))  # (n,)
        if point_valid_mask is not None:
            for key, arr in pdict.items():
                if arr is None:
                    continue
                pdict[key] = arr[point_valid_mask]  # (n, d)

        if self.min_num_points > 0 and pdict["point_xyz_w"].size(0) < self.min_num_points:
            assert print(
                f"{sample_dict['uid']}, {sample_dict['shard_url']}, only has {pdict['point_xyz_w'].size(0)} valid points"
            )

        # gather rgbd random
        rgbd: structures.RGBDImage = sample_dict.get("rgbd_random", None)  # (b=1, num_views, h, w)
        if rgbd is not None:
            rgbd_dict_random = dict(
                rgb=rgbd.rgb,  # (1, num_views, h, w, 3rgb) [0, 1] straight
                depth=rgbd.depth,  # (1, num_views, h, w)
                normal_w=rgbd.normal_w,
                hit_map=rgbd.hit_map,
                alpha=rgbd.other_maps.get("alpha", None),  # (1, num_views, h, w, 1) [0, 1]
                albedo=rgbd.other_maps.get("albedo", None),  # (1, num_views, h, w, 3) [0, 1]
                roughness_metallic=rgbd.other_maps.get("roughness_metallic", None),  # (1, num_views, h, w, 2) [0, 1]
                H_c2w=rgbd.camera.H_c2w,  # (1, num_views, 4, 4)
                intrinsic=rgbd.camera.intrinsic,  # (1, num_views, 3, 3)
            )
        else:
            rgbd_dict_random = None

        # gather rgbd cond
        rgbd: structures.RGBDImage = sample_dict.get("rgbd_cond", None)  # (b=1, num_views, h, w)
        if rgbd is not None:
            assert rgbd.rgb.isfinite().all(), (
                f"{sample_dict['uid']}, {sample_dict['shard_url']}, "
                f"rgb, nan: {rgbd.rgb.isnan().any()}"
                f"inf: {rgbd.rgb.isinf().any()}"
            )
            if rgbd.other_maps.get("alpha", None) is not None:
                assert rgbd.other_maps["alpha"].isfinite().all(), (
                    f"{sample_dict['uid']}, {sample_dict['shard_url']}, "
                    f"alpha, nan: {rgbd.other_maps['alpha'].isnan().any()}"
                    f"inf: {rgbd.other_maps['alpha'].isinf().any()}"
                )

            rgbd_dict_cond = dict(
                rgb=rgbd.rgb,  # (1, num_views, h, w, 3rgb) [0, 1] straight
                # depth=rgbd.depth,  # (1, num_views, h, w)
                # normal_w=rgbd.normal_w,
                # hit_map=rgbd.hit_map,
                alpha=rgbd.other_maps.get("alpha", None),  # (1, num_views, h, w, 1) [0, 1]
                # albedo=rgbd.other_maps.get("albedo", None),  # (1, num_views, h, w, 3) [0, 1]
                # roughness_metallic=rgbd.other_maps.get("roughness_metallic", None),  # (1, num_views, h, w, 2) [0, 1]
                H_c2w=rgbd.camera.H_c2w,  # (1, num_views, 4, 4)
                intrinsic=rgbd.camera.intrinsic,  # (1, num_views, 3, 3)
            )
        else:
            rgbd_dict_cond = None

        for key in pdict:
            if pdict[key] is None:
                pdict[key] = -1

        if rgbd_dict_random is not None:
            for key in rgbd_dict_random:
                if rgbd_dict_random[key] is None:
                    rgbd_dict_random[key] = -1
                if isinstance(rgbd_dict_random[key], torch.Tensor):
                    rgbd_dict_random[key] = rgbd_dict_random[key].squeeze(0)
        else:
            rgbd_dict_random = -1

        if rgbd_dict_cond is not None:
            for key in rgbd_dict_cond:
                if rgbd_dict_cond[key] is None:
                    rgbd_dict_cond[key] = -1
                if isinstance(rgbd_dict_cond[key], torch.Tensor):
                    rgbd_dict_cond[key] = rgbd_dict_cond[key].squeeze(0)
        else:
            rgbd_dict_cond = -1

        # compile out_dict
        out_dict = dict(
            dset_type="vpg_generator_with_pcd_with_cond",
            uid=sample_dict["uid"],
            shard_url=sample_dict["shard_url"],
            **pdict,
            rgbd_dict_random=rgbd_dict_random,  # (q, h, w)
            rgbd_dict_cond=rgbd_dict_cond,  # (q, h, w)
            total_decoding_time=sample_dict["total_decoding_time"],  # float, secs
        )

        return out_dict

    def process_for_mesh(self, sample_dict: T.Dict[str, T.Any]):
        """
        Args:
            sample_dict:
                uid (str):
                    Unique identifier from byte_dict["__key__"]
                point_xyz_w (torch.Tensor):
                    (n, 3) Point coordinates in world space, [-1, 1]
                point_rgb (torch.Tensor, optional):
                    (n, 3) Point RGB colors, [0, 1]
                point_normal_w (torch.Tensor, optional):
                    (n, 3) Point normals in world space
                point_ray_origin_w (torch.Tensor, optional):
                    (n, 3)
                point_ray_direction_w (torch.Tensor, optional):
                    (n, 3)
                rgbd_random (structures.RGBDImage, optional):
                    (b=1, q, h, w) Multi-view RGBD data
        Returns:
            # point
            point_xyz_w (torch.Tensor):
                (n, 3), Point coordinates in world space, [-1, 1]
            point_rgb (torch.Tensor, optional):
                (n, 3) or -1, Point RGB colors, [-1, 1]
            point_normal_w (torch.Tensor, optional):
                (num_frames, n, 3) or -1, Point normals in world space
            point_plucker:
                (n, 6)
            point_ray_o:
                (n, xyz_w)
            point_ray_d:
                (n, 3xyz_w)

            # rgbd random
            rgb_ori:
                (q, 3rgb, h, w) or -1, [0, 1] the loaded views
            H_c2w:
                (q, 4, 4) or -1, camera pose of the loaded views
            intrinsic:
                (q, 3, 3) or -1, camera intrinsics of the loaded views
            rgb_mask:
                (q, 1, h, w) float, [0, 1]  alpha map
            hit_mask:
                (q, 1, h, w) bool, hit map
            normal_w:
                (q, 3xyz, h, w) or -1, [-1, 1] the loaded views
            z_c:
                (q, 1, h, w)
            keep_ray_t_z_c_bug:
                always False
        """

        # compute point
        point_xyz_w = sample_dict["point_xyz_w"]  # (n, 3)
        point_rgb = sample_dict["point_rgb"] * 2 - 1  # (n, 3) [-1, 1]
        point_ray_o = sample_dict["point_ray_origin_w"]  # (n, 3)
        point_ray_d = sample_dict["point_ray_direction_w"]  # (n, 3)
        point_plucker = utils.get_plucker_representation(
            ray_origin=point_ray_o,  # (n, 3)
            ray_direction=point_ray_d,  # (n, 3)
        )  # (n, 6)

        # gather rgbd random
        rgbd: structures.RGBDImage = sample_dict["rgbd_random"]  # (b=1, num_views, h, w)
        _, q, h, w = rgbd.shape

        # tmp = torch.eye(4).repeat(*rgbd.camera.H_c2w.shape[:-2], 1, 1)
        # print(f"\n\n{rgbd.depth.shape=}, {rgbd.camera.intrinsic.shape=}, {tmp.shape=}\n\n")

        unproject_dict = utils.compute_3d_xyz(
            z_map=rgbd.depth,  # (b, q, h, w)
            intrinsic=rgbd.camera.intrinsic,  # (b, q, 3, 3)
            H_c2w=torch.eye(4).repeat(*rgbd.camera.H_c2w.shape[:-2], 1, 1),  # to get results in camera coordinates
            subsample=1,
            other_maps=None,
        )  # (b, q, h, w, 3)  can contain nan
        xyz_c = unproject_dict["xyz_w"]  # (b, q, h, w, 3)

        # print(f"\n\n{xyz_c.shape=}\n\n")

        # import trimesh

        # tmp_dir = DEBUG_ROOT / "mesh_overfit/xyz_c"
        # tmp_dir.mkdir(parents=True, exist_ok=True)
        # for tmp_i in range(xyz_c.shape[1]):
        #     tmp_pcd = trimesh.PointCloud(vertices=xyz_c[0, tmp_i].reshape((-1, 3)).numpy(), process=False)
        #     _ = tmp_pcd.export(tmp_dir / f"xyz_c_{tmp_i:03d}.ply")

        rgbd_dict = dict(
            rgb_ori=rgbd.rgb.squeeze(0).permute(0, 3, 1, 2),  # (num_views, 3rgb, h, w) [0, 1]
            z_c=rgbd.depth.reshape(q, 1, h, w),  # (num_views, 1, h, w)
            xyz_c=xyz_c[0].permute(0, 3, 1, 2),  # (num_views, 3, h, w)
            normal_w=rgbd.normal_w.squeeze(0).permute(0, 3, 1, 2),  # num_views, 3xyz, h, w)
            hit_mask=rgbd.hit_map.bool().reshape(q, 1, h, w),  #  (num_views, 1, h, w) bool
            rgb_mask=rgbd.other_maps["alpha"].reshape(q, 1, h, w),  #  (num_views, 1, h, w) bool
            H_c2w=rgbd.camera.H_c2w.squeeze(0),  # (num_views, 4, 4)
            intrinsic=rgbd.camera.intrinsic.squeeze(0),  # (num_views, 3, 3)
            keep_ray_t_z_c_bug=False,
        )

        if self.for_mesh_occ_num_points_to_use > 0:
            if self.for_mesh_overfit:
                _xyz_w = point_xyz_w[: self.for_mesh_occ_num_points_to_use]
            else:
                ridx = self.rng.permutation(point_xyz_w.shape[0])[: self.for_mesh_occ_num_points_to_use]
                _xyz_w = point_xyz_w[ridx]  # (n', 3)
        else:
            _xyz_w = point_xyz_w  # (n, 3)

        if self.for_mesh_occ_method == "o3d":
            o3d_pcd = o3d_utils.creat_pcd(points=_xyz_w.cpu().float().numpy())
            occ_grid = o3d_utils.create_dense_voxel_grid_from_o3d_pcd(
                o3d_pcd=o3d_pcd,
                num_voxels=self.for_mesh_occ_grid_res,
                cell_width=2.0 / self.for_mesh_occ_grid_res,
                start_xyz_w=-1.0,
            )  # (res_z, res_y, res_x)  bool
            occ_grid = torch.from_numpy(occ_grid)  # (res_z, res_y, res_x)  bool
        elif self.for_mesh_occ_method == "torch":
            occ_grid = compute_occupancy_grid(
                xyz_w=_xyz_w,
                grid_size=64,
                min_xyz_w=-1,
                max_xyz_w=1,
            )  # (res_z, res_y, res_x)  bool
        else:
            raise NotImplementedError(f"{self.for_mesh_occ_method=}")

        min_num_to_add = self.for_mesh_min_num_occ_to_add
        max_num_to_add = self.for_mesh_max_num_occ_to_add
        num_to_add = np.random.randint(min_num_to_add, max_num_to_add + 1)
        occ_expand_type = self.for_mesh_occ_expand_type
        if num_to_add > 0:
            expanded_occ_grid = expand_occ_grid_for_mesh(
                occ_grid=occ_grid[None, None],
                num_to_add=num_to_add,
                occ_expand_type=occ_expand_type,
                dtype=torch.float,
                device=torch.device("cpu"),
            )[0, 0]  # (res_z, res_y, res_x)
            n_occ_voxels = torch.sum(expanded_occ_grid)
            if self.max_num_voxels > 0:
                assert n_occ_voxels <= self.max_num_voxels, f"{n_occ_voxels=}, {self.max_num_voxels=}"

            occ_grid = expanded_occ_grid

        # print(f"\n\n[dataset] {torch.sum(_xyz_w.abs())=}, {torch.sum(occ_grid.float().abs())=}\n\n")

        # compile out_dict
        out_dict = dict(
            dset_type="tokenizer",
            uid=sample_dict["uid"],
            shard_url=sample_dict["shard_url"],
            # point
            point_xyz_w=point_xyz_w,  # (n, 3xyz_w)  [-1, 1]
            point_rgb=point_rgb,  # (n, 3rgb)  [0, 1] or -1
            point_normal_w=-1,
            point_ray_o=point_ray_o,  # (n, 3xyz_w)
            point_ray_d=point_ray_d,  # (n, 3xyz_w)
            point_plucker=point_plucker,  # (n, 6)
            # for mesh
            occ_grid=occ_grid,
            # rgbd random
            **rgbd_dict,
        )

        return out_dict

    def process_for_img_cond_ldm(self, sample_dict: T.Dict[str, T.Any]):
        """
        Args:
            sample_dict:
                uid (str):
                    Unique identifier from byte_dict["__key__"]
                point_xyz_w (torch.Tensor):
                    (n, 3) Point coordinates in world space, [-1, 1]
                point_rgb (torch.Tensor, optional):
                    (n, 3) Point RGB colors, [0, 1]
                point_normal_w (torch.Tensor, optional):
                    (n, 3) Point normals in world space
                point_ray_origin_w (torch.Tensor, optional):
                    (n, 3)
                point_ray_direction_w (torch.Tensor, optional):
                    (n, 3)
                rgbd_sphere (structures.RGBDImage, optional):
                    (b=1, q, h, w) Multi-view RGBD data
        Returns:
            # point
            point_xyz_w (torch.Tensor):
                (n, 3), Point coordinates in world space, [-1, 1]
            point_rgb (torch.Tensor, optional):
                (n, 3) or -1, Point RGB colors, [-1, 1]
            point_normal_w (torch.Tensor, optional):
                (num_frames, n, 3) or -1, Point normals in world space
            point_plucker:
                (n, 6)
            point_ray_o:
                (n, xyz_w)
            point_ray_d:
                (n, 3xyz_w)

            # rgbd sphere
            rgb_ori:
                (q, 3rgb, h, w) or -1, [0, 1] the loaded views
            H_c2w:
                (q, 4, 4) or -1, camera pose of the loaded views
            intrinsic:
                (q, 3, 3) or -1, camera intrinsics of the loaded views
            rgb_mask:
                (q, 1, h, w) float, [0, 1]  alpha map
            hit_mask:
                (q, 1, h, w) bool, hit map
            normal_w:
                (q, 3xyz, h, w) or -1, [-1, 1] the loaded views
            z_c:
                (q, 1, h, w)
            keep_ray_t_z_c_bug:
                always False
        """

        # compute point
        point_xyz_w = sample_dict["point_xyz_w"]  # (n, 3)
        point_rgb = sample_dict["point_rgb"] * 2 - 1  # (n, 3) [-1, 1]
        point_ray_o = sample_dict["point_ray_origin_w"]  # (n, 3)
        point_ray_d = sample_dict["point_ray_direction_w"]  # (n, 3)

        # gather rgbd random
        if self.mode == "img_cond_ldm":
            rgbd: structures.RGBDImage = sample_dict["rgbd_sphere"]  # (b=1, num_views, h, w)
        elif self.mode == "img_cond_ldm_with_rgbd_cond":
            rgbd: structures.RGBDImage = sample_dict["rgbd_cond"]  # (b=1, num_views, h, w)
        elif self.mode == "img_cond_ldm_with_rgbd_cond_or_sphere":
            if "rgbd_cond" in sample_dict:
                rgbd: structures.RGBDImage = sample_dict["rgbd_cond"]  # (b=1, num_views, h, w)
            elif "rgbd_sphere" in sample_dict:
                rgbd: structures.RGBDImage = sample_dict["rgbd_sphere"]  # (b=1, num_views, h, w)
            else:
                raise ValueError(f"{list(sample_dict.keys())=}")
        else:
            raise ValueError(f"{self.mode=}")

        scene_renormalize_scale = 1.0
        # Identity default; see `process_for_lito_img_cond_ldm` for what these two fields are.
        H_w2b = torch.eye(4, device=rgbd.camera.H_c2w.device, dtype=rgbd.camera.H_c2w.dtype)  # (4, 4)

        if self.img_cond_ldm_cam_transformation is not None:
            H_c2w_for_cond_img = rgbd.camera.H_c2w[0, 0]  # (4, 4)

            cam_dict = convert_camera_wrt_cond_img_space(
                dtype=rgbd.camera.H_c2w.dtype,
                device=rgbd.camera.H_c2w.device,
                H_c2w=None,
                H_c2w_for_cond_img=H_c2w_for_cond_img,
                img_cond_ldm_cam_transformation=self.img_cond_ldm_cam_transformation,
            )
            R_w2b = cam_dict["R_w2b"]
            H_w2b = cam_dict["H_w2b"]

            # if self.img_cond_ldm_cam_transformation == "y_up":
            #     # rotate the world coordinate so that the first camera's camera pose
            #     # is at diag([1, -1, -1]), ie, the world is y-up
            #     R_w2c = rgbd.camera.H_c2w[0, 0, :3, :3].t()  # (3, 3)
            #     R_c2b = torch.tensor(
            #         [
            #             [1, 0, 0],
            #             [0, -1, 0],
            #             [0, 0, -1],
            #         ],
            #         dtype=R_w2c.dtype,
            #         device=R_w2c.device,
            #     )  # (3, 3)
            #     R_w2b = R_c2b @ R_w2c
            #     H_w2b = torch.eye(4)  # (4, 4)
            #     H_w2b[:3, :3] = R_w2b
            # elif self.img_cond_ldm_cam_transformation == "z_up":
            #     # rotate the world coordinate so that the first camera's camera pose
            #     # is below and the pinhole is at (r, 0, 0), ie, the world is z-up
            #     R_w2c = rgbd.camera.H_c2w[0, 0, :3, :3].t()  # (3, 3)
            #     R_c2b = torch.tensor(
            #         [
            #             [0, 0, -1],
            #             [1, 0, 0],
            #             [0, -1, 0],
            #         ],
            #         dtype=R_w2c.dtype,
            #         device=R_w2c.device,
            #     )  # (3, 3)
            #     R_w2b = R_c2b @ R_w2c
            #     H_w2b = torch.eye(4)  # (4, 4)
            #     H_w2b[:3, :3] = R_w2b
            # elif self.img_cond_ldm_cam_transformation == "identity_rotation":
            #     # rotate the world coordinate so that the first camera's oriention aligns with the world.
            #     # The pinhole is at (0, 0, -r)
            #     R_w2c = rgbd.camera.H_c2w[0, 0, :3, :3].t()  # (3, 3)
            #     R_c2b = torch.eye(3)  # (3, 3)
            #     R_w2b = R_c2b @ R_w2c
            #     H_w2b = torch.eye(4)  # (4, 4)
            #     H_w2b[:3, :3] = R_w2b
            # else:
            #     raise ValueError(f"{self.img_cond_ldm_cam_transformation=}")

            # debug_diff = torch.sum(torch.abs(H_w2b_new - H_w2b))
            # print(f"\n\ndiff: {debug_diff=}, {H_w2b_new.shape=}, {H_w2b.shape=}\n\n")

            point_xyz_w = linalg_utils.matmul(R_w2b, point_xyz_w.unsqueeze(-1)).squeeze(-1)  # (n, 3)
            point_ray_o = linalg_utils.matmul(R_w2b, point_ray_o.unsqueeze(-1)).squeeze(-1)  # (n, 3)
            point_ray_d = linalg_utils.matmul(R_w2b, point_ray_d.unsqueeze(-1)).squeeze(-1)  # (n, 3)

            # print(f"rgbd.camera.H_c2w: {rgbd.camera.H_c2w}")
            rgbd.coordinate_transform(H_w2n=H_w2b.unsqueeze(0))
            # print(f"rgbd.camera.H_c2b: {rgbd.camera.H_c2w}")

            # NOTE: after rotation, xyz_w could be out of bounding box of [-1, 1].
            # If that happens, we need to scale it.
            point_xyz_w_max_abs = torch.abs(point_xyz_w).max()
            if point_xyz_w_max_abs <= 1.0 + 1e-6:
                scene_renormalize_scale = 1.0
                flag_renormalize = False
            else:
                scene_renormalize_scale = (1 - 1e-6) / point_xyz_w_max_abs
                flag_renormalize = True

        if self.img_cond_ldm_scene_renormalize_scale_threshold is not None:
            # NOTE: since this is a IterableDataset and we have `try...except...` in the __iter__ function.
            # So we can safely raise Error here.
            assert scene_renormalize_scale >= self.img_cond_ldm_scene_renormalize_scale_threshold, (
                f"We ignore data that will be shrinked too much as {scene_renormalize_scale=} "
                f"with {self.img_cond_ldm_scene_renormalize_scale_threshold=}."
            )

        _, q, h, w = rgbd.shape

        depth = rgbd.depth.reshape(q, 1, h, w)
        H_c2w = rgbd.camera.H_c2w.squeeze(0)  # (1, num_views, 4, 4) -> (num_views, 4, 4)

        if flag_renormalize:
            point_xyz_w = point_xyz_w * scene_renormalize_scale
            point_ray_o = point_ray_o * scene_renormalize_scale
            # Since the point_ray_d is normalized, we do not need to change it
            depth = depth * scene_renormalize_scale
            H_c2w[..., :3, 3] = H_c2w[..., :3, 3] * scene_renormalize_scale

        # compute point_plucker in the new b coordinate
        point_plucker = utils.get_plucker_representation(
            ray_origin=point_ray_o,  # (n, 3)
            ray_direction=point_ray_d,  # (n, 3)
        )  # (n, 6)

        rgbd_dict = dict(
            rgb_ori=rgbd.rgb.squeeze(0).permute(0, 3, 1, 2),  # (num_views, 3rgb, h, w) [0, 1]
            z_c=depth,  # (num_views, 1, h, w)
            normal_w=rgbd.normal_w.squeeze(0).permute(0, 3, 1, 2),  # num_views, 3xyz, h, w)
            hit_mask=rgbd.hit_map.bool().reshape(q, 1, h, w),  #  (num_views, 1, h, w) bool
            rgb_mask=rgbd.other_maps["alpha"].reshape(q, 1, h, w),  #  (num_views, 1, h, w) float
            H_c2w=H_c2w,  # (num_views, 4, 4)
            intrinsic=rgbd.camera.intrinsic.squeeze(0),  # (num_views, 3, 3)
            keep_ray_t_z_c_bug=False,
        )

        # compile out_dict
        out_dict = dict(
            dset_type="img_cond_ldm",
            uid=sample_dict["uid"],
            shard_url=sample_dict["shard_url"],
            # point
            point_xyz_w=point_xyz_w,  # (n, 3xyz_w)  [-1, 1]
            point_rgb=point_rgb,  # (n, 3rgb)  [0, 1] or -1
            point_normal_w=-1,
            point_ray_o=point_ray_o,  # (n, 3xyz_w)
            point_ray_d=point_ray_d,  # (n, 3xyz_w)
            point_plucker=point_plucker,  # (n, 6)
            # The object -> world similarity, in two parts. See `process_for_lito_img_cond_ldm`
            # for the naming and for why they are never premultiplied.
            H_obj2world=H_w2b,  # (4, 4) PURE rotation, zero translation
            scale_obj2world=torch.tensor(float(scene_renormalize_scale), dtype=torch.float32),  # ()
            # rgbd random
            **rgbd_dict,
        )

        return out_dict

    def process_for_lito_img_cond_ldm(self, sample_dict: T.Dict[str, T.Any]):
        """
        Args:
            sample_dict:
                uid (str):
                    Unique identifier from byte_dict["__key__"]
                point_xyz_w (torch.Tensor):
                    (n, 3) Point coordinates in world space, [-1, 1]
                point_rgb (torch.Tensor, optional):
                    (n, 3) Point RGB colors, [0, 1]
                point_normal_w (torch.Tensor, optional):
                    (n, 3) Point normals in world space
                point_ray_origin_w (torch.Tensor, optional):
                    (n, 3)
                point_ray_direction_w (torch.Tensor, optional):
                    (n, 3)
                rgbd_sphere (structures.RGBDImage, optional):
                    (b=1, q, h, w) Multi-view RGBD data
        Returns:
            # point
            point_xyz_w (torch.Tensor):
                (n, 3), Point coordinates in world space, [-1, 1]
            point_rgb (torch.Tensor, optional):
                (n, 3) or -1, Point RGB colors, [-1, 1]
        """

        # compute point
        pdict = dict(
            point_xyz_w=sample_dict["point_xyz_w"],  # (n, 3xyz_w)  [-1, 1]
            point_rgb=sample_dict.get("point_rgb"),  # (n, 3rgb) [0, 1]
            point_normal_w=sample_dict.get("point_normal_w"),  # (n, 3xyz_w)
            point_alpha=sample_dict.get("point_alpha"),  # (n, 1) [0, 1]
            point_albedo=sample_dict.get("point_albedo"),  # (n, 3rgb) [0, 1]
            point_roughness_metallic=sample_dict.get("point_roughness_metallic"),  # (n, 2) [0, 1]
            point_ray_origin_direction_w=sample_dict.get("point_ray_origin_direction_w"),  # (n, 6)
        )
        if pdict["point_ray_origin_direction_w"] is None:
            point_ray_o = sample_dict["point_ray_origin_w"]  # (n, 3)
            point_ray_d = sample_dict["point_ray_direction_w"]  # (n, 3)
            assert point_ray_o is not None and point_ray_d is not None
            point_ray_origin_direction_w = torch.cat([point_ray_o, point_ray_d], dim=-1)
            pdict["point_ray_origin_direction_w"] = point_ray_origin_direction_w

        # gather rgbd random
        if self.mode == "lito_img_cond_ldm":
            rgbd: structures.RGBDImage = sample_dict["rgbd_sphere"]  # (b=1, num_views, h, w)
        elif self.mode == "lito_img_cond_ldm_with_rgbd_cond":
            rgbd: structures.RGBDImage = sample_dict["rgbd_cond"]  # (b=1, num_views, h, w)
        elif self.mode == "lito_img_cond_ldm_with_rgbd_cond_or_sphere":
            _rgbds = []
            if "rgbd_cond" in sample_dict:
                _rgbds.append(sample_dict["rgbd_cond"])  # (b=1, num_views, h, w)
                # rgbd: structures.RGBDImage = sample_dict["rgbd_cond"]  # (b=1, num_views, h, w)
            if "rgbd_sphere" in sample_dict:
                _rgbds.append(sample_dict["rgbd_sphere"])  # (b=1, num_views, h, w)
                # rgbd: structures.RGBDImage = sample_dict["rgbd_sphere"]  # (b=1, num_views, h, w)
            assert len(_rgbds) > 0
            idx = np.random.randint(low=0, high=len(_rgbds))
            rgbd = _rgbds[idx]
            del _rgbds
        else:
            raise ValueError(f"{self.mode=}")

        scene_renormalize_scale = 1.0
        # Identity default, so `H_obj2world` in out_dict is unconditional: with no canonicalization
        # the object coordinate IS the world coordinate. Set before the branch rather than in an
        # `else` so there is exactly one place the default lives.
        H_w2b = torch.eye(4, device=rgbd.camera.H_c2w.device, dtype=rgbd.camera.H_c2w.dtype)  # (4, 4)

        if self.img_cond_ldm_cam_transformation is not None:
            H_c2w_for_cond_img = rgbd.camera.H_c2w[0, 0]  # (4, 4)

            cam_dict = convert_camera_wrt_cond_img_space(
                dtype=rgbd.camera.H_c2w.dtype,
                device=rgbd.camera.H_c2w.device,
                H_c2w=None,
                H_c2w_for_cond_img=H_c2w_for_cond_img,
                img_cond_ldm_cam_transformation=self.img_cond_ldm_cam_transformation,
            )
            R_w2b = cam_dict["R_w2b"]
            H_w2b = cam_dict["H_w2b"]

            for key in [
                "point_xyz_w",
                "point_normal_w",
                "point_ray_origin_direction_w",
            ]:
                arr = pdict.get(key, None)
                if arr is not None:
                    if key != "point_ray_origin_direction_w":
                        arr = linalg_utils.matmul(R_w2b, arr.unsqueeze(-1)).squeeze(-1)  # (n, 3)
                    else:
                        arr = torch.cat(
                            [
                                linalg_utils.matmul(R_w2b, arr[..., :3].unsqueeze(-1)).squeeze(-1),  # (n, 3)
                                linalg_utils.matmul(R_w2b, arr[..., 3:6].unsqueeze(-1)).squeeze(-1),  # (n, 3)
                            ],
                            dim=-1,
                        )  # (n, 6)
                    pdict[key] = arr

            rgbd.coordinate_transform(H_w2n=H_w2b.unsqueeze(0))

            # NOTE: after rotation, xyz_w could be out of bounding box of [-1, 1].
            # If that happens, we need to scale it.
            point_xyz_w_max_abs = torch.abs(pdict["point_xyz_w"]).max()
            if point_xyz_w_max_abs <= 1.0 + 1e-6:
                scene_renormalize_scale = 1.0
                flag_renormalize = False
            else:
                scene_renormalize_scale = (1 - 1e-6) / point_xyz_w_max_abs
                flag_renormalize = True

        else:
            flag_renormalize = False

        if self.img_cond_ldm_scene_renormalize_scale_threshold is not None:
            # NOTE: since this is a IterableDataset and we have `try...except...` in the __iter__ function.
            # So we can safely raise Error here.
            assert scene_renormalize_scale >= self.img_cond_ldm_scene_renormalize_scale_threshold, (
                f"We ignore data that will be shrinked too much as {scene_renormalize_scale=} "
                f"with {self.img_cond_ldm_scene_renormalize_scale_threshold=}."
            )

        _, q, h, w = rgbd.shape

        if flag_renormalize:
            for key in [
                "point_xyz_w",
            ]:
                arr = pdict.get(key, None)
                if arr is not None:
                    arr = arr * scene_renormalize_scale
                    pdict[key] = arr

            for key in [
                "point_ray_origin_direction_w",
            ]:
                arr = pdict.get(key, None)
                if arr is not None:
                    arr[..., :3] = arr[..., :3] * scene_renormalize_scale
                    pdict[key] = arr

            # Since the point_ray_d is normalized, we do not need to change it
            rgbd.depth = rgbd.depth * scene_renormalize_scale
            rgbd.camera.H_c2w[..., :3, 3] = rgbd.camera.H_c2w[..., :3, 3] * scene_renormalize_scale

        assert rgbd.rgb.isfinite().all(), (
            f"{sample_dict['uid']}, {sample_dict['shard_url']}, "
            f"rgb, nan: {rgbd.rgb.isnan().any()}"
            f"inf: {rgbd.rgb.isinf().any()}"
        )
        if rgbd.other_maps.get("alpha", None) is not None:
            assert rgbd.other_maps["alpha"].isfinite().all(), (
                f"{sample_dict['uid']}, {sample_dict['shard_url']}, "
                f"alpha, nan: {rgbd.other_maps['alpha'].isnan().any()}"
                f"inf: {rgbd.other_maps['alpha'].isinf().any()}"
            )

        # create rgbd_dict_cond
        rgbd_dict_cond = dict(
            rgb=rgbd.rgb,  # (1, num_views, h, w, 3rgb) [0, 1] straight
            # depth=rgbd.depth,  # (1, num_views, h, w)
            # normal_w=rgbd.normal_w,
            # hit_map=rgbd.hit_map,
            alpha=rgbd.other_maps.get("alpha", None),  # (1, num_views, h, w, 1) [0, 1]
            # albedo=rgbd.other_maps.get("albedo", None),  # (1, num_views, h, w, 3) [0, 1]
            # roughness_metallic=rgbd.other_maps.get("roughness_metallic", None),  # (1, num_views, h, w, 2) [0, 1]
            H_c2w=rgbd.camera.H_c2w,  # (1, num_views, 4, 4)
            intrinsic=rgbd.camera.intrinsic,  # (1, num_views, 3, 3)
        )

        for key in pdict:
            if pdict[key] is None:
                pdict[key] = -1

        for key in rgbd_dict_cond:
            if rgbd_dict_cond[key] is None:
                rgbd_dict_cond[key] = -1
            if isinstance(rgbd_dict_cond[key], torch.Tensor):
                rgbd_dict_cond[key] = rgbd_dict_cond[key].squeeze(0)

        # compile out_dict
        out_dict = dict(
            dset_type="lito_img_cond_ldm",
            uid=sample_dict["uid"],
            shard_url=sample_dict["shard_url"],
            # point
            **pdict,
            # ---- the object -> world SIMILARITY, in two parts ------------------------------
            # Everything else in this dict -- points, cameras, and hence the shape latent and the
            # decoded Gaussians -- is expressed in the WORLD coordinate (this file's "b"). These two
            # fields are what a consumer needs to reason in the ORIGINAL render coordinate (this
            # file's "w", the "object" coordinate) instead: notably the asset's own up axis is +z
            # there, i.e. `H_obj2world[:3, 2]` here, which canonicalization otherwise tilts
            # arbitrarily. See `lito.trainers.multi.cameras`.
            #
            # NAMED FOR THE CONSUMER, NOT FOR THIS FILE, and the letters are the opposite of the
            # intuitive ones: this file's `w` is the ORIGINAL frame and its `b` is where training
            # happens, so `H_obj2world` IS `H_w2b`. Wiring that backwards is silent, which is why
            # the interface carries the unambiguous name.
            #
            # KEPT SEPARATE rather than premultiplied into one similarity matrix: applying
            # `diag(s, s, s, 1) @ H_obj2world` to a pose scales the ROTATION block too and yields a
            # camera whose basis is not orthonormal, which raises nowhere and renders a subtly
            # sheared view. See `cameras.convert_H_c2obj_to_H_c2w` for the two-part rule.
            H_obj2world=H_w2b,  # (4, 4) PURE rotation, zero translation
            # 0-d, so `default_collate` yields (b,) -- the shape `cameras.py` documents, with no
            # reshape anywhere in between. Replaces the former `scene_renormalize_scale` key, which
            # had no readers; the local variable keeps that name. `float()` because the local is a
            # python float on one branch and a 0-d tensor on the other (`1 / xyz.abs().max()`), and
            # `torch.tensor` on a tensor warns.
            scale_obj2world=torch.tensor(float(scene_renormalize_scale), dtype=torch.float32),  # ()
            rgbd_dict_cond=rgbd_dict_cond,  # (q, h, w)
            total_decoding_time=sample_dict["total_decoding_time"],  # float, secs
        )

        return out_dict

    def __iter__(self):
        """
        Returns:

        """
        # add a random sleep so all workers do not crowd the bandwidth
        if torch.utils.data.get_worker_info() is not None:  # within a worker
            r_time = np.random.rand(1).item() * 10
            time.sleep(r_time)

        base_iter = iter(self.webdataset)

        while True:
            try:
                sample_dicts = next(base_iter)  # (b,) list of sample_dict
                # convert sample to the expect format for each mode
                out_dicts = []
                for sample_dict in sample_dicts:
                    if self.mode == "all":
                        out_dict = self.process_for_all(sample_dict)
                    elif self.mode == "voxel":
                        out_dict = self.process_for_voxel(sample_dict)
                    elif self.mode == "mesh":
                        out_dict = self.process_for_mesh(sample_dict)
                    elif self.mode == "tokenizer":
                        out_dict = self.process_for_tokenizer(sample_dict)
                    elif self.mode == "lito_tokenizer":
                        out_dict = self.process_for_lito_tokenizer(sample_dict)
                    elif self.mode == "flexible_tokenizer":
                        out_dict = self.process_for_flexible_tokenizer(sample_dict)
                    elif self.mode == "vpg_tokenizer":
                        out_dict = self.process_for_vpg_tokenizer(sample_dict)
                    elif self.mode == "vpg_preprocess_tokenizer":
                        out_dict = self.process_for_vpg_preprocess_tokenizer(sample_dict)
                    elif self.mode == "vpg_tokenizer_with_pcd":
                        out_dict = self.process_for_vpg_tokenizer_with_pcd(sample_dict)
                    elif self.mode == "vpg_generator_with_pcd_with_cond":
                        out_dict = self.process_for_vpg_generator_with_pcd_with_cond(sample_dict)
                    elif self.mode in [
                        "img_cond_ldm",
                        "img_cond_ldm_with_rgbd_cond",
                        "img_cond_ldm_with_rgbd_cond_or_sphere",
                    ]:
                        out_dict = self.process_for_img_cond_ldm(sample_dict)
                    elif self.mode in [
                        "lito_img_cond_ldm",
                        "lito_img_cond_ldm_with_rgbd_cond",
                        "lito_img_cond_ldm_with_rgbd_cond_or_sphere",
                    ]:
                        out_dict = self.process_for_lito_img_cond_ldm(sample_dict)
                    else:
                        raise NotImplementedError(self.mode)
                    out_dicts.append(out_dict)

                for r in range(self.debug_num_repeat):
                    yield out_dicts  # list of dict

            except StopIteration:
                break
            except Exception:
                traceback.print_exc()
                continue


class ObjIterableDataModule(base.BaseDataModule):
    """
    Since DObjIterableDataset uses webdataset and is expected to
    be used with `resampled = True` when creating the webdataset,
    we do not need to do any special things besides
    concatenate the urls to each tar files.
    """

    name = "obj_wdset"

    def __init__(
        self,
        split_dict_urls: T.List[str],  # local paths or http(s) URLs of split dicts: train/valid/test -> list of tars
        overfit_urls: T.List[str] | None = None,
        method: str = "wdset",  # specifically different from the old `webdataset` method
        train_dataset_class: str = "ObjIterableDataset",
        train_dataset_config: T.Optional[T.Dict[str, T.Any]] = None,
        valid_dataset_class: str = "ObjIterableDataset",
        valid_dataset_config: T.Optional[T.Dict[str, T.Any]] = None,
        test_dataset_class: str = "ObjIterableDataset",
        test_dataset_config: T.Optional[T.Dict[str, T.Any]] = None,
        predict_dataset_class: str = "ObjIterableDataset",
        predict_dataset_config: T.Optional[T.Dict[str, T.Any]] = None,
        train_dataloader_config: T.Optional[T.Dict[str, T.Any]] = None,
        valid_dataloader_config: T.Optional[T.Dict[str, T.Any]] = None,
        test_dataloader_config: T.Optional[T.Dict[str, T.Any]] = None,
        predict_dataloader_config: T.Optional[T.Dict[str, T.Any]] = None,
    ):
        super().__init__(
            method=method,
            train_dataset_config=train_dataset_config,
            valid_dataset_config=valid_dataset_config,
            test_dataset_config=test_dataset_config,
            predict_dataset_config=predict_dataset_config,
            train_dataloader_config=train_dataloader_config,
            valid_dataloader_config=valid_dataloader_config,
            test_dataloader_config=test_dataloader_config,
            predict_dataloader_config=predict_dataloader_config,
        )
        self.train_dataset_class = train_dataset_class
        self.valid_dataset_class = valid_dataset_class
        self.test_dataset_class = test_dataset_class
        self.predict_dataset_class = predict_dataset_class
        self.split_dict_urls = split_dict_urls

        if isinstance(self.split_dict_urls, str):
            self.split_dict_urls = [self.split_dict_urls]

        all_split_dict = dict()
        for url in self.split_dict_urls:
            split_dict = load_json(url)

            for key in split_dict:
                if key not in all_split_dict:
                    all_split_dict[key] = split_dict[key]
                else:
                    all_split_dict[key] = all_split_dict[key] + split_dict[key]

        # overfit to specific urls
        if overfit_urls is not None:
            for tmp_k in all_split_dict:
                all_split_dict[tmp_k] = overfit_urls

        for key in all_split_dict:
            all_split_dict[key] = sorted(all_split_dict[key])
            print(f"{key}: total {len(all_split_dict[key])} tars")
        self.all_split_dict = all_split_dict

        if self.train_dataset_config is not None:
            assert len(self.all_split_dict.get("train", [])) > 0
        if self.valid_dataset_config is not None:
            assert len(self.all_split_dict.get("valid", [])) > 0
        if self.test_dataset_config is not None:
            assert len(self.all_split_dict.get("test", [])) > 0
        if self.predict_dataset_config is not None:
            assert len(self.all_split_dict.get("predict", [])) > 0

    def prepare_data(self, world_size: int = None) -> None:
        """
        Only called by processes with local_rank = 0.
        """
        pass

    def setup(self, stage: str) -> None:
        """
        We create dataset here.
        """
        if self.trainer is not None:
            global_rank = self.trainer.global_rank
        else:
            print("warning, self.trainer is None, set global rank = 0")
            global_rank = 0

        # train
        if self.train_dataset_config is None:
            self.train_dataset = None
        else:
            if self.train_dataset_class == "ObjIterableDataset":
                self.train_dataset = ObjIterableDataset(
                    shard_blobby_urls=self.all_split_dict["train"],
                    **self.train_dataset_config,
                )
            else:
                raise NotImplementedError
            print(f"(global rank = {global_rank}) finished getting train dataset")

        # valid
        if self.valid_dataset_config is None:
            self.val_dataset = None
        else:
            if self.valid_dataset_class == "ObjIterableDataset":
                self.val_dataset = ObjIterableDataset(
                    shard_blobby_urls=self.all_split_dict["valid"],
                    **self.valid_dataset_config,
                )
            else:
                raise NotImplementedError
            print(f"(global rank = {global_rank}) finished getting valid dataset")

        # test
        if self.test_dataset_config is None:
            self.test_dataset = None
        else:
            if self.test_dataset_class == "ObjIterableDataset":
                self.test_dataset = ObjIterableDataset(
                    shard_blobby_urls=self.all_split_dict["test"],
                    **self.test_dataset_config,
                )
            else:
                raise NotImplementedError
            print(f"(global rank = {global_rank}) finished getting test dataset")

        # test
        if self.predict_dataset_config is None:
            self.predict_dataset = None
        else:
            if self.predict_dataset_class == "ObjIterableDataset":
                self.predict_dataset = ObjIterableDataset(
                    shard_blobby_urls=self.all_split_dict["predict"],
                    **self.predict_dataset_config,
                )
            else:
                raise NotImplementedError
            print(f"(global rank = {global_rank}) finished getting predict dataset")


if __name__ == "__main__":
    # Print one batch: python -m lito.datasets.obj_wdset <shard.tar> [<shard.tar> ...]
    dset = ObjIterableDataset(
        shard_blobby_urls=sys.argv[1:],
        batch_size=2,
        mode="all",
    )

    dset_iter = iter(dset)
    data = next(dset_iter)
    print(data)
