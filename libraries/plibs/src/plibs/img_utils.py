#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# The file implements utils for loading images.

import io
import math
import typing as T

import numpy as np
from packaging import version

import torch
import torchvision
import torchvision.transforms.v2


def imread(
    filename: T.Union[str, io.BytesIO],
    mode: str,
) -> torch.Tensor:
    """
    Load an image "UNCHANGED", ie, if uint8, the output will be uint8 (0-255),
    if uint16, the output will be uint16 (0-65535), if float32, the output will be float32, etc.

    Args:
        filename:
            filename of the image or raw byte (uint8) tensor
        mode:
            'unchanged':
                return the raw image in original dtype (not the best idea) as
                pytorch does not support uint16 well (ie, no torch.max()).
            'converted':
                convert the image to torch.float32, keep the raw values
            'scaled':
                convert the image to torch.float32, and scale the max dtype value to 1.
                E.g, in the case of uint16, 65535 is mapped to 1.

    Returns:
        (c, h, w). When the image is grayscale, c = 1.
    """

    img = imread_unchanged(filename)  # (c, h, w)
    if mode == "unchanged":
        return img
    elif mode == "converted":
        return torchvision.transforms.v2.functional.to_dtype(
            img,
            dtype=torch.float32,
            scale=False,
        )
    elif mode == "scaled":
        if version.parse(torchvision.__version__) >= version.parse("0.20.0"):
            return torchvision.transforms.v2.functional.to_dtype(
                img,
                dtype=torch.float32,
                scale=True,
            )
        else:
            # there is bug in torchvision that it does not scale uint16 properly
            if img.dtype == torch.uint8:
                img = img.float() / 255.0
            elif img.dtype == torch.uint16:
                img = img.float() / 65535.0
            elif img.is_floating_point():
                pass
            else:
                raise NotImplementedError(f"img.dtype: {img.dtype}")
            return img
    else:
        raise NotImplementedError


def imread_unchanged(
    filename: T.Union[str, io.BytesIO],
) -> torch.Tensor:
    """
    Load an image "UNCHANGED", ie, if uint8, the output will be uint8 (0-255),
    if uint16, the output will be uint16 (0-65535), if float32, the output will be float32, etc.

    Args:
        filename:
            filename of the image, or unit8 raw byte tensor

    Returns:
        (c, h, w). When the image is grayscale, c = 1.

    Notes:
        only torchvision.version >= 0.20.0 (ie pytorch 2.5)
    """

    if is_qoi(filename):
        import qoi

        if hasattr(filename, "read") or isinstance(filename, (bytes, bytearray, torch.Tensor)):
            if hasattr(filename, "read"):
                data = filename.read()
            elif isinstance(filename, torch.Tensor):
                data = filename.detach().cpu().contiguous().numpy().tobytes()
            else:
                data = filename
            arr = qoi.decode(data)  # (h, w, 3/4) uint8
        else:
            arr = qoi.read(filename)
        img = torch.from_numpy(arr).permute(2, 0, 1)  # (c, h, w) uint8
        return img

    if version.parse(torchvision.__version__) >= version.parse("0.20.0"):
        # support 8-bit and 16-bit
        if hasattr(filename, "read") or isinstance(filename, (bytes, bytearray)):
            # Handle file-like objects or bytes data (e.g., from zip)
            if hasattr(filename, "read"):
                data = filename.read()
            else:
                data = filename
            # Copy the data to make it writable for torch.frombuffer
            data_copy = bytearray(data)
            img = torchvision.io.decode_image(
                torch.frombuffer(data_copy, dtype=torch.uint8),
                mode=torchvision.io.ImageReadMode.UNCHANGED,
            )  # (c, h, w), c=1 if grayscale

        else:
            # Handle regular file paths
            img = torchvision.io.decode_image(
                filename,  # need torchvision version >= 0.20 to take str
                mode=torchvision.io.ImageReadMode.UNCHANGED,
            )  # (c, h, w), c=1 if grayscale
    else:
        import cv2

        if isinstance(filename, str):
            arr = cv2.imread(filename, cv2.IMREAD_UNCHANGED)  # (h, w, c) or (h, w)
        elif isinstance(filename, torch.Tensor):
            filename = filename.cpu().to(torch.uint8).flatten().numpy()
            arr = cv2.imdecode(filename, cv2.IMREAD_UNCHANGED)
        else:
            raise NotImplementedError(f"filename: {filename}")

        if arr.ndim == 2:
            arr = arr[:, :, None]  # (h, w, 1)

        # opencv reads as bgr
        if arr.shape[-1] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        elif arr.shape[-1] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)

        img = torch.from_numpy(arr).permute(2, 0, 1)  # (c, h, w)

    return img


def _looks_like_qoi_header(head: bytes) -> bool:
    if len(head) < 14:
        return False
    if head[:4] != b"qoif":
        return False
    channels = head[12]
    colorspace = head[13]
    if channels not in (3, 4):
        return False
    if colorspace not in (0, 1):
        return False
    return True


def is_qoi(filename: T.Union[str, io.BytesIO, bytes, bytearray, torch.Tensor]) -> bool:
    QOI_MIN_LEN = 14 + 8
    QOI_END_MARKER = b"\x00" * 7 + b"\x01"

    if isinstance(filename, torch.Tensor):
        filename = filename.detach().cpu().contiguous().numpy().tobytes()

    # Case 1: path string -> check extension only (cheap).
    # If you want to verify actual bytes for paths too, see note below.
    if isinstance(filename, str):
        return filename.lower().endswith(".qoi")

    # Case 2: raw bytes-like
    if isinstance(filename, (bytes, bytearray)):
        data = bytes(filename)
        if len(data) < QOI_MIN_LEN:
            return False
        if not _looks_like_qoi_header(data[:14]):
            return False
        # End marker is part of the spec; this is still a "simple" strong check.
        return data[-8:] == QOI_END_MARKER

    # Case 3: file-like (io.BytesIO)
    if hasattr(filename, "read"):
        f = filename

        # Try to read without consuming (seek/tell)
        try:
            pos = f.tell()
            head = f.read(14)
            if not _looks_like_qoi_header(head):
                f.seek(pos)
                return False

            # If we can also check end marker cheaply:
            f.seek(0, io.SEEK_END)
            end_pos = f.tell()
            if end_pos < QOI_MIN_LEN:
                f.seek(pos)
                return False
            f.seek(end_pos - 8)
            tail = f.read(8)
            f.seek(pos)
            return tail == QOI_END_MARKER
        except Exception:
            # Non-seekable stream: fall back to reading all bytes (consumes it).
            data = f.read()
            if len(data) < QOI_MIN_LEN:
                return False
            if not _looks_like_qoi_header(data[:14]):
                return False
            return data[-8:] == QOI_END_MARKER

    return False


def laplacian_sharpness_score(
    x: torch.Tensor,
    gaussian_sigma: float = None,
    valid_mask: torch.Tensor = None,
) -> torch.Tensor:
    """
    Compute the sharpness score of images.

    Algorithm:
        Filter the images with laplacian filter (how each pixel is different from the local avg).
        This returns a roughly zero-mean image. Then we compute the variance.
        Higher scores indicates sharper images.

    Args:
        x:
            (*, h, w, 3rgb) (*, h, w, 4rgba) straight or (*, h, w, 1) float in [0, 1]
        gaussian_sigma:
            float, if not None and > 0, apply a gaussian blur to the images first to remove noise.
            Note: With gaussian_sigma > 0, scores will be lower.
        valid_mask:
            (*, h, w) bool. If not None, only compute the variance of the valid regions.
    Returns:
        scores:
            (*,) Higher means sharper. Lower means blurrier.
    """
    *b_shape, h, w, c = x.shape
    b = math.prod(b_shape)
    x = x.reshape(b, h, w, c).permute(0, 3, 1, 2)  # (b, c, h, w)

    # convert to grayscale (b, 1, h, w)
    if c == 1:
        pass
    elif c == 3:
        x = torchvision.transforms.v2.functional.rgb_to_grayscale(
            inpt=x,  # (b, c, h, w)
            num_output_channels=1,
        )  # (b, 1, h, w)
    elif c == 4:
        x = x[:, :3] * x[:, 3:4]  # (b, 3, h, w) blackbg
        x = torchvision.transforms.v2.functional.rgb_to_grayscale(
            inpt=x,  # (b, c, h, w)
            num_output_channels=1,
        )  # (b, 1, h, w)
    else:
        raise RuntimeError(x.shape)

    # Optional denoising before Laplacian.
    # This prevents noise/JPEG artifacts from falsely increasing sharpness.
    if gaussian_sigma is not None and gaussian_sigma > 0:
        gaussian_kernel_size = int(math.ceil(6 * gaussian_sigma + 1))
        if gaussian_kernel_size % 2 == 0:
            gaussian_kernel_size = gaussian_kernel_size + 1
        gaussian_kernel_size = max(gaussian_kernel_size, 3)

        x = torchvision.transforms.v2.functional.gaussian_blur(
            inpt=x,  # (b, 1, h, w)
            kernel_size=[gaussian_kernel_size, gaussian_kernel_size],
            sigma=[gaussian_sigma, gaussian_sigma],
        )  # (b, 1, h, w)

    laplacian_kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)  # (1, 1, 3, 3)

    # Reflect padding avoids fake black borders from zero padding
    x = torch.nn.functional.pad(x, (1, 1, 1, 1), mode="reflect")  # (b, 1, h+2, w+2)
    laplacian_out = torch.nn.functional.conv2d(input=x, weight=laplacian_kernel, padding=0)  # (b, 1, h, w)

    if valid_mask is None:
        score = laplacian_out.var(dim=(1, 2, 3), unbiased=False)  # (b,)
    else:
        valid_mask = valid_mask.reshape(b, 1, h, w).to(device=x.device)
        # only if the entire 3x3 region is valid we consider it valid
        valid_mask = (
            torch.nn.functional.max_pool2d(
                (valid_mask < 0.5).float(),
                kernel_size=3,
                stride=1,
                padding=1,
            )
            == 0
        ).squeeze(1)  # (b, h, w) bool

        total_valid = valid_mask.sum(dim=(1, 2))  # (b,)
        masked_laplacian_out = laplacian_out * valid_mask.unsqueeze(1).to(
            dtype=laplacian_out.dtype, device=laplacian_out.device
        )  #
        _mean = masked_laplacian_out.sum(dim=(1, 2, 3)) / total_valid.clamp_min(min=1)  # (b,)
        _second_moment = (masked_laplacian_out.square()).sum(dim=(1, 2, 3)) / total_valid.clamp_min(min=1)  # (b,)
        score = _second_moment - (_mean.square())  # (b,)
        score = score.clamp_min(0.0)
        score = torch.where(total_valid > 0, score, torch.zeros_like(score))

    # convert variance to std
    score = score.sqrt()  # (b,)

    score = score.reshape(*b_shape)  # (*,)
    return score  # (*,)


def blur_effect_sharpness_score(
    x: torch.Tensor,
    kernel_sizes: T.Union[int, T.List[int]] = 11,
) -> torch.Tensor:
    """
    Compute the sharpness score of images using the blur-effect method.

    What blur-effect method does in a high level:
      - The image is compared to a re-blurred version of itself.
      - If re-blurring changes the image a lot, the original was probably sharp.
      - If re-blurring changes it only a little, the original was probably already blurry.

    `blur_effect` returns a blur score in [0, 1] (0 = sharp, 1 = maximally blurred; higher = blurrier).
    This function returns `1 - blur_effect`, so the output is a sharpness score (higher = sharper),
    consistent with `laplacian_sharpness_score`.

    The score seems to be robust to resolution (same image, different resizes output similar scores).

    Args:
        x:
            (*, h, w, 3rgb) (*, h, w, 4rgba) straight or (*, h, w, 1) float in [0, 1]
        kernel_sizes:
            (k,) different blur kernel sizes to use.
            kernel_sizes must keep the same value in order to compare results between images.
            11 is closest to human perception.
            This means that the metric can clearly discriminate blur up to an average 11x11 filter;
            if blur is higher, the metric still gives good results but its values tend towards an asymptote.

    Returns:
        scores:
            (*, k) Higher means sharper. Lower means blurrier.

    Ref:
        https://scikit-image.org/docs/0.25.x/auto_examples/filters/plot_blur_effect.html?utm_source=chatgpt.com#id2
    """
    from skimage.measure import blur_effect

    if isinstance(kernel_sizes, int):
        kernel_sizes = [kernel_sizes]

    *b_shape, h, w, c = x.shape
    b = math.prod(b_shape)
    x = x.reshape(b, h, w, c).permute(0, 3, 1, 2)  # (b, c, h, w)

    # convert to grayscale (b, 1, h, w)
    if c == 1:
        pass
    elif c == 3:
        x = torchvision.transforms.v2.functional.rgb_to_grayscale(
            inpt=x,  # (b, c, h, w)
            num_output_channels=1,
        )  # (b, 1, h, w)
    elif c == 4:
        x = x[:, :3] * x[:, 3:4]  # (b, 3, h, w) blackbg
        x = torchvision.transforms.v2.functional.rgb_to_grayscale(
            inpt=x,  # (b, c, h, w)
            num_output_channels=1,
        )  # (b, 1, h, w)
    else:
        raise RuntimeError(x.shape)

    x_np = x.detach().cpu().float().numpy()  # (b, 1, h, w)

    all_scores = []  # (b, k)
    for ik in range(len(kernel_sizes)):
        scores = []  # (b,)
        for ib in range(b):
            blur_score = float(
                blur_effect(
                    image=x_np[ib, 0],  # (h, w)
                    h_size=kernel_sizes[ik],
                )
            )
            # constant image gives nan
            if not np.isfinite(blur_score):
                blur_score = 1  # treat constant image as most blur
            scores.append(1 - blur_score)
        scores = torch.tensor(scores)  # (b,)
        all_scores.append(scores)
    all_scores = torch.stack(all_scores, dim=-1)  # (b, k)

    all_scores = all_scores.reshape(*b_shape, len(kernel_sizes)).to(device=x.device)  # (*, k) float32
    return all_scores  # (*, k)
