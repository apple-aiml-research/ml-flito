#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Resolving a weight location -- a local path, an HF Hub file, or an http(s) URL -- to a local path.
#
# THIN BY DESIGN. Everything hard about caching a download lives in
# `plibs.download_utils.safe_fetch` (http(s)) and in `huggingface_hub` (HF): the cross-process lock,
# the atomic publish, the refusal to trust a partial download. This module only adds what is
# specific to "a weight location given in a config":
#
#   * a local path -- or an HF repo id such as `Qwen/Qwen2-VL-7B-Instruct`, which `from_pretrained`
#     resolves itself -- passes through untouched, so pre-staged weights need no network;
#   * `hf://<org>/<repo>/<file>` names one FILE in an HF repo (e.g. HPSv3's `.safetensors`);
#   * a `.zip` URL is understood to be a model DIRECTORY and is unpacked;
#   * `_dir_with_config` finds the directory a loader actually wants.
#
# See documentation/reward-loss-design.md §5.

import os
import typing as T
import zipfile

from plibs import download_utils

#: URL schemes downloaded with `plibs.download_utils`. Anything else that is not `hf://` is passed
#: through as a local path (or an HF repo id), so a local directory containing "://" is not a concern.
_REMOTE_PREFIXES: T.Tuple[str, ...] = ("http://", "https://")

#: Prefix naming one file in a HuggingFace Hub repo: `hf://<org>/<repo>/<path in the repo>`.
_HF_FILE_PREFIX = "hf://"


def _hf_hub_file(src: str) -> str:
    """
    Download one file of an HF Hub repo, ``hf://<org>/<repo>/<path>``, and return its local path.

    Goes through ``huggingface_hub.hf_hub_download``, which caches in the HuggingFace cache
    (``$HF_HOME``) and is safe under concurrent processes.

    Args:
        src:
            ``hf://<org>/<repo>/<path in the repo>``.

    Returns:
        Local path of the cached file.

    Raises:
        ValueError: ``src`` does not name a file inside a repo.
    """
    parts = src[len(_HF_FILE_PREFIX) :].split("/")
    if len(parts) < 3 or not all(parts):
        raise ValueError(f"expected hf://<org>/<repo>/<file>, got {src!r}")
    from huggingface_hub import hf_hub_download  # noqa: PLC0415  # only when an hf:// source is used

    return hf_hub_download(repo_id="/".join(parts[:2]), filename="/".join(parts[2:]))


def _dir_with_config(root: str) -> str:
    """
    Return the directory that actually holds ``config.json`` -- ``root`` or its single subdirectory.

    A zipped HuggingFace model directory may unpack either flat or nested inside one folder named
    after the model, depending on how it was created. Rather than requiring the archive to have been
    built a particular way, look one level down when ``root`` itself has no ``config.json``.

    Falls back to ``root`` unchanged when neither holds one, so the caller's own error names the
    missing file rather than this helper guessing. Two candidate subdirectories are equally
    ambiguous, so those fall back too.

    Args:
        root:
            Local directory to inspect.

    Returns:
        ``root``, or its single subdirectory that contains ``config.json``.
    """
    if os.path.exists(os.path.join(root, "config.json")):
        return root
    subdirs = [os.path.join(root, d) for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    if len(subdirs) == 1 and os.path.exists(os.path.join(subdirs[0], "config.json")):
        return subdirs[0]
    return root


def resolve_weight_source(src: str, cache_dir: str) -> str:
    """
    Resolve a local path, an ``hf://`` file or an http(s) URL to a local path.

    Local paths (and HF repo ids, which ``from_pretrained`` resolves itself) pass through untouched,
    and that early return is what keeps this usable offline with pre-staged weights.

    ``hf://<org>/<repo>/<file>`` downloads that one file through ``huggingface_hub`` (HF cache).

    For an http(s) URL, cached under ``cache_dir``:
      * ``*.zip`` -- taken to be a model DIRECTORY (e.g. Qwen2-VL-7B-Instruct). Downloaded, unpacked,
        and the directory holding ``config.json`` is returned. The archive itself is not kept.
      * anything else -- a single file (e.g. ``*.safetensors``), returned as its cached path.

    SAFE UNDER CONCURRENT PROCESSES AND CRASHES, because ``safe_fetch`` is: exactly one of N DDP
    ranks downloads, an interrupted transfer is never mistaken for a complete one, and the publish is
    an atomic rename. None of that logic lives here -- see ``plibs.download_utils``.

    Args:
        src:
            Local path or HF repo id, ``hf://<org>/<repo>/<file>``, or a URL beginning with one of
            ``_REMOTE_PREFIXES``.
        cache_dir:
            Directory for http(s) downloads. Created on demand. Should be git-ignored. Callers pick
            this from ``lito.script_utils.cache_dirs`` so one ``$LITO_CACHE_DIR`` covers every kind.

    Returns:
        A local filesystem path: a directory for a ``.zip`` source, a file otherwise.

    Raises:
        AssertionError: The download produced nothing, or an empty file (from ``safe_fetch``).
        zipfile.BadZipFile: The downloaded archive is corrupt.
    """
    if str(src).startswith(_HF_FILE_PREFIX):
        return _hf_hub_file(src)
    if not str(src).startswith(_REMOTE_PREFIXES):
        return src

    base = os.path.basename(src)
    if not base.endswith(".zip"):
        return download_utils.safe_fetch_http_file(url=src, target=os.path.join(cache_dir, base))

    def _fetch(workdir: str):
        """Download the archive into ``workdir``."""
        download_utils.download_http_file(url=src, dest=os.path.join(workdir, base))

    def _unpack(workdir: str):
        """Unzip in place and drop the archive, so only the model directory is published.

        Runs inside ``safe_fetch``'s scratch directory, so a corrupt archive raises before anything
        is published and the next call re-downloads rather than trusting a half-extracted tree.
        """
        archive = os.path.join(workdir, base)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(workdir)
        os.unlink(archive)

    # `safe_fetch` directly rather than the single-file convenience: what gets published here is
    # the unpacked DIRECTORY (`publish=None`), not the archive that produced it.
    target = download_utils.safe_fetch(
        target=os.path.join(cache_dir, base[: -len(".zip")]),
        fetch=_fetch,
        publish=None,
        postprocess=_unpack,
        source=src,
    )
    return _dir_with_config(target)
