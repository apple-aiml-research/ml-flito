#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""Load the SAM 3D Objects inference pipeline.

Everything that must happen *before* ``sam3d_objects`` is imported (skipping the package's ``init``
side-module, picking the attention backends) runs in `bootstrap`, at import time of this module, so
import this module before any ``sam3d_objects`` submodule.

The pipeline is described entirely by the checkpoint's ``pipeline.yaml`` and is instantiated with
hydra, as the upstream ``notebook/inference.py`` does, so whichever variant the release ships (plain
``InferencePipeline`` or ``InferencePipelinePointMap``) is what runs. The released checkpoint is the
pointmap pipeline: it estimates its own pointmap from the image with MoGe.
"""

import os
import threading
import typing as T


def _select_attention_backend() -> None:
    """Mirror ``sam3d_objects.pipeline.inference_pipeline.set_attention_backend``.

    That function only runs once ``inference_pipeline`` is imported, which is *after* some model
    modules have already latched their backend from the environment. Setting it here first makes the
    choice deterministic regardless of import order.
    """
    gpu_name = "CPU"
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:  # pragma: no cover - torch should always import here
        pass
    if any(tag in gpu_name for tag in ("A100", "H100", "H200")):
        os.environ.setdefault("ATTN_BACKEND", "flash_attn")
        os.environ.setdefault("SPARSE_ATTN_BACKEND", "flash_attn")


def bootstrap() -> None:
    """Prepare the process for importing / running ``sam3d_objects``. Idempotent."""
    # sam3d_objects/__init__.py imports a `sam3d_objects.init` module that is not part of the
    # open-source release; notebook/inference.py skips it the same way.
    os.environ.setdefault("LIDRA_SKIP_INIT", "true")
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix and not os.environ.get("CUDA_HOME"):
        os.environ["CUDA_HOME"] = conda_prefix
    _select_attention_backend()


bootstrap()

from omegaconf import DictConfig, ListConfig, OmegaConf  # noqa: E402

# --- hydra instantiation safety (same policy as notebook/inference.py) ---------------

_WHITELIST_PREFIXES = {"sam3d_objects", "torch", "torchvision", "moge"}


def _check_hydra_safety(config: "DictConfig") -> None:
    """Refuse to hydra-instantiate ``_target_``s outside the SAM3D / torch / MoGe namespaces.

    The policy (whitelisted prefixes, denied callables) of upstream ``notebook/inference.py``'s
    ``check_hydra_safety`` (SAM License, see ACKNOWLEDGEMENTS); importing that module would drag in
    gradio / kaolin / matplotlib, which the demo does not need.
    """
    import builtins

    from hydra.utils import get_method

    denied = {
        builtins.exec,
        builtins.eval,
        builtins.__import__,
        builtins.help,
        os.chdir,
        os.chmod,
        os.chown,
        os.chroot,
        os.fchdir,
        os.fchmod,
        os.fchown,
        os.fork,
        os.forkpty,
        os.getcwd,
        os.kill,
        os.killpg,
        os.lchown,
        os.putenv,
        os.remove,
        os.removedirs,
        os.rename,
        os.renames,
        os.replace,
        os.rmdir,
        os.setuid,
        os.system,
        os.truncate,
        os.unlink,
    }

    to_check: T.List[T.Any] = [config]
    while to_check:
        node = to_check.pop()
        if isinstance(node, DictConfig):
            to_check.extend(list(node.values()))
            target = node.get("_target_", None)
            if target is None:
                continue
            if target.split(".", 1)[0] not in _WHITELIST_PREFIXES:
                raise RuntimeError(f"refusing to hydra-instantiate {target!r} (not whitelisted)")
            try:
                resolved = get_method(target)
            except Exception:
                resolved = None
            if resolved in denied:
                raise RuntimeError(f"refusing to hydra-instantiate {target!r} (blacklisted)")
        elif isinstance(node, ListConfig):
            to_check.extend(list(node))


def resolve_config_path(checkpoint_dir: str) -> str:
    """``<checkpoint_dir>/pipeline.yaml`` (or ``checkpoint_dir`` itself if it is a file)."""
    if os.path.isfile(checkpoint_dir):
        return checkpoint_dir
    path = os.path.join(checkpoint_dir, "pipeline.yaml")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"no pipeline.yaml under {checkpoint_dir!r}. Download the checkpoints first "
            "(demos/compare/README.md, 'Checkpoints')."
        )
    return path


def _load_pipeline(
    config_path: str,
    device_id: int,
    rendering_engine: str = "pytorch3d",
):
    """Instantiate the SAM3D inference pipeline described by ``config_path``.

    Args:
        config_path:
            str, Path to the release's ``pipeline.yaml``.
        device_id:
            int, CUDA ordinal the pipeline is pinned to.
        rendering_engine:
            str, Kept at ``"pytorch3d"`` like ``notebook/inference.py`` so nvdiffrast is not required.
            Only used by mesh / texture postprocessing, which the demo disables.

    Returns:
        The instantiated pipeline object. The depth model (MoGe) is kept: SAM3D estimates its own
        pointmap from the image, the way it is meant to run.
    """
    from hydra.utils import instantiate

    config = OmegaConf.load(config_path)
    config.rendering_engine = rendering_engine
    config.compile_model = False
    config.workspace_dir = os.path.dirname(os.path.abspath(config_path))
    config.device = f"cuda:{device_id}"
    # Keep the depth model on the same GPU as the rest of the pipeline. Only override a key the config
    # already declares, so we never inject an argument its target rejects.
    if config.get("depth_model", None) is not None and "device" in config.depth_model:
        config.depth_model.device = f"cuda:{device_id}"

    _check_hydra_safety(config)
    print(f"[sam3d] instantiating {config.get('_target_', '?')} on cuda:{device_id} from {config_path}")
    pipeline = instantiate(config)
    pipeline.is_pointmap_pipeline = "depth_model" in config
    return pipeline


# Loading is slow (instantiate + weight load), so one pipeline per (checkpoint, GPU) serves every
# slot that asks for it. The lock covers slots loading on several threads.
_PIPELINE_CACHE: T.Dict[str, T.Any] = {}
_PIPELINE_CACHE_LOCK = threading.Lock()


def load_pipeline_cached(cache_identifier: str, **kwargs):
    """`_load_pipeline`, memoized per process on ``cache_identifier``."""
    with _PIPELINE_CACHE_LOCK:
        if cache_identifier not in _PIPELINE_CACHE:
            _PIPELINE_CACHE[cache_identifier] = _load_pipeline(**kwargs)
        return _PIPELINE_CACHE[cache_identifier]
