#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Load LiTo / FLiTo checkpoints (tokenizer, generator, multi-trainer) for inference.


import ast
import copy
import inspect
import os
import typing as T
from urllib.parse import urlparse
import warnings

import torch

from lito.script_utils import config_utils
from lito.trainers.multi import export as multi_export
from plibs import download_utils

#: Constructor arguments that name OTHER checkpoints a trainer loads at construction (its tokenizer,
#: its teacher). A checkpoint's own state dict already holds every one of those weights, so loading it
#: never needs them: they are nulled, and the trainer builds those modules from their configs for the
#: state-dict load to fill. That keeps loading offline, and lets a checkpoint whose recorded URLs are
#: not reachable from here (e.g. the storage of the cluster that trained it) load anyway.
SUB_CHECKPOINT_ARGS: T.Tuple[str, ...] = ("pretrained_model_checkpoint_url", "pretrained_dit_checkpoint_url")


def is_http_url(s: str) -> bool:
    """Whether ``s`` is an ``http://`` or ``https://`` URL."""
    return s.startswith(("http://", "https://"))


#: Keys a release generator checkpoint holds that the generator it builds leaves out (the tokenizer's mesh decoder,
#: which the demo's SDF mesh loads on its own), so Lightning's `strict=False` load lists them as unused.
EXPECTED_UNUSED_KEY_PREFIXES = ("pretrained_tokenizer.mesh_decoder.",)
_UNUSED_KEYS_MESSAGE = "Found keys that are not in the model state dict but in the checkpoint: "


#: Keys a slim release checkpoint leaves out on purpose, which building the model restores on its own: Meta's stock
#: DINOv2, loaded from torch.hub (`lito.models.dino`), and the tokenizer's LPIPS training loss, built by
#: `lpips.LPIPS(net="vgg")` (`LightTokenizationTrainer.get_lpips_models`), in a generator or in a tokenizer checkpoint.
#: Lightning's `strict=False` load lists them as missing.
EXPECTED_MISSING_KEY_PREFIXES = ("patch_encoder.dinov2_model.", "pretrained_tokenizer.lpips_model.", "lpips_model.")
_MISSING_KEYS_MESSAGE = "Found keys that are in the model state dict but not in the checkpoint: "


def _is_expected_keys_warning(message: str) -> bool:
    """True for Lightning's unused- or missing-keys warning when every key it lists is expected
    (`EXPECTED_UNUSED_KEY_PREFIXES`, `EXPECTED_MISSING_KEY_PREFIXES`)."""
    for start, prefixes in (
        (_UNUSED_KEYS_MESSAGE, EXPECTED_UNUSED_KEY_PREFIXES),
        (_MISSING_KEYS_MESSAGE, EXPECTED_MISSING_KEY_PREFIXES),
    ):
        if message.startswith(start):
            try:
                keys = ast.literal_eval(message[len(start) :])
            except (ValueError, SyntaxError):
                return False
            return bool(keys) and all(str(k).startswith(prefixes) for k in keys)
    return False


def fetch_checkpoint(
    checkpoint_url: str,
    download_dir_root: str = "artifacts/checkpoints",
) -> str:
    """
    Local path of a checkpoint given as a local file or as an ``http(s)://`` URL.

    A URL is downloaded once to ``<download_dir_root>/<parent dir>/<basename>`` (e.g.
    ``artifacts/checkpoints/v1.0/flito_1step.ckpt`` for ``https://huggingface.co/apple/FLiTo/resolve/v1.0/flito_1step.ckpt``) through
    ``plibs.download_utils.safe_fetch``, which makes a SHARED download directory safe for concurrent
    processes -- every DDP rank constructs its own copy of a trainer, so all N reach this at the same
    moment against one path:

      * exactly ONE process downloads; the rest wait briefly and reuse it.
      * a reader never observes a partial file: the publish is an atomic rename, and completeness is
        recorded by a SENTINEL (``<file>.download_complete``) rather than inferred from the file
        existing. Delete the sentinel to force a re-download.

    Args:
        checkpoint_url:
            str, Local path, or ``http(s)://`` URL of the checkpoint file.
        download_dir_root:
            str, Cache root for downloaded checkpoints.

    Returns:
        str, Local path of the checkpoint file.

    Raises:
        FileNotFoundError: ``checkpoint_url`` is neither a URL nor an existing local file.
    """
    if is_http_url(checkpoint_url):
        target = checkpoint_cache_path(checkpoint_url=checkpoint_url, download_dir_root=download_dir_root)
        return download_utils.safe_fetch_http_file(url=checkpoint_url, target=target)
    if not os.path.isfile(checkpoint_url):
        raise FileNotFoundError(f"checkpoint {checkpoint_url!r} is neither an http(s) URL nor an existing local file")
    return checkpoint_url


def checkpoint_cache_path(checkpoint_url: str, download_dir_root: str = "artifacts/checkpoints") -> str:
    """
    Where `fetch_checkpoint` keeps the download of an ``http(s)://`` checkpoint URL:
    ``<download_dir_root>/<parent dir>/<basename>``, as an absolute path. It is complete once
    ``<path>.download_complete`` exists (``plibs.download_utils.is_fetched(path, publish=<basename>)``).

    Args:
        checkpoint_url:
            str, ``http(s)://`` URL of the checkpoint file.
        download_dir_root:
            str, Cache root for downloaded checkpoints.

    Returns:
        str, Absolute local path of the download.
    """
    url_path = urlparse(checkpoint_url).path
    return os.path.abspath(
        os.path.join(download_dir_root, os.path.basename(os.path.dirname(url_path)), os.path.basename(url_path))
    )


def update_config(
    *,
    ori_config: T.Dict[str, T.Any],
    new_config: T.Dict[str, T.Any],
    allow_new_key: bool,
):
    for tmp_k, tmp_v in new_config.items():
        if not allow_new_key:
            assert tmp_k in ori_config, f"{tmp_k=}"
        if isinstance(tmp_v, dict):
            if tmp_k in ori_config:
                ori_config[tmp_k] = update_config(
                    ori_config=ori_config[tmp_k],
                    new_config=tmp_v,
                    allow_new_key=allow_new_key,
                )
            else:
                ori_config[tmp_k] = tmp_v
        else:
            ori_config[tmp_k] = tmp_v
    return ori_config


def null_sub_checkpoint_args(params: T.Dict[str, T.Any], cls: type) -> T.Dict[str, T.Any]:
    """A copy of ``params`` with every ``SUB_CHECKPOINT_ARGS`` entry that ``cls`` accepts set to None.

    Args:
        params:
            dict, Constructor kwargs from a checkpoint's ``plm_config.params``.
        cls:
            type, The trainer class they are for.

    Returns:
        dict, The kwargs to construct ``cls`` with when its weights come from a checkpoint.
    """
    accepted = inspect.signature(cls.__init__).parameters
    out = dict(params)
    for name in SUB_CHECKPOINT_ARGS:
        if name in accepted:
            out[name] = None
    return out


def assert_tokenizer_loaded(
    model: torch.nn.Module,
    state_dict: T.Mapping[str, T.Any],
    checkpoint_url: str,
):
    """Fail if a weight of the model's tokenizer is missing from the checkpoint it was loaded from.

    The loads here are ``strict=False`` (an inference build legitimately omits optional training
    modules), which would also hide a tokenizer whose architecture -- built from the bundled config,
    see ``SUB_CHECKPOINT_ARGS`` -- does not match the checkpoint: the missing weights would just stay
    randomly initialized. LPIPS is excluded: it is a training loss, rebuilt from its own pretrained
    weights at construction.

    Args:
        model:
            The loaded module.
        state_dict:
            The state dict it was loaded from.
        checkpoint_url:
            str, For the error message.

    Raises:
        KeyError: Some ``pretrained_tokenizer.*`` weight of ``model`` is not in ``state_dict``.
    """
    missing = [
        k
        for k in model.state_dict()
        if k.startswith("pretrained_tokenizer.") and ".lpips_model." not in k and k not in state_dict
    ]
    if missing:
        raise KeyError(
            f"{checkpoint_url}: {len(missing)} tokenizer weight(s) are missing from the checkpoint (first: "
            f"{missing[:5]}), so its tokenizer does not match the bundled src/lito/configs/lito.yaml."
        )


def extract_generator(model: T.Optional[T.Any]) -> T.Optional[T.Any]:
    """Pull the ``LiToDiTTrainer`` out of whatever a checkpoint built.

    Downstream consumers -- MLX inference, the FastAPI server -- all want a ``LiToDiTTrainer``.
    Depending on how the checkpoint was trained, that is either the top-level module or a child of it:

      * ``LiToDiTTrainer``       -> itself.
      * ``LiToDiTMultiTrainer``  -> its main generator. Composition puts the
        generator one level down, so without this every consumer would need to know
        which trainer class produced the checkpoint.
      * anything else (e.g. ``LightTokenizationTrainer``) -> None, because there is
        no generator to hand back.

    Duck-typed rather than isinstance-checked, so importing this module does not drag
    in every trainer class (and their model dependencies) just to inspect a
    checkpoint.

    Args:
        model: A loaded LightningModule, or None when ``load_params=False``.

    Returns:
        The generator, or None if the model does not contain one.
    """
    if model is None:
        return None
    # LiToDiTMultiTrainer: a ModuleDict of generators plus the name of the main one.
    generators = getattr(model, "generators", None)
    main_name = getattr(getattr(model, "spec", None), "main_generator", None)
    if generators is not None and main_name is not None:
        return generators[main_name]
    # LiToDiTTrainer: has the generator surface directly.
    if getattr(model, "velocity_estimator", None) is not None:
        return model
    return None


def _check_sampler(
    multi_samplers: T.Dict[str, T.Dict[str, T.Any]],
    multi_sampler: T.Optional[str],
):
    """Raise if ``multi_sampler`` names a sampler the checkpoint does not record."""
    if multi_sampler is not None and multi_sampler not in multi_samplers:
        raise ValueError(
            f"unknown multi_sampler {multi_sampler!r}; this checkpoint records "
            f"{sorted(multi_samplers)}:\n{multi_export.describe_recipes(multi_samplers)}"
        )


def load_model(
    checkpoint_url: str,
    download_dir_root: str = "artifacts/checkpoints",
    overwrite: bool = False,
    dtype: torch.dtype = torch.float,
    device: torch.device = torch.device("cpu"),
    eval: bool = True,
    freeze: bool = True,
    load_params: bool = True,
    config_overwrite: T.Optional[T.Dict[str, T.Any]] = None,
    config_overwrite_allow_new_key: bool = False,
    skip_fd_losses: bool = False,
    unwrap_multi_generator: bool = True,
    multi_generator: T.Optional[str] = None,
    multi_sampler: T.Optional[str] = None,
) -> T.Dict[str, T.Any]:
    """
    Download (if needed) and load a checkpoint.

    Every weight comes from the checkpoint itself: the sub-checkpoints a trainer would load at
    construction (``SUB_CHECKPOINT_ARGS``) are never fetched, see there.

    Args:
        checkpoint_url:
            local path to the checkpoint, or an ``http(s)://`` URL. URLs are downloaded into
            ``download_dir_root`` once and reused (see ``fetch_checkpoint``).
        download_dir_root:
            where downloaded checkpoints are cached
        overwrite:
            ACCEPTED AND IGNORED: kept because callers pass it. A cached download is reused whenever its
            completeness sentinel exists; delete ``<file>.download_complete`` to re-download.
        config_overwrite:
            a dict that contains key-values to be overwritten in the originall config
        config_overwrite_allow_new_key:
            if True, we allow new keys that do not exist in the original config.
        skip_fd_losses:
            if True, ask the trainer not to construct its FD loss judges by passing
            `build_fd_losses=False`. Those judges are hefty, training-only feature
            decoders, so inference paths never need them; strict=False below ignores
            their leftover checkpoint weights. Silently a no-op for trainer classes
            whose __init__ does not take `build_fd_losses` (see below), which notably
            includes LiToDiTMultiTrainer -- see `unwrap_multi_generator`.
        unwrap_multi_generator:
            For a LiToDiTMultiTrainer checkpoint, build ONLY the requested generator, from the
            per-generator config the checkpoint records -- rather than constructing the whole
            training recipe. Default True because that recipe is expensive: see
            `lito.trainers.multi.export`. In short, the recipe path re-downloads every generator's
            `init_from`, builds the auxiliary trunks, and builds EVERY JUDGE (HPSv3 alone is a
            ~15 GB download).

            The one behavior change to know about: for such a checkpoint `model` is then the
            GENERATOR rather than the composed trainer. `generator` means the same thing either
            way, which is why `extract_generator`'s docstring tells consumers to read that key.
            Set False to get the full trainer back (a resume, or anything that needs the phases).
        multi_generator:
            Which generator to unwrap; None uses the checkpoint's recorded main one. Ignored unless
            the checkpoint is a multi-trainer one.
        multi_sampler:
            Name of a recorded `valid_samplers` entry. Resolved to the generator THAT SAMPLER READS,
            which is the useful spelling for a caller reproducing a training metric: a recipe's
            samplers can name different generators (a student, its non-EMA twin, the frozen teacher),
            so "the sampler I want" and "the generator to unwrap" are one decision, not two.
            Resolved HERE rather than by the caller because the answer is inside the checkpoint, and
            making the caller find it would mean a second multi-GB `torch.load`. Mutually exclusive
            with `multi_generator`.
    Returns:
        dict with `model`, `generator`, `config`, `ori_config`, `global_step`, `checkpoint_filename`,
        `multi_samplers` (the recorded `valid_samplers` recipes, see
        `lito.trainers.multi.export.sampler_recipes`; also read from an exported generator
        checkpoint's `exported_from` record; None for a checkpoint that records none),
        `multi_generator` (the generator they belong to, or None) and `release_sampler` (a released
        plain checkpoint's recorded sampler, its `release.sampler`, or None).
    """
    _ = overwrite  # see the docstring
    checkpoint_filename = fetch_checkpoint(checkpoint_url=checkpoint_url, download_dir_root=download_dir_root)

    # load checkpoint
    checkpoint = torch.load(checkpoint_filename, map_location=torch.device("cpu"), weights_only=False)
    raw_ori_config = checkpoint["config"]
    global_step = checkpoint["global_step"]

    if config_overwrite is None:
        ori_config = raw_ori_config
    else:
        ori_config = update_config(
            ori_config=copy.deepcopy(raw_ori_config),
            new_config=config_overwrite,
            allow_new_key=config_overwrite_allow_new_key,
        )

    # A multi-trainer checkpoint is loaded from its own recorded per-generator config, offline.
    # Detected from the loaded dict rather than from the config's target string, because what the
    # export actually needs is the RECORD -- see `export.is_multi_trainer_checkpoint`.
    multi_samplers: T.Optional[T.Dict[str, T.Dict[str, T.Any]]] = None
    resolved_multi_generator: T.Optional[str] = None
    if unwrap_multi_generator and multi_export.is_multi_trainer_checkpoint(checkpoint):
        multi_samplers = multi_export.sampler_recipes(checkpoint)
        assert multi_sampler is None or multi_generator is None, (
            f"pass either multi_sampler={multi_sampler!r} or multi_generator={multi_generator!r}, not "
            f"both: a sampler already determines which generator it reads."
        )
        _check_sampler(multi_samplers=multi_samplers, multi_sampler=multi_sampler)
        if multi_sampler is not None:
            multi_generator = multi_samplers[multi_sampler]["generator"]
        exported = multi_export.export_generator_checkpoint(checkpoint=checkpoint, generator_name=multi_generator)
        resolved_multi_generator = exported["exported_from"]["generator"]
        print(
            f"unwrapping LiToDiTMultiTrainer checkpoint -> generator {resolved_multi_generator!r} "
            f"(offline, from the checkpoint's own recorded config: no init_from refetch, no "
            f"auxiliary generators, no judges)",
            flush=True,
        )
        # The exported config REPLACES the multi-trainer's, so everything below -- including a
        # `config_overwrite` -- applies to the generator, which is what a caller asking for a
        # generator means. `ori_config` keeps the multi-trainer's for reference.
        ori_config = (
            exported["config"]
            if config_overwrite is None
            else update_config(
                ori_config=copy.deepcopy(exported["config"]),
                new_config=config_overwrite,
                allow_new_key=config_overwrite_allow_new_key,
            )
        )
        model = None
        if load_params:
            plm_cls = config_utils.get_obj_from_str(ori_config["plm_config"]["target"])
            # Instantiated + `load_state_dict`ed rather than `load_from_checkpoint`ed, because the
            # rewritten checkpoint exists only in memory: routing it through Lightning would mean
            # writing a multi-GB temp file back to disk to read it straight in again. This is the
            # same two-step the multi-trainer itself uses in `_build_generator`.
            plm_config = dict(ori_config["plm_config"])
            plm_config["params"] = null_sub_checkpoint_args(dict(plm_config.get("params", {})), plm_cls)
            model = config_utils.instantiate_from_config(plm_config)
            # `strict=False` for the same reason as the main path: an inference build legitimately
            # omits optional modules (lpips, FD queues) the training checkpoint carried.
            result = model.load_state_dict(exported["state_dict"], strict=False)
            assert any(k.startswith("velocity_estimator.") for k in exported["state_dict"]), (
                f"generator {resolved_multi_generator!r} carries no velocity_estimator weights"
            )
            assert_tokenizer_loaded(model=model, state_dict=exported["state_dict"], checkpoint_url=checkpoint_url)
            if result.unexpected_keys:
                print(f"  ignored {len(result.unexpected_keys)} unexpected key(s) from the checkpoint", flush=True)
            model.to(device=device, dtype=dtype)
            if eval:
                model.eval()
            if freeze:
                model.freeze()
        print(f"loaded model from {checkpoint_filename} at iter {global_step}", flush=True)
        return dict(
            model=model,
            generator=extract_generator(model),
            config=ori_config,
            ori_config=raw_ori_config,
            global_step=global_step,
            checkpoint_filename=checkpoint_filename,
            multi_samplers=multi_samplers,
            multi_generator=resolved_multi_generator,
            release_sampler=(checkpoint.get("release") or {}).get("sampler"),
        )

    # A generator exported from a multi-trainer checkpoint (`scripts/export_generator_ckpt.py`, which
    # is how released checkpoints are made) keeps that run's sampler recipes under `exported_from`.
    # Surfaced exactly like the unwrapped case, because they are what says how to sample it.
    exported_from = checkpoint.get("exported_from") or {}
    if exported_from.get("valid_samplers"):
        multi_samplers = dict(exported_from["valid_samplers"])
        resolved_multi_generator = exported_from.get("generator")
        _check_sampler(multi_samplers=multi_samplers, multi_sampler=multi_sampler)

    model = None
    if load_params:
        # Always load checkpoint storages onto CPU. MPS can't hold float64
        # tensors (some checkpoints contain fp64 buffers), so passing
        # ``map_location=device`` when ``device == 'mps'`` blows up inside
        # ``torch.load``. The subsequent ``model.to(device=device, dtype=dtype)``
        # handles the actual device move and the fp64 -> fp32 cast.
        #
        # Resolved generically from the target string rather than by an if/elif
        # chain: a chain raises NotImplementedError for any trainer class added
        # later, which made LiToDiTMultiTrainer checkpoints unloadable by every
        # eval path and unusable as a `pretrained_dit_checkpoint_url` teacher.
        plm_cls = config_utils.get_obj_from_str(ori_config["plm_config"]["target"])
        plm_params = null_sub_checkpoint_args(dict(ori_config["plm_config"]["params"]), plm_cls)
        if skip_fd_losses:
            # Injected by signature check rather than per-class branching, to keep the
            # generic dispatch above: only some trainers own FD judges (and so take
            # `build_fd_losses`), and passing an unknown kwarg would be a TypeError.
            # NOTE: no-op for composed trainers like LiToDiTMultiTrainer, which build
            # their generators from a nested spec -- the flag never reaches the children,
            # so those checkpoints still construct their judges.
            if "build_fd_losses" in inspect.signature(plm_cls.__init__).parameters:
                plm_params["build_fd_losses"] = False
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = plm_cls.load_from_checkpoint(
                checkpoint_path=checkpoint_filename,
                map_location=torch.device("cpu"),
                strict=False,  # we might not have lpips
                **plm_params,
            )
        for w in caught:  # every other warning, as it was
            if not _is_expected_keys_warning(str(w.message)):
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        assert_tokenizer_loaded(model=model, state_dict=checkpoint["state_dict"], checkpoint_url=checkpoint_url)
        model.to(device=device, dtype=dtype)
        if eval:
            model.eval()
        if freeze:
            model.freeze()

    print(f"loaded model from {checkpoint_filename} at iter {global_step}", flush=True)
    return dict(
        model=model,
        generator=extract_generator(model),
        config=ori_config,
        ori_config=raw_ori_config,
        global_step=global_step,
        checkpoint_filename=checkpoint_filename,
        # None (not missing) when the checkpoint records no recipes, so a caller can read the keys
        # unconditionally rather than branching on the checkpoint kind.
        multi_samplers=multi_samplers,
        multi_generator=resolved_multi_generator,
        # A released plain checkpoint's recorded sampler (its `release.sampler`), else None.
        release_sampler=(checkpoint.get("release") or {}).get("sampler"),
    )
