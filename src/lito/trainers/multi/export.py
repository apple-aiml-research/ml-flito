#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Read a ``LiToDiTMultiTrainer`` checkpoint WITHOUT constructing the training setup.
#
# WHY THIS EXISTS. ``LiToDiTMultiTrainer`` holds its generators as child modules, so its state-dict
# keys are namespaced (``generators.<name>.velocity_estimator....``) and its config describes phases,
# losses and judges rather than one model. Everything downstream of training -- eval scripts, MLX
# inference, the FastAPI server -- wants a plain ``LiToDiTTrainer``.
#
# ``load_model`` CAN open such a checkpoint directly, because ``extract_generator`` hands back the
# right child. But that path constructs the whole recipe, and three of the things it constructs are
# not merely wasteful:
#
#   * every generator's ``init_from`` source is re-downloaded and applied, only to be overwritten by
#     the outer checkpoint you already have. That is potentially several multi-GB fetches.
#   * the auxiliary generators are built -- a DMD recipe has three ~680M trunks (plus their DINOs)
#     where eval reads one.
#   * EVERY JUDGE is built: for a checkpoint trained with an ``hps`` judge that is HPSv3's Qwen2-VL-7B,
#     a 15 GB download and ~16.6 GB of resident weights for a model eval never calls.
#     ``load_model``'s ``skip_fd_losses`` cannot reach them: it is injected by signature check onto
#     the TOP-LEVEL class, and the multi-trainer builds judges from a nested spec.
#
# Everything here runs FULLY OFFLINE instead. ``LiToDiTMultiTrainer.on_save_checkpoint`` records each
# generator's resolved config in ``multi_generator_configs`` for exactly this purpose, so the
# architecture is recovered from the checkpoint rather than fetched.
#
# THIS MODULE IS IN ``src/lito/`` AND NOT IN ``scripts/`` deliberately: ``st_model_utils`` imports it,
# and the repo's dependency direction is ``scripts/ -> src/lito/`` only (documentation/repo-structure.md).
# ``scripts/export_generator_ckpt.py`` is the thin CLI over it.

import typing as T

#: Keys a ``valid_samplers`` entry may carry that define HOW to sample. Deliberately not every
#: ``SamplerSpec`` field: ``view_indices`` and ``every_n_val`` describe the training-time FID protocol
#: (which views to bucket, how often to run) rather than the sampler, and eval chooses its own views
#: from the dataset.
SAMPLER_RECIPE_KEYS: T.Tuple[str, ...] = (
    "generator",
    "engine",
    "method",
    "steps",
    "use_ema",
    "cfg_scale",
    "init_coord_src",
)

#: ``SamplerSpec`` defaults, mirrored so a sampler entry that omits a key resolves the same way the
#: trainer would. Duplicated rather than imported because ``spec.py`` is the authority and this is a
#: read-only view of a checkpoint -- ``test_multi_export.py`` pins the two together so a divergence is
#: a test failure.
SAMPLER_DEFAULTS: T.Mapping[str, T.Any] = dict(
    engine="fm",
    method="euler",
    steps=1,
    use_ema=True,
    cfg_scale=1.0,
    init_coord_src="voxel_decoder",
)


def is_multi_trainer_checkpoint(checkpoint: T.Mapping[str, T.Any]) -> bool:
    """Whether ``checkpoint`` was written by ``LiToDiTMultiTrainer``.

    Keyed on ``multi_generator_configs``, the record ``on_save_checkpoint`` writes, rather than on the
    config's ``plm_config.target`` string. Both would work for a current checkpoint, but this one is
    the thing the export actually NEEDS -- so a checkpoint that names the class and predates the
    record is correctly reported as not exportable instead of failing later.

    Args:
        checkpoint: A loaded checkpoint dict.

    Returns:
        True if the per-generator configs are present.
    """
    return checkpoint.get("multi_generator_configs", None) is not None


def generator_names(checkpoint: T.Mapping[str, T.Any]) -> T.List[str]:
    """The generators a multi-trainer checkpoint carries, sorted.

    Args:
        checkpoint: A loaded multi-trainer checkpoint.

    Returns:
        Sorted generator names, or an empty list for a non-multi checkpoint.
    """
    return sorted(checkpoint.get("multi_generator_configs", None) or {})


def sampler_recipes(checkpoint: T.Mapping[str, T.Any]) -> T.Dict[str, T.Dict[str, T.Any]]:
    """The ``valid_samplers`` recipes recorded in a multi-trainer checkpoint, by name.

    THIS IS WHAT MAKES AN EVAL NUMBER COMPARABLE TO A TRAINING CURVE, and getting it from the
    checkpoint rather than from a CLI default is not a convenience. A multi-trainer recipe can train a
    generator whose ``init_from`` ancestor was a flow-matching model into a 1-step MEANFLOW student:
    its ``mode`` attribute still says ``flow_matching`` while the sampler that reports its FID says
    ``engine: imf, steps: 1``. Sampling it the first way reads an instantaneous-velocity model as if
    it predicted a mean velocity over the whole interval -- which does not raise and does not look
    wrong, it just produces garbage.

    Read from ``config.plm_config.params.valid_samplers``, which is plain recorded config -- so this
    needs no model construction and no download.

    Args:
        checkpoint: A loaded multi-trainer checkpoint.

    Returns:
        ``name -> recipe``, each recipe holding every key in ``SAMPLER_RECIPE_KEYS`` with
        ``SAMPLER_DEFAULTS`` filled in. Empty if the checkpoint declares no ``valid_samplers``.
    """
    params = ((checkpoint.get("config") or {}).get("plm_config") or {}).get("params") or {}
    out: T.Dict[str, T.Dict[str, T.Any]] = {}
    for entry in params.get("valid_samplers") or []:
        name = entry.get("name")
        if name is None:
            continue
        recipe = {k: entry.get(k, SAMPLER_DEFAULTS.get(k)) for k in SAMPLER_RECIPE_KEYS}
        out[str(name)] = recipe
    return out


def describe_recipes(recipes: T.Mapping[str, T.Mapping[str, T.Any]]) -> str:
    """One line per sampler recipe, for an error message or a startup report.

    Takes the RECIPES rather than a checkpoint, so a caller that already resolved them (eval, which
    carries them on ``load_model``'s result) does not have to reconstruct a checkpoint dict to reuse
    this formatting.

    Args:
        recipes: ``name -> recipe``, as returned by ``sampler_recipes``.

    Returns:
        A human-readable multi-line description, or a note that none are recorded.
    """
    if not recipes:
        return "    (none recorded)"
    return "\n".join(
        f"    {name}: generator={r['generator']!r} engine={r['engine']} steps={r['steps']} "
        f"method={r['method']} cfg_scale={r['cfg_scale']} use_ema={r['use_ema']} "
        f"init_coord_src={r['init_coord_src']!r}"
        for name, r in recipes.items()
    )


def describe_samplers(checkpoint: T.Mapping[str, T.Any]) -> str:
    """``describe_recipes`` over a checkpoint's own recorded samplers.

    Args:
        checkpoint: A loaded multi-trainer checkpoint.

    Returns:
        A human-readable multi-line description.
    """
    return describe_recipes(sampler_recipes(checkpoint))


def export_generator_checkpoint(
    checkpoint: T.Dict[str, T.Any],
    generator_name: T.Optional[str] = None,
) -> T.Dict[str, T.Any]:
    """Build a standalone ``LiToDiTTrainer`` checkpoint from a multi-trainer one, offline.

    Three things have to be rewritten, and missing any one of them yields a file that looks loadable
    and is not:

    1. ``state_dict`` -- strip the ``generators.<name>.`` prefix.
    2. ``config.plm_config`` -- replace the multi-trainer's (phases, losses, judges, several
       generators) with the single generator's own recorded ``{target, params}``. This is what
       ``load_model`` reads.
    3. ``hyper_parameters`` -- same substitution. ``load_from_checkpoint`` uses the checkpoint's
       hparams as the base for the constructor kwargs, so leaving the multi-trainer's there would
       pass ``phases=...`` to ``LiToDiTTrainer.__init__`` and raise on an unexpected argument.

    The multi-trainer's own records are preserved under ``exported_from`` rather than dropped, so a
    consumer that needs the SAMPLING RECIPE (see ``sampler_recipes``) can still recover it from the
    exported checkpoint -- which the earlier version of this function could not, because replacing
    ``config`` threw ``valid_samplers`` away.

    Args:
        checkpoint: A loaded ``LiToDiTMultiTrainer`` checkpoint.
        generator_name: Which generator to export. None uses the recorded main one.

    Returns:
        A new checkpoint dict, ready to ``torch.save`` or to load in memory.

    Raises:
        KeyError: If the checkpoint was not written by ``LiToDiTMultiTrainer``, or does not contain
            the requested generator, or the requested generator has no weights.
    """
    configs = checkpoint.get("multi_generator_configs", None)
    if configs is None:
        raise KeyError(
            "checkpoint has no `multi_generator_configs`, so it was not written by "
            "LiToDiTMultiTrainer (or predates that key). Nothing to export -- if it is already a "
            "LiToDiTTrainer checkpoint, use it directly."
        )

    name = generator_name or checkpoint.get("multi_main_generator", None)
    if name is None:
        raise KeyError(f"no generator given and the checkpoint records no main generator. Available: {sorted(configs)}")
    if name not in configs:
        raise KeyError(f"generator {name!r} not in this checkpoint; available: {sorted(configs)}")

    # Written by `on_save_checkpoint` under `optim_config.strip_reconstructible_weights`: these
    # generators were saved WITHOUT the weights construction rebuilds from their `init_from`.
    # Checked before the key filtering below, because the filtering cannot tell the two failure
    # shapes apart: a fully stripped generator yields an empty dict (caught below, but reported as
    # a truncated file), while a partly stripped one still has every `velocity_estimator.*` key and
    # would export without complaint, missing only its tokenizer and DINO trunk.
    stripped = checkpoint.get("multi_stripped_state_prefixes", None) or {}
    if name in stripped:
        what = "every weight" if "" in stripped[name] else ", ".join(sorted(stripped[name]))
        raise KeyError(
            f"generator {name!r} cannot be exported from this checkpoint: it was written with "
            f"`optim_config.strip_reconstructible_weights`, which omitted {what}. Those weights live "
            f"only in that generator's `init_from` source, and this module is deliberately offline. "
            f"Export the main generator ({checkpoint.get('multi_main_generator', None)!r}, never "
            f"stripped) instead, or re-run with the flag off to get a self-contained checkpoint."
        )

    prefix = f"generators.{name}."
    state_dict = {
        key[len(prefix) :]: value for key, value in checkpoint["state_dict"].items() if key.startswith(prefix)
    }
    if not state_dict:
        raise KeyError(f"no state-dict keys under {prefix!r}; the checkpoint may be truncated")
    if not any(k.startswith("velocity_estimator.") for k in state_dict):
        raise KeyError(
            f"generator {name!r} has no `velocity_estimator.*` weights after stripping {prefix!r}. "
            f"Exporting this would produce a checkpoint that loads to a randomly-initialized model."
        )

    plm_config = configs[name]
    params = plm_config.get("params", {})

    exported = dict(
        state_dict=state_dict,
        hyper_parameters=params,
        # `config` is the whole input config in a training checkpoint; only `plm_config` is read back
        # by load_model, so a minimal one suffices and is less misleading than carrying the
        # multi-trainer's data/optim blocks along.
        config=dict(plm_config=plm_config),
        global_step=checkpoint.get("global_step", 0),
        epoch=checkpoint.get("epoch", 0),
        exported_from=dict(
            trainer="LiToDiTMultiTrainer",
            generator=name,
            phases=checkpoint.get("multi_phase_names", None),
            main_generator=checkpoint.get("multi_main_generator", None),
            # KEPT, and load-bearing: the sampling recipe lives in the multi-trainer's config, which
            # step 2 above replaces. Without this an exported checkpoint could not tell a consumer
            # how the training run actually sampled it -- and picking a sampler wrong is silent.
            valid_samplers=sampler_recipes(checkpoint) or None,
        ),
    )
    # Lightning's `load_from_checkpoint` raises KeyError without `pytorch-lightning_version` (it
    # migrates by it), so a SAVED export -- what `load_model` opens with `load_from_checkpoint` --
    # needs it. `hparams_name` says how `hyper_parameters` were saved ("kwargs").
    for key in ("pytorch-lightning_version", "hparams_name"):
        if key in checkpoint:
            exported[key] = checkpoint[key]
    return exported
