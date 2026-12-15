#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# Where downloaded artifacts (pretrained encoders, VAEs, checkpoints, ...) are cached on disk.
#
# POLICY ONLY. The MECHANISM -- locking, atomic publish, completeness sentinels -- lives in
# `plibs.download_utils.safe_fetch`, which knows nothing about lito's directory layout or env vars.
# This module is the other half: one place that answers "where should this kind of thing go", so the
# answer is not spelled differently in `feature_encoders`, `dino` and three trainers.
#
# THE ONE KNOB is `$LITO_CACHE_DIR`. Set it and every download in the process lands under it, reused
# across runs and across ranks; leave it unset and each subsystem keeps whatever default it had.
# One variable rather than one per subsystem, because the actual operational need is "put downloads
# on the node-local SSD" -- that is a single mount point, and four env vars to express one intent is
# worse than one.
#
# WHY TWO FUNCTIONS. Some callers can fall back to an ephemeral per-process temp directory (the
# encoders, the VAE) and some cannot, because they hand a path to a loader that keeps reading it
# (HPSv3's `from_pretrained`, a checkpoint file). `default_cache_dir` may return None and says so in
# its type; `persistent_cache_dir` never does. Collapsing them into one function with a flag would
# hide exactly the distinction a caller has to get right.

import os
import pathlib
import typing as T

#: The single environment variable controlling where downloads are cached.
#:
#: Three states, and the middle one is the default:
#:   unset      -> ``FALLBACK_ROOT/<kind>``. CACHING IS ON BY DEFAULT.
#:   a path     -> ``<path>/<kind>``.
#:   EMPTY      -> no cache; callers that support it fall back to a per-process temp directory.
#:
#: On by default because the only reason it was not is gone. Downloads used to be per-process
#: precisely so concurrent ranks could not corrupt a shared path; ``plibs.download_utils.safe_fetch``
#: now makes a shared path safe (one download across N ranks, atomic publish, completeness sentinel),
#: so the ephemeral default was buying nothing and costing a full re-download on every process start.
#:
#: The empty-string opt-out exists for a read-only or space-constrained filesystem, and because a
#: cache that never evicts is a real cost: checkpoints are namespaced per run, so they accumulate.
CACHE_DIR_ENV = "LITO_CACHE_DIR"

#: Recognized artifact kinds, each becoming a subdirectory of `$LITO_CACHE_DIR`.
#:
#: A CLOSED set on purpose. The cost of a typo is not an error, it is a silently separate cache
#: directory and a multi-gigabyte re-download -- `"encoder"` and `"encoders"` would each look like a
#: perfectly good cache. Adding a kind is one line here, which is cheap; debugging a phantom
#: re-download is not.
KINDS: T.Tuple[str, ...] = (
    "hpsv3",  # models/hpsv3_loss.py -- Qwen2-VL backbone + HPSv3 reward head (http(s) sources)
    "pickscore",  # models/pickscore_loss.py -- PickScore CLIP-H-14 preference model (http(s) sources)
    "checkpoints",  # trainers/* -- pretrained tokenizer / DiT checkpoints
)

#: Root used by `persistent_cache_dir` when `$LITO_CACHE_DIR` is unset. Relative, and therefore
#: resolved against the CURRENT WORKING DIRECTORY -- see that function's docstring.
FALLBACK_ROOT = "artifacts"

#: The value a ``cache_dir`` argument takes to mean "resolve it from the policy in this module".
#:
#: WHY A SENTINEL AND NOT ``None``. ``None`` is the natural spelling for "no cache", and it used to
#: mean BOTH that and "use the default" depending on which function you were looking at -- one
#: public entry point resolved the policy for ``cache_dir=None`` while a helper one call deeper read
#: it as ephemeral. Same parameter name, two meanings, one call level apart. ``AUTO`` splits them so
#: each spelling means exactly one thing:
#:
#:     cache_dir=AUTO   -> ask the policy (this module). The default everywhere.
#:     cache_dir=None   -> NO CACHE. Download to a per-process temp dir and delete it.
#:     cache_dir=<path> -> use that path.
#:
#: WHY NOT A COMPUTED DEFAULT in the signature (``cache_dir=default_cache_dir("encoders")``), which
#: would be more explicit still: Python evaluates default arguments ONCE at function-definition time,
#: so ``$LITO_CACHE_DIR`` would be read at import and frozen. Anything that sets the variable after
#: import -- a shell wrapper, and every ``monkeypatch.setenv`` in the test suite -- would silently
#: stop working.
#:
#: A directory literally named ``auto`` is therefore not addressable as a bare string. Pass
#: ``pathlib.Path("auto")`` or ``"./auto"``; only the exact ``str`` ``"auto"`` is the sentinel.
AUTO = "auto"

#: What a ``cache_dir`` argument accepts, for annotating call sites.
CacheDirArg = T.Union[str, pathlib.Path, None]


def _assert_known_kind(kind: str):
    """Reject an unrecognized artifact kind.

    Args:
        kind: The caller's requested kind.

    Raises:
        AssertionError: ``kind`` is not in ``KINDS``.
    """
    assert kind in KINDS, (
        f"unknown cache kind {kind!r}; expected one of {list(KINDS)}. A typo here would not raise "
        f"anywhere else -- it would silently create a second cache directory and re-download "
        f"everything. Add the kind to `KINDS` if it is genuinely new."
    )


def cache_root() -> T.Optional[pathlib.Path]:
    """The configured cache root, or ``None`` when caching is explicitly DISABLED.

    Distinguishes "unset" from "set to empty", which the two public functions treat differently:
    unset means "use the default root", empty means "the caller asked for no cache".

    Returns:
        ``$LITO_CACHE_DIR`` with ``~`` expanded; ``FALLBACK_ROOT`` when it is unset; ``None`` when it
        is set but empty.
    """
    raw = os.environ.get(CACHE_DIR_ENV, None)
    if raw is None:
        return pathlib.Path(FALLBACK_ROOT).expanduser()
    raw = raw.strip()
    return pathlib.Path(raw).expanduser() if raw else None


def default_cache_dir(kind: str) -> T.Optional[pathlib.Path]:
    """Where to cache ``kind``, or ``None`` if caching was explicitly turned off.

    For callers that HAVE an ephemeral fallback (a per-process temp directory). Returns a path in the
    normal case -- caching is ON by default, see ``CACHE_DIR_ENV`` -- and ``None`` only when
    ``$LITO_CACHE_DIR`` is set to the empty string, which is the deliberate opt-out.

    Args:
        kind: One of ``KINDS``.

    Returns:
        ``<root>/<kind>``, absolute, or ``None`` when caching is disabled.

    Raises:
        AssertionError: ``kind`` is not in ``KINDS``.
    """
    _assert_known_kind(kind)
    root = cache_root()
    return None if root is None else pathlib.Path(os.path.abspath(root / kind))


def persistent_cache_dir(kind: str, fallback_root: str = FALLBACK_ROOT) -> pathlib.Path:
    """Where to cache ``kind``, always a real path -- even when caching was turned off.

    For callers with NO ephemeral option: those that hand the path to something which keeps reading it
    after the download returns (``from_pretrained`` on a directory, ``torch.load`` on a file), so the
    directory cannot be deleted underneath it. This is the ONLY difference from
    ``default_cache_dir``: an empty ``$LITO_CACHE_DIR`` cannot be honoured here, so it falls back
    rather than returning ``None``.

    RELATIVE FALLBACK, RESOLVED ONCE. ``fallback_root`` defaults to ``"artifacts"``, relative to the
    current working directory. The result is made absolute here so a later ``os.chdir`` cannot move
    the cache -- but it is still resolved against whatever the CWD is at call time, which on a cluster
    is the task runtime directory. Pass an absolute ``fallback_root``, or set ``$LITO_CACHE_DIR``, if
    that is not what you want.

    Args:
        kind: One of ``KINDS``.
        fallback_root: Root to use when ``$LITO_CACHE_DIR`` is unset or empty.

    Returns:
        ``<root>/<kind>``, absolute. The directory is NOT created -- ``safe_fetch`` does that when it
        actually fetches.

    Raises:
        AssertionError: ``kind`` is not in ``KINDS``.
    """
    _assert_known_kind(kind)
    root = cache_root()
    if root is None:
        root = pathlib.Path(fallback_root).expanduser()
    return pathlib.Path(os.path.abspath(root / kind))


def resolve_cache_dir(cache_dir: CacheDirArg, kind: str) -> T.Optional[pathlib.Path]:
    """
    Turn a caller's ``cache_dir`` argument into a path, or ``None`` for "no cache".

    THE one place the three spellings are interpreted, so a caller cannot invent a fourth meaning.
    For entry points whose callee HAS an ephemeral fallback (a per-process temp directory); use
    ``resolve_persistent_cache_dir`` for those that do not.

    Args:
        cache_dir:
            ``AUTO`` -> ask the policy; ``None`` -> no cache; a str/Path -> that path. See ``AUTO``.
        kind: One of ``KINDS``, used only when resolving ``AUTO``.

    Returns:
        The directory to cache in, or ``None`` meaning the caller should not cache at all. Note
        ``AUTO`` can itself resolve to ``None``: that is ``$LITO_CACHE_DIR=`` (empty), the deliberate
        opt-out.

    Raises:
        AssertionError: ``kind`` is not in ``KINDS`` (only checked when resolving ``AUTO``).
    """
    if cache_dir is None:
        return None
    if isinstance(cache_dir, str) and cache_dir == AUTO:
        return default_cache_dir(kind)
    return pathlib.Path(cache_dir).expanduser()


def resolve_persistent_cache_dir(cache_dir: CacheDirArg, kind: str) -> pathlib.Path:
    """
    Like ``resolve_cache_dir``, but for callers that CANNOT work without a cache directory.

    Those are the ones that hand the path to something which keeps reading it after the fetch
    returns -- ``from_pretrained`` on a model directory, ``torch.load`` on a checkpoint file -- so the
    directory cannot be a temp dir that gets deleted. For them ``None`` is not a valid request, and
    saying so is better than silently caching anyway: the caller asked for something impossible.

    Args:
        cache_dir: ``AUTO`` -> ask the policy; a str/Path -> that path. ``None`` is rejected.
        kind: One of ``KINDS``.

    Returns:
        The directory to cache in, never ``None``. Unlike ``resolve_cache_dir``, an empty
        ``$LITO_CACHE_DIR`` cannot be honoured here and falls back to ``FALLBACK_ROOT`` instead.

    Raises:
        AssertionError: ``cache_dir`` is ``None``, or ``kind`` is not in ``KINDS``.
    """
    assert cache_dir is not None, (
        f"cache_dir=None means 'do not cache', but this consumer ({kind!r}) reads its files after the "
        f"download returns and so cannot use a temporary directory. Pass "
        f"cache_dirs.AUTO (the default) or an explicit path."
    )
    if isinstance(cache_dir, str) and cache_dir == AUTO:
        return persistent_cache_dir(kind)
    return pathlib.Path(cache_dir).expanduser()
