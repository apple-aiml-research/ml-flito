#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
# One safe way to download something once and cache it, usable from many concurrent processes.
#
# WHY THIS EXISTS. Before this module the repo had six hand-rolled variants of "download it if we do
# not have it", and every persistent-cache variant decided completeness with its OWN HEURISTIC:
#
#     any(cache_dir.iterdir())        # image_vae      -> one file landed => trusted forever
#     next(root.rglob("hubconf.py"))  # dino src       -> extract wrote that file first => trusted
#     local_pth.is_file()             # dino weights   -> file created, 0 bytes => trusted
#     os.path.getsize(dest) > 0       # weight_sources -> truncated-but-nonempty => trusted
#
# Every one of those is satisfied by a PARTIAL download, and the resulting failure is silent: the
# model constructs, the forward runs, the outputs are garbage. This was observed in practice -- a
# `timeout`-killed test run left `siglip_so400m/model.safetensors` at 0 bytes, and every later run
# happily reused it.
#
# `safe_fetch` replaces all four heuristics with one FACT: a sentinel file that only the writer
# creates, and only after the payload is fully in place. Nothing else is trusted.
#
# THE THREE THINGS IT GUARANTEES, which is what "safe" in the name means:
#   1. Concurrency-safe. N processes may call it at once for the same target; exactly one downloads
#      and the rest wait and reuse. See `download_lock`.
#   2. Crash-safe. A process killed at ANY point (including SIGKILL, where no cleanup runs) leaves
#      either the previous state or the new one -- never a half-published target that a later run
#      would trust.
#   3. Never trusts a partial download. Absent sentinel => the target is discarded and re-fetched.
#
# USE WITH DISTRIBUTED TRAINING. The lock blocks, so it must not be taken while other ranks are
# inside a collective, or the collective times out while this rank waits on a file lock. In practice
# that means: fetch during process/module construction, BEFORE the process group is initialized. If
# a fetch must happen after that, the safe pattern is rank-0-fetches followed by a barrier, not this
# lock. See the `download_lock` docstring.

import contextlib
import errno
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import typing as T
from urllib.parse import urlparse

try:
    import fcntl  # POSIX only; absent on Windows.
except ImportError:  # pragma: no cover - plibs targets linux/darwin
    fcntl = None

_LOGGER = logging.getLogger(__name__)

#: Sentinel filename used when the published target is a DIRECTORY. Lives INSIDE the directory so it
#: is published by the same atomic rename as the payload -- see `safe_fetch`.
DONE_BASENAME = ".download_complete"

#: Suffix used when the published target is a FILE, where a sentinel cannot live inside it.
DONE_SUFFIX = ".download_complete"

#: Prefix for the private scratch directories `safe_fetch` creates next to the target. Never
#: trusted, so debris left by a hard kill is harmless and can be deleted at any time.
TMP_PREFIX = ".tmp-"

#: Prefix for lock files. NEVER DELETE THESE -- see `download_lock`.
LOCK_PREFIX = ".lock-"


def default_done_pathname(target: str, publish: T.Optional[str]) -> str:
    """
    The sentinel path ``safe_fetch`` uses for ``target`` when the caller does not supply one.

    Two shapes, because a file cannot contain a sentinel:
      * publishing a DIRECTORY (``publish is None``) -> ``<target>/.download_complete``, which the
        payload's own atomic rename publishes, so payload and sentinel appear together or not at all.
      * publishing a FILE -> ``<target>.download_complete``, necessarily written after the rename.

    Args:
        target: Final path the download will be published as.
        publish: The ``publish`` argument that will be passed to ``safe_fetch``.

    Returns:
        Absolute-or-relative path (matching ``target``) of the sentinel file.
    """
    if publish is None:
        return os.path.join(target, DONE_BASENAME)
    return target + DONE_SUFFIX


def default_lock_pathname(target: str) -> str:
    """
    The lock path ``safe_fetch`` uses for ``target`` when the caller does not supply one.

    Placed BESIDE the target rather than inside it: the target may not exist yet, and it is replaced
    wholesale by a rename, which would move the lock file out from under a waiting process.

    Args:
        target: Final path the download will be published as.

    Returns:
        Path of the lock file, in ``target``'s parent directory.
    """
    parent, name = os.path.split(os.path.abspath(target))
    return os.path.join(parent, f"{LOCK_PREFIX}{name}")


@contextlib.contextmanager
def download_lock(lock_pathname: str):
    """
    Hold an exclusive, cross-process lock for the duration of the block.

    Uses ``fcntl.flock``, which the KERNEL releases when the file descriptor closes -- including when
    the process dies, is killed, or segfaults. That property is the reason this is a flock rather
    than a "create a lock file, delete it afterwards" protocol: the latter strands the lock whenever
    a holder dies, wedging every other process until someone deletes it by hand.

    NEVER DELETE THE LOCK FILE. Removing it while another process holds it does not release anything;
    it means the next process creates a NEW inode and locks that instead, so two processes hold
    "the" lock simultaneously. Lock files therefore accumulate in the cache directory, which is
    intentional -- they are a few bytes each, and code that asserts a cache directory is "clean"
    must ignore them (see `LOCK_PREFIX`).

    LIMITS, which the caller must design around rather than assume away:
      * Per FILESYSTEM. Concurrent processes on different machines are not serialized unless the
        lock file is on shared storage.
      * ``flock`` is advisory and UNRELIABLE ON NFS. There it may silently fail to exclude, which is
        why ``safe_fetch`` is independently correct without the lock -- the lock is an optimization
        (one download instead of N), not the correctness mechanism.
      * NOT re-entrant. ``flock`` conflicts between two file descriptors even in the SAME process,
        so nesting two ``download_lock`` blocks on the same path SELF-DEADLOCKS.
      * A no-op (with a warning) where ``fcntl`` is unavailable.
      * It BLOCKS, with no timeout. A holder that hangs blocks every waiter, and the waiters' stack
        traces will show ``flock`` rather than the real problem -- so a message is logged before
        blocking to make that diagnosable.

    Args:
        lock_pathname: Lock file path. Its parent directory is created if absent.

    Yields:
        None, with the lock held.
    """
    os.makedirs(os.path.dirname(os.path.abspath(lock_pathname)) or ".", exist_ok=True)
    if fcntl is None:  # pragma: no cover - plibs targets linux/darwin
        _LOGGER.warning("fcntl unavailable; concurrent fetches of %s are NOT serialized", lock_pathname)
        yield
        return
    # Opened "a" so the descriptor is only ever a lock token: never truncates, never reads.
    with open(lock_pathname, "a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            # Only log when we are actually about to wait, so the happy path stays quiet.
            _LOGGER.info("waiting for another process to finish fetching (lock %s)", lock_pathname)
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def is_fetched(target: str, publish: T.Optional[str] = None, done_pathname: T.Optional[str] = None) -> bool:
    """
    Whether ``target`` holds a COMPLETE download, per its sentinel.

    Deliberately does not look at the payload at all. The payload existing means nothing -- that is
    precisely the heuristic this module exists to replace.

    Args:
        target: Final path.
        publish: The ``publish`` argument used for the fetch, to derive the default sentinel.
        done_pathname: Explicit sentinel path; overrides ``publish``.

    Returns:
        True if the sentinel exists.
    """
    done = done_pathname if done_pathname is not None else default_done_pathname(target, publish)
    return os.path.exists(done)


def _assert_single_process(target: str):
    """Refuse a ``force`` re-fetch when the job looks multi-process.

    ``force`` republishes a target that other processes may already be READING BY PATH, so a reader
    can observe the swap mid-read. Serializing writers does not help: the readers hold no lock.

    Best-effort by design: ``WORLD_SIZE`` is set by torchrun and by PyTorch Lightning's subprocess
    launcher in each child, so this fires on ranks 1..N-1 even when rank 0 cannot tell. Launchers
    that set nothing slip through, which is why the ``force`` docstring says single-process rather
    than relying on this.

    Args:
        target: Final path, for the error message.

    Raises:
        AssertionError: If ``WORLD_SIZE`` indicates more than one process.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    assert world_size == 1, (
        f"safe_fetch(force=True) on {target!r} is SINGLE-PROCESS ONLY, but WORLD_SIZE={world_size}. "
        f"Re-publishing a target that other processes may already be reading by path lets a reader "
        f"observe the swap mid-read, and no writer lock prevents that because readers take none. "
        f"To refresh a cache in a distributed job, delete the sentinel from ONE process while the "
        f"others are not reading (e.g. before the job starts), then fetch normally."
    )


def safe_fetch(
    *,
    target: str,
    fetch: T.Callable[[str], T.Any],
    publish: T.Optional[str] = None,
    done_pathname: T.Optional[str] = None,
    lock_pathname: T.Optional[str] = None,
    postprocess: T.Optional[T.Callable[[str], T.Any]] = None,
    source: str = "",
    force: bool = False,
) -> str:
    """
    Fetch something once into ``target``, safely under concurrent processes and crashes.

    The protocol, in the order it runs. Every step is load-bearing::

        1. sentinel exists?                  -> return immediately, WITHOUT taking the lock
        2. take the lock
        3. sentinel exists?  (RE-CHECK)      -> another process won while we waited; return
        4. workdir = mkdtemp beside target   -> same filesystem, so the rename below is atomic
        5. fetch(workdir)                    -> caller's downloader populates it
        6. postprocess(workdir)              -> optional: unzip, extract, rearrange
        7. verify the payload is non-empty
        8. write the sentinel INSIDE workdir (directory case only)
        9. discard an unsentinelled target   -> abandoned debris; safe, because nobody can be reading
       10. os.replace(payload, target)       -> ATOMIC publish
       11. write the sentinel (file case)    -> after the payload, never before
       12. release the lock; remove workdir

    Step 1 matters for cost: a warm cache is one ``stat`` and no lock, so N ranks do not serialize on
    a lock to discover there is nothing to do. Step 3 matters for correctness of the optimization:
    without it, N processes each wait for the lock and then each download anyway, and the lock buys
    nothing but serialization. Step 9 is only safe because the lock is held AND no sentinel exists,
    which together mean no other process can be reading the target.

    DIRECTORY vs FILE is decided by ``publish``, not by a mode flag:
      * ``publish is None`` -> the whole ``workdir`` becomes ``target``. The sentinel is written
        inside it first, so payload and sentinel are published by ONE atomic rename and there is no
        window in which the payload exists without its sentinel.
      * ``publish="name"`` -> ``workdir/name`` becomes ``target``. A file cannot hold a sentinel, so
        the sentinel is written beside it afterwards. A single-file ``os.replace`` is already atomic,
        so the sentinel there is belt-and-braces rather than the mechanism.

    Args:
        target:
            Final path to publish as. Its parent directory is created if absent. Must be on a
            writable filesystem, because the scratch directory is created next to it.
        fetch:
            ``fetch(workdir)`` -- populate the given empty directory. Its return value is ignored,
            so a downloader that returns the path it wrote can be passed directly. Any exception
            propagates and nothing is published.
        publish:
            Relative path inside ``workdir`` to publish as ``target``. ``None`` publishes the whole
            directory. See above.
        done_pathname:
            Sentinel path. Defaults to ``default_done_pathname(target, publish)``.
        lock_pathname:
            Lock path. Defaults to ``default_lock_pathname(target)``. Two fetches that must not run
            concurrently have to agree on this; two unrelated ones must not share it.
        postprocess:
            ``postprocess(workdir)`` -- run after ``fetch`` and before publishing, for unzip or
            rearrange steps. Runs under the lock, inside the scratch directory, so a failure leaves
            the cache untouched.
        source:
            Human-readable description of where the data came from (typically the URL). Used in log
            lines and written into the sentinel, so a stale cache entry can be traced back.
        force:
            Re-fetch even if the sentinel exists. SINGLE-PROCESS ONLY -- see
            ``_assert_single_process`` for why, and for the distributed alternative.

    Returns:
        ``target``.

    Raises:
        AssertionError: ``force`` in a multi-process job, or ``fetch`` produced nothing.
        OSError: A filesystem error that is not a lost publish race.
        Anything ``fetch`` or ``postprocess`` raises.
    """
    done = done_pathname if done_pathname is not None else default_done_pathname(target, publish)
    lock = lock_pathname if lock_pathname is not None else default_lock_pathname(target)

    # Can the sentinel ride along inside the atomic rename? Only when we publish a whole directory
    # AND the sentinel lives directly inside it -- which is the default, but a caller may pass a
    # sentinel elsewhere. Getting this wrong is not cosmetic: writing the sentinel into the scratch
    # directory when the caller looks for it OUTSIDE the target means it is never found, and the
    # target is re-downloaded on every single call.
    done_rides_along = publish is None and os.path.dirname(os.path.abspath(done)) == os.path.abspath(target)

    if force:
        _assert_single_process(target)
    elif os.path.exists(done):
        return target  # step 1: fast path, no lock

    parent = os.path.dirname(os.path.abspath(target))
    os.makedirs(parent, exist_ok=True)

    with download_lock(lock):  # step 2
        if not force and os.path.exists(done):
            # Step 3. Another process published while we waited for the lock.
            _LOGGER.info("another process already fetched %s; reusing it", target)
            return target

        workdir = tempfile.mkdtemp(prefix=TMP_PREFIX, dir=parent)  # step 4
        try:
            _LOGGER.info("fetching %s -> %s", source or "data", target)
            fetch(workdir)  # step 5
            if postprocess is not None:
                postprocess(workdir)  # step 6

            payload = workdir if publish is None else os.path.join(workdir, publish)
            _assert_payload_present(payload=payload, workdir=workdir, publish=publish, source=source)  # step 7

            if done_rides_along:
                _write_sentinel(done_pathname=os.path.join(workdir, os.path.basename(done)), source=source)  # step 8

            if publish is None:
                # A directory rename onto a populated directory raises ENOTEMPTY, so clear whatever
                # is there first (step 9) and tolerate losing the race anyway (step 10) -- the latter
                # is what keeps this correct where `flock` did not actually exclude.
                _clear_target_for_publish(target=target, done=done, force=force)
                claim_published_dir(payload, target)
            else:
                # A single-file rename is atomic and succeeds over an existing file, so there is
                # nothing to clear and no race to lose: last writer wins with identical bytes.
                os.replace(payload, target)  # step 10

            if not done_rides_along:
                # Step 11. After the payload, never before. Written even if another process won the
                # publish race: the statement it makes -- "target is complete" -- is true either way.
                _write_sentinel(done_pathname=done, source=source)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)  # step 12

    return target


def _assert_payload_present(payload: str, workdir: str, publish: T.Optional[str], source: str):
    """Assert ``fetch`` actually produced something, before it can be published.

    The safety net for a downloader that fails without raising. That is not hypothetical: it is how a
    zero-byte weights file got into a cache and was reused for every later run.

    Args:
        payload: Path about to be published.
        workdir: The scratch directory, for the error message.
        publish: The ``publish`` argument, to tailor the message.
        source: Description of the source, for the error message.

    Raises:
        AssertionError: The payload is missing, or is an empty file or directory.
    """
    where = f" from {source!r}" if source else ""
    if publish is None:
        entries = os.listdir(workdir)
        assert entries, f"fetch{where} produced an EMPTY directory ({workdir}); nothing to publish"
        return
    assert os.path.exists(payload), (
        f"fetch{where} did not produce {publish!r} in {workdir} (found: {sorted(os.listdir(workdir))})"
    )
    if os.path.isdir(payload):
        assert os.listdir(payload), f"fetch{where} produced an EMPTY directory at {payload}"
    else:
        assert os.path.getsize(payload) > 0, f"fetch{where} produced a ZERO-BYTE file at {payload}"


def _write_sentinel(done_pathname: str, source: str):
    """Create the sentinel that marks a download complete.

    Written last (or, for a directory, inside the scratch dir just before the atomic rename), so its
    existence can never precede the payload it vouches for.

    Args:
        done_pathname: Path to create.
        source: Written into the file, so a cache entry can be traced to its origin.
    """
    with open(done_pathname, "w") as handle:
        handle.write(f"{source}\n" if source else "")


def _clear_target_for_publish(target: str, done: str, force: bool):
    """Remove an existing directory ``target`` so the publish rename can proceed.

    ``os.replace`` of a directory onto a NON-EMPTY directory raises ``ENOTEMPTY``, so anything
    already at ``target`` has to go first. There are exactly two reasons it can be there, and both
    are safe to delete *because the caller holds the lock*:

    * **No sentinel** -- abandoned debris from a run that published a payload and died before writing
      the sentinel, or from an older non-atomic implementation. Nobody can be reading it, because a
      reader only proceeds once it sees a sentinel. Clearing it is also NECESSARY, not tidy: without
      it a crashed fetch could never be recovered, since the rename would fail forever.
    * **``force``** -- the caller explicitly asked to re-publish. Safe only because ``force`` is
      asserted single-process (see ``_assert_single_process``); with concurrent readers there is no
      safe moment to swap a directory they hold paths into.

    Without the ``force`` branch, ``force`` is a SILENT NO-OP: the sentinel still exists, so nothing
    is cleared, the rename hits ENOTEMPTY, and ``claim_published_dir`` reads that as "another process
    won" and discards the freshly fetched copy -- leaving the stale one in place with no error.

    Args:
        target: Final path.
        done: Sentinel path, checked to distinguish debris from a complete cache entry.
        force: Whether the caller asked to re-publish over a complete entry.
    """
    if not os.path.lexists(target):
        return
    if os.path.exists(done) and not force:
        return  # complete and not forced: `safe_fetch` should have returned at its re-check
    if force:
        _LOGGER.info("force=True: replacing %s", target)
    else:
        _LOGGER.warning("discarding %s: present but never marked complete (interrupted earlier fetch)", target)
    if os.path.isdir(target) and not os.path.islink(target):
        shutil.rmtree(target, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            os.unlink(target)


def claim_published_dir(src: str, target: str) -> bool:
    """
    Publish ``src`` as ``target``, treating "someone else got there first" as success.

    Split out of ``safe_fetch`` because it is also what makes the whole thing correct WITHOUT the
    lock -- on NFS, where ``flock`` may silently fail to exclude, and between processes that share no
    lock discipline at all. ``os.replace`` of a directory onto a POPULATED directory raises
    ``ENOTEMPTY``, so a bare rename turns losing a harmless race into a crash.

    Args:
        src: Scratch directory holding the finished payload. Consumed either way.
        target: Final path.

    Returns:
        True if this call published, False if another process had already done so.

    Raises:
        OSError: Any rename failure that is not a lost race.
    """
    try:
        os.replace(src, target)
        return True
    except OSError as e:
        if e.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise
        # Verify a winner really left something usable, so a genuine failure cannot be mistaken for
        # a lost race and silently swallowed.
        if not (os.path.isdir(target) and os.listdir(target)):
            raise
        _LOGGER.info("another process published %s first; discarding this copy", target)
        shutil.rmtree(src, ignore_errors=True)
        return False


# -----------------------------------------------------------------------------
# Convenience for HTTP(S) downloads
# -----------------------------------------------------------------------------


#: Hosts of the Hugging Face Hub, the only ones a Hugging Face token is sent to (`_auth_headers`). Its file links
#: redirect to its CDN, another host, to which `requests` does not forward the token.
_HF_HOSTS = ("huggingface.co", "hf.co")

#: Statuses with which an address a URL redirected to says it no longer works: a signed link that expired.
_EXPIRED_STATUSES = (401, 403, 410)


class _Incomplete(Exception):
    """The server closed a connection before sending the bytes it announced."""


class _NoRanges(Exception):
    """A range request did not get its range of the same file: the server ignores ranges, or the file changed."""


def _backoff_seconds(failures: int) -> float:
    """Seconds to wait before the next attempt, after `failures` attempts in a row without progress."""
    return min(2**failures, 30)


def _rate_limited_seconds(response) -> float:
    """Seconds a rate-limited (429) response asks to wait, plus one, at most 300: Hugging Face's
    `RateLimit: "resolvers";r=0;t=<seconds>` (the end of its 5-minute window) or `Retry-After: <seconds>`. A minute if
    it names neither."""
    for header, pattern in (("ratelimit", r"\bt=(\d+)"), ("retry-after", r"^\s*(\d+)\s*$")):
        m = re.search(pattern, response.headers.get(header, ""))
        if m:
            return min(int(m[1]) + 1, 300)
    return 60


def _status(e: Exception) -> T.Optional[int]:
    """The HTTP status of the response `e` came with, if any."""
    return getattr(getattr(e, "response", None), "status_code", None)


def _wait_seconds(e: Exception, failures: int) -> float:
    """Seconds to wait before the next attempt after `e`: what a rate-limited (429) response asks for, else the backoff
    after `failures` attempts in a row without progress."""
    return _rate_limited_seconds(e.response) if _status(e) == 429 else _backoff_seconds(failures)


def _reason(e: Exception) -> str:
    """`e` in a progress message: "HTTP <status>" for an HTTP error, else its type."""
    status = _status(e)
    return f"HTTP {status}" if status else type(e).__name__


def _hf_token() -> T.Optional[str]:
    """This machine's Hugging Face token as `huggingface_hub` finds it (`HF_TOKEN`, or the one `hf auth login` stored);
    None without one, or with `HF_HUB_DISABLE_IMPLICIT_TOKEN` set."""
    try:
        from huggingface_hub import constants, get_token  # noqa: PLC0415
    except ImportError:
        return os.environ.get("HF_TOKEN") or None
    return None if constants.HF_HUB_DISABLE_IMPLICIT_TOKEN else get_token()


def _is_hf_hub(url: str) -> bool:
    """Whether `url` is on the Hugging Face Hub."""
    return urlparse(url).hostname in _HF_HOSTS


def _auth_headers(url: str) -> T.Dict[str, str]:
    """The Authorization header for a Hugging Face Hub URL when this machine has a Hugging Face token: rate limits per
    account instead of per IP address, and access to private and gated repos. {} for any other URL."""
    token = _hf_token() if _is_hf_hub(url) else None
    return {"Authorization": f"Bearer {token}"} if token else {}


def _resolve(url: str, timeout: float) -> str:
    """The address `url` redirects to (`url` itself if it does not), found by asking for its first byte."""
    import requests  # noqa: PLC0415

    with (
        requests.Session() as session,
        session.get(
            url, stream=True, timeout=timeout, headers={"Range": "bytes=0-0", **_auth_headers(url)}
        ) as response,
    ):
        response.raise_for_status()
        return response.url


class _Link:
    """Where a download asks for its bytes. A URL that redirects, as a Hugging Face file link does to a signed address
    on Hugging Face's CDN, is followed once, by the size probe, and each request goes to that address: one request to
    the Hub per file instead of one per piece, and the Hub's rate limits count those. A signed address expires
    (Hugging Face's after an hour); when it answers a status in `_EXPIRED_STATUSES`, the URL is followed again.

    Messages name `url`, never the address: a signed address grants access to the file until it expires."""

    def __init__(self, url: str, timeout: float, address: T.Optional[str] = None):
        self.url, self._timeout = url, timeout
        self._address, self._expired = address or url, None
        self._lock = threading.Lock()

    def address(self) -> str:
        """The address to ask now. If it expired, the URL is followed again first (once, whichever connection asks)."""
        with self._lock:
            if self._expired == self._address:
                from tqdm import tqdm  # noqa: PLC0415

                tqdm.write(f"The address {self.url} redirected to has expired; following the link again")
                self._address, self._expired = _resolve(self.url, self._timeout), None
            return self._address

    def expired(self, e: Exception, address: str) -> bool:
        """Whether `e`, from asking `address`, says that address expired: a status in `_EXPIRED_STATUSES` from an
        address the URL redirected to. If so, the next `address()` follows the URL again."""
        if address == self.url or _status(e) not in _EXPIRED_STATUSES:
            return False
        with self._lock:
            self._expired = address
        return True


def _retriable_errors() -> T.Tuple[type, ...]:
    """The errors after which a download attempt is retried (`_retry_or_raise` decides whether to)."""
    import requests  # noqa: PLC0415

    return (
        requests.ConnectionError,
        requests.Timeout,
        requests.exceptions.ChunkedEncodingError,
        requests.HTTPError,
        _Incomplete,
    )


def _retry_or_raise(e: Exception, progressed: bool, failures: int, retries: int, expired: bool = False) -> int:
    """The new count of attempts in a row without progress, or re-raise `e`: at once for a client HTTP error (e.g. 404),
    after `retries` such attempts for anything else. A rate-limited request (429) is retried like a server error, as is
    one to an address that `expired` (`_Link.expired`)."""
    import requests  # noqa: PLC0415

    status = _status(e)
    if isinstance(e, requests.HTTPError) and not expired and (status is None or (status < 500 and status != 429)):
        raise e
    failures = 1 if progressed else failures + 1
    if failures > retries:
        raise e
    return failures


def _content_range(response) -> T.Optional[T.Dict[str, int]]:
    """A 206 response's Content-Range ("bytes <first>-<last>/<size>") as {"first", "last", "size"}; None for any other
    response."""
    if response.status_code != 206:
        return None
    m = re.fullmatch(r"bytes (?P<first>\d+)-(?P<last>\d+)/(?P<size>\d+)", response.headers.get("content-range", ""))
    return {k: int(v) for k, v in m.groupdict().items()} if m else None


def _strong_etag(response) -> T.Optional[str]:
    """The response's ETag if it is a strong one, the only kind If-Range takes."""
    etag = response.headers.get("etag")
    return etag if etag and not etag.startswith("W/") else None


def _probe_ranges(url: str, timeout: float, retries: int = 8) -> T.Optional[T.Dict[str, T.Any]]:
    """{"size", "etag", "address"} of the file at `url` if its server answers a range request (for the first byte),
    else None. "address" is where `url` redirects to, or `url` itself (`_Link`). A rate-limited answer (429) is asked
    again after the wait it names, up to `retries` times."""
    import requests  # noqa: PLC0415

    headers = {"Range": "bytes=0-0", **_auth_headers(url)}
    try:
        with requests.Session() as session:
            for attempt in range(retries + 1):
                with session.get(url, stream=True, timeout=timeout, headers=headers) as response:
                    if response.status_code != 429 or attempt == retries:
                        cr = _content_range(response)
                        if cr is None or cr["first"] != 0:
                            return None
                        return {"size": cr["size"], "etag": _strong_etag(response), "address": response.url}
                    wait = _rate_limited_seconds(response)
                print(f"{url} is rate limited (HTTP 429); asking again in {wait:.0f} s", flush=True)
                time.sleep(wait)
    except requests.RequestException:
        return None
    return None


def _download_one_connection(link: _Link, dest: str, chunk_size: int, timeout: float, retries: int):
    """`download_http_file` over one connection. A dropped connection resumes with a Range request (If-Range: the
    file's ETag); a server that answers it with the whole file instead (it ignores ranges, or the file changed) sends
    the file again from the start."""
    import requests  # noqa: PLC0415
    from tqdm import tqdm  # noqa: PLC0415

    name = os.path.basename(dest)
    written, size, etag, failures, pbar = 0, None, None, 0, None
    try:
        with requests.Session() as session, open(dest, "wb") as f:
            while True:
                start, address = written, None
                try:
                    address = link.address()
                    headers = {"Range": f"bytes={written}-", **({"If-Range": etag} if etag else {})} if written else {}
                    headers.update(_auth_headers(address))
                    with session.get(address, stream=True, timeout=timeout, headers=headers) as response:
                        response.raise_for_status()
                        cr = _content_range(response)
                        if written and not (cr and cr["first"] == written and size in (None, cr["size"])):
                            f.seek(0)  # not the rest of this file
                            f.truncate()
                            written = start = 0
                            if cr:  # a range of another file (it changed): ask for the whole file
                                continue
                        if written:
                            size = cr["size"]
                        else:  # the whole file
                            size, etag = int(response.headers.get("content-length", 0)) or None, _strong_etag(response)
                            if pbar is None:
                                pbar = tqdm(total=size, unit="B", unit_scale=True, unit_divisor=1024, desc=name)
                            else:
                                pbar.reset(total=size)
                        for chunk in response.iter_content(chunk_size=chunk_size):
                            f.write(chunk)
                            written += len(chunk)
                            pbar.update(len(chunk))
                    if size is None or written >= size:
                        break
                    raise _Incomplete(f"the connection closed after {written} of {size} bytes")
                except _retriable_errors() as e:
                    expired = address is not None and link.expired(e, address)
                    try:
                        failures = _retry_or_raise(e, written > start, failures, retries, expired=expired)
                    except _Incomplete as gave_up:
                        raise IOError(
                            f"download of {link.url} is truncated: got {written} of {size} bytes"
                        ) from gave_up
                    if expired:  # the next attempt follows the link again, at once
                        continue
                    wait = _wait_seconds(e, failures)
                    tqdm.write(
                        f"Download of {name} interrupted at {written / 1e9:.2f} GB ({_reason(e)}); "
                        f"resuming in {wait} s ({failures}/{retries})"
                    )
                    time.sleep(wait)
    finally:
        if pbar is not None:
            pbar.close()
    if size is not None and written != size:
        raise IOError(f"download of {link.url} is truncated: got {written} of {size} bytes")


def _download_pieces(
    link: _Link,
    dest: str,
    size: int,
    etag: T.Optional[str],
    connections: int,
    piece_size: int,
    chunk_size: int,
    timeout: float,
    retries: int,
):
    """`download_http_file` over `connections` connections at once. Each takes the next `piece_size` bytes nobody has
    taken, asks for them with a Range request (If-Range: the file's ETag), and resumes its piece on its own when its
    connection drops. Raises `_NoRanges` when a request gets anything but its range of the same file."""
    import concurrent.futures  # noqa: PLC0415

    import requests  # noqa: PLC0415
    from tqdm import tqdm  # noqa: PLC0415

    name, url = os.path.basename(dest), link.url
    firsts = iter(range(0, size, piece_size))
    lock, stop, received = threading.Lock(), threading.Event(), [0]
    with open(dest, "wb") as f:
        f.truncate(size)  # each piece writes its own bytes
    pbar = tqdm(total=size, unit="B", unit_scale=True, unit_divisor=1024, desc=f"{name} ({connections} connections)")

    def fetch_piece(session, f, first: int):
        last = min(first + piece_size, size) - 1
        pos, failures = first, 0
        while pos <= last:
            start, address = pos, None
            try:
                address = link.address()
                headers = {"Range": f"bytes={pos}-{last}", **({"If-Range": etag} if etag else {})}
                headers.update(_auth_headers(address))
                with session.get(address, stream=True, timeout=timeout, headers=headers) as response:
                    if response.status_code == 416:  # the file is shorter now
                        raise _NoRanges(f"{url} has no bytes {pos}-{last} any more")
                    response.raise_for_status()
                    cr = _content_range(response)
                    if not (cr and cr["first"] == pos and cr["size"] == size):
                        raise _NoRanges(
                            f"{url} answered a request for bytes {pos}-{last} of {size} with HTTP "
                            f"{response.status_code}, {response.headers.get('content-range')}"
                        )
                    f.seek(pos)
                    for chunk in response.iter_content(chunk_size=chunk_size):
                        if stop.is_set():
                            return
                        chunk = chunk[: last + 1 - pos]  # nothing past the range
                        f.write(chunk)
                        pos += len(chunk)
                        with lock:
                            received[0] += len(chunk)
                            pbar.update(len(chunk))
                if pos <= last:
                    raise _Incomplete(f"bytes {first}-{last}: the connection closed at {pos}")
            except _retriable_errors() as e:
                expired = address is not None and link.expired(e, address)
                try:
                    failures = _retry_or_raise(e, pos > start, failures, retries, expired=expired)
                except _Incomplete as gave_up:
                    raise IOError(f"download of {url} is truncated: bytes {first}-{last} stopped at {pos}") from gave_up
                if expired:  # the next attempt follows the link again, at once
                    continue
                wait = _wait_seconds(e, failures)
                tqdm.write(
                    f"Download of {name}: bytes {first}-{last} interrupted at {pos} ({_reason(e)}); "
                    f"resuming in {wait} s ({failures}/{retries})"
                )
                if stop.wait(wait):
                    return

    def worker():
        with requests.Session() as session, open(dest, "r+b") as f:  # one session: its connection is kept alive
            while not stop.is_set():
                with lock:
                    first = next(firsts, None)
                if first is None:
                    return
                fetch_piece(session, f, first)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=connections)
    try:
        for future in concurrent.futures.as_completed([pool.submit(worker) for _ in range(connections)]):
            future.result()
    except BaseException:
        stop.set()  # the other connections stop at their next chunk, or within `timeout`
        raise
    finally:
        pool.shutdown(wait=True)
        pbar.close()
    if received[0] != size:
        raise IOError(f"download of {url} is truncated: got {received[0]} of {size} bytes")


def download_http_file(
    url: str,
    dest: str,
    chunk_size: int = 1024 * 1024,
    timeout: float = 60.0,
    retries: int = 8,
    connections: int = 8,
    piece_size: int = 64 * 1024 * 1024,
):
    """
    Stream one HTTP(S) URL to ``dest``, with a progress bar.

    A file of two or more ``piece_size`` pieces, from a server that answers byte ranges, arrives over up to
    ``connections`` connections at once, one piece each at a time (a CDN often caps the speed of each connection). Any
    other file arrives over one. A connection that drops or stalls (no data for ``timeout`` seconds) resumes where it
    stopped, with a Range request, after a short wait; ``retries`` attempts in a row without progress give up. If-Range
    (the file's ETag) and the size each response reports keep pieces of a changed file out: such a file is downloaded
    again from the start, over one connection, as is the file from a server that ignores ranges.

    A URL that redirects (a Hugging Face file link redirects to Hugging Face's CDN) is followed once, by the size
    probe, and the pieces are asked from where it points; it is followed again when that signed address expires
    (`_Link`). So a Hugging Face file costs one request against the Hub's rate limits, not one per piece. A
    rate-limited request (HTTP 429) waits as long as the response says, then tries again. Requests to the Hugging
    Face Hub carry this machine's Hugging Face token, if it has one (`hf auth login`, or ``HF_TOKEN``): rate limits
    per account instead of per IP address, and access to private and gated repos.

    Not safe on its own (no lock, no sentinel, writes ``dest`` in place); call it through
    ``safe_fetch_http_file``, which runs it inside a private scratch directory.

    Args:
        url: HTTP(S) URL of one file.
        dest: Local path to write.
        chunk_size: Bytes per read.
        timeout: Seconds to wait for the server to connect or send data.
        retries: Attempts in a row without progress (per piece) before giving up.
        connections: Most connections at once; 1 downloads over one connection.
        piece_size: Bytes each connection asks for at a time.

    Raises:
        requests.HTTPError: The server answered with an error status: at once for a client error (e.g. 404), after
            ``retries`` attempts for a server error or a rate limit.
        IOError: The file is still incomplete after ``retries`` attempts in a row without progress. A truncated
            checkpoint must never be published.
    """
    import requests  # noqa: PLC0415

    try:
        probe = _probe_ranges(url, timeout, retries) if connections > 1 else None
        if probe is not None and probe["size"] >= 2 * piece_size:
            try:
                return _download_pieces(
                    _Link(url, timeout, probe["address"]),
                    dest,
                    probe["size"],
                    probe["etag"],
                    min(connections, -(-probe["size"] // piece_size)),
                    piece_size,
                    chunk_size,
                    timeout,
                    retries,
                )
            except _NoRanges as e:
                print(f"{e}: downloading {os.path.basename(dest)} again, over one connection", flush=True)
                probe = None  # follow the link again: the file changed, or its server ignores ranges
        address = probe["address"] if probe is not None else None
        return _download_one_connection(_Link(url, timeout, address), dest, chunk_size, timeout, retries)
    except requests.HTTPError as e:
        if _status(e) in (401, 403) and _is_hf_hub(url) and _hf_token() is None:
            hint = "if the repo is private or gated, log in first with `hf auth login`, or set HF_TOKEN"
            raise requests.HTTPError(f"{e} ({hint})", response=e.response) from e
        raise


def safe_fetch_http_file(url: str, target: str, **kwargs) -> str:
    """
    ``safe_fetch`` a single HTTP(S) file to ``target``.

    Args:
        url: HTTP(S) URL of one file.
        target: Final local path for that file.
        **kwargs: Forwarded to ``safe_fetch`` (e.g. ``postprocess``, ``force``).

    Returns:
        ``target``.
    """
    name = os.path.basename(target)

    def _fetch(workdir: str):
        print(f"Downloading {url} to {target}", flush=True)
        start = time.time()
        download_http_file(url=url, dest=os.path.join(workdir, name))
        size = os.path.getsize(os.path.join(workdir, name))
        print(f"Downloaded {name} ({size / 1e9:.2f} GB) in {time.time() - start:.0f} s", flush=True)

    return safe_fetch(target=target, fetch=_fetch, publish=name, source=url, **kwargs)
