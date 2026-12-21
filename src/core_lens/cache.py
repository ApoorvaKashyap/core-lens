"""Optional on-disk cache shared across processes.

CoRE Lens memoises schema detection, boundary resolution and place tables
in memory for the life of a process. Scripts that are run many times in new
processes (for example a generate, check, repair and run loop) pay those
costs on every start. Turning the persistent cache on stores those results on
disk, so a later process reads them back instead of scanning the data again.

Entries are keyed on the call's arguments, the core-lens version and the
*data version*. The data version is either a string you supply (for example a
release tag of the dataset) or, by default, a fingerprint of the files the
result was computed from: the path, size and modification time of each
Parquet file (size, modification time and ETag for cloud objects). Changing
the data therefore misses the old entries; nothing is ever served stale
because of a data change the fingerprint can see.

The cache is off by default. Turn it on with :func:`configure_cache`, or for
every process by setting environment variables:

* ``CORE_LENS_PERSISTENT_CACHE=1`` turns it on.
* ``CORE_LENS_CACHE_DIR=/path`` sets the directory (default
  ``~/.cache/core_lens``). The bbox index sidecars are written here too.
* ``CORE_LENS_DATA_VERSION=<tag>`` keys entries by this tag instead of file
  fingerprints.

Entries are stored with :mod:`pickle`, and unpickling runs code, so an entry
is only read when it and its directory belong to the current user, are not
writable by anyone else and are not symlinks; entries failing that check are
recomputed and never loaded. On platforms without POSIX ownership (Windows)
the check is skipped, so keep the cache in a per-user directory there.

Example::

    import core_lens

    core_lens.configure_cache()                      # ~/.cache/core_lens
    core_lens.configure_cache(data_version="2025.2")  # key on a release tag
    core_lens.cache_info()
    core_lens.clear_cache()
"""

from __future__ import annotations

import functools
import hashlib
import os
import pathlib
import pickle
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, ParamSpec, TypeVar

from loguru import logger

from core_lens.utils.paths import (
    FileSelector,
    FileType,
    is_cloud_uri,
    resolve_fs_and_path,
)
from core_lens.utils.polars_utils import SIDECAR_SUFFIX, _cached_schema_internal

__all__ = ["cache_info", "clear_cache", "configure_cache"]

P = ParamSpec("P")
R = TypeVar("R")

KINDS = ("schema", "boundary", "places")
_TRUE = {"1", "true", "yes", "on"}


# Process-wide, like logging configuration. configure_cache() swaps in a new
# frozen _Config, and every reader takes one snapshot of it, so a call running
# while another thread reconfigures uses one consistent configuration.
@dataclass(frozen=True)
class _Config:
    enabled: bool
    directory: pathlib.Path
    data_version: str | None


def _default_dir() -> pathlib.Path:
    env = os.environ.get("CORE_LENS_CACHE_DIR")
    return (
        pathlib.Path(env).expanduser()
        if env
        else pathlib.Path.home() / ".cache" / "core_lens"
    )


def _from_env() -> _Config:
    return _Config(
        enabled=os.environ.get("CORE_LENS_PERSISTENT_CACHE", "").strip().lower()
        in _TRUE,
        directory=_default_dir(),
        data_version=os.environ.get("CORE_LENS_DATA_VERSION") or None,
    )


_config = _from_env()


def configure_cache(
    enabled: bool = True,
    directory: str | os.PathLike[str] | None = None,
    data_version: str | None = None,
) -> None:
    """Turn the persistent on-disk cache on or off for this process.

    The setting is process-wide: it applies to every thread. Calls already
    running when it changes finish with the configuration they started with.

    Args:
        enabled (bool): Whether results are read from and written to disk.
        directory (str | os.PathLike | None): Cache directory. ``None`` keeps
            ``CORE_LENS_CACHE_DIR`` or the default ``~/.cache/core_lens``.
            Bbox index sidecars are written here as well.
        data_version (str | None): Key entries by this tag instead of file
            fingerprints. Use it when the data is versioned (it skips the
            file listing, which matters for large cloud datasets); change it
            whenever the data changes. ``None`` uses fingerprints.

    """
    global _config
    _config = _Config(
        enabled=enabled,
        directory=pathlib.Path(directory).expanduser() if directory else _default_dir(),
        data_version=data_version,
    )


def cache_dir() -> pathlib.Path:
    """Return the configured cache directory (it may not exist yet)."""
    return _config.directory


def cache_info() -> dict[str, Any]:
    """Describe the persistent cache.

    Returns:
        dict[str, Any]: ``enabled``, ``directory``, ``data_version``, and per
        kind (``schema``, ``boundary``, ``places``) the number of entries and
        their total size in bytes.

    """
    cfg = _config
    kinds: dict[str, dict[str, int]] = {}
    for kind in KINDS:
        files = list((cfg.directory / kind).glob("*.pkl"))
        kinds[kind] = {
            "entries": len(files),
            "bytes": sum(f.stat().st_size for f in files),
        }
    return {
        "enabled": cfg.enabled,
        "directory": str(cfg.directory),
        "data_version": cfg.data_version,
        "kinds": kinds,
    }


def clear_cache(*, disk: bool = True, memory: bool = True) -> None:
    """Delete cached results.

    Args:
        disk (bool): Remove the on-disk entries and bbox index sidecars in the
            cache directory.
        memory (bool): Clear this process's in-memory caches.

    """
    if disk:
        directory = _config.directory
        for kind in KINDS:
            shutil.rmtree(directory / kind, ignore_errors=True)
        if directory.is_dir():
            for f in directory.iterdir():
                if f.name.endswith((SIDECAR_SUFFIX, ".etag")):
                    f.unlink(missing_ok=True)
    if memory:
        # These modules sit above this one and import it.
        from core_lens.aoi import _cached_resolve_boundary
        from core_lens.base.entity import _cached_build_index, _cached_detect
        from core_lens.places import _cached_place_table

        for fn in (
            _cached_detect,
            _cached_build_index,
            _cached_resolve_boundary,
            _cached_place_table,
            _cached_schema_internal,
        ):
            fn.cache_clear()


def data_fingerprint(path: str) -> str:
    """Fingerprint the Parquet data at ``path``.

    Args:
        path (str): Local path or cloud URI of a file or a directory.

    Returns:
        str: A digest of the path, size and modification time of every
        Parquet file (plus the ETag of cloud objects), or ``"missing"`` if
        the path does not exist.

    """

    if not is_cloud_uri(path):
        p = pathlib.Path(path)
        if p.is_file():
            st = p.stat()
            return f"{st.st_size}:{st.st_mtime_ns}"
        if not p.is_dir():
            return "missing"
        entries = sorted(
            (str(f.relative_to(p)), f.stat().st_size, f.stat().st_mtime_ns)
            for f in p.rglob("*.parquet")
            if not f.name.endswith(SIDECAR_SUFFIX)
        )
        return hashlib.sha256(repr(entries).encode()).hexdigest()

    fs, arrow_path = resolve_fs_and_path(path)
    info = fs.get_file_info(arrow_path)
    if info.type == FileType.NotFound:
        return "missing"
    infos = (
        fs.get_file_info(FileSelector(arrow_path, recursive=True))
        if info.type == FileType.Directory
        else [info]
    )
    objects = sorted(
        (
            i.path,
            i.size,
            str(i.mtime),
            str((getattr(i, "metadata", None) or {}).get("ETag", "")),
        )
        for i in infos
        if i.type == FileType.File and i.path.endswith(".parquet")
    )
    return hashlib.sha256(repr(objects).encode()).hexdigest()


def _key(kind: str, fn: Callable[..., Any], args: tuple[Any, ...], version: str) -> str:
    from core_lens import __version__

    raw = repr((kind, fn.__qualname__, __version__, version, args))
    return hashlib.sha256(raw.encode()).hexdigest()


def persistent(
    kind: str,
    sources: Callable[..., Iterable[tuple[str, str]]],
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Store a function's results on disk when the persistent cache is on.

    Wrap the computing function and put ``functools.cache`` outside it, so
    the disk is consulted once per process per key.

    Args:
        kind (str): Entry kind, one of :data:`KINDS`; also the subdirectory.
        sources (Callable): Called with the function's arguments; yields
            ``(label, data_path_or_uri)`` pairs whose fingerprints form the
            data version when no ``data_version`` is configured. Labels go
            into the key as they are, so they can carry non-path inputs.

    Returns:
        Callable: The decorator.

    """

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            cfg = _config
            if not cfg.enabled:
                return fn(*args, **kwargs)
            try:
                if cfg.data_version is not None:
                    version = "tag:" + cfg.data_version
                else:
                    version = repr(
                        [
                            (lbl, data_fingerprint(src))
                            for lbl, src in sources(*args, **kwargs)
                        ]
                    )
                path = (
                    cfg.directory
                    / kind
                    / (_key(kind, fn, (args, sorted(kwargs.items())), version) + ".pkl")
                )
            except Exception as exc:
                logger.debug("persistent cache: no key for {}: {}", kind, exc)
                return fn(*args, **kwargs)

            if path.exists():
                try:
                    value: R = _load(path)
                    logger.debug("persistent cache hit: {} {}", kind, path.name)
                    return value
                except Exception as exc:
                    logger.debug("persistent cache: unreadable {}: {}", path, exc)

            value = fn(*args, **kwargs)
            _write(path, value)
            return value

        return wrapper

    return decorator


def _is_private(st: os.stat_result) -> bool:
    """Whether ``st`` is owned by this user, not a symlink, and not group/other writable."""
    if not hasattr(os, "getuid"):
        return True
    return (
        not stat.S_ISLNK(st.st_mode)
        and st.st_uid == os.getuid()
        and not st.st_mode & (stat.S_IWGRP | stat.S_IWOTH)
    )


def _load(path: pathlib.Path) -> Any:
    """Unpickle the entry at ``path`` only if it and its directory are private.

    Args:
        path (pathlib.Path): The entry file.

    Returns:
        Any: The stored value.

    Raises:
        PermissionError: If the entry or its directory fails :func:`_is_private`.

    """
    if not _is_private(path.parent.lstat()):
        raise PermissionError(f"cache directory {path.parent} is not private")
    # Opened without following symlinks and checked through the open handle,
    # so the file cannot be swapped between the check and the read.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as fh:
        if not _is_private(os.fstat(fh.fileno())):
            raise PermissionError(f"cache entry {path} is not private")
        return pickle.load(fh)  # noqa: S301


def _write(path: pathlib.Path, value: Any) -> None:
    # Write to a temporary file and rename, so concurrent processes never
    # read a partial entry.
    tmp: str | None = None
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not _is_private(path.parent.lstat()):
            logger.debug(
                "persistent cache: {} is not private, not writing", path.parent
            )
            return
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        with os.fdopen(fd, "wb") as fh:
            pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    except Exception as exc:
        logger.debug("persistent cache: could not write {}: {}", path, exc)
        if tmp is not None:
            pathlib.Path(tmp).unlink(missing_ok=True)
