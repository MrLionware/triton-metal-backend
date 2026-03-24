"""
Disk-based cache for compiled Metal kernel sources and traces.

Avoids re-tracing and re-generating MSL source on every run for kernels that
have already been compiled.  The Metal runtime compilation itself (via
``MTLDevice.makeLibrary()``) is fast (~1 ms), but the Python-level trace and
MSL codegen can be non-trivial for complex kernels.  This cache stores the
mapping from a content-addressable key (SHA-256 of the kernel source + options)
to the generated MSL string, so repeated runs can skip directly to
``compile_metal_source()``.

The cache is stored under ``~/.cache/triton-metal/`` by default, and persists
across Python processes.

Usage::

    from triton_metal.cache import get_cache

    cache = get_cache()

    # Check if we already have MSL for this source.
    msl = cache.get(kernel_source_key)
    if msl is None:
        msl = expensive_codegen(...)
        cache.put(kernel_source_key, msl)

    # Compile the MSL with Metal (fast).
    library = compile_metal_source(device, msl)
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Dict, Optional

# ---------------------------------------------------------------------------
# Default cache location
# ---------------------------------------------------------------------------

CACHE_DIR = os.path.expanduser("~/.cache/triton-metal")


# ---------------------------------------------------------------------------
# KernelCache
# ---------------------------------------------------------------------------

class KernelCache:
    """Persistent disk-based cache for generated MSL kernel sources.

    Each entry maps a SHA-256 content key (derived from the kernel's Python
    source, constexpr values, grid shape, etc.) to the generated MSL source
    string.  An ``index.json`` file tracks all entries with metadata.

    Parameters
    ----------
    cache_dir : str
        Directory on disk where cached files are stored.
    """

    def __init__(self, cache_dir: str = CACHE_DIR) -> None:
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.index_path = os.path.join(cache_dir, "index.json")
        self._index: Dict[str, dict] = self._load_index()

    # -- Public API ---------------------------------------------------------

    def get(self, source_key: str) -> Optional[str]:
        """Look up cached MSL source for the given key.

        Parameters
        ----------
        source_key : str
            The raw string to hash (e.g. kernel Python source + constexprs +
            grid).  The cache hashes this internally.

        Returns
        -------
        str or None
            The cached MSL source string, or ``None`` on a cache miss.
        """
        key = self._hash(source_key)
        entry = self._index.get(key)
        if entry is None:
            return None

        path = os.path.join(self.cache_dir, entry["filename"])
        if not os.path.exists(path):
            # Stale index entry -- remove it.
            del self._index[key]
            self._save_index()
            return None

        try:
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        except OSError:
            return None

    def put(self, source_key: str, msl_source: str) -> None:
        """Cache the generated MSL source string.

        Parameters
        ----------
        source_key : str
            The raw string to hash (same value you would pass to :meth:`get`).
        msl_source : str
            The MSL source code to store.
        """
        key = self._hash(source_key)
        filename = f"{key}.msl"
        path = os.path.join(self.cache_dir, filename)

        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(msl_source)
        except OSError as exc:
            # Non-fatal: if we cannot write to the cache we just skip it.
            import warnings
            warnings.warn(
                f"triton-metal cache: failed to write {path}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        self._index[key] = {
            "filename": filename,
            "source_key_hash": key,
            "created_at": time.time(),
            "msl_size_bytes": len(msl_source.encode("utf-8")),
        }
        self._save_index()

    def has(self, source_key: str) -> bool:
        """Return ``True`` if the cache contains an entry for *source_key*.

        This is slightly cheaper than :meth:`get` because it does not read
        the MSL file from disk -- it only checks the index and verifies
        the file exists.
        """
        key = self._hash(source_key)
        entry = self._index.get(key)
        if entry is None:
            return False
        path = os.path.join(self.cache_dir, entry["filename"])
        return os.path.exists(path)

    def clear(self) -> None:
        """Clear all cached kernels and remove the index.

        The cache directory itself is preserved (but emptied).
        """
        for entry in self._index.values():
            path = os.path.join(self.cache_dir, entry["filename"])
            try:
                os.remove(path)
            except OSError:
                pass

        self._index.clear()
        self._save_index()

    @property
    def size(self) -> int:
        """Return the number of entries currently in the cache."""
        return len(self._index)

    def stats(self) -> dict:
        """Return summary statistics about the cache.

        Returns
        -------
        dict
            Keys: ``"num_entries"``, ``"total_msl_bytes"``,
            ``"cache_dir"``, ``"oldest_entry"``, ``"newest_entry"``.
        """
        total_bytes = sum(
            e.get("msl_size_bytes", 0) for e in self._index.values()
        )
        timestamps = [e.get("created_at", 0) for e in self._index.values()]
        return {
            "num_entries": len(self._index),
            "total_msl_bytes": total_bytes,
            "cache_dir": self.cache_dir,
            "oldest_entry": min(timestamps) if timestamps else None,
            "newest_entry": max(timestamps) if timestamps else None,
        }

    # -- Internal helpers ---------------------------------------------------

    def _hash(self, source: str) -> str:
        """Return a truncated SHA-256 hex digest of *source*.

        The 16-character prefix gives 64 bits of collision resistance, which
        is more than sufficient for a local development cache.
        """
        return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]

    def _load_index(self) -> Dict[str, dict]:
        """Load the index file from disk, returning an empty dict on error."""
        if not os.path.exists(self.index_path):
            return {}
        try:
            with open(self.index_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
            return {}
        except (json.JSONDecodeError, OSError):
            return {}

    def _save_index(self) -> None:
        """Persist the index dictionary to disk as JSON."""
        try:
            tmp_path = self.index_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._index, f, indent=2, sort_keys=True)
            os.replace(tmp_path, self.index_path)
        except OSError:
            # Non-fatal: index write failure means the next run will
            # re-generate (but not lose existing .msl files).
            pass


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------

_cache: Optional[KernelCache] = None


def get_cache() -> KernelCache:
    """Return the global ``KernelCache`` singleton.

    The instance is created lazily on first call so that importing
    ``triton_metal.cache`` does not perform any filesystem I/O until the
    cache is actually needed.
    """
    global _cache
    if _cache is None:
        _cache = KernelCache()
    return _cache


def make_cache_key(
    kernel_name: str,
    source_code: str,
    constexprs: Optional[dict] = None,
    grid: Optional[tuple] = None,
) -> str:
    """Build a deterministic cache key string from kernel identity components.

    Parameters
    ----------
    kernel_name : str
        The kernel function name.
    source_code : str
        The Python source of the kernel (or its MSL output).
    constexprs : dict or None
        Compile-time constant values.
    grid : tuple or None
        Grid dimensions.

    Returns
    -------
    str
        A string suitable for passing to :meth:`KernelCache.get` /
        :meth:`KernelCache.put`.
    """
    parts = [f"kernel:{kernel_name}", f"src:{source_code}"]
    if constexprs:
        sorted_items = sorted(constexprs.items())
        parts.append(f"constexprs:{sorted_items!r}")
    if grid is not None:
        parts.append(f"grid:{grid!r}")
    return "|".join(parts)


__all__ = [
    "KernelCache",
    "get_cache",
    "make_cache_key",
    "CACHE_DIR",
]
