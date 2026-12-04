"""Process-isolated VNN-LIB 2.0 parsing and cache management."""

from __future__ import annotations

__docformat__ = "restructuredtext"
__all__ = ["parse_query_isolated"]

import hashlib
import multiprocessing
import tempfile
import time
import traceback
from importlib.metadata import version as distribution_version
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from pathlib import Path

from torchvnnlib._query import VNNLibQuery
from torchvnnlib._query_codec import (
    _SCHEMA_VERSION,
    VNNLibQueryCodecError,
    dump_query,
    load_query,
)
from torchvnnlib._v2 import parse_query
from torchvnnlib._v2_stream import STREAMING_ABI


def _read_source_snapshot(path: Path) -> tuple[bytes, str]:
    """Read and hash one immutable source generation for cache identity."""
    content = path.read_bytes()
    return content, hashlib.sha256(content).hexdigest()


def _cache_entry_name(source_sha256: str) -> str:
    """Include every compatibility authority in the cache filename."""
    compatibility = f"{_SCHEMA_VERSION}\0{distribution_version('vnnlib')}\0{STREAMING_ABI}".encode()
    suffix = hashlib.sha256(compatibility).hexdigest()[:16]
    return f"{source_sha256}-{suffix}.json"


def _paths_alias(left: Path, right: Path) -> bool:
    """Return whether two paths name the same destination or existing file."""
    if left.resolve(strict=False) == right.resolve(strict=False):
        return True
    try:
        return left.samefile(right)
    except FileNotFoundError:
        return False


def _worker(
    source: str,
    output: str,
    source_sha256: str | None,
    error_connection: Connection,
) -> None:
    """Parse and serialize inside a disposable child process."""
    try:
        dump_query(parse_query(source), output, source_sha256=source_sha256)
    except BaseException:
        error_connection.send(traceback.format_exc())
        raise
    finally:
        error_connection.close()


def _stop_worker(process: BaseProcess) -> None:
    """Terminate a worker without allowing cleanup to block indefinitely."""
    process.terminate()
    process.join(timeout=1.0)
    if process.is_alive():
        process.kill()
        process.join(timeout=1.0)
    if process.is_alive():
        raise RuntimeError("Isolated VNN-LIB worker did not stop after terminate and kill")


def _receive_worker_error(connection: Connection) -> str | None:
    """Read a ready error pipe while preserving EOF as an absent detail."""
    try:
        detail = connection.recv()
    except EOFError:
        return None
    return detail if isinstance(detail, str) else f"worker sent invalid error detail: {detail!r}"


def _wait_for_worker(
    process: BaseProcess,
    error_receiver: Connection,
    deadline: float,
    timeout_seconds: float,
) -> str | None:
    """Wait for worker exit within one monotonic deadline and return error detail."""
    detail = None
    error_channel_closed = False
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _stop_worker(process)
                raise TimeoutError(f"Isolated VNN-LIB parsing exceeded {timeout_seconds:g} seconds")
            waitables = (
                (process.sentinel,) if error_channel_closed else (error_receiver, process.sentinel)
            )
            ready = wait(waitables, timeout=remaining)
            if process.sentinel in ready:
                break
            if error_receiver in ready and detail is None:
                detail = _receive_worker_error(error_receiver)
                if detail is None:
                    error_receiver.close()
                    error_channel_closed = True

        process.join(timeout=max(0.0, deadline - time.monotonic()))
        if process.is_alive():
            _stop_worker(process)
            raise TimeoutError(f"Isolated VNN-LIB parsing exceeded {timeout_seconds:g} seconds")
        if detail is None and not error_channel_closed and error_receiver.poll():
            detail = _receive_worker_error(error_receiver)
        return detail
    finally:
        if not error_channel_closed:
            error_receiver.close()


def parse_query_isolated(
    path: str | Path,
    *,
    cache_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    timeout_seconds: float = 300.0,
) -> VNNLibQuery:
    """Parse a file in a spawned process and optionally maintain a safe cache.

    ``cache_dir`` derives the entry name from the source digest computed here,
    avoiding a second full source read in callers.  It is mutually exclusive
    with an explicit ``cache_path``.

    :param path: Property file to parse in the child process.
    :param cache_path: Optional explicit cache entry path.
    :param cache_dir: Optional directory for a content-addressed cache entry.
    :param timeout_seconds: Maximum worker runtime before termination.
    :return: Parsed query loaded from the worker output or a valid cache entry.
    :raises ValueError: When cache locations conflict or the timeout is not positive.
    :raises RuntimeError: When the isolated parser process fails.
    :raises TimeoutError: When the isolated parser exceeds the worker timeout.
    """
    if cache_path is not None and cache_dir is not None:
        raise ValueError("cache_path and cache_dir are mutually exclusive")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    source = Path(path)
    source_content: bytes | None = None
    source_sha256: str | None = None
    if cache_path is not None or cache_dir is not None:
        source_content, source_sha256 = _read_source_snapshot(source)
        assert source_sha256 is not None
    if cache_path is not None:
        cache = Path(cache_path)
    elif cache_dir is not None:
        if source_sha256 is None:
            raise AssertionError("cache source digest was not computed")
        cache = Path(cache_dir) / _cache_entry_name(source_sha256)
    else:
        cache = None
    if cache is not None and _paths_alias(source, cache):
        raise ValueError("cache path must not alias the VNN-LIB source")
    if cache is not None and cache.exists():
        try:
            return load_query(cache, expected_source_sha256=source_sha256)
        except (OSError, VNNLibQueryCodecError):
            pass

    temporary_parent = cache.parent if cache is not None else None
    if temporary_parent is not None:
        temporary_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temporary_parent) as directory:
        output = Path(directory) / "query.json"
        worker_source = source
        if source_content is not None:
            worker_source = Path(directory) / source.name
            worker_source.write_bytes(source_content)
        context = multiprocessing.get_context("spawn")
        error_receiver, error_sender = context.Pipe(duplex=False)
        process = context.Process(
            target=_worker,
            args=(str(worker_source), str(output), source_sha256, error_sender),
        )
        deadline = time.monotonic() + timeout_seconds
        process.start()
        error_sender.close()
        detail = _wait_for_worker(process, error_receiver, deadline, timeout_seconds)
        if process.exitcode != 0:
            detail = detail or f"worker exited with code {process.exitcode}"
            raise RuntimeError(f"Isolated VNN-LIB parsing failed:\n{detail}")
        query = load_query(output, expected_source_sha256=source_sha256)
        if cache is not None:
            output.replace(cache)
        return query
