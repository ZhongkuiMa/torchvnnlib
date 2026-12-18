"""Main TorchVNNLIB class for loading and converting VNN-LIB files."""

__docformat__ = "restructuredtext"
__all__ = ["ConversionStats", "TensorProperties", "TensorProperty", "TorchVNNLIB"]

import logging
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, Literal, TypedDict, cast

from torchvnnlib._ast import (
    And,
    Or,
    flatten,
    optimize,
    preprocess_vnnlib,
    tokenize,
)
from torchvnnlib._ast import (
    parse as parse_ast,
)
from torchvnnlib._backend import Backend, RationalBackend, TensorLike, get_backend
from torchvnnlib._fast_type import (
    VNNLIBType,
    fast_detect_type,
    parse_simple_patterns,
    process_type1,
    process_type2,
    process_type3,
    process_type4,
    process_type5,
)
from torchvnnlib._isolated import parse_query_isolated
from torchvnnlib._logging import _enable_verbose
from torchvnnlib._query import VNNLibQuery, VNNLibVersion
from torchvnnlib._to_tensor import convert_to_tensor
from torchvnnlib._v2 import detect_version, parse_query

_logger = logging.getLogger(__name__)

TensorProperty = tuple[TensorLike, tuple[TensorLike, ...]]
TensorProperties = tuple[tuple[TensorProperty, ...], ...]


def _fast_input_bounds_are_complete(
    properties: list[list[tuple[TensorLike, list[TensorLike]]]],
    backend: Backend,
) -> bool:
    """Return whether every fast-path input region is a finite, non-empty box.

    This is the AST path's ``validate_input_bounds`` contract. A fast result
    that misses it (a missing, infinite or contradictory bound) falls back
    to the AST path, which raises the canonical error.
    """
    for group in properties:
        for input_bounds, _output_constraints in group:
            if not backend.isfinite(input_bounds).all():
                return False
            if (input_bounds[:, 0] > input_bounds[:, 1]).any():
                return False
    return True


class ConversionStats(TypedDict):
    """Schema for per-file conversion statistics recorded by :class:`TorchVNNLIB`.

    :param type: Detected VNN-LIB structural type.
    :param used_fast: Whether the fast-type processor was used.
    :param time: Total conversion time in seconds.
    :param n_inputs: Number of input variables.
    :param n_outputs: Number of output variables.
    :param output_format: Tensor backend or ``"rational"`` for an exact parse.
    :param fallback_reason: Reason for AST fallback, if any.
    """

    type: str
    used_fast: bool
    time: float
    n_inputs: int
    n_outputs: int
    output_format: str
    fallback_reason: str | None


def _save_property_file(
    or_properties: tuple[TensorProperty, ...],
    or_folder_path: str,
    backend: Backend,
) -> None:
    """Save one OR group to per-property files inside ``or_folder_path``.

    :param or_properties: Properties as ``(input_bounds, output_constraints)`` tuples.
    :param or_folder_path: Destination directory.
    :param backend: Backend used for serialization.
    """
    for j, and_property in enumerate(or_properties):
        _logger.info(f"Converting {j + 1}/{len(or_properties)} properties")
        input_bounds, output_constrs = and_property
        data = {"input": input_bounds, "output": output_constrs}
        file_name = f"sub_prop_{j}{backend.file_extension}"
        file_path = str(Path(or_folder_path) / file_name)
        backend.save(data, file_path)


def _write_property_snapshot(
    and_properties: TensorProperties,
    target_path: Path,
    backend: Backend,
    *,
    use_parallel: bool,
) -> None:
    """Write one complete snapshot below a new staging directory.

    :param and_properties: One inner list per OR group.
    :param target_path: New staging directory.
    :param backend: Backend used for serialization.
    :param use_parallel: Serialize independent OR groups concurrently.
    """
    or_folder_paths = []
    for i in range(len(and_properties)):
        or_folder_path = str(target_path / f"or_group_{i}")
        or_folder_paths.append(or_folder_path)
        Path(or_folder_path).mkdir(parents=True, exist_ok=True)

    save = partial(_save_property_file, backend=backend)
    if use_parallel:
        with ThreadPoolExecutor() as executor:
            list(executor.map(save, and_properties, or_folder_paths))
    else:
        for properties, folder_path in zip(and_properties, or_folder_paths, strict=True):
            save(properties, folder_path)


def _publish_property_snapshot(
    and_properties: TensorProperties,
    target_path: Path,
    backend: Backend,
    *,
    overwrite: bool,
    use_parallel: bool,
) -> None:
    """Publish an exact snapshot, rolling back replacement failures."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.is_symlink() or (target_path.exists() and not target_path.is_dir()):
        raise FileExistsError(
            f"Conversion target must be a directory snapshot, not a file or symlink: {target_path}"
        )
    lock_path = target_path.with_name(f".{target_path.name}.lock")
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    stage_path: Path | None = None
    backup_path: Path | None = None
    try:
        if target_path.exists() and not overwrite:
            raise FileExistsError(f"Conversion target already exists: {target_path}")
        stage_path = Path(
            tempfile.mkdtemp(prefix=f".{target_path.name}.tmp-", dir=target_path.parent)
        )
        _write_property_snapshot(
            and_properties,
            stage_path,
            backend,
            use_parallel=use_parallel,
        )

        if target_path.exists():
            backup_path = Path(
                tempfile.mkdtemp(prefix=f".{target_path.name}.backup-", dir=target_path.parent)
            )
            backup_path.rmdir()
            target_path.replace(backup_path)
        try:
            stage_path.replace(target_path)
            stage_path = None
        except BaseException:
            if backup_path is not None and backup_path.exists():
                backup_path.replace(target_path)
                backup_path = None
            raise
        if backup_path is not None:
            shutil.rmtree(backup_path)
            backup_path = None
    finally:
        os.close(lock_fd)
        lock_path.unlink(missing_ok=True)
        if stage_path is not None:
            shutil.rmtree(stage_path, ignore_errors=True)
        if backup_path is not None and backup_path.exists():
            if not target_path.exists():
                backup_path.replace(target_path)
            else:
                shutil.rmtree(backup_path, ignore_errors=True)


class TorchVNNLIB:
    """VNN-LIB to tensor converter supporting PyTorch and NumPy backends.

    Pipeline: classify the VNNLIB file by property type (TYPE1-5 or
    unknown), then either dispatch to a fast type-specific processor
    or fall back to the full AST pipeline (tokenize -> parse -> optimize
    -> flatten -> convert).  The converted properties are written as
    ``.pth`` (torch) or ``.npz`` (numpy) files.

    Fast-path condition: when ``detect_fast_type=True`` (default), the
    file is first classified by structural pattern; TYPE1-5 files use
    specialised processors that skip the full parser. Unknown types
    fall back to ``_process_ast``. Set ``detect_fast_type=False`` to
    force the AST pipeline unconditionally.

    :param verbose: Print detailed timing information.
    :param use_parallel: Use parallel processing where possible.
    :param detect_fast_type: Use optimized type-specific processors.
    :param output_format: Output format (``"torch"`` for .pth or
        ``"numpy"`` for .npz).
    """

    def __init__(
        self,
        verbose: bool = False,
        use_parallel: bool = False,
        detect_fast_type: bool = True,
        output_format: str = "torch",
    ) -> None:
        """Initialize TorchVNNLIB converter.

        :param verbose: Print detailed timing information.

        :param use_parallel: Use parallel processing where possible.

        :param detect_fast_type: Use optimized type-specific processors.

        :param output_format: Output format ('torch' for .pth or 'numpy' for .npz).

        """
        self.verbose = verbose
        if verbose:
            _enable_verbose()
        self.use_parallel = use_parallel
        self.detect_fast_type = detect_fast_type
        self.output_format = output_format
        self.backend = get_backend(cast(Literal["torch", "numpy"], output_format))
        self.conversion_stats: dict[str, ConversionStats] = {}

    def _process_type1(
        self, lines: list[str], n_inputs: int, n_outputs: int, t: float
    ) -> list[list[tuple[TensorLike, list[TensorLike]]]] | None:
        """Process TYPE1 VNNLIB, or return None to fall back to the AST path."""
        parsed_data = parse_simple_patterns(lines, verbose=self.verbose)
        if parsed_data["complex_lines"]:
            _logger.info("  TYPE1 lines outside the simple patterns; using AST processing")
            return None
        and_properties = process_type1(
            parsed_data["simple_input_bounds"],
            parsed_data["simple_output_constrs"],
            parsed_data["complex_lines"],
            n_inputs,
            n_outputs,
            self.backend,
            verbose=self.verbose,
            simple_output_bounds=parsed_data["simple_output_bounds"],
        )
        _logger.info(f"  Type1 processing: {time.perf_counter() - t:.4f}s")
        return and_properties

    def _process_type234(
        self,
        processor_func: Callable[..., list[list[tuple[TensorLike, list[TensorLike]]]]],
        lines: list[str],
        n_inputs: int,
        n_outputs: int,
        use_parsed_data: bool,
    ) -> list[list[tuple[TensorLike, list[TensorLike]]]]:
        """Dispatch to a TYPE2/3/4/5 processor; caller logs elapsed time."""
        if use_parsed_data:
            parsed_data = parse_simple_patterns(lines, verbose=self.verbose)
            return processor_func(
                lines,
                n_inputs,
                n_outputs,
                self.backend,
                verbose=self.verbose,
                parsed_data=parsed_data,
            )
        return processor_func(lines, n_inputs, n_outputs, self.backend, verbose=self.verbose)

    # Dispatch table: VNNLIBType -> (processor, needs_parse_simple_patterns).
    # ``TYPE1`` is special-cased (it owns its parse_simple_patterns call inside
    # ``_process_type1``); the rest share the ``_process_type234`` scaffolding.
    _TYPE234_DISPATCH: ClassVar[dict[VNNLIBType, tuple[Callable[..., Any], bool]]] = {
        VNNLIBType.TYPE2: (process_type2, True),
        VNNLIBType.TYPE3: (process_type3, True),
        VNNLIBType.TYPE4: (process_type4, False),
        VNNLIBType.TYPE5: (process_type5, False),
    }

    @staticmethod
    def detect_version(
        vnnlib_path: str = "", *, lines: list[str] | tuple[str, ...] | None = None
    ) -> VNNLibVersion:
        """Detect a VNN-LIB input's declared language version."""
        return detect_version(vnnlib_path, lines=lines)

    @staticmethod
    def parse_query(
        vnnlib_path: str = "", *, lines: list[str] | tuple[str, ...] | None = None
    ) -> VNNLibQuery:
        """Parse VNN-LIB 2.0 into the immutable query representation."""
        return parse_query(vnnlib_path, lines=lines)

    @staticmethod
    def parse_query_isolated(
        vnnlib_path: str,
        *,
        cache_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        timeout_seconds: float = 300.0,
    ) -> VNNLibQuery:
        """Parse VNN-LIB 2.0 in a disposable process with an optional safe cache."""
        return parse_query_isolated(
            vnnlib_path,
            cache_path=cache_path,
            cache_dir=cache_dir,
            timeout_seconds=timeout_seconds,
        )

    def _process_by_type(
        self,
        vnnlib_type: VNNLIBType,
        lines: list[str],
        n_inputs: int,
        n_outputs: int,
    ) -> list[list[tuple[TensorLike, list[TensorLike]]]] | None:
        """Process VNN-LIB file using type-specific processor."""
        t = time.perf_counter()

        if vnnlib_type == VNNLIBType.TYPE1:
            return self._process_type1(lines, n_inputs, n_outputs, t)

        handler = self._TYPE234_DISPATCH.get(vnnlib_type)
        if handler is not None:
            processor_func, use_parsed_data = handler
            result = self._process_type234(
                processor_func, lines, n_inputs, n_outputs, use_parsed_data
            )
            _logger.info(f"  {vnnlib_type.name} processing: {time.perf_counter() - t:.4f}s")
            return result

        _logger.info("Complex structure detected, using AST processing")
        return None

    def _process_ast(
        self, lines: list[str], n_inputs: int, n_outputs: int, *, exact: bool = False
    ) -> list[list[tuple[TensorLike, list[TensorLike]]]]:
        """Process using AST pipeline (tokenize, parse, optimize, flatten, convert)."""
        t = time.perf_counter()
        tokens_list = tokenize(lines, verbose=self.verbose, use_parallel=self.use_parallel)
        _logger.info(f"  Tokenization: {time.perf_counter() - t:.4f}s")

        t = time.perf_counter()
        expr = parse_ast(
            tokens_list, verbose=self.verbose, use_parallel=self.use_parallel, exact=exact
        )
        if not isinstance(expr, And | Or):
            raise ValueError(f"Expected And or Or expression, got {type(expr).__name__}: {expr}")
        nary_expr = expr
        _logger.info(
            f"  Parsing: {len(nary_expr.args)} expressions, {time.perf_counter() - t:.4f}s"
        )

        t = time.perf_counter()
        expr = optimize(expr, verbose=self.verbose, use_parallel=self.use_parallel)
        _logger.info(f"  Optimization: {time.perf_counter() - t:.4f}s")

        t = time.perf_counter()
        expr = flatten(expr)
        _logger.info(f"  Flattening: {time.perf_counter() - t:.4f}s")

        t = time.perf_counter()
        and_properties = convert_to_tensor(
            expr,
            n_inputs,
            n_outputs,
            RationalBackend() if exact else self.backend,
            verbose=self.verbose,
            use_parallel=self.use_parallel,
        )
        elapsed = time.perf_counter() - t
        num_props = len(and_properties)
        _logger.info(f"  Tensor conversion: {num_props} AND properties, {elapsed:.4f}s")
        return and_properties

    def parse(
        self,
        vnnlib_path: str = "",
        *,
        lines: list[str] | None = None,
        exact: bool = False,
    ) -> TensorProperties:
        """Parse VNN-LIB input into immutable tensor properties.

        :param vnnlib_path: Path to .vnnlib file (ignored when *lines* is provided).
        :param lines: In-memory VNNLIB lines (skip file read).
        :param exact: Use the canonical AST with exact decimal arithmetic.
            Return NumPy object arrays of integers and fractions instead of
            the configured floating-point tensors. Applies only to this call.
        :return: OR groups containing ordered input and output tensor properties.
        """
        version = detect_version(vnnlib_path, lines=lines)
        if version.major >= 2:
            raise ValueError(
                "parse() only returns legacy VNN-LIB 1.0 tensor properties; "
                "use parse_query() for VNN-LIB 2.0"
            )
        if lines is None:
            _logger.info(f"TorchVNNLIB: converting {vnnlib_path}")
            t = time.perf_counter()
            vnnlib_file = Path(vnnlib_path)
            with vnnlib_file.open() as f:
                lines = f.readlines()
            _logger.info(f"  Read file: {time.perf_counter() - t:.4f}s")
        else:
            _logger.info("TorchVNNLIB: converting in-memory lines")
        _logger.info(f"  Output format: {self.output_format}")
        t_start = time.perf_counter()

        t = time.perf_counter()
        lines, n_inputs, n_outputs = preprocess_vnnlib(lines)
        elapsed = time.perf_counter() - t
        _logger.info(f"  Preprocessing: {n_inputs} inputs, {n_outputs} outputs, {elapsed:.4f}s")

        use_type_processor = False
        detected_type = VNNLIBType.COMPLEX
        fallback_reason: str | None = None

        if self.detect_fast_type and not exact:
            vnnlib_type = fast_detect_type(lines, verbose=self.verbose)
            detected_type = vnnlib_type

            and_properties = self._process_by_type(vnnlib_type, lines, n_inputs, n_outputs)
            if and_properties is not None and not _fast_input_bounds_are_complete(
                and_properties, self.backend
            ):
                and_properties = None
                fallback_reason = "incomplete-fast-input-bounds"
            use_type_processor = and_properties is not None
            if not use_type_processor and fallback_reason is None:
                fallback_reason = "unsupported-fast-syntax"

        if not use_type_processor:
            and_properties = self._process_ast(lines, n_inputs, n_outputs, exact=exact)

        if and_properties is None:
            raise RuntimeError(
                f"Internal error: neither fast-path nor AST produced properties for {vnnlib_path}"
            )
        total_time = time.perf_counter() - t_start
        _logger.info(f"  Total: {total_time:.4f}s")

        self.conversion_stats[vnnlib_path] = {
            "type": str(detected_type),
            "used_fast": use_type_processor,
            "time": total_time,
            "n_inputs": n_inputs,
            "n_outputs": n_outputs,
            "output_format": "rational" if exact else self.output_format,
            "fallback_reason": fallback_reason,
        }
        return tuple(
            tuple((input_bounds, tuple(output_constrs)) for input_bounds, output_constrs in group)
            for group in and_properties
        )

    def convert(
        self,
        vnnlib_path: str = "",
        target_folder_path: str | None = None,
        *,
        lines: list[str] | None = None,
        overwrite: bool = False,
    ) -> None:
        """Convert VNN-LIB input and write tensor properties to disk.

        :param vnnlib_path: Path to .vnnlib file (ignored when *lines* is provided).
        :param target_folder_path: Output directory path.
        :param lines: In-memory VNNLIB lines (skip file read).
        :param overwrite: Replace an existing snapshot transactionally.

        :raises ValueError: If in-memory input has no explicit output directory.
        """
        if lines is not None and target_folder_path is None:
            raise ValueError("target_folder_path is required when converting in-memory lines")
        t_start = time.perf_counter()
        properties = self.parse(vnnlib_path, lines=lines)
        target_path = (
            Path(target_folder_path)
            if target_folder_path is not None
            else Path(vnnlib_path).with_suffix("")
        )
        _publish_property_snapshot(
            properties,
            target_path,
            self.backend,
            overwrite=overwrite,
            use_parallel=self.use_parallel,
        )
        elapsed = time.perf_counter() - t_start
        self.conversion_stats[vnnlib_path]["time"] = elapsed
        _logger.info(f"  Writing complete: {elapsed:.4f}s total")
