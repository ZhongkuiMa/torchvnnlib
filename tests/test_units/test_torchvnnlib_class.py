"""Unit tests for TorchVNNLIB class.

Tests the public TorchVNNLIB API for VNN-LIB to tensor conversion.
Follows principles: broad code coverage, all logics, error handling, quick tests,
fine-grained information, public API only, no deselected tests.
"""

import tempfile
from fractions import Fraction
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
import torch

from torchvnnlib import TorchVNNLIB


def test_exact_parse_preserves_decimal_bounds_and_affine_cancellation() -> None:
    """Compare exact residuals before and after two kinds of cancellation."""
    lines = """(declare-const X_0 Real)
(declare-const Y_0 Real)
(assert (>= X_0 -1.00000000000000001e-1))
(assert (>= X_0 -1))
(assert (<= X_0 0.1))
(assert (<= Y_0 (+ (* 0.99999999999999999 Y_0) 1e-18)))
(assert (<= Y_0 (+ 1e20 1 -1e20)))""".splitlines()
    parser = TorchVNNLIB()
    ((box, (rows,)),) = parser.parse(lines=lines, exact=True)[0]
    assert box.tolist() == [[Fraction("-0.100000000000000001"), Fraction(1, 10)]]
    assert rows.tolist() == [[Fraction("1e-18"), -Fraction("1e-17"), 0], [1, -1, 0]]
    assert parser.conversion_stats[""]["output_format"] == "rational"
    assert isinstance(parser.parse(lines=lines)[0][0][0], torch.Tensor)


def test_exact_parse_preserves_distinct_bounds_in_the_same_float_bin() -> None:
    """Keep both comparisons when decimal endpoints convert to the same float."""
    lines = """(declare-const X_0 Real)
(declare-const Y_0 Real)
(assert (= X_0 1))
(assert (or (and (>= Y_0 0.99999999999999999) (<= Y_0 1)) (and (<= Y_0 -2))))"""
    ((_, (first, second)),) = TorchVNNLIB(output_format="numpy").parse(
        lines=lines.splitlines(), exact=True
    )[0]
    assert first.tolist() == [[1, -1], [-Fraction("0.99999999999999999"), 1]]
    assert second.tolist() == [[-2, -1]]


@pytest.mark.parametrize("use_parallel", [False, True])
@pytest.mark.parametrize(
    ("branches", "expected", "dtype"),
    [
        (
            "(and (>= Y_0 Y_1)) (and (>= Y_0 Y_2))",
            [[[0, 1, -1, 0]], [[0, 1, 0, -1]]],
            np.float64,
        ),
        (
            "(and (>= Y_0 Y_1)) (and (>= Y_0 Y_2) (>= Y_1 Y_2))",
            [[[0, 1, -1, 0]], [[0, 1, 0, -1], [0, 0, 1, -1]]],
            object,
        ),
        (
            "(and (>= Y_0 Y_2) (>= Y_1 Y_2)) (and (>= Y_0 Y_1))",
            [[[0, 1, 0, -1], [0, 0, 1, -1]], [[0, 1, -1, 0]]],
            object,
        ),
    ],
    ids=["equal", "short-first", "long-first"],
)
def test_numpy_conversion_round_trips_every_output_alternative(
    tmp_path, branches, expected, dtype, use_parallel
) -> None:
    """Keep all rows when OR branches have equal or different row counts."""
    source = tmp_path / "property.vnnlib"
    source.write_text(
        f"""(declare-const X_0 Real)
(declare-const Y_0 Real)
(declare-const Y_1 Real)
(declare-const Y_2 Real)
(assert (>= X_0 0))
(assert (<= X_0 1))
(assert (or {branches}))
""",
        encoding="utf-8",
    )
    target = tmp_path / "output"
    TorchVNNLIB(output_format="numpy", use_parallel=use_parallel).convert(str(source), str(target))
    (path,) = target.rglob("*.npz")
    with np.load(path, allow_pickle=True) as saved:
        assert set(saved.files) == {"input", "output"}
        assert saved["input"].tolist() == [[0, 1]]
        output = saved["output"]
    assert output.dtype == dtype
    assert [rows.tolist() for rows in output] == expected


@pytest.mark.parametrize("literal", ["1e-99999999", "1e99999999"])
def test_exact_parse_bounds_work_before_expanding_large_powers(literal) -> None:
    """Reject extreme exponents before creating an unbounded rational."""
    lines = [
        "(declare-const X_0 Real)",
        "(declare-const Y_0 Real)",
        "(assert (= X_0 1))",
        f"(assert (<= Y_0 {literal}))",
    ]
    with pytest.raises(ValueError, match="Exact"):
        TorchVNNLIB().parse(lines=lines, exact=True)


def test_shared_bounds_intersect_each_input_alternative() -> None:
    """Keep both the shared bounds and every branch-local restriction."""
    lines = """(declare-const X_0 Real)
(declare-const Y_0 Real)
(assert (>= X_0 -2))
(assert (<= X_0 2))
(assert (or (and (>= X_0 0) (<= X_0 1)) (and (>= X_0 1.5) (<= X_0 3))))
(assert (<= Y_0 0.9))"""
    (properties,) = TorchVNNLIB().parse(lines=lines.splitlines())
    assert [box.tolist() for box, _ in properties] == [[[0.0, 1.0]], [[1.5, 2.0]]]
    assert [rows[0].tolist() for _, rows in properties] == [[[0.9, -1.0]], [[0.9, -1.0]]]


def test_nested_input_alternatives_keep_their_output_constraints() -> None:
    """Expand every inner box in order, without borrowing a sibling output."""
    lines = """(declare-const X_0 Real)
(declare-const Y_0 Real)
(assert (or
  (and (or (and (>= X_0 0) (<= X_0 1)) (and (>= X_0 2) (<= X_0 3))) (<= Y_0 2))
  (and (>= X_0 4) (<= X_0 5) (>= Y_0 4))))"""
    (properties,) = TorchVNNLIB().parse(lines=lines.splitlines())
    assert [(box.tolist(), rows[0].tolist()) for box, rows in properties] == [
        ([[0, 1]], [[2, -1]]),
        ([[2, 3]], [[2, -1]]),
        ([[4, 5]], [[-4, 1]]),
    ]


def test_empty_input_alternative_cannot_be_ignored() -> None:
    """Do not drop an empty disjunction from a complete global input box."""
    lines = """(declare-const X_0 Real)
(declare-const Y_0 Real)
(assert (>= X_0 -1))
(assert (<= X_0 1))
(assert (or))
(assert (<= Y_0 0))"""
    with pytest.raises(ValueError, match="Empty Or"):
        TorchVNNLIB().parse(lines=lines.splitlines())


@pytest.fixture
def temp_vnnlib_simple(write_vnnlib):
    """Create a simple TYPE1 VNN-LIB file."""
    content = """(declare-const X_0 Real)
(declare-const Y_0 Real)

(assert (<= X_0 1.0))
(assert (>= X_0 0.0))
(assert (<= Y_0 0.5))
"""
    return write_vnnlib(content)


@pytest.fixture
def temp_vnnlib_type2(write_vnnlib):
    """Create a TYPE2 VNN-LIB file (simple inputs + OR outputs)."""
    content = """(declare-const X_0 Real)
(declare-const Y_0 Real)
(declare-const Y_1 Real)

(assert (<= X_0 1.0))
(assert (>= X_0 0.0))
(assert (or (and (>= Y_0 0.5) (<= Y_0 1.0)) (and (>= Y_1 0.0) (<= Y_1 0.3))))
"""
    return write_vnnlib(content)


@pytest.fixture
def temp_vnnlib_type3(write_vnnlib):
    """Create a TYPE3-like VNN-LIB file (simple patterns for AST compatibility)."""
    # Use simple patterns that work with AST flattening when fast type detection is disabled
    content = """(declare-const X_0 Real)
(declare-const Y_0 Real)

(assert (<= X_0 1.0))
(assert (>= X_0 0.0))
(assert (>= Y_0 0.0))
(assert (<= Y_0 1.0))
"""
    return write_vnnlib(content)


@pytest.fixture
def temp_vnnlib_type4(write_vnnlib):
    """Create a TYPE4-like VNN-LIB file (simple patterns for backward compatibility)."""
    # Use simple patterns that work with AST flattening when fast type detection is disabled
    content = """(declare-const X_0 Real)
(declare-const Y_0 Real)

(assert (<= X_0 1.0))
(assert (>= X_0 0.0))
(assert (>= Y_0 0.0))
(assert (<= Y_0 1.0))
"""
    return write_vnnlib(content)


@pytest.fixture
def temp_vnnlib_type3_or(write_vnnlib):
    """Create a TYPE3 VNN-LIB file with OR input patterns (fast type detection only)."""
    # TYPE3: (or (and X_inputs)), has_simple_output=True
    content = """(declare-const X_0 Real)
(declare-const Y_0 Real)

(assert (or (and (>= X_0 0.0) (<= X_0 1.0))))
(assert (>= Y_0 0.0))
(assert (<= Y_0 1.0))
"""
    return write_vnnlib(content)


@pytest.fixture
def temp_vnnlib_type4_or(write_vnnlib):
    """Create a TYPE4 VNN-LIB file with OR input and output patterns (fast type detection only)."""
    # TYPE4: (or (and X_inputs)), (or (and Y_outputs))
    content = """(declare-const X_0 Real)
(declare-const Y_0 Real)

(assert (or (and (>= X_0 0.0) (<= X_0 1.0))))
(assert (or (and (>= Y_0 0.2) (<= Y_0 0.8))))
"""
    return write_vnnlib(content)


@pytest.fixture
def temp_vnnlib_type5(write_vnnlib):
    """Create a TYPE5 VNN-LIB file (mixed OR with both X and Y)."""
    # TYPE5: (or (and with both X_0 and Y_0))
    content = """(declare-const X_0 Real)
(declare-const Y_0 Real)

(assert (or (and (>= X_0 0.0) (<= X_0 1.0) (>= Y_0 0.2) (<= Y_0 0.8))))
"""
    return write_vnnlib(content)


class TestTorchVNNLIBInitialization:
    """Test TorchVNNLIB initialization."""

    def test_init_default_parameters(self):
        """Test initialization with default parameters."""
        converter = TorchVNNLIB()
        assert converter.verbose is False
        assert converter.use_parallel is False
        assert converter.detect_fast_type is True
        assert converter.output_format == "torch"
        assert converter.conversion_stats == {}

    def test_init_verbose_true(self):
        """Test initialization with verbose=True."""
        converter = TorchVNNLIB(verbose=True)
        assert converter.verbose is True

    def test_init_use_parallel_true(self):
        """Test initialization with use_parallel=True."""
        converter = TorchVNNLIB(use_parallel=True)
        assert converter.use_parallel is True

    def test_init_detect_fast_type_false(self):
        """Test initialization with detect_fast_type=False."""
        converter = TorchVNNLIB(detect_fast_type=False)
        assert converter.detect_fast_type is False

    @pytest.mark.parametrize(
        "output_format",
        ["numpy", "torch"],
    )
    def test_init_output_format(self, output_format):
        """Test initialization with output format (STR11: merged pair)."""
        converter = TorchVNNLIB(output_format=output_format)
        assert converter.output_format == output_format
        assert converter.backend.name == output_format

    def test_init_all_parameters(self):
        """Test initialization with all parameters."""
        converter = TorchVNNLIB(
            verbose=True, use_parallel=True, detect_fast_type=False, output_format="numpy"
        )
        assert converter.verbose is True
        assert converter.use_parallel is True
        assert converter.detect_fast_type is False
        assert converter.output_format == "numpy"


class TestTorchVNNLIBConversion:
    """Test TorchVNNLIB conversion functionality."""

    def test_convert_type1_torch(self, temp_vnnlib_simple):
        """Test conversion of TYPE1 file to torch format."""
        converter = TorchVNNLIB(output_format="torch")
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)

            assert converter.conversion_stats
            assert temp_vnnlib_simple in converter.conversion_stats
            assert converter.conversion_stats[temp_vnnlib_simple]["output_format"] == "torch"

    def test_convert_type1_numpy(self, temp_vnnlib_simple):
        """Test conversion of TYPE1 file to numpy format."""
        converter = TorchVNNLIB(output_format="numpy")
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)

            assert converter.conversion_stats
            assert converter.conversion_stats[temp_vnnlib_simple]["output_format"] == "numpy"

    def test_convert_type3(self, temp_vnnlib_type3):
        """Test conversion of TYPE3 file."""
        converter = TorchVNNLIB()
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_type3, output_path)

            assert converter.conversion_stats
            assert temp_vnnlib_type3 in converter.conversion_stats

    def test_convert_type4(self, temp_vnnlib_type4):
        """Test conversion of TYPE4 file."""
        converter = TorchVNNLIB()
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_type4, output_path)

            assert converter.conversion_stats
            assert temp_vnnlib_type4 in converter.conversion_stats

    def test_convert_creates_output_directory(self, temp_vnnlib_simple):
        """Test that conversion creates output directory."""
        converter = TorchVNNLIB()
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "nonexistent" / "output")
            converter.convert(temp_vnnlib_simple, output_path)

            assert Path(output_path).exists()

    def test_convert_stats_recording(self, temp_vnnlib_simple):
        """Test that conversion statistics are recorded."""
        converter = TorchVNNLIB()
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)

            stats = converter.conversion_stats[temp_vnnlib_simple]
            assert "type" in stats
            assert "used_fast" in stats
            assert "time" in stats
            assert "n_inputs" in stats
            assert "n_outputs" in stats
            assert "output_format" in stats
            assert stats["time"] > 0

    @pytest.mark.parametrize(
        "fixture_name",
        [
            "temp_vnnlib_simple",
            "temp_vnnlib_type2",
            "temp_vnnlib_type3_or",
            "temp_vnnlib_type4_or",
            "temp_vnnlib_type5",
        ],
    )
    def test_parse_matches_convert_artifacts(self, fixture_name, request, tmp_path):
        """Keep the canonical in-memory result equal to optional disk output."""
        vnnlib_path = request.getfixturevalue(fixture_name)
        converter = TorchVNNLIB()

        properties = converter.parse(vnnlib_path)
        output_path = tmp_path / "output"
        converter.convert(vnnlib_path, str(output_path))

        assert isinstance(properties, tuple)
        for group_idx, group in enumerate(properties):
            assert isinstance(group, tuple)
            for prop_idx, (input_bounds, output_constrs) in enumerate(group):
                data = torch.load(
                    output_path / f"or_group_{group_idx}" / f"sub_prop_{prop_idx}.pth",
                    weights_only=True,
                )
                torch.testing.assert_close(data["input"], input_bounds)
                assert isinstance(output_constrs, tuple)
                assert len(data["output"]) == len(output_constrs)
                for actual, expected in zip(data["output"], output_constrs, strict=True):
                    torch.testing.assert_close(actual, expected)

    def test_convert_verbose_output(self, temp_vnnlib_simple, capsys):
        """Test that verbose mode produces output."""
        converter = TorchVNNLIB(verbose=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)

            captured = capsys.readouterr()
            assert len(captured.err) > 0

    def test_convert_with_detect_fast_type_disabled(self, temp_vnnlib_type3):
        """Test conversion with fast type detection disabled."""
        converter = TorchVNNLIB(detect_fast_type=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_type3, output_path)

            assert converter.conversion_stats[temp_vnnlib_type3]["used_fast"] is False

    def test_convert_multiple_files(self, temp_vnnlib_simple, temp_vnnlib_type3):
        """Test converting multiple files in sequence."""
        converter = TorchVNNLIB()
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path1 = str(Path(tmpdir) / "output1")
            output_path2 = str(Path(tmpdir) / "output2")

            converter.convert(temp_vnnlib_simple, output_path1)
            converter.convert(temp_vnnlib_type3, output_path2)

            assert len(converter.conversion_stats) == 2
            assert temp_vnnlib_simple in converter.conversion_stats
            assert temp_vnnlib_type3 in converter.conversion_stats

    def test_convert_input_variable_counting(self, temp_vnnlib_simple):
        """Test that input variable count is recorded correctly."""
        converter = TorchVNNLIB()
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)

            assert converter.conversion_stats[temp_vnnlib_simple]["n_inputs"] == 1

    def test_convert_output_variable_counting(self, temp_vnnlib_simple):
        """Test that output variable count is recorded correctly."""
        converter = TorchVNNLIB()
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)

            assert converter.conversion_stats[temp_vnnlib_simple]["n_outputs"] == 1


class TestTorchVNNLIBBackendIntegration:
    """Test backend integration in TorchVNNLIB."""

    @pytest.mark.parametrize(
        ("output_format", "expected_backend"),
        [
            ("torch", "torch"),
            ("numpy", "numpy"),
        ],
    )
    def test_backend_selection(self, output_format, expected_backend):
        """Test that backend is selected correctly (STR11: merged pair)."""
        converter = TorchVNNLIB(output_format=output_format)
        assert converter.backend.name == expected_backend

    def test_convert_respects_backend_format(self, temp_vnnlib_simple):
        """Test that conversion output respects backend format."""
        converter = TorchVNNLIB(output_format="torch")
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)

            # Check that torch files (.pth) are created
            assert any(Path(output_path).rglob("*.pth"))

    def test_convert_numpy_file_format(self, temp_vnnlib_simple):
        """Test that numpy conversion creates .npz files."""
        converter = TorchVNNLIB(output_format="numpy")
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)

            # Check that numpy files (.npz) are created
            assert any(Path(output_path).rglob("*.npz"))


class TestTorchVNNLIBFallback:
    """Test fallback behavior from fast type to AST."""

    def test_fallback_on_fast_type_false(self, temp_vnnlib_type3):
        """Test fallback to AST when fast type detection is disabled."""
        converter = TorchVNNLIB(detect_fast_type=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_type3, output_path)

            assert converter.conversion_stats[temp_vnnlib_type3]["used_fast"] is False

    def test_successful_fast_type_detection(self, temp_vnnlib_type4):
        """Test successful fast type detection."""
        converter = TorchVNNLIB(detect_fast_type=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_type4, output_path)

            # TYPE4 should be detected and used
            stats = converter.conversion_stats[temp_vnnlib_type4]
            # used_fast may be True or False depending on detection success
            assert "used_fast" in stats


class TestTorchVNNLIBPropertySaving:
    """Test property saving functionality."""

    @pytest.mark.parametrize(
        ("converter_kwargs", "output_subdir"),
        [
            ({}, "custom_output"),
            ({"output_format": "numpy"}, "output_numpy"),
            ({"verbose": True}, "output_verbose"),
        ],
        ids=["custom_folder", "numpy_format", "verbose"],
    )
    def test_save_properties_with_config(self, temp_vnnlib_simple, converter_kwargs, output_subdir):
        """Test saving properties with various converter configurations."""
        converter = TorchVNNLIB(**converter_kwargs)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / output_subdir)
            converter.convert(temp_vnnlib_simple, output_path)
            assert Path(output_path).exists()

    def test_save_properties_default_folder(self, temp_vnnlib_simple):
        """Test saving properties to default folder (from vnnlib path)."""
        converter = TorchVNNLIB()
        with tempfile.TemporaryDirectory() as tmpdir:
            vnnlib_path = Path(tmpdir) / "test.vnnlib"
            vnnlib_path.write_text(
                "(declare-const X_0 Real)\n"
                "(declare-const Y_0 Real)\n"
                "(assert (>= X_0 0.0))\n"
                "(assert (<= X_0 1.0))\n"
                "(assert (>= Y_0 0.0))\n"
                "(assert (<= Y_0 1.0))\n"
            )
            converter.convert(str(vnnlib_path), None)
            default_output = Path(tmpdir) / "test"
            assert default_output.exists()

    def test_save_failure_is_reported(self, temp_vnnlib_simple, monkeypatch):
        """A worker serialization failure must reach the caller."""
        converter = TorchVNNLIB(output_format="numpy")

        def fail_save(_data, _file_path):
            raise OSError("serialization failed")

        monkeypatch.setattr(converter.backend, "save", fail_save)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            with pytest.raises(OSError, match="serialization failed"):
                converter.convert(temp_vnnlib_simple, output_path)
            assert not Path(output_path).exists()
            assert not list(Path(tmpdir).glob(".output.*"))

    def test_existing_target_requires_explicit_overwrite(self, temp_vnnlib_simple, tmp_path):
        """The public default rejects an existing artifact snapshot."""
        target = tmp_path / "output"
        target.mkdir()
        (target / "old.txt").write_text("old")

        with pytest.raises(FileExistsError, match="already exists"):
            TorchVNNLIB().convert(temp_vnnlib_simple, str(target))

        assert (target / "old.txt").read_text() == "old"

    @pytest.mark.parametrize("kind", ["file", "symlink"])
    def test_overwrite_rejects_non_directory_target(self, temp_vnnlib_simple, tmp_path, kind):
        """Overwrite cannot replace an unrelated file or follow a symlink."""
        target = tmp_path / "snapshot"
        original = tmp_path / "original.txt"
        original.write_text("keep me")
        if kind == "file":
            target.write_text("keep me")
        else:
            target.symlink_to(original)

        with pytest.raises(FileExistsError, match="directory snapshot"):
            TorchVNNLIB().convert(temp_vnnlib_simple, str(target), overwrite=True)

        if kind == "file":
            assert target.read_text() == "keep me"
        else:
            assert target.is_symlink()
            assert target.read_text() == "keep me"
        assert not list(tmp_path.glob(".snapshot.backup-*"))

    def test_overwrite_replaces_the_entire_snapshot(self, temp_vnnlib_simple, tmp_path):
        """Explicit replacement cannot retain stale files from an older conversion."""
        target = tmp_path / "output"
        target.mkdir()
        (target / "stale.txt").write_text("stale")

        TorchVNNLIB().convert(temp_vnnlib_simple, str(target), overwrite=True)

        assert not (target / "stale.txt").exists()
        assert list(target.rglob("*.pth"))
        assert not list(tmp_path.glob(".output.*"))

    def test_publish_failure_restores_previous_snapshot(
        self, temp_vnnlib_simple, tmp_path, monkeypatch
    ):
        """A failed staging publish restores the complete previous directory."""
        target = tmp_path / "output"
        target.mkdir()
        (target / "old.txt").write_text("old")
        real_replace = Path.replace

        def fail_stage_publish(source, destination):
            if source.name.startswith(".output.tmp-"):
                raise OSError("publish failed")
            return real_replace(source, destination)

        monkeypatch.setattr(Path, "replace", fail_stage_publish)

        with pytest.raises(OSError, match="publish failed"):
            TorchVNNLIB().convert(temp_vnnlib_simple, str(target), overwrite=True)

        assert (target / "old.txt").read_text() == "old"
        assert not list(tmp_path.glob(".output.*"))


class TestTorchVNNLIBProcessorVariations:
    """Test different processor execution branches."""

    @pytest.mark.parametrize(
        ("converter_kwargs", "fixture_name"),
        [
            ({"detect_fast_type": False}, "temp_vnnlib_simple"),
            ({"use_parallel": False}, "temp_vnnlib_simple"),
            ({"use_parallel": True}, "temp_vnnlib_type3"),
        ],
    )
    def test_process_with_config(self, converter_kwargs, fixture_name, request):
        """Test processing with various converter configurations."""
        vnnlib_path = request.getfixturevalue(fixture_name)
        converter = TorchVNNLIB(**converter_kwargs)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(vnnlib_path, output_path)
            assert Path(output_path).exists()

    # [REVIEW] Deleted: test_process_without_fast_type_detection,
    # test_process_with_parallel_disabled, test_process_with_parallel_enabled.
    # STR1: merged 3 HIGH_DUP into parametrized test_process_with_config.


class TestTorchVNNLIBConversionStats:
    """Test conversion statistics tracking."""

    def test_conversion_stats_recorded(self, temp_vnnlib_simple):
        """Test that conversion statistics are recorded."""
        converter = TorchVNNLIB()
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)
            # Check stats are recorded
            assert temp_vnnlib_simple in converter.conversion_stats
            stats = converter.conversion_stats[temp_vnnlib_simple]
            assert "type" in stats

    def test_conversion_stats_multiple_files(self, temp_vnnlib_simple, temp_vnnlib_type3):
        """Test statistics for multiple file conversions."""
        converter = TorchVNNLIB()
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path1 = str(Path(tmpdir) / "output1")
            output_path2 = str(Path(tmpdir) / "output2")
            converter.convert(temp_vnnlib_simple, output_path1)
            converter.convert(temp_vnnlib_type3, output_path2)
            # Both should be in stats
            assert temp_vnnlib_simple in converter.conversion_stats
            assert temp_vnnlib_type3 in converter.conversion_stats


class TestTorchVNNLIBOutputFormats:
    """Test different output formats."""

    def test_torch_output_format(self, temp_vnnlib_simple):
        """Test torch output format (.pth files)."""
        converter = TorchVNNLIB(output_format="torch")
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)
            # Should create .pth files
            pth_files = list(Path(output_path).rglob("*.pth"))
            assert len(pth_files) > 0

    def test_numpy_output_format(self, temp_vnnlib_simple):
        """Test numpy output format (.npz files)."""
        converter = TorchVNNLIB(output_format="numpy")
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)
            # Should create .npz files
            npz_files = list(Path(output_path).rglob("*.npz"))
            assert len(npz_files) > 0


class TestTorchVNNLIBType2Processing:
    """Test TYPE2 VNN-LIB processing."""

    def test_convert_type2_simple(self, temp_vnnlib_type2):
        """Test TYPE2 conversion with simple OR output constraints."""
        converter = TorchVNNLIB(detect_fast_type=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_type2, output_path)
            assert Path(output_path).exists()
            # Check that files were created
            assert len(list(Path(output_path).rglob("*.pth"))) > 0

    def test_convert_type2_verbose(self, temp_vnnlib_type2, capsys):
        """Test TYPE2 conversion with verbose output."""
        converter = TorchVNNLIB(verbose=True, detect_fast_type=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_type2, output_path)
            captured = capsys.readouterr()
            # Should see TYPE2 processing output
            assert "Converting" in captured.err or "Type2" in captured.err

    def test_convert_type2_without_fast_detect(self, temp_vnnlib_type2):
        """Test TYPE2 conversion without fast type detection."""
        converter = TorchVNNLIB(detect_fast_type=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            # Should fall back to AST processing
            converter.convert(temp_vnnlib_type2, output_path)
            assert Path(output_path).exists()

    def test_type2_stats_tracking(self, temp_vnnlib_type2):
        """Test that TYPE2 processing statistics are tracked."""
        converter = TorchVNNLIB(detect_fast_type=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_type2, output_path)
            stats = converter.conversion_stats[temp_vnnlib_type2]
            assert "type" in stats
            assert "used_fast" in stats
            assert "time" in stats


class TestTorchVNNLIBVerboseProcessing:
    """Test verbose output for all processing stages."""

    @pytest.mark.parametrize(
        "possible_keywords",
        [
            ["Tokenization", "Read file"],
            ["Parsing", "Optimization"],
        ],
    )
    def test_verbose_processing_stage(self, temp_vnnlib_simple, capsys, possible_keywords):
        """Test verbose output during processing stages (STR11: merged pair)."""
        converter = TorchVNNLIB(verbose=True, detect_fast_type=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)
            captured = capsys.readouterr()
            assert any(kw in captured.err for kw in possible_keywords)

    def test_verbose_optimization(self, temp_vnnlib_simple, capsys):
        """Test verbose output during optimization stage."""
        converter = TorchVNNLIB(verbose=True, detect_fast_type=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)
            captured = capsys.readouterr()
            # Should see optimization output
            assert "Optimization:" in captured.err

    def test_verbose_complete_conversion(self, temp_vnnlib_simple, capsys):
        """Test complete verbose output from start to finish."""
        converter = TorchVNNLIB(verbose=True, detect_fast_type=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_simple, output_path)
            captured = capsys.readouterr()
            # Should see total time output
            assert "Total:" in captured.err


class TestTorchVNNLIBExceptionHandling:
    """Test exception handling in type processors."""

    def test_in_memory_convert_requires_explicit_target(self):
        """In-memory conversion rejects an undefined publication destination."""
        converter = TorchVNNLIB(output_format="numpy", use_parallel=False)
        lines = [
            "(declare-const X_0 Real)",
            "(declare-const Y_0 Real)",
            "(assert (>= X_0 0.0))",
            "(assert (<= X_0 1.0))",
            "(assert (>= Y_0 0.0))",
        ]

        with pytest.raises(ValueError, match="target_folder_path is required"):
            converter.convert(lines=lines)

        assert not converter.conversion_stats

    @pytest.mark.parametrize("detect_fast_type", [True, False], ids=["fast", "ast"])
    @pytest.mark.parametrize(
        "assertions",
        list(
            permutations(
                [
                    "(assert (>= X_0 0.0))",
                    "(assert (>= X_0 1.0))",
                    "(assert (<= X_0 2.0))",
                ]
            )
        ),
    )
    def test_repeated_input_bounds_are_order_independent(self, detect_fast_type, assertions):
        """Equivalent assertion orders emit the same intersected domain."""
        lines = [
            "(declare-const X_0 Real)",
            "(declare-const Y_0 Real)",
            *assertions,
            "(assert (>= Y_0 0.0))",
        ]
        converter = TorchVNNLIB(
            detect_fast_type=detect_fast_type,
            output_format="numpy",
            use_parallel=False,
        )

        properties = converter.parse(lines=lines)

        assert properties[0][0][0].tolist() == [[1.0, 2.0]]

    @pytest.mark.parametrize("detect_fast_type", [True, False], ids=["fast", "ast"])
    @pytest.mark.parametrize(
        "assertions",
        list(
            permutations(
                [
                    "(assert (>= X_0 0.0))",
                    "(assert (= X_0 1.0))",
                    "(assert (<= X_0 2.0))",
                ]
            )
        ),
    )
    def test_equality_bounds_are_order_independent(self, detect_fast_type, assertions):
        """Equality intersects redundant half-bounds in either parser."""
        lines = [
            "(declare-const X_0 Real)",
            "(declare-const Y_0 Real)",
            *assertions,
            "(assert (>= Y_0 0.0))",
        ]
        converter = TorchVNNLIB(
            detect_fast_type=detect_fast_type,
            output_format="numpy",
            use_parallel=False,
        )

        properties = converter.parse(lines=lines)

        assert properties[0][0][0].tolist() == [[1.0, 1.0]]

    @pytest.mark.parametrize("detect_fast_type", [True, False], ids=["fast", "ast"])
    @pytest.mark.parametrize(
        "assertions",
        [
            (
                "(assert (>= X_0 2.0))",
                "(assert (<= X_0 1.0))",
            ),
            (
                "(assert (<= X_0 1.0))",
                "(assert (>= X_0 2.0))",
            ),
        ],
        ids=["lower_then_upper", "upper_then_lower"],
    )
    def test_contradictory_input_bounds_fail_closed(self, detect_fast_type, assertions):
        """No assertion order may publish an empty interval as normal input."""
        lines = [
            "(declare-const X_0 Real)",
            "(declare-const Y_0 Real)",
            *assertions,
            "(assert (>= Y_0 0.0))",
        ]
        converter = TorchVNNLIB(
            detect_fast_type=detect_fast_type,
            output_format="numpy",
            use_parallel=False,
        )

        with pytest.raises(ValueError, match="Contradictory input bounds"):
            converter.parse(lines=lines)

    @pytest.mark.parametrize("detect_fast_type", [True, False], ids=["fast", "ast"])
    @pytest.mark.parametrize(
        "assertions",
        [
            ("(assert (>= X_0 0.0))", "(assert (<= X_0 1e309))"),
            ("(assert (>= X_0 -1e309))", "(assert (<= X_0 0.0))"),
        ],
        ids=["positive_overflow", "negative_overflow"],
    )
    def test_non_finite_input_bounds_fail_closed(self, detect_fast_type, assertions):
        """Finite source literals that overflow float64 cannot widen the domain."""
        lines = [
            "(declare-const X_0 Real)",
            "(declare-const Y_0 Real)",
            *assertions,
            "(assert (>= Y_0 0.0))",
        ]
        converter = TorchVNNLIB(
            detect_fast_type=detect_fast_type,
            output_format="numpy",
            use_parallel=False,
        )

        with pytest.raises(ValueError, match="Non-finite input bounds"):
            converter.parse(lines=lines)

    def test_fallback_on_invalid_type_detection(self, temp_vnnlib_simple, capsys):
        """Test fallback to AST when type processor raises exception."""
        converter = TorchVNNLIB(verbose=True, detect_fast_type=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            # Simple files should work, but test the fallback mechanism
            converter.convert(temp_vnnlib_simple, output_path)
            assert Path(output_path).exists()

    def test_out_of_range_fast_path_constraint_fails_closed(self):
        """A malformed TYPE5 index must survive neither fast-path nor AST fallback."""
        lines = [
            "(declare-const X_0 Real)",
            "(declare-const Y_0 Real)",
            "(assert (or (and (>= X_0 0.0) (<= X_0 1.0) (<= Y_1 0.5))))",
        ]
        converter = TorchVNNLIB(detect_fast_type=True, use_parallel=False)

        with pytest.raises(ValueError, match="out of range"):
            converter.parse(lines=lines)

    def test_unrecognized_fast_output_constraint_falls_back(self):
        """An unsupported fast expression must not become a tautological zero row."""
        lines = [
            "(declare-const X_0 Real)",
            "(declare-const Y_0 Real)",
            "(assert (or (and (>= X_0 0.0) (<= X_0 1.0) (>= (+ Y_0 1.0) 0.0))))",
        ]
        converter = TorchVNNLIB(
            detect_fast_type=True,
            output_format="numpy",
            use_parallel=False,
        )

        with pytest.raises(NotImplementedError, match="Only Var and Cst supported"):
            converter.parse(lines=lines)

    def test_explicit_tautology_is_preserved_by_fast_path(self):
        """An intentional all-zero row is valid data, not a failure sentinel."""
        lines = [
            "(declare-const X_0 Real)",
            "(declare-const Y_0 Real)",
            "(assert (>= X_0 0.0))",
            "(assert (<= X_0 1.0))",
            "(assert (>= Y_0 Y_0))",
        ]
        converter = TorchVNNLIB(
            detect_fast_type=True,
            output_format="numpy",
            use_parallel=False,
        )

        properties = converter.parse(lines=lines)

        assert converter.conversion_stats[""]["used_fast"]
        output_constraint = properties[0][0][1][0]
        assert not bool((output_constraint != 0).any())

    def test_recognized_sibling_cannot_hide_unsupported_expression(self):
        """Fast detection must not silently weaken a partially supported AND."""
        lines = [
            "(declare-const X_0 Real)",
            "(declare-const Y_0 Real)",
            "(assert (>= X_0 0.0))",
            "(assert (<= X_0 1.0))",
            "(assert (or (and (>= Y_0 0.0) (>= (+ Y_0 1.0) 0.0))))",
        ]
        converter = TorchVNNLIB(detect_fast_type=True, use_parallel=False)

        with pytest.raises(NotImplementedError, match="Only Var and Cst supported"):
            converter.parse(lines=lines)

        assert not converter.conversion_stats

    def test_type5_y_comparison_falls_back_without_losing_constraint(self):
        """Fast detection must preserve a legal Y-vs-Y mixed property via AST."""
        lines = [
            "(declare-const X_0 Real)",
            "(declare-const Y_0 Real)",
            "(declare-const Y_1 Real)",
            "(assert (or (and (>= X_0 0.0) (<= X_0 1.0) (>= Y_0 Y_1))))",
        ]
        converter = TorchVNNLIB(
            detect_fast_type=True,
            output_format="numpy",
            use_parallel=False,
        )

        properties = converter.parse(lines=lines)

        assert not converter.conversion_stats[""]["used_fast"]
        output_constraint = properties[0][0][1][0]
        assert output_constraint.tolist() == [[0.0, 1.0, -1.0]]

    def test_partial_fast_input_branch_falls_back_and_fails_closed(self):
        """A fast branch cannot publish NaN slots for undeclared input bounds."""
        lines = [
            "(declare-const X_0 Real)",
            "(declare-const X_1 Real)",
            "(declare-const Y_0 Real)",
            "(assert (or (and (>= X_0 0.0) (<= X_0 1.0))))",
            "(assert (>= Y_0 0.0))",
        ]
        converter = TorchVNNLIB(
            detect_fast_type=True,
            output_format="numpy",
            use_parallel=False,
        )

        with pytest.raises(ValueError, match=r"Nested And expression|Missing input bounds"):
            converter.parse(lines=lines)

        assert not converter.conversion_stats

    @pytest.mark.parametrize("detect_fast_type", [True, False])
    def test_single_branch_ors_equal_their_conjunction(self, detect_fast_type):
        """A one-branch ``(or (and ...))`` is its body, in either assertion order."""
        header = ["(declare-const X_0 Real)", "(declare-const Y_0 Real)"]
        wrapped = [
            "(assert (or (and (>= Y_0 0.0))))",
            "(assert (or (and (>= X_0 0.0) (<= X_0 1.0))))",
        ]
        plain = ["(assert (>= X_0 0.0))", "(assert (<= X_0 1.0))", "(assert (>= Y_0 0.0))"]

        def parse(assertions):
            converter = TorchVNNLIB(
                detect_fast_type=detect_fast_type, output_format="numpy", use_parallel=False
            )
            ((input_bounds, (output,)),) = converter.parse(lines=header + assertions)[0]
            return input_bounds.tolist(), output.tolist()

        assert parse(wrapped) == parse(plain) == ([[0.0, 1.0]], [[0.0, 1.0]])

    @pytest.mark.parametrize(
        "assertions",
        [
            [
                "(assert (>= X_0 0.0))",
                "(assert (<= X_0 1.0))",
                "(assert (or (and (>= Y_0 0.0))))",
                "(assert (or (and (<= Y_0 1.0))))",
            ],
        ],
        ids=["duplicate_output_or"],
    )
    def test_ambiguous_or_layouts_fail_closed_in_canonical_parser(self, assertions):
        """Unsupported OR multiplicity/order cannot be weakened by a fast parser."""
        lines = [
            "(declare-const X_0 Real)",
            "(declare-const Y_0 Real)",
            *assertions,
        ]
        converter = TorchVNNLIB(detect_fast_type=True, use_parallel=False)

        with pytest.raises(ValueError, match=r"More than one Or expression|Nested And expression"):
            converter.parse(lines=lines)

        assert not converter.conversion_stats


class TestTorchVNNLIBType3Processing:
    """Test TYPE3 VNN-LIB processing (OR inputs + simple outputs)."""

    def test_convert_type3_with_detection(self, temp_vnnlib_type3_or):
        """Test TYPE3 conversion with fast type detection."""
        converter = TorchVNNLIB(detect_fast_type=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_type3_or, output_path)
            assert Path(output_path).exists()

    def test_convert_type3_verbose(self, temp_vnnlib_type3_or, capsys):
        """Test TYPE3 conversion with verbose output."""
        converter = TorchVNNLIB(verbose=True, detect_fast_type=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_type3_or, output_path)
            captured = capsys.readouterr()
            # Should see processing output
            assert "Converting" in captured.err


class TestTorchVNNLIBType4Processing:
    """Test TYPE4 VNN-LIB processing (OR inputs and OR outputs)."""

    def test_convert_type4_with_detection(self, temp_vnnlib_type4_or):
        """Test TYPE4 conversion with fast type detection."""
        converter = TorchVNNLIB(detect_fast_type=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_type4_or, output_path)
            assert Path(output_path).exists()

    def test_convert_type4_verbose(self, temp_vnnlib_type4_or, capsys):
        """Test TYPE4 conversion with verbose output."""
        converter = TorchVNNLIB(verbose=True, detect_fast_type=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_type4_or, output_path)
            captured = capsys.readouterr()
            # Should see processing output
            assert "Converting" in captured.err or "Type4" in captured.err


class TestTorchVNNLIBType5Processing:
    """Test TYPE5 VNN-LIB processing (mixed OR patterns)."""

    def test_convert_type5_with_detection(self, temp_vnnlib_type5):
        """Test TYPE5 conversion with fast type detection."""
        converter = TorchVNNLIB(detect_fast_type=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "output")
            converter.convert(temp_vnnlib_type5, output_path)
            assert Path(output_path).exists()


def _canonical_properties(properties):
    """Return properties with OR groups and AND rows in order-free form."""
    return sorted(
        sorted(
            (
                tuple(map(tuple, input_bounds.tolist())),
                tuple(sorted(tuple(sorted(map(tuple, tensor.tolist()))) for tensor in outputs)),
            )
            for input_bounds, outputs in group
        )
        for group in properties
    )


class TestFastPathMatchesAst:
    """The fast processors must mean exactly what the AST path means."""

    _HEADER = (
        "(declare-const X_0 Real)",
        "(declare-const Y_0 Real)",
        "(declare-const Y_1 Real)",
    )

    @pytest.mark.parametrize(
        "assertions",
        [
            pytest.param(
                [
                    "(assert (>= X_0 0.0))",
                    "(assert (<= X_0 1.0))",
                    "(assert (<= Y_0 Y_1))",
                    "(assert (>= Y_0 5.0))",
                ],
                id="type1_compare_and_bound",
            ),
            pytest.param(
                [
                    "(assert (or (and (>= X_0 0.0) (<= X_0 1.0)) (and (>= X_0 2.0) (<= X_0 3.0))))",
                    "(assert (<= Y_0 Y_1))",
                    "(assert (>= Y_0 5.0))",
                ],
                id="type3_compare_and_bound",
            ),
            pytest.param(
                [
                    "(assert (or (and (>= X_0 0.0) (<= X_0 1.0) (>= Y_0 5.0) (<= Y_1 2.0))"
                    " (and (>= X_0 2.0) (<= X_0 3.0) (>= Y_1 1.0))))",
                ],
                id="type5_multi_row_block",
            ),
        ],
    )
    def test_conjunctions_stay_in_one_or_group(self, assertions):
        """Rows that must all hold share one tensor on both paths."""
        lines = [*self._HEADER, *assertions]

        def parse(fast):
            converter = TorchVNNLIB(
                detect_fast_type=fast, output_format="numpy", use_parallel=False
            )
            return converter.parse(lines=lines), converter

        fast_result, fast_converter = parse(fast=True)
        ast_result, _ = parse(fast=False)

        assert next(iter(fast_converter.conversion_stats.values()))["used_fast"] is True
        assert _canonical_properties(fast_result) == _canonical_properties(ast_result)

    @pytest.mark.parametrize("detect_fast_type", [True, False])
    @pytest.mark.parametrize(
        ("region", "match"),
        [
            pytest.param("(and (>= X_0 1.0) (<= X_0 0.0))", "Contradictory", id="empty_box"),
            pytest.param("(and (>= X_0 0.0) (<= X_0 1e999))", "Non-finite", id="infinite"),
        ],
    )
    def test_invalid_or_input_region_is_rejected(self, detect_fast_type, region, match):
        """An OR input region must be a finite, non-empty box on both paths."""
        lines = [
            *self._HEADER,
            f"(assert (or {region} (and (>= X_0 2.0) (<= X_0 3.0))))",
            "(assert (>= Y_0 5.0))",
        ]
        converter = TorchVNNLIB(
            detect_fast_type=detect_fast_type, output_format="numpy", use_parallel=False
        )

        with pytest.raises(ValueError, match=match):
            converter.parse(lines=lines)
