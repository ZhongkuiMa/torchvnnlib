"""Differential tests for the bounded VNN-LIB 2.0 streaming grammar."""

import gzip
from dataclasses import replace

import pytest

import torchvnnlib._v2 as v2_module
from torchvnnlib import TorchVNNLIB, VNNLibComparator, VNNLibParseBackend, VNNLibVersion
from torchvnnlib._v2_stream import try_parse_canonical_query

CANONICAL_QUERY = """; canonical NN4Sys-style query
(vnnlib-version <2.0>)
(declare-network f
  (declare-input X float32 [2])
  (declare-output Y float32 [1]))
(assert (or
  (and (<= 0.0 X[0]) (<= X[0] 1.0) (>= X[1] 0.0) (< Y[0] 0.5))
  (and (>= X[0] 1.0) (<= X[1] 1.0) (> -0.25 Y[0]))))
"""


MULTI_INPUT = """(vnnlib-version <2.0>)
(declare-network f
  (declare-input X real [1,2])
  (declare-input Z float32 [1])
  (declare-output Y real [1]))
"""
GLOBAL_BOX = """(assert (and (>= X[0,1] -0.0) (<= X[0,1] 0.12345678901234567890)))
; Repeated coordinates remain separate assertions.
(assert (and (>= Z[0] -1.25) (<= Z[0] 0.0)))
(assert (and (>= X[0,1] 0.00) (<= X[0,1] 0.250)))
(assert (> Y[0] 0.5))
"""


@pytest.mark.parametrize(
    "assertions",
    [
        GLOBAL_BOX,
        """(assert (or
  (and (>= X[0,0] -1.0) (<= X[0,0] 0.0) (> Z[0] -0.5) (<= Y[0] 0.5))
  (and (>= Y[0] 0.1) (<= Y[0] 0.9) (>= X[0,0] 0.0) (<= X[0,0] 1.00))))
""",
    ],
    ids=["global", "branch"],
)
def test_paired_bounds_preserve_domains_literals_and_outputs(tmp_path, assertions):
    text = MULTI_INPUT + assertions
    source = tmp_path / "intervals.vnnlib.gz"
    source.write_bytes(gzip.compress(text.encode()))

    streamed = TorchVNNLIB.parse_query(source)
    official = TorchVNNLIB.parse_query(lines=text.splitlines(keepends=True))

    assert streamed.parse_backend is VNNLibParseBackend.CANONICAL_STREAM
    assert replace(streamed, parse_backend=VNNLibParseBackend.OFFICIAL_AST) == official


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("X[0,1]", "X[0,2]"),
        ("X[0,1]", "X[0]"),
        ("Z[0]", "W[0]"),
        ("Z[0]", "Y[0]"),
        ("-1.25", "-1.25e0"),
        ("(<= X[0,1]", "(<= X[0,0]"),
        ("(assert (> Y[0] 0.5))", "(assert (> Y[0] 0.5)) (assert (< Y[0] 1.0))"),
    ],
)
def test_incomplete_or_ambiguous_global_box_defers_to_official_parser(tmp_path, before, after):
    source = tmp_path / "outside.vnnlib"
    source.write_text(MULTI_INPUT + GLOBAL_BOX.replace(before, after), encoding="utf-8")

    assert try_parse_canonical_query(source) is None


def test_streamed_query_matches_official_owned_ir(tmp_path):
    source = tmp_path / "canonical.vnnlib"
    source.write_text(CANONICAL_QUERY, encoding="utf-8")

    streamed = TorchVNNLIB.parse_query(source)
    official = TorchVNNLIB.parse_query(lines=CANONICAL_QUERY.splitlines(keepends=True))

    assert streamed.parse_backend is VNNLibParseBackend.CANONICAL_STREAM
    assert official.parse_backend is VNNLibParseBackend.OFFICIAL_AST
    assert replace(streamed, parse_backend=VNNLibParseBackend.OFFICIAL_AST) == official
    assert streamed.branch_input_domains[0].bound_at(0).comparator is VNNLibComparator.GE


@pytest.mark.parametrize(
    ("dtype", "input_constraint", "output_constraint"),
    [
        ("float32", "(<= X[0,1] 1.2500)", "(!= Y[0] -0.0)"),
        ("real", "(> -2.500 X[1,0])", "(== 3.000 Y[0])"),
        ("float32", "(== X[1,1] 0.125)", "(< Y[0] 4.500)"),
        ("real", "(>= X[0,0] -0.000)", "(<= 1.000 Y[0])"),
    ],
)
def test_streamed_comparison_boundaries_match_official_owned_ir(
    tmp_path,
    dtype,
    input_constraint,
    output_constraint,
):
    text = f"""(vnnlib-version <2.0>)
(declare-network f
  (declare-input X {dtype} [2,2])
  (declare-output Y {dtype} [1]))
(assert (or (and {input_constraint} {output_constraint})))
"""
    source = tmp_path / "comparison.vnnlib"
    source.write_text(text, encoding="utf-8")

    streamed = TorchVNNLIB.parse_query(source)
    official = TorchVNNLIB.parse_query(lines=text.splitlines(keepends=True))

    assert streamed.parse_backend is VNNLibParseBackend.CANONICAL_STREAM
    assert replace(streamed, parse_backend=VNNLibParseBackend.OFFICIAL_AST) == official


def test_streaming_path_does_not_call_official_parser(tmp_path, monkeypatch):
    source = tmp_path / "canonical.vnnlib"
    source.write_text(CANONICAL_QUERY, encoding="utf-8")

    def fail_official_parser(path):
        raise AssertionError(f"official parser unexpectedly called for {path}")

    monkeypatch.setattr(v2_module.vnnlib, "parse_query_file", fail_official_parser)

    assert TorchVNNLIB.parse_query(source).parse_backend is VNNLibParseBackend.CANONICAL_STREAM


def test_streaming_path_reads_gzip_without_materializing_source(tmp_path, monkeypatch):
    source = tmp_path / "canonical.vnnlib.gz"
    with gzip.open(source, mode="wt", encoding="utf-8") as stream:
        stream.write(CANONICAL_QUERY)

    monkeypatch.setattr(
        v2_module.vnnlib,
        "parse_query_string",
        lambda text: pytest.fail("official string parser unexpectedly called"),
    )

    assert TorchVNNLIB.parse_query(source).parse_backend is VNNLibParseBackend.CANONICAL_STREAM


def test_noncanonical_file_falls_back_to_official_parser(tmp_path, monkeypatch):
    source = tmp_path / "general.vnnlib"
    source.write_text(
        """(vnnlib-version <2.0>)
(declare-network f
  (declare-input X float32 [1])
  (declare-output Y float32 [1]))
(assert (>= X[0] 0.0))
(assert (<= Y[0] 1.0))
""",
        encoding="utf-8",
    )
    original = v2_module.vnnlib.parse_query_file
    calls = 0

    def counted_parser(path):
        nonlocal calls
        calls += 1
        return original(path)

    monkeypatch.setattr(v2_module.vnnlib, "parse_query_file", counted_parser)

    query = TorchVNNLIB.parse_query(source)

    assert calls == 1
    assert query.parse_backend is VNNLibParseBackend.OFFICIAL_AST


def test_input_not_equal_falls_back_without_losing_query_semantics(tmp_path):
    text = CANONICAL_QUERY.replace("(<= 0.0 X[0])", "(!= X[0] 0.0)", 1)
    source = tmp_path / "input_not_equal.vnnlib"
    source.write_text(text, encoding="utf-8")

    query = TorchVNNLIB.parse_query(source)
    official = TorchVNNLIB.parse_query(lines=text.splitlines(keepends=True))

    assert query.parse_backend is VNNLibParseBackend.OFFICIAL_AST
    assert query == official


@pytest.mark.parametrize(
    "replacement",
    [
        ("X[0]", "UNKNOWN[0]"),
        ("X[0]", "X[2]"),
        ("0.0", "0"),
        ("0.0", "0.0e0"),
        ("(< Y[0] 0.5)", "(+ Y[0] 0.5)"),
        (")\n", ")\n(assert (<= Y[0] 1.0))\n"),
    ],
)
def test_streaming_recognizer_rejects_noncanonical_structure(tmp_path, replacement):
    source = tmp_path / "noncanonical.vnnlib"
    old, new = replacement
    source.write_text(CANONICAL_QUERY.replace(old, new, 1), encoding="utf-8")

    assert try_parse_canonical_query(source) is None


_ARABIC_INDIC = {digit: chr(0x0660 + digit) for digit in range(10)}


@pytest.mark.parametrize(
    "replacements",
    [
        pytest.param([("X[0])", f"X[{_ARABIC_INDIC[1]}])")], id="arabic_indic_index"),
        pytest.param([("[2]", f"[{_ARABIC_INDIC[2]}]")], id="arabic_indic_shape"),
        pytest.param([("<= 0.0 X", f"<= {_ARABIC_INDIC[0]}.0 X")], id="arabic_indic_number"),
        pytest.param([("<2.0>", "< 2.0 >")], id="spaced_version"),
        pytest.param([("network f", "network and")], id="keyword_network"),
        pytest.param([("X", "_X")], id="underscore_symbol"),
        pytest.param([("Y", "Y.1-a")], id="dotted_symbol"),
        pytest.param([("X", "or")], id="keyword_symbol"),
        pytest.param([("[2]", "[]"), ("X[0]", "X[]"), ("X[1]", "X[]")], id="scalar_shape"),
    ],
)
def test_streaming_recognizer_defers_outside_official_identifier_grammar(tmp_path, replacements):
    """Inputs the official grammar may reject are never accepted by the fast path."""
    text = CANONICAL_QUERY
    for old, new in replacements:
        text = text.replace(old, new)
    source = tmp_path / "query.vnnlib"
    source.write_text(text, encoding="utf-8")

    assert try_parse_canonical_query(source) is None


@pytest.mark.parametrize(
    "header",
    ["(vnnlib-version < 2.0 >)", "(vnnlib-version <2.0 >)", "(vnnlib-version < 2.0>)"],
)
def test_version_declaration_rejects_spaced_brackets(header):
    """The version is the single token <major.minor>, as in the official grammar."""
    with pytest.raises(ValueError, match="Malformed"):
        TorchVNNLIB.detect_version(lines=[header, "(declare-network f)"])


@pytest.mark.parametrize("suffix", ["", ".gz"])
def test_version_detection_skips_long_leading_comments(tmp_path, suffix):
    """A comment block longer than the prefix bound cannot hide the declaration."""
    text = ("; " + "x" * 78 + "\n") * 1000 + CANONICAL_QUERY
    source = tmp_path / f"long_comment.vnnlib{suffix}"
    if suffix:
        with gzip.open(source, "wt", encoding="utf-8") as stream:
            stream.write(text)
    else:
        source.write_text(text, encoding="utf-8")

    assert TorchVNNLIB.detect_version(source) == VNNLibVersion(2, 0)
    query = TorchVNNLIB.parse_query(source)
    assert query.parse_backend is VNNLibParseBackend.CANONICAL_STREAM
