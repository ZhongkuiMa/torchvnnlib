import errno
import json
import multiprocessing

import pytest

import torchvnnlib._isolated as isolated_module
import torchvnnlib._query_codec as codec
from torchvnnlib import (
    TorchVNNLIB,
    VNNLibParseBackend,
    VNNLibQueryCodecError,
    dump_query,
    load_query,
)

QUERY = """(vnnlib-version <2.0>)
(declare-network f
  (declare-input X float32 [1])
  (declare-output Y float32 [1]))
(assert (>= X[0] -0.2500))
(assert (< Y[0] 1.500))
"""

MIXED_QUERY = """(vnnlib-version <2.0>)
(declare-network f
  (declare-input X float32 [1])
  (declare-output Y float32 [1]))
(assert (or
  (and (>= X[0] -0.2500) (< Y[0] 1.500))
  (and (<= X[0] 0.7500) (> Y[0] 2.500))))
"""


def test_query_codec_round_trip_preserves_owned_ir(tmp_path):
    query = TorchVNNLIB.parse_query(lines=QUERY.splitlines(keepends=True))
    path = tmp_path / "query.json"

    dump_query(query, path, source_sha256="abc")

    assert load_query(path, expected_source_sha256="abc") == query
    assert load_query(path).parse_backend is VNNLibParseBackend.OFFICIAL_AST


def test_failed_query_write_keeps_the_previous_document_and_no_partial_file(tmp_path, monkeypatch):
    query = TorchVNNLIB.parse_query(lines=QUERY.splitlines(keepends=True))
    path = tmp_path / "query.json"
    dump_query(query, path, source_sha256="old")
    original = path.read_bytes()

    def no_space(_fd):
        raise OSError(errno.ENOSPC, "full volume")

    monkeypatch.setattr(codec.os, "fsync", no_space)
    with pytest.raises(OSError, match="full volume"):
        dump_query(query, path, source_sha256="new")

    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == original
    assert load_query(path, expected_source_sha256="old") == query


def test_query_codec_round_trip_preserves_branch_input_domains(tmp_path):
    query = TorchVNNLIB.parse_query(lines=MIXED_QUERY.splitlines(keepends=True))
    path = tmp_path / "query.json"

    dump_query(query, path, source_sha256="abc")
    restored = load_query(path, expected_source_sha256="abc")

    assert restored == query
    assert restored.branch_input_domains[0].bound_at(0).lexeme == "-0.2500"
    assert restored.branch_input_domains[1].bound_at(0).lexeme == "0.7500"


def test_query_codec_rejects_source_and_payload_corruption(tmp_path):
    query = TorchVNNLIB.parse_query(lines=QUERY.splitlines(keepends=True))
    path = tmp_path / "query.json"
    dump_query(query, path, source_sha256="abc")

    with pytest.raises(VNNLibQueryCodecError, match="source digest"):
        load_query(path, expected_source_sha256="def")

    document = json.loads(path.read_text(encoding="utf-8"))
    document["payload"]["input_domain"]["lexemes"] = "YmFk"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(VNNLibQueryCodecError, match="checksum"):
        load_query(path, expected_source_sha256="abc")


def test_query_codec_rejects_streaming_abi_mismatch(tmp_path):
    query = TorchVNNLIB.parse_query(lines=QUERY.splitlines(keepends=True))
    path = tmp_path / "query.json"
    dump_query(query, path, source_sha256="abc")
    document = json.loads(path.read_text(encoding="utf-8"))
    document["streaming_abi"] += 1
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(VNNLibQueryCodecError, match="streaming parser ABI"):
        load_query(path, expected_source_sha256="abc")


def test_isolated_parser_recovers_from_corrupt_cache(tmp_path):
    source = tmp_path / "property.vnnlib"
    cache = tmp_path / "cache" / "property.json"
    source.write_text(QUERY, encoding="utf-8")
    cache.parent.mkdir()
    cache.write_text("not-json", encoding="utf-8")

    query = TorchVNNLIB.parse_query_isolated(source, cache_path=cache)

    assert query.global_input_domain.bound_at(0).lexeme == "-0.2500"
    assert load_query(cache) == query


def test_isolated_parser_derives_cache_entry_from_source_digest(tmp_path):
    source = tmp_path / "property.vnnlib"
    cache_dir = tmp_path / "cache"
    source.write_text(QUERY, encoding="utf-8")

    query = TorchVNNLIB.parse_query_isolated(source, cache_dir=cache_dir)

    entries = tuple(cache_dir.glob("*.json"))
    assert len(entries) == 1
    assert load_query(entries[0]) == query


def test_isolated_parser_rejects_ambiguous_cache_location(tmp_path):
    source = tmp_path / "property.vnnlib"
    source.write_text(QUERY, encoding="utf-8")

    with pytest.raises(ValueError, match="mutually exclusive"):
        TorchVNNLIB.parse_query_isolated(
            source,
            cache_path=tmp_path / "query.json",
            cache_dir=tmp_path / "cache",
        )


def test_isolated_parser_rejects_lexical_source_cache_alias(tmp_path, monkeypatch):
    """A normalized cache alias cannot replace the source with JSON."""
    source = tmp_path / "property.vnnlib"
    source.write_text(QUERY, encoding="utf-8")
    source_bytes = source.read_bytes()
    cache_alias = tmp_path / "missing" / ".." / source.name
    monkeypatch.setattr(
        isolated_module.multiprocessing,
        "get_context",
        lambda _mode: pytest.fail("alias must be rejected before worker creation"),
    )

    with pytest.raises(ValueError, match="must not alias"):
        TorchVNNLIB.parse_query_isolated(source, cache_path=cache_alias)

    assert source.read_bytes() == source_bytes


def test_isolated_parser_rejects_hard_link_source_cache_alias(tmp_path, monkeypatch):
    """An inode-level cache alias cannot replace the source with JSON."""
    source = tmp_path / "property.vnnlib"
    cache_alias = tmp_path / "property-cache.json"
    source.write_text(QUERY, encoding="utf-8")
    source_bytes = source.read_bytes()
    cache_alias.hardlink_to(source)
    monkeypatch.setattr(
        isolated_module.multiprocessing,
        "get_context",
        lambda _mode: pytest.fail("alias must be rejected before worker creation"),
    )

    with pytest.raises(ValueError, match="must not alias"):
        TorchVNNLIB.parse_query_isolated(source, cache_path=cache_alias)

    assert source.read_bytes() == source_bytes


def test_isolated_parser_rejects_nonpositive_timeout(tmp_path):
    source = tmp_path / "property.vnnlib"
    source.write_text(QUERY, encoding="utf-8")

    with pytest.raises(ValueError, match="must be positive"):
        TorchVNNLIB.parse_query_isolated(source, timeout_seconds=0)


def test_isolated_parser_terminates_timed_out_worker(tmp_path, monkeypatch):
    source = tmp_path / "property.vnnlib"
    source.write_text(QUERY, encoding="utf-8")

    class Process:
        sentinel = object()
        exitcode = None
        terminated = False

        def start(self):
            pass

        def terminate(self):
            self.terminated = True
            self.exitcode = -15

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return self.exitcode is None

        def kill(self):
            self.exitcode = -9

    process = Process()

    class Context:
        @staticmethod
        def Pipe(duplex):  # noqa: N802 - mirror multiprocessing context API
            return multiprocessing.Pipe(duplex=duplex)

        @staticmethod
        def Process(*, target, args):  # noqa: N802 - mirror multiprocessing context API
            return process

    monkeypatch.setattr(isolated_module.multiprocessing, "get_context", lambda _mode: Context())
    monkeypatch.setattr(isolated_module, "wait", lambda _objects, timeout: [])

    with pytest.raises(TimeoutError, match=r"exceeded 0\.01 seconds"):
        TorchVNNLIB.parse_query_isolated(source, timeout_seconds=0.01)

    assert process.terminated


def test_isolated_parser_does_not_hash_source_without_cache(tmp_path, monkeypatch):
    """No-cache isolation avoids an unnecessary full parent-process read."""
    source = tmp_path / "property.vnnlib"
    source.write_text(QUERY, encoding="utf-8")

    def fail_snapshot(_path):
        raise AssertionError("source snapshot should not be read")

    monkeypatch.setattr(isolated_module, "_read_source_snapshot", fail_snapshot)

    query = TorchVNNLIB.parse_query_isolated(source)

    assert query.global_input_domain.bound_at(0).lexeme == "-0.2500"


def test_isolated_parser_cache_uses_the_hashed_source_snapshot(tmp_path, monkeypatch):
    """A source rewrite after hashing cannot change the parsed cache generation."""
    source = tmp_path / "property.vnnlib"
    cache = tmp_path / "cache.json"
    source.write_text(QUERY, encoding="utf-8")

    class Process:
        sentinel = object()
        exitcode = None

        def __init__(self, target, args):
            self.target = target
            self.args = args

        def start(self):
            source.write_text(MIXED_QUERY, encoding="utf-8")
            self.target(*self.args)
            self.exitcode = 0

        def join(self, timeout=None):
            pass

        def is_alive(self):
            return False

    process_holder = {}

    class Context:
        @staticmethod
        def Pipe(duplex):  # noqa: N802 - mirror multiprocessing context API
            return multiprocessing.Pipe(duplex=duplex)

        @staticmethod
        def Process(*, target, args):  # noqa: N802 - mirror multiprocessing context API
            process = Process(target, args)
            process_holder["process"] = process
            return process

    monkeypatch.setattr(isolated_module.multiprocessing, "get_context", lambda _mode: Context())
    monkeypatch.setattr(
        isolated_module,
        "wait",
        lambda _objects, timeout: [process_holder["process"].sentinel],
    )

    query = TorchVNNLIB.parse_query_isolated(source, cache_path=cache)

    assert query.global_input_domain.bound_at(0).lexeme == "-0.2500"
    assert load_query(cache) == query


def test_isolated_worker_reports_write_failures_without_error_file(monkeypatch):
    query = TorchVNNLIB.parse_query(lines=QUERY.splitlines(keepends=True))
    messages = []
    closed = False

    class Connection:
        def send(self, message):
            messages.append(message)

        def close(self):
            nonlocal closed
            closed = True

    monkeypatch.setattr(isolated_module, "parse_query", lambda source: query)

    def fail_dump(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(isolated_module, "dump_query", fail_dump)

    with pytest.raises(OSError, match="No space left"):
        isolated_module._worker(  # noqa: SLF001 - exercise the child error channel directly
            "source", "output", "digest", Connection()
        )

    assert "No space left on device" in messages[0]
    assert closed


def test_isolated_worker_eof_is_reported_as_missing_detail():
    """A closed worker pipe cannot leak EOFError from the parent API."""

    class Connection:
        @staticmethod
        def recv():
            raise EOFError

    assert isolated_module._receive_worker_error(Connection()) is None  # noqa: SLF001
