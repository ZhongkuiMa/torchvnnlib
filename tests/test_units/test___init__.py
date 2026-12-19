"""Public package facade contracts."""

__docformat__ = "restructuredtext"

import subprocess
import sys

import torchvnnlib


def test_public_api_is_exact() -> None:
    """Keep the supported root facade explicit and deterministic."""
    assert torchvnnlib.__all__ == [
        "TensorProperties",
        "TensorProperty",
        "TorchVNNLIB",
        "VNNLibAdd",
        "VNNLibBranch",
        "VNNLibCapabilities",
        "VNNLibComparator",
        "VNNLibConstant",
        "VNNLibConstraint",
        "VNNLibExpression",
        "VNNLibFlatInputBound",
        "VNNLibInputBound",
        "VNNLibInputDomain",
        "VNNLibMultiply",
        "VNNLibNegate",
        "VNNLibNetwork",
        "VNNLibParseBackend",
        "VNNLibQuery",
        "VNNLibQueryCodecError",
        "VNNLibSubtract",
        "VNNLibTensor",
        "VNNLibTensorKind",
        "VNNLibVariable",
        "VNNLibVersion",
        "__version__",
        "detect_version",
        "dump_query",
        "load_query",
        "parse_query",
        "parse_query_isolated",
    ]


def test_query_only_import_does_not_load_torch() -> None:
    """Keep the base package usable without importing the optional backend."""
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            "import sys; import torchvnnlib; assert 'torch' not in sys.modules",
        ],
        check=True,
    )
