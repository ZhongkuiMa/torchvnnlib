# TorchVNNLIB

[![Build Status](https://github.com/ZhongkuiMa/torchvnnlib/actions/workflows/unit-tests.yml/badge.svg)](https://github.com/ZhongkuiMa/torchvnnlib/actions/workflows/unit-tests.yml)

Parse VNN-LIB verification properties into package-owned values. The legacy
VNN-LIB 1.0 API produces ordered PyTorch tensors or NumPy arrays; the 2.0 API
produces an immutable typed query representation with the official parser as
the general-language authority.

## Installation

```bash
git clone https://github.com/ZhongkuiMa/torchvnnlib.git
cd torchvnnlib
pip install -e ".[dev,torch]"
```

Requirements: Python 3.11+, numpy. Optional: torch (install with `pip install -e ".[torch]"`).

## Quick Start

```python
from torchvnnlib import TorchVNNLIB
import torch

converter = TorchVNNLIB(output_format="torch", detect_fast_type=True)
properties = converter.parse("property.vnnlib")
input_bounds, output_constraints = properties[0][0]
print(input_bounds.shape)          # (n_inputs, 2)
print(len(output_constraints))     # inequality tensors
```

Use `converter.parse("property.vnnlib", exact=True)` when the original decimal
bounds or cancellations in a linear row matter. This call uses the canonical
AST and returns NumPy object arrays of integers and `Fraction` values in the
same layout. The default tensor API and `convert()` keep their floating-point
behavior. Exact parsing rejects nonfinite values and limits literal length
and negative decimal exponents to bound the size of intermediate integers.

VNN-LIB 2.0 uses a separate API because named networks, shaped tensors, and
general query expressions cannot be represented by the legacy tensor tuple:

```python
from torchvnnlib import detect_version, parse_query

version = detect_version("query.vnnlib.gz")
query = parse_query("query.vnnlib.gz")
print(version, query.networks, query.branches, query.capabilities)
print(query.parse_backend)  # official-ast or canonical-stream
```

`parse_query()` accepts plain or gzip-compressed input and returns only frozen
TorchVNNLIB dataclasses; objects from the upstream `vnnlib` parser are not
exposed. A version declaration must be the first non-comment statement;
malformed or late declarations are rejected. Query execution and network
binding belong to the consuming verifier.

The streaming parser handles two file layouts for one network with one or
more inputs and one output tensor. An OR of conjunctions keeps input bounds
local to each branch. Separate assertions of paired closed input bounds
followed by a scalar output comparison use a shared input domain. Both
layouts preserve the original decimal literals and tensor indices. Other
syntax falls back to the official parser. In-memory `lines=` input always
uses the official parser for differential checks.

For NumPy output, use `output_format="numpy"` and `numpy.load(..., allow_pickle=True)`.

## API

```python
TorchVNNLIB(
    verbose=False,          # print timing info
    use_parallel=False,     # multi-threaded conversion
    detect_fast_type=True,  # use optimized type-specific processors
    output_format="torch",  # "torch" (.pth) or "numpy" (.npz)
)

converter.convert(
    vnnlib_path,              # path to .vnnlib file
    target_folder_path=None,  # output directory (default: vnnlib stem)
    overwrite=False,          # explicitly replace an existing snapshot
)
```

`parse()` is the canonical API and preserves source order without filesystem
round trips. `convert()` delegates to `parse()` and writes the same tensors
when persistent artifacts are required. Conversion publishes a complete
directory snapshot: an existing target raises `FileExistsError` unless
`overwrite=True`, in which case a failed Python-level publish restores the
previous snapshot. Output directories are never merged.

Each output file contains two keys:

| Key | Shape | Description |
|-----|-------|-------------|
| `"input"` | `(n_inputs, 2)` | Per-variable `[lower, upper]` bounds |
| `"output"` | list of `(n_constraints, 1+n_vars)` | Linear inequalities: `b + Ax >= 0` |

OR-disjunctions produce one subdirectory per group.

## Type Detection

With `detect_fast_type=True`, legacy input is first parsed completely and every
child is checked against the five fast bound/disjunction grammars. Supported
trees use optimized tensor lowering; any unsupported child sends the complete
property through the canonical AST path. Set it to `False` to force canonical
AST processing.

## Limitations

The legacy `parse()` API has these restrictions:

- Input variables must have both lower and upper bounds (closed intervals)
- Only linear output constraints are supported
- Variables must follow the `X_i` / `Y_i` naming convention
- No if-then-else control flow

`parse_query()` parses VNN-LIB 2.0 syntax but does not itself execute networks
or claim that a downstream verifier supports every parsed capability.

Implementation structure and contribution rules live in
[ARCHITECTURE.md](ARCHITECTURE.md) and [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).
