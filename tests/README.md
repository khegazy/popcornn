# Tests

Run them from the repository root, after `pip install -e ".[dev]"`:

```bash
pytest -m "not slow"                      # the fast tests, which CI runs
pytest -m slow                            # the slow tests
pytest                                    # every test
pytest --doctest-modules popcornn --continue-on-collection-errors  # the docstring examples
```

A test marked `slow` takes more than about 10 s of CPU time. Tests that take a
`device` run on the CPU and, when CUDA is available, on the GPU too; without a
GPU the CUDA cases are skipped. Tests of an MLIP wrapper whose package is not
installed are skipped, and its docstring examples fail to import (two
collection errors, for `ani` and `newtonnet`, in the run below).

## How long they take

<!-- timings -->

Wall time of one run of each command, including start-up and collection, on
one NERSC Perlmutter GPU node held alone (AMD EPYC 7763, 64 cores; NVIDIA
A100 80 GB), with PyTorch 2.8 and CUDA 12.8, on 2026-12-14:

| Command | Wall time | Result |
| --- | --- | --- |
| `pytest -m "not slow"` | 1 min 55 s | 1180 passed, 35 skipped |
| `pytest -m slow` | 4 min 11 s | 417 passed, 52 skipped |
| every test (the two above) | 6 min 7 s | 1597 passed, 87 skipped |
| `pytest --doctest-modules popcornn ...` | 48 s | 10 passed, 2 import errors |

On a shared node, or on a machine with fewer cores, they take longer.
