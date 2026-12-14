# Install

Popcornn needs Python 3.11 or later. The base install brings everything
the analytic potentials, the pair potentials and the UMA machine-learned
interatomic potential ({term}`MLIP`) need.

## From PyPI

```bash
pip install popcornn
```

This step takes about 2.5 min: 146 s in each of two runs on a NERSC
Perlmutter GPU node held alone (2026-12-14), each in a fresh Python 3.12
conda environment with pip's cache off. It downloads 136 packages for
popcornn 0.7.0, mostly PyTorch with its CUDA libraries and `fairchem-core`,
and the environment then takes 6.1 GB. On a slower network it takes longer.

The example configurations and `examples/run.py` are not part of the
package; to run them, also get the repository (below) or download its
`examples/` folder.

## From source

```bash
conda create --name popcornn python=3.12
conda activate popcornn

git clone https://github.com/khegazy/popcornn.git
pip install -e ./popcornn
```

`pip install -e` is an editable install: after you pull updates from the
repository, you do not need to reinstall.

This step takes about 2.5 min: 143 s in each of two runs, measured as for
the PyPI install above. It downloads 130 packages, since the source no longer
requires `pytest`, `pytest-cov` and `matplotlib`, and the environment again
takes 6.1 GB.

## What each potential needs

Popcornn has no optional extras for potentials: the base install covers
the potentials marked "nothing" below, and every other MLIP needs its own
package installed into the same environment.

| Potentials | Needs |
| --- | --- |
| Analytic surfaces (`muller_brown`, `wolfe_schlegel`, `schwefel`, `sphere`) and pair potentials (`lennard_jones`, `morse`, `harmonic`, `repel`) | nothing |
| `uma` | nothing to install (`fairchem-core` comes with popcornn), but its weights download from Hugging Face, which needs an account with access to the UMA models and a login token |
| `mace` | its own package and `pyg-lib` (`torch-cluster` with `torch_geometric` 2.7 or earlier) |
| `orb` | its own package, `orb-models` 0.6 or later; the weights download at first use |
| `newtonnet`, `leftnet`, `ani` | their own package or code |

{ref}`machine-learned-interatomic-potentials` gives the exact install
command, link and pitfalls of each.

To contribute, install the `dev` extra and the git hook as described in
{doc}`../development/index`.
