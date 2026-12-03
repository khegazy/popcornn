# Popcornn

**Pop**cornn (*Path Optimization with a Continuous Representation Neural
Network*) finds how a chemical reaction gets from a starting structure
(the **reactant**) to an ending structure (the **product**), and the
transition state on the way. Given those two structures, relaxed on the
energy model it will use, and that model, popcornn represents the reaction path as one smooth curve, computed
by a small neural network, and adjusts the network until the path crosses
the lowest energy barrier it can find. The method is described in
Hegazy et al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272).
It targets the transition state, so the converged path is not a
minimum-energy path, and its transition state is a starting point for a
saddle-point optimizer (see [`docs/index.md`](docs/index.md)). Popcornn
does not relax the reactant and product; relax them first on the same
energy model and settings (see
[`docs/getting-started.md`](docs/getting-started.md)), or a run can
converge without finding a transition state.

The energy model can be an analytic test surface (Müller–Brown, a
Wolfe–Quapp-type quartic), a simple pair potential, or a machine-learned
interatomic potential (UMA, MACE, Orb, ...). For background on reaction
paths and transition states, see [`docs/concepts.md`](docs/concepts.md).

## Installation

```bash
conda create --name popcornn python=3.12
conda activate popcornn

git clone https://github.com/khegazy/popcornn.git
pip install -e ./popcornn
```

The `pip install` step takes about 2.5 min: 153 s and 158 s in two runs
on a NERSC Perlmutter node (2026-11-25), each in a fresh Python 3.12
environment with pip's cache off. It downloads 137 packages, mostly
PyTorch with its CUDA libraries and `fairchem-core`, and the
environment then takes 6.1 GB. On a slower network it takes longer.

That installs everything the analytic potentials, the pair potentials
and UMA need (UMA's weights also need a Hugging Face login). Every other
machine-learned potential (MACE, Orb, ...) needs its own package; see
[`docs/potentials.md`](docs/potentials.md).

## Examples

The configs in `examples/configs/` go from two-dimensional analytic
surfaces to a reaction from a published organic-chemistry benchmark. Run
any of them from the `examples/` folder with

```bash
python run.py --config configs/<name>.yaml
```

| Config | What it is | Needs | Runtime* |
| --- | --- | --- | --- |
| `wolfe.yaml` | 2D Wolfe–Quapp-type analytic surface (`wolfe_schlegel`; see [`docs/potentials.md`](docs/potentials.md)) | nothing beyond the base install | 21 s (opt. 3.5 s, 108 iterations) |
| `muller_brown.yaml` | 2D Müller–Brown analytic surface | nothing beyond the base install | 18 s (opt. 7.2 s, 192 iterations) |
| `loss_example.yaml` | The same Wolfe–Quapp-type surface with the `pvre` and `vre` integrands combined | nothing beyond the base install | 26 s (opt. 9.9 s, 186 iterations) |
| `lj13.yaml` | 13-atom Lennard–Jones cluster rearrangement | nothing beyond the base install | 24 s (opt. 11.2 s, 171 iterations) |
| `gg3.yaml` | an organic reaction from the Grambow–Green dataset‡: 2-methoxyethanol → methanol + oxirane (C₃H₈O₂, 13 atoms) | GPU + the UMA model installed (see [`docs/potentials.md`](docs/potentials.md)); on a CPU it would take hours (see [`docs/getting-started.md`](docs/getting-started.md)) | 12.6 min† (opt. 3.4 s repel stage, 49 iterations; 12.0 min UMA stage, 142 iterations) |

\*Wall time of `python run.py --config configs/<name>.yaml` on one
NVIDIA A100-SXM4-80GB (NERSC Perlmutter GPU node), popcornn 0.4.0 with
padaquad 2.0.0, measured 2026-11-26; later releases have not been
re-timed. About 11–18 s of each run is spent
outside the optimization stages (start-up such as imports and CUDA
initialization, and writing the output). "opt."
is the optimization time of the stages and the number of iterations
until the convergence threshold was met. Every run stopped at its
threshold, so the iteration counts, and the times,
depend on the seed and the machine: over seeds 0–9 on a CPU,
Müller–Brown took 48 to 504 iterations to the same barrier (see
"Known issues" under 0.4.0 in the [CHANGELOG](CHANGELOG.md), and
[`docs/convergence.md`](docs/convergence.md) for why). †Timed without
imports or writing the output (the `Popcornn` constructor and
`optimize_path` only). ‡C. A. Grambow, L. Pattanaik and W. H. Green, 2020,
"Reactants, products, and transition states of elementary chemical
reactions based on quantum chemistry", *Scientific Data* 7, 137,
[doi:10.1038/s41597-020-0460-4](https://doi.org/10.1038/s41597-020-0460-4);
the reaction was identified from the bonds of the reactant and product in
`examples/configs/gg3.xyz`.

The configs other than `loss_example.yaml` set `device: cuda`; on a
machine without an NVIDIA GPU, change it to `cpu` (`loss_example.yaml`
uses the GPU when one is available and the CPU otherwise). A run on atoms writes the optimized path to
`popcornn_path.xyz` and the predicted transition state to
`popcornn_ts.xyz` (not written when the path has no transition state); a
run on a two-dimensional surface draws the path in `popcornn_path.pdf`.
To run your own reaction, point `images:` in the config at an `xyz` or
`traj` file with the reactant first and the product last; the
[Getting started guide](docs/getting-started.md) walks through this, and
[`docs/structures.md`](docs/structures.md) explains how to prepare the
structures.

## Where to go next

- [Getting started](docs/getting-started.md): from installation to a
  run on your own reaction.
- [Concepts](docs/concepts.md): what a reaction path and a transition
  state are, and why a neural network represents the path.
- [Input structures](docs/structures.md): preparing the reactant, product
  and intermediate structures, and reading the output.
- [Configuration reference](docs/configuration.md): every key of a
  config.
- [Potentials](docs/potentials.md): what is built in, and how to install
  the machine-learned potentials.
- [Convergence](docs/convergence.md): choosing `threshold` and
  `patience` for your system.
- [Memory & OOM](docs/memory-and-oom.md): what to do if the GPU runs out
  of memory.
- [Advanced](docs/advanced.md): multi-stage optimization, schedulers,
  transition-state losses.
- [Glossary](docs/glossary.md): the terms the documentation uses.

## Citing

If you use popcornn in your research, please cite this repository. The
method is described in Hegazy et al., 2026, "Neural Network Path
Optimization for Finding Transition States on a Machine Learned
Potential", [arXiv:2611.22272](https://arxiv.org/abs/2611.22272).

## Support and contributing

Popcornn is under active development. Open a
[GitHub issue](https://github.com/khegazy/popcornn/issues) for bugs or
questions, and pull requests are welcome.

Before your first commit, install the development tools and the git hook
that lints and formats your changes with ruff on every commit:

```bash
pip install -e "./popcornn[dev]"
cd popcornn && pre-commit install
git config blame.ignoreRevsFile .git-blame-ignore-revs  # git blame skips formatting-only commits
```

To check the whole repository by hand, run `pre-commit run --all-files`.
