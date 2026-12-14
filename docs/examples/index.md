# Examples

The configs in `examples/configs/` go from two-dimensional analytic
surfaces to a reaction from a published organic-chemistry benchmark. Each
page below shows one config, what it demonstrates, how to run it and what
to expect. Run any of them from the `examples/` folder of the repository
with

```bash
python run.py --config configs/<name>.yaml
```

| Config | What it is | Needs | Runtime* |
| --- | --- | --- | --- |
| {doc}`wolfe.yaml <wolfe>` | 2D Wolfe–Quapp analytic surface (`wolfe_schlegel`) | nothing beyond the base install | 11 s (opt. 2.2 s, 97 iterations) |
| {doc}`muller_brown.yaml <muller_brown>` | 2D Müller–Brown analytic surface | nothing beyond the base install | 14 s (opt. 5.6 s, 139 iterations) |
| {doc}`loss_example.yaml <loss_example>` | The same Wolfe–Quapp surface with the `pvre` and `vre` path losses combined | nothing beyond the base install | 16 s (opt. 8.4 s, 187 iterations) |
| {doc}`lj13.yaml <lj13>` | 13-atom Lennard–Jones cluster rearrangement | nothing beyond the base install | 19 s (opt. 10.3 s, 171 iterations) |
| {doc}`gg3.yaml <gg3>` | An organic reaction from the Grambow–Green dataset‡: 2-methoxyethanol → methanol + oxirane (C₃H₈O₂, 13 atoms) | GPU + the UMA model installed (see {ref}`uma`); on a CPU it would take hours | 7.7 and 9.2 min in two runs (opt. 3 s repel stage, 49 iterations; 7.4 and 9.0 min UMA stage, 108 and 129 iterations) |

\*Wall time of `python run.py --config configs/<name>.yaml`, the mean of three
runs (the two runs of `gg3` are given separately), on one NVIDIA
A100-SXM4-80GB (a NERSC Perlmutter GPU node held alone), popcornn 0.8.0 with
padaquad 2.1.0, PyTorch 2.13.0 and fairchem-core 2.26.0 in a fresh Python
3.12 environment made by `pip install`, measured 2026-12-14. About 8 s of
each of the four small runs is spent outside the optimization stages
(start-up such as imports and CUDA initialization, and writing the output),
and about 12 s of each `gg3` run, 11 s of which is loading the UMA weights.
"opt." is the optimization time of the stages and the number of iterations
until the convergence threshold was met. Every run stopped at its
threshold, so the iteration counts, and the times, depend on the seed and
the machine: the two `gg3` runs, with the same seed, stopped after 108 and
129 iterations of the UMA stage, and over seeds 0–9 on a CPU, Müller–Brown
took 48 to 504 iterations to the same barrier (see "Known issues" under
0.4.0 in the {doc}`../release_notes`, and {ref}`integrator-tolerances` for
why).
‡C. A. Grambow, L. Pattanaik and W. H. Green, 2020, "Reactants, products,
and transition states of elementary chemical reactions based on quantum
chemistry", *Scientific Data* 7, 137,
[doi:10.1038/s41597-020-0460-4](https://doi.org/10.1038/s41597-020-0460-4);
the reaction was identified from the bonds of the reactant and product in
`examples/configs/gg3.xyz`.

The configs other than `loss_example.yaml` set `device: cuda`; on a machine
without an NVIDIA GPU, change it to `cpu` (`loss_example.yaml` uses the GPU
when one is available and the CPU otherwise); {ref}`first-run-cpu` lists
the other CPU settings. A run on atoms writes the optimized path to
`popcornn_path.xyz` and the predicted transition state to `popcornn_ts.xyz`
(not written when the path has no transition state); a run on a
two-dimensional surface draws the path in `popcornn_path.pdf` (see
{ref}`run-py-files`). To run your own reaction, point `images:` in a config
at an `xyz` or `traj` file with the reactant first and the product last;
{doc}`../getting_started/your_reaction` walks through this.

```{toctree}
:hidden:
:maxdepth: 1

wolfe
muller_brown
loss_example
lj13
gg3
```
