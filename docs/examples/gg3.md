(example-gg3)=
# Organic reaction on UMA (gg3)

An organic reaction from the Grambow–Green dataset (Grambow, Pattanaik and
Green, 2020, *Scientific Data* 7, 137,
[doi:10.1038/s41597-020-0460-4](https://doi.org/10.1038/s41597-020-0460-4)):
2-methoxyethanol → methanol + oxirane (C₃H₈O₂, 13 atoms), on the UMA
machine-learned potential. It is the template for a run on your own
reaction.

```{literalinclude} ../../examples/configs/gg3.yaml
:language: yaml
```

**What it demonstrates.**

- **Two stages** (see {ref}`multi-stage-optimization`): a `repel` stage
  with the `geodesic` path loss removes atom clashes, with `track_ts: false`
  (see {ref}`why-a-separate-repel-pre-step`); a UMA stage with `pvre` then
  finds the TS, with the recipe of {ref}`convergence`. The commented lines
  show where a `newtonnet` model would replace UMA.
- **Prepared endpoints.** The reactant and product in
  `examples/configs/gg3.xyz` are minima of UMA (`uma-s-1p1`, `omol`,
  charge 0, spin 1): the largest force on any atom is below 0.01 eV/Å at
  both. Each frame's comment line sets `charge=0 spin=1`, which UMA's
  `omol` task needs (see {ref}`tags-charge-and-spin`). The same run with
  the `morse` pair potential in place of UMA, on which the endpoints are
  not minima, converges but finds no TS (see
  {ref}`endpoints-must-be-minima`).

**Run it** from the `examples/` folder, on a GPU, with access to the UMA
weights (see {ref}`uma`):

```bash
python run.py --config configs/gg3.yaml
```

**What to expect.** The run writes `popcornn_path.xyz`, the path as 101
structures, and `popcornn_ts.xyz`, the TS with its energy and forces (see
{ref}`run-py-files`). On one A100 it took 7.7 and 9.2 min in two
runs, including the 11 s that loading the UMA weights takes: 3 s for the 49
iterations of the `repel` stage and 7.4 and 9.0 min for the 108 and 129
iterations of the UMA stage, about 4.1 s per iteration (see the {doc}`index`
table).

**On a CPU** it runs (set `device: cpu`, add `max_batch: 1000` to the `repel`
stage's `integrator_params` and `max_batch: 20` to the UMA stage's, and add `trade_speed_for_memory: false` to the
`integrator_params` of both stages), but slowly: with 8 CPU threads on a NERSC
Perlmutter login node, its UMA stage took 105 to 366 s per iteration and
over 14 GB of memory, so the 108 to 129 iterations it needed on the GPU would take
hours.
