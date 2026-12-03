(example-wolfe)=
# Wolfe–Quapp surface

A two-dimensional quartic surface of the Wolfe–Quapp type
(`wolfe_schlegel`), with three minima and three saddle points, so a path
can cross different saddles. {ref}`built-in-analytic-potentials` gives its
formula and how it differs from the published surface.

```{literalinclude} ../../examples/configs/wolfe.yaml
:language: yaml
```

**What it demonstrates.** The recipe of {ref}`convergence` on a surface
with several possible saddles: `pvre` looks for the path over the lowest
barrier (see {ref}`loss-functions`). Unlike `muller_brown.yaml`, it sets
`track_loss: false`, so the `loss` column shows "—".

**Run it** from the `examples/` folder (on a machine without an NVIDIA GPU,
first change `device: cuda` to `device: cpu`):

```bash
python run.py --config configs/wolfe.yaml
```

**What to expect.** The run writes `popcornn_path.pdf`, the path drawn on
the contours of the potential with the TS marked. On an A100 it took 21 s,
108 iterations of which took 3.5 s (see the {doc}`index` table); the number
of iterations depends on the seed and the machine.
