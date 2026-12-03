(example-muller-brown)=
# Müller–Brown

The two-dimensional Müller–Brown surface (`muller_brown`; Müller and
Brown, 1979, [doi:10.1007/BF00547608](https://doi.org/10.1007/BF00547608)):
three minima connected by two saddle points, with a curved minimum-energy
path. It is the quickest check that an installation works, and the system
of most measurements on these pages.

```{literalinclude} ../../examples/configs/muller_brown.yaml
:language: yaml
```

**What it demonstrates.** The recipe of {ref}`convergence` (`pvre`,
`rtol: 1.0`, `threshold: 0.1`) on the default `mlp` path, with
`track_loss: true` so that the `loss` column is filled. The two images are
bare coordinates, the reactant and the product (see {ref}`accepted-inputs`).
{doc}`../getting_started/first_run` runs the same stage from Python.

**Run it** from the `examples/` folder (on a machine without an NVIDIA GPU,
first change `device: cuda` to `device: cpu`):

```bash
python run.py --config configs/muller_brown.yaml
```

**What to expect.** The run writes `popcornn_path.pdf`, the path drawn on
the contours of the potential with the TS marked. On a CPU, the end of the
stage looks like this (the columns of the TS losses cut out; timed with
`OMP_NUM_THREADS=4` on a NERSC Perlmutter login node):

```text
      94      0.0463      1.7354e+02      9.3352e-02   ...    106.0346      0.0404        0.31           1
converged at iter 94  (loss_grad_norm=9.3352e-02 < threshold=1.0000e-01 for patience=1)
stage 0 done  iters=95  time=2.9s  time/iter=0.0301s  barrier=106.0346  ts_force_norm=0.0404
```

The barrier is unitless here. The iteration at which the stage stops
depends on the seed and the machine (48 to 504 over seeds 0 to 9 on a CPU,
always to the barrier 106.0346; see {ref}`integrator-tolerances`), and the
A100 run of the {doc}`index` table stopped after 192. padaquad's "The
integral did not converge" warnings, for the gradient integral and for
the `track_loss` integral, are expected here (see
{ref}`normal-run-warnings`).
