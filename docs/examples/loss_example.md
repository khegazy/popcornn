(example-loss)=
# Combining integrands

The Wolfe–Quapp surface of {doc}`wolfe`, with a loss that is a weighted sum
of two integrands.

```{literalinclude} ../../examples/configs/loss_example.yaml
:language: yaml
```

**What it demonstrates.** {confval}`integrator_params.path_integrand_names`
with a list, `[pvre, vre]`, weighted by
{confval}`integrator_params.path_integrand_scales`, `[1.0, 0.1]`: `pvre`
targets the TS and `vre` the minimum-energy path (see {ref}`loss-functions`).
It also uses a small path network (`width: 16`, `depth: 4`). It is a
demonstration, not a recipe: its `threshold: 1.0`, `rtol: 1.0e-2` and
`atol: 1.0e-2` are not derived from a target force. With `vre` in the loss
no threshold follows from one (see {ref}`when-eq-2-does-not-apply`), and
the small network's $\sigma_{\min}$ is 0.28 instead of about 1 (see
{ref}`sigma-min-other-settings`). To add `vre` only near the end of a
stage, see {ref}`scheduler-examples`.

**Run it** from the `examples/` folder. It sets no `device`, so it uses the
GPU when one is available and the CPU otherwise:

```bash
python run.py --config configs/loss_example.yaml
```

**What to expect.** The run writes `popcornn_path.pdf`, the path drawn on
the contours of the potential with the TS marked when one was found. On an
A100 it took 26 s, 186 iterations of which took 9.9 s (see the
{doc}`index` table), timed on the surface with $0.2x$ that earlier releases
used; on a CPU, the surface with $0.3x$ takes 187 iterations where that one
took 186.
