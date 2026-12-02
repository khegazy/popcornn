# Memory and OOM errors

An out-of-memory (OOM) error is raised when a computation needs more GPU
(CUDA) memory than is free. popcornn computes the loss and its gradient by
*adaptive quadrature*: numerical integration that evaluates the path at a
set of points in the path parameter `t` (0 at the reactant, 1 at the
product), more of them where the integrand changes quickly. The integral is
built from *panels*, pieces of the range of `t` that are split until their
estimated error is small enough. The number of points evaluated in one
call to the path and the potential therefore changes from call to call,
and on large systems with a machine-learned interatomic potential (MLIP)
that variability causes most OOM errors.

`popcornn/popcornn.py` sets

```python
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
```

when it is imported, which avoids most of them. If you still run out of
memory, work through the steps below in order.

## 1. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

PyTorch's default memory allocator works best when the same sizes are
requested again and again. The adaptive integrator does not do that: it
may evaluate 16 points in one call and 64 in the next. Without
expandable segments, the free GPU memory becomes fragmented into pieces
too small for the next request, and a call can fail even though enough
memory is free in total.

popcornn sets this environment variable when `popcornn.popcornn` is
imported (for example by `from popcornn import Popcornn`), and it
replaces any value you set before. The variable takes effect only if it
is set before PyTorch first allocates GPU memory. If your script uses the
GPU before importing popcornn, set it yourself

```python
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
```

at the very top of your entry-point file.

## 2. `max_batch`

If you still run out of memory, cap the number of points per call:

```yaml
integrator_params:
  path_integrand_names: pvre
  max_batch: 32
```

This passes at most 32 points to the path and potential in one call.
It is slower, since more calls are made one after the other. With
`integrate_gradient: true` (the default), and in the `track_loss`
integral, it limits the memory of each call, not the total: padaquad (the
quadrature package popcornn uses) evaluates every waiting panel before
accepting or splitting any, and how many of their outputs it holds at
once is set by the [memory options](#memory-options) below. With
`integrate_gradient: false` padaquad evaluates
at most `max_batch // nodes-per-panel` panels and backpropagates
through them before evaluating more, so `max_batch` also bounds the
working memory; there it must be at least the number of nodes per
panel (7 for `gk7`, 21 for `gk21`), else padaquad raises an error.

With `max_batch` left at `None`, padaquad finds the batch size during
the first `integrate_path` call of a `PathIntegrator`. It calls the
integrand on 10, 100 and 1,000 copies of one point (fewer when the
first pass is smaller) and starts from the largest call that ran, then
lets the batch grow by factors of 10 whenever more points are waiting,
until a call runs out of memory;
that call is retried at 0.75 times its size until it fits, and the
batch size then stops growing. The gradient integral and the
`track_loss` integral each find their own size. padaquad returns the
size with the refined mesh, and popcornn passes both to every later
call, so the search happens once per integrator, not once per
optimizer step. The OOM errors of the search are caught and logged as
warnings; they are expected. The TS region loss's integral uses the batch
size the stage's gradient integral found.

On a CPU, pin `max_batch` for anything larger than the analytic potentials:
there, an allocation that does not fit can get the process killed by
the operating system instead of raising an error padaquad can catch.

If a batch runs out of memory later, padaquad shrinks it and retries,
and the smaller size is kept for the rest of that stage (it never
grows back). With `integrate_gradient: false`, an error in a backward
pass makes padaquad restore the gradients and restart that integral
with smaller batches; popcornn passes it the path's parameters so this
works even when a potential uses a custom autograd function.

### Memory options

```yaml
integrator_params:
  trade_speed_for_memory: true   # popcornn default (padaquad's is false)
  evaluation_buffer: 5368709120  # bytes; popcornn default 5 GiB (padaquad's is null)
  result_device: cpu            # default cpu; null keeps them on the GPU
  record_evaluations: true       # default true
```

These four padaquad options decide where and when the integrand's
values are held during an integral. They never change which points are
evaluated, the panels, or the integral (padaquad user guide, "Devices and
memory"; popcornn's tests check this bit for bit). They matter when the
integrand's output is large. With `integrate_gradient: true` (the
default) the output *is* the gradient: one entry per parameter of the
path at each point, 4 bytes per entry in float32. The number of
parameters $P$ grows with the number of coordinates
$D = 3 n_\text{atoms}$; for the default network (`width: 128`,
`depth: 2`) it is $P = 2 \cdot 128 + 129\,D$. A 1,000-atom system, as in
catalysis when a slab or a large cluster is kept in the path, has
$P \approx 390{,}000$, about 1.5 MB per point, so a refinement pass (one
round of evaluating all waiting panels) of a few thousand points holds
several GB. For gg3 (13 atoms, $P = 5{,}287$), the largest example
configuration, a pass of about 100 points holds about 2 MB, so the options
make no practical difference for the examples.

- **`trade_speed_for_memory`** (popcornn default `true`). With `false`,
  padaquad keeps every value of a refinement pass on the GPU until the
  pass is evaluated, then computes the quadrature once. With `true`, it
  computes the quadrature once `evaluation_buffer` bytes of values are
  waiting and moves those values to `result_device`, so the GPU holds
  at most the buffer plus one call's values. The freed memory also lets
  the batch-size search settle on a larger `max_batch`. It applies to the gradient integral with
  `integrate_gradient: true` and to the `track_loss` integral; with
  `integrate_gradient: false` it is ignored, because padaquad then
  integrates and backpropagates each call at once.
- **`evaluation_buffer`** (popcornn default 5 GiB, `5368709120`;
  padaquad's is `null`). With `trade_speed_for_memory: true`, how many
  bytes of values may wait on the GPU before their quadrature is
  computed. A pass whose values fit in the buffer is integrated once,
  as with `trade_speed_for_memory: false`, so the buffer costs time
  only for passes larger than it; the example configurations never fill it.
  `null` computes the quadrature after every call, which holds the
  least memory and costs about 0.2 ms per call on an A100 (0.1 ms on a
  CPU), as measured for padaquad 2.0.0 (75 calls of 46 points; padaquad's
  [release notes](https://khegazy.github.io/padaquad/release_notes.html),
  release 2.0.0, the entry on `trade_speed_for_memory`). Lower the buffer when 5 GB of values
  on the GPU, next to the potential's own memory, does not fit. Ignored
  unless `trade_speed_for_memory: true` and `integrate_gradient: true`.
- **`result_device`** (default `cpu`). Where the values of accepted
  panels and the per-panel results are stored. `null` keeps them on the
  GPU, which skips the copy to the host but holds them until the end of
  the integral, and then `trade_speed_for_memory` saves little.
- **`record_evaluations`** (default `true`). Whether the values of
  accepted panels are kept at all. popcornn does not read them, so
  `false` saves their copy and memory, which matters for very large $P$.
  padaquad then builds the next call's starting mesh with its
  `power_law` merge rule, which may start with more panels, and logs a
  warning once per stage. The values are always recorded while
  `track_ts` is on (including the diagnostic integral at the end of
  each stage), because the transition-state samples are read from them.
  `track_ts` is on by default, so `record_evaluations: false` saves
  memory only in stages that also set `track_ts: false`.

**`runtime_checks`** (popcornn default `false`; padaquad's is `true`)
is not a memory option, but it also costs memory: with `true`, padaquad
checks every call's output for NaN or infinite values, which builds a
temporary array as large as the call's output, and checks its own
bookkeeping once per call. With `false`, a NaN or infinite value is
accepted and reaches the gradient, so turn it on to find where a path or
potential produces one.

padaquad logs a warning on the first integral of each stage when
`trade_speed_for_memory` is on with `evaluation_buffer: null`. It is
advice; the run is correct.

Each stage of `optimize_path` builds a new integrator, so the batch size
found in one stage does **not** carry over to the next. Stages usually use
different potentials, whose memory needs differ.

## 3. Float precision

Switching from `float32` to `float64` doubles the memory of every
tensor, so

```yaml
initialization_params:
  dtype: float32       # default
```

is preferred unless you need the precision of `float64`.

## 4. Smaller path network

Each parameter of the path's neural network (a multi-layer perceptron,
MLP) adds one entry to the gradient at every point of the integral, so a
smaller network needs less memory. Lower `width` in `path_params` if
memory is tight:

```yaml
path_params:
  name: mlp
  width: 64    # default is 128
  depth: 2
```

**Changing `width` changes the convergence threshold.** The recipe on
[Convergence](convergence.md) assumes that the smallest singular value of
the path Jacobian, $\sigma_{\min}(J)$, is about 1, which holds for
`width: 128`. $\sigma_{\min}$ grows as the square root of the width
(Hegazy et al., 2026, [arXiv:2611.22272](https://arxiv.org/abs/2611.22272),
Supplementary Note A, Eq. A28), so halving `width` multiplies it by
$\sqrt{64/128} \approx 0.71$, and `threshold` should be scaled the same
way:

$$\text{threshold}_{\text{new}} \;=\; \text{threshold}_{128} \cdot \sqrt{W_{\text{new}} / 128}.$$

See [Paths](paths.md) for the measured $\sigma_{\min}$ and
[Derivation](derivation.md) for why `threshold` is proportional to it.

## 5. CPU offload

You can run the whole optimization on the CPU with `device: cpu` in
`initialization_params`. The computer's main memory is usually larger than
a GPU's, but the run is much slower, which makes this practical mostly for
the analytic potentials and small systems. Pin `max_batch` on a CPU (see
[`max_batch`](#2-max_batch)): there, a call that does not fit can get the
process killed instead of raising an error.

## What to do if it's still OOM

If you have worked through steps 1 to 5 and still run out of memory, file
a GitHub issue with:

- The full traceback, including the actual CUDA allocator message.
- `nvidia-smi` output showing how much memory the GPU actually has.
- The full config file you're running.
- The popcornn and padaquad versions
  (`pip show popcornn padaquad | grep -i 'name\|version'`), and for an
  install from a source folder, the commit of each
  (`git rev-parse HEAD` in that folder), since the version alone does
  not identify the code there.
