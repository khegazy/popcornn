# Memory and out-of-memory errors

What a popcornn iteration holds in memory, which out-of-memory
({term}`OOM`) errors stop a run, and the settings that lower the memory,
in the order to try them. Read it when a run on a GPU runs out of memory,
or before a CPU run on anything larger than the two-dimensional surfaces.

An OOM error is raised when a computation needs more GPU (CUDA) memory than
is free. Popcornn computes the loss and its gradient by
{term}`adaptive quadrature`: numerical integration that evaluates the path
at a set of points in the {term}`path parameter` `t`, more of them where
the integrand changes quickly. The integral is built from *panels*, pieces
of the range of `t` that are split until their estimated error is small
enough. The number of points evaluated in one call to the path and the
potential therefore changes from call to call, and on large systems with a
machine-learned interatomic potential ({term}`MLIP`) that variability
causes most OOM errors.

`popcornn/popcornn.py` sets

```python
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
```

when it is imported, unless you set the variable yourself, which avoids
most of them. If you still run out of memory, first see which computation
ran out ({ref}`which-out-of-memory-errors-stop-a-run`) and what its memory
grows with ({ref}`what-one-call-costs`), then work through the steps below
in order.

:::{admonition} If you ran out of memory, do this first
1. **Look for padaquad's warnings** "Caught OOM in a call of N points
   (... GB free of ... GB after freeing its memory). Reducing max_batch
   from N to M." padaquad has already caught these errors, retried the
   same points in smaller calls, and kept the smaller size for the rest of
   the stage, so a few of them need no action.
2. **If they repeat, or the run stops or is killed**, set
   {confval}`integrator_params.max_batch` in the stage's
   `integrator_params` to the last M that padaquad reported, or lower. On
   a CPU, where an oversized call can get the process killed without a
   warning, start at 1000 for pair potentials and about 20 for an MLIP
   ({ref}`max-batch`).
3. **If even one point does not fit** (`torch.OutOfMemoryError` with "the
   batch size cannot be reduced"), lower the memory per point: a smaller
   path network (`width`), but only together with a new `threshold`
   ({ref}`smaller-path-network`), or a GPU with more memory.

The rest of this page explains each step;
{ref}`which-out-of-memory-errors-stop-a-run` tells the errors apart.
:::

(what-one-call-costs)=
## What one call costs

With {confval}`integrator_params.integrate_gradient` on (the default),
each call of the integrand computes the gradient of the loss with respect
to the path's $P$ parameters at each of its $N$ points, in one vectorized
backward pass (automatic differentiation of all $N$ points at once). The
working memory of that pass grows with the square of $N$ and in proportion
to the size of the network. Measured for this page on a CPU (the increase
of the process's peak memory during one call of popcornn's gradient
integrand; LJ13, `lennard_jones`, `pvre`, float32; GPU memory was not
measured):

| Points per call $N$ | `width` | $P$ | Peak memory of the call |
| ---: | ---: | ---: | ---: |
| 50 | 128 | 5,287 | 0.16 GB |
| 100 | 128 | 5,287 | 0.72 GB |
| 200 | 128 | 5,287 | 3.0 GB |
| 100 | 64 | 2,663 | 0.38 GB |
| 100 | 256 | 10,535 | 1.5 GB |
| 100 | 512 | 21,031 | 3.1 GB |

Doubling $N$ multiplies the memory by about 4, and doubling `width` by
about 2. The values the call returns, $N \times P$ numbers, are much
smaller: 4.2 MB for $N = 200$ and `width: 128`. So:

- The lever for one call's memory is the number of points per call:
  {confval}`integrator_params.max_batch`, or padaquad's automatic batch
  size. A wider network, a larger molecule or a larger MLIP makes each
  point cost more, so a smaller batch fits.
- The four {ref}`memory options <memory-options>` decide only where the
  returned values are kept until the integral is done. They matter when $P$
  is large (hundreds of atoms), not for the memory of one call.
- `integrate_gradient: false` integrates the loss and backpropagates
  through each call once, so its working memory grows only in proportion to
  $N$: in the same measurement it stayed below 60 MB, the resolution of the
  measurement, up to $N = 400$. The cost: padaquad then places points where
  the loss changes quickly, not where its gradient does, and `rtol` and
  `atol` then bound the error of the loss, not of the gradient, so the
  tolerances of the {ref}`convergence recipe <integrator-tolerances>` no
  longer follow from `threshold` (popcornn's own reasoning from the code;
  untested).

(which-out-of-memory-errors-stop-a-run)=
## Which out-of-memory errors stop a run

padaquad catches an out-of-memory error raised inside a call of the
integrand, which includes the backward pass above, logs a warning ("Caught
OOM in a call of ... points"), and evaluates the same points again in
smaller calls. These errors do not stop a run. A run stops on one of the
following, which the end of the traceback tells apart:

1. **The smallest call does not fit.** padaquad cannot shrink a call below
   one point (with `integrate_gradient: false`, one panel: 7 points for
   `gk7`) and raises `torch.OutOfMemoryError` with "the batch size cannot
   be reduced" in its message. Lower the memory per point: steps 3 and 4
   below, a smaller `evaluation_buffer`, or a GPU with more memory.
2. **A pass's values do not fit in one array.** This happens only with
   `trade_speed_for_memory: false`, and padaquad's message names the size
   of the pass. Turn `trade_speed_for_memory` back on.
3. **The backward pass of one panel does not fit.** This happens only with
   `integrate_gradient: false`; padaquad raises `BackwardOutOfMemoryError`.
   Lower the memory per point as in item 1.
4. **An evaluation outside the integrals.** The TS search evaluates the
   path at $t = 0$, $t = 1$ and each energy peak (`ts_search` in the
   traceback), the TS loss evaluates the path and its gradient at the TS
   (`ts_losses.py`), and each stage loads its potential. padaquad does not
   protect these. The TS search splits its points into calls no larger
   than the batch size padaquad found to fit for the stage's integrals, and
   the TS loss uses one point, so they run out of memory only when the GPU
   is nearly full already, for example when another process shares it or
   the MLIP itself barely fits.
5. **No traceback, only "Killed".** On a CPU the operating system ended
   the process; pin `max_batch` (see {ref}`max-batch`).

## 1. Expandable segments

This step applies only if your script uses the GPU before it imports
popcornn; otherwise popcornn has already done it, and you can go to step 2.

PyTorch's default memory allocator works best when the same sizes are
requested again and again. The adaptive integrator does not do that: it
may evaluate 16 points in one call and 64 in the next. Without expandable
segments, the free GPU memory becomes fragmented into pieces too small for
the next request, and a call can fail even though enough memory is free in
total.

Popcornn sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` when
`popcornn.popcornn` is imported (for example by
`from popcornn import Popcornn`), unless you set it before. The variable
takes effect only if it is set before PyTorch first allocates GPU memory.
If your script uses the GPU before importing popcornn, set it yourself at
the very top of your entry-point file:

```python
import os

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
```

(max-batch)=
## 2. `max_batch`

If you still run out of memory, cap the number of points per call with
{confval}`integrator_params.max_batch`:

```yaml
integrator_params:
  path_integrand_names: pvre
  max_batch: 32
```

This passes at most 32 points to the path and potential in one call. It is
slower, since more calls are made one after the other. With
`integrate_gradient: true`, and in the `track_loss` integral, it limits the
memory of each call, not the total: padaquad evaluates every waiting panel
before accepting or splitting any, and how many of their outputs it holds
at once is set by the {ref}`memory options <memory-options>` below. With
`integrate_gradient: false` padaquad evaluates at most
`max_batch // nodes-per-panel` panels and backpropagates through them
before evaluating more, so `max_batch` also bounds the working memory;
there it must be at least the number of nodes per panel (7 for `gk7`, 21
for `gk21`), else padaquad raises an error.

**The automatic batch size.** With `max_batch` unset, padaquad finds the
batch size during the first `integrate_path` call of a
{class}`~popcornn.tools.PathIntegrator`. It calls the integrand on 10, 100
and 1,000 copies of one point (fewer when the first pass is smaller); a
test call that runs out of memory is retried at 0.5 times its size up to
10 points and at 0.75 times above, and the batch starts from the largest
call that ran. It then lets the batch grow by factors of 10 whenever more
points are waiting, until a call runs out of memory; that call is retried
at 0.75 times its size until it fits, and the batch size then stops
growing. The gradient integral and the `track_loss` integral each find
their own size. padaquad returns the size with the refined mesh, and
popcornn passes both to every later call, so the search happens once per
integrator, not once per optimizer step. The OOM errors of the search are
caught and logged as warnings; they are expected. The TS region loss's
integral uses the batch size the stage's gradient integral found.

If a batch runs out of memory later, padaquad shrinks it and retries, and
the smaller size is kept for the rest of that stage (it never grows back).
With `integrate_gradient: false`, an error in a backward pass makes
padaquad restore the gradients and restart that integral with smaller
batches; popcornn passes it the path's parameters so this works even when
a potential uses a custom autograd function.

Each stage of `optimize_path` builds a new integrator, so the batch size
found in one stage does **not** carry over to the next. Stages usually use
different potentials, whose memory needs differ.

**On a CPU, pin `max_batch`** for anything larger than the analytic
potentials: there, an allocation that does not fit can get the process
killed by the operating system instead of raising an error padaquad can
catch. A starting value of 1000 suits pair potentials such as `lj13.yaml`;
for an MLIP use a much smaller value, since each point also needs second
derivatives and the memory of one call grows faster than the number of
points in it: start at about 20 (enough for 13 atoms on UMA) and lower it
if the process runs out of memory or is killed.

(memory-options)=
### Memory options

```yaml
integrator_params:
  trade_speed_for_memory: true
  evaluation_buffer: 5368709120  # bytes (5 GiB)
  result_device: cpu            # null keeps the values on the GPU
  record_evaluations: true
```

These four padaquad options
({confval}`integrator_params.trade_speed_for_memory`,
{confval}`integrator_params.evaluation_buffer`,
{confval}`integrator_params.result_device`,
{confval}`integrator_params.record_evaluations`; the values above are
popcornn's defaults) decide where and when the integrand's values are held
during an integral. They never change which points are evaluated, the
panels, or the integral (padaquad user guide, "Devices and memory";
popcornn's tests check this bit for bit). They matter when the integrand's
output is large. With `integrate_gradient: true` the output *is* the
gradient: one entry per parameter of the path at each point, 4 bytes per
entry in float32. The number of parameters $P$ grows with the number of
coordinates $D = 3 n_\text{atoms}$; for the default network (`width: 128`,
`depth: 2`) it is $P = 2 \cdot 128 + 129\,D$. A 1,000-atom system, as in
catalysis when a slab or a large cluster is kept in the path, has
$P \approx 390{,}000$, about 1.5 MB per point, so a refinement pass (one
round of evaluating all waiting panels) of a few thousand points holds
several GB. For gg3 (13 atoms, $P = 5{,}287$), the largest example
configuration, a pass of about 100 points holds about 2 MB, so the options
make no practical difference for the examples.

- **`trade_speed_for_memory`** (on in popcornn; off by default in
  padaquad). Off, padaquad keeps every value of a refinement pass on the
  GPU until the pass is evaluated, then computes the quadrature once. On,
  it computes the quadrature once `evaluation_buffer` bytes of values are
  waiting and moves those values to `result_device`, so the GPU holds at
  most the buffer plus one call's values. The freed memory also lets the
  batch-size search settle on a larger batch. It applies to the gradient
  integral with `integrate_gradient: true` and to the `track_loss`
  integral; with `integrate_gradient: false` it is ignored, because
  padaquad then integrates and backpropagates each call at once.
- **`evaluation_buffer`** (padaquad's own default is `null`). With
  `trade_speed_for_memory` on, how many bytes of values may wait on the GPU
  before their quadrature is computed. A pass whose values fit in the
  buffer is integrated once, as with `trade_speed_for_memory: false`, so the
  buffer costs time only for passes larger than it; the example
  configurations never fill it. `null` computes the quadrature after every
  call, which holds the least memory and costs about 0.2 ms per call on an
  A100 (0.1 ms on a CPU), as measured for padaquad 2.0.0 (75 calls of 46
  points; padaquad's
  [release notes](https://khegazy.github.io/padaquad/release_notes.html),
  release 2.0.0, the entry on `trade_speed_for_memory`). Lower the buffer
  when 5 GB of values on the GPU, next to the potential's own memory, does
  not fit. Ignored unless `trade_speed_for_memory` and
  `integrate_gradient` are both on.
- **`result_device`**. Where the values of accepted panels and the
  per-panel results are stored. `null` keeps them on the GPU, which skips
  their copy to the computer's main memory but holds them until the end of
  the integral, and then `trade_speed_for_memory` saves little.
- **`record_evaluations`**. Whether the values of accepted panels are kept
  at all. Popcornn does not read them, so `false` saves their copy and
  memory, which matters for very large $P$. padaquad then builds the next
  call's starting mesh with its `power_law` merge rule, which may start
  with more panels, and logs a warning once per stage. The values are
  always recorded while `track_ts` is on (including the diagnostic integral
  at the end of each stage), because the transition-state samples are read
  from them. `track_ts` is on by default, so `record_evaluations: false`
  saves memory only in stages that also set `track_ts: false`.

**{confval}`integrator_params.runtime_checks`** (off in popcornn; on by
default in padaquad) is not a memory option, but it also costs memory: on,
padaquad checks every call's output for NaN or infinite values, which
builds a temporary array as large as the call's output, and checks its own
bookkeeping once per call. Off, a NaN or infinite value is accepted and
reaches the gradient, so turn it on to find where a path or potential
produces one.

padaquad logs a warning on the first integral of each stage when
`trade_speed_for_memory` is on with `evaluation_buffer: null`, and another
when `trade_speed_for_memory` is on while `result_device` is the device of
the integration, which is the case on a CPU with the defaults (see
{ref}`cpu-offload`). Both are advice; the run is correct.

## 3. Float precision

Switching {confval}`initialization_params.dtype` from `float32` to
`float64` doubles the memory of every tensor, so keep `float32` unless you
need the precision of `float64`.

(smaller-path-network)=
## 4. Smaller path network

Each parameter of the path's neural network adds one entry to the gradient
at every point of the integral, and the memory of one call grows in
proportion to `width` (see {ref}`what-one-call-costs`), so a smaller
network needs less memory. Lower `width` in `path_params` if memory is
tight:

```yaml
path_params:
  name: mlp
  width: 64
  depth: 2
```

**Changing `width` changes the convergence threshold**, as any other change
to the network does. The measured $\sigma_{\min}$ is 0.90 for the default
network and 0.71 for `width: 64`, so Eq. (2) of {ref}`choosing-threshold`
gives 0.090 and 0.071 at a target force norm of 0.05. The shipped
`threshold: 0.1` is the 0.090 rounded up; for `width: 64` use
`threshold: 0.07`. {ref}`sigma-min-other-settings` gives the measurements
and shows how to compute the threshold for your settings.

(cpu-offload)=
## 5. Running on the CPU

You can run the whole optimization on the CPU with
{confval}`initialization_params.device` set to `cpu`. The computer's main
memory is usually larger than a GPU's, but the run is much slower, which
makes this practical mostly for the analytic potentials and small systems.
Pin `max_batch` on a CPU (see {ref}`max-batch`): there, a call that does
not fit can get the process killed instead of raising an error.

On a CPU, `trade_speed_for_memory` saves nothing, because the default
`result_device: cpu` is then the device the integration runs on. padaquad
says so in a warning at the first integral of each stage
("trade_speed_for_memory=True with result_device on the solver's device
(cpu) ..."), which is expected. `trade_speed_for_memory: false` silences it
and does not change the result.

## If it still runs out of memory

If you have worked through steps 1 to 5 and still run out of memory, open a
[GitHub issue](https://github.com/khegazy/popcornn/issues) with:

- The full traceback, including the actual CUDA allocator message.
- `nvidia-smi` output showing how much memory the GPU actually has.
- The full config file you are running.
- The popcornn and padaquad versions
  (`pip show popcornn padaquad | grep -i 'name\|version'`), and for an
  install from a source folder, the commit of each (`git rev-parse HEAD` in
  that folder), since the version alone does not identify the code there.
