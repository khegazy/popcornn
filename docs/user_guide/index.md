# User guide

One page per topic, for looking up how a part of popcornn behaves and when
to change it. Every configuration key mentioned here links to its entry in
the {ref}`configuration-reference`, which holds its meaning and default.

**Concepts**

- {doc}`how_it_works`: reaction paths, transition states, and why the path
  is a neural network.
- {doc}`structures`: preparing the reactant, product and intermediate
  structures; periodic cells, fixed atoms, charge and spin.
- {doc}`stages`: what one stage does, and running several in a row.

**The three choices of each run**

- {doc}`potentials`: the energy models, what each needs installed, and
  their pitfalls.
- {doc}`paths`: the path representations and the calibration of the
  default network.
- {doc}`losses`: the path losses and which one to pick.

**Controlling a run**

- {doc}`ts_search`: how the transition state is found, what the barrier
  means, and the TS losses.
- {doc}`schedules`: changing values during a stage, and integration
  envelopes.
- {doc}`convergence`: choosing the threshold and tolerances, and what to do
  when a stage does not converge.
- {doc}`memory`: out-of-memory errors and the memory settings.

**Results and problems**

- {doc}`output`: the progress table, the metrics file, and the structures
  a run returns.
- {doc}`troubleshooting`: symptoms and where their explanation lives.
- {doc}`extending`: your own path losses, schedulers, envelopes, potentials
  and paths.
- {doc}`/reference/source_map`: where each class and step lives in the code.

```{toctree}
:hidden:
:maxdepth: 1

how_it_works
structures
stages
potentials
paths
losses
ts_search
schedules
convergence
memory
output
troubleshooting
extending
```
