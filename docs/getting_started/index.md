# Getting started

Popcornn finds the transition state (TS) of a reaction between a relaxed
reactant and product, by optimizing a reaction path written as a small
neural network on an energy model of your choice (Hegazy et al., 2026,
[arXiv:2611.22272](https://arxiv.org/abs/2611.22272)). Three steps take
you from a clean machine to a refined TS of your own reaction. Terms in
links are defined in the {doc}`../glossary`.

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} 1. Install
:link: install
:link-type: doc

`pip install popcornn`, and what each machine-learned potential needs.
:::

:::{grid-item-card} 2. First run
:link: first_run
:link-type: doc

The Müller–Brown surface in seconds, from Python and from YAML, and how to
read the progress table.
:::

:::{grid-item-card} 3. Your reaction
:link: your_reaction
:link-type: doc

Relax the endpoints, run two stages on UMA, read the result, and refine
the TS with a saddle-point optimizer.
:::
::::

Already know the method? {doc}`quick_reference` has a minimal run, the
keys that matter, the outputs and the errors on one page.

```{toctree}
:hidden:
:maxdepth: 1

install
first_run
your_reaction
quick_reference
```
