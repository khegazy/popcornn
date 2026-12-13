# Potentials

A stage's potential is built by {func}`~popcornn.potential.get_potential`
from the stage's `potential_params`: `name` (or, in Python, `calculator`) picks the class below, and every
other key is passed to that class's constructor. The constructor's
`Parameters` section on each class's page lists those keys.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potential.get_potential
```

## Built-in potentials

Each class is selected by its name in a configuration, which is the name of
its module in `popcornn/potential/`:

| Name | Class |
| --- | --- |
| `muller_brown` | {class}`~popcornn.potential.muller_brown.MullerBrown` |
| `wolfe_schlegel` | {class}`~popcornn.potential.wolfe_schlegel.WolfeSchlegel` |
| `schwefel` | {class}`~popcornn.potential.schwefel.Schwefel` |
| `sphere` | {class}`~popcornn.potential.sphere.Sphere` |
| `constant` | {class}`~popcornn.potential.constant.Constant` |
| `lennard_jones` | {class}`~popcornn.potential.lennard_jones.LennardJones` |
| `morse` | {class}`~popcornn.potential.morse.Morse` |
| `harmonic` | {class}`~popcornn.potential.harmonic.Harmonic` |
| `repel` | {class}`~popcornn.potential.repel.Repel` |
| `uma` | {class}`~popcornn.potential.uma.UMA` |
| `mace` | {class}`~popcornn.potential.mace.MACE` |
| `orb` | {class}`~popcornn.potential.orb.Orb` |
| `newtonnet` | {class}`~popcornn.potential.newtonnet.NewtonNet` |
| `leftnet` | {class}`~popcornn.potential.leftnet.LeftNet` |
| `ani` | {class}`~popcornn.potential.ani.ANI` |

## Analytic surfaces

Two-dimensional (or, for `schwefel` and `sphere`, any-dimensional) test
surfaces, for trying popcornn and its settings in seconds. Their coordinates
and energies are unitless.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potential.muller_brown.MullerBrown
   ~popcornn.potential.wolfe_schlegel.WolfeSchlegel
   ~popcornn.potential.schwefel.Schwefel
   ~popcornn.potential.sphere.Sphere
   ~popcornn.potential.constant.Constant
```

## Pair potentials

Simple potentials for atoms, summed over atom pairs. `repel` is the one the
usual first stage uses to remove atom clashes.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potential.lennard_jones.LennardJones
   ~popcornn.potential.morse.Morse
   ~popcornn.potential.harmonic.Harmonic
   ~popcornn.potential.repel.Repel
```

## Machine-learned interatomic potentials

Wrappers of MLIPs, which need their own package installed (see
{ref}`machine-learned-interatomic-potentials`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potential.uma.UMA
   ~popcornn.potential.mace.MACE
   ~popcornn.potential.orb.Orb
   ~popcornn.potential.newtonnet.NewtonNet
   ~popcornn.potential.leftnet.LeftNet
   ~popcornn.potential.ani.ANI
```

## Your own potential

Subclass {class}`~popcornn.potential.base_potential.BasePotential` and
register it with the decorator
{func}`~popcornn.potential.register_potential` to use it by name (see
{ref}`adding-your-own-potential`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potential.base_potential.BasePotential
   ~popcornn.potential.base_potential.PotentialOutput
   ~popcornn.potential.register_potential
   ~popcornn.potential.base_potential.POTENTIALS
   ~popcornn.potential.base_potential.BUILTIN_POTENTIALS
```
