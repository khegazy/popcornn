# Potentials

A stage's potential is built by {func}`~popcornn.potentials.get_potential`
from the stage's `potential_params`: `name` (or, in Python, `calculator`) picks the class below, and every
other key is passed to that class's constructor. The constructor's
`Parameters` section on each class's page lists those keys.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potentials.get_potential
```

## Built-in potentials

Each class is selected by its name in a configuration, which is the name of
its module in `popcornn/potentials/`:

| Name | Class |
| --- | --- |
| `muller_brown` | {class}`~popcornn.potentials.muller_brown.MullerBrown` |
| `wolfe_schlegel` | {class}`~popcornn.potentials.wolfe_schlegel.WolfeSchlegel` |
| `schwefel` | {class}`~popcornn.potentials.schwefel.Schwefel` |
| `sphere` | {class}`~popcornn.potentials.sphere.Sphere` |
| `constant` | {class}`~popcornn.potentials.constant.Constant` |
| `lennard_jones` | {class}`~popcornn.potentials.lennard_jones.LennardJones` |
| `morse` | {class}`~popcornn.potentials.morse.Morse` |
| `harmonic` | {class}`~popcornn.potentials.harmonic.Harmonic` |
| `repel` | {class}`~popcornn.potentials.repel.Repel` |
| `uma` | {class}`~popcornn.potentials.uma.UMA` |
| `mace` | {class}`~popcornn.potentials.mace.MACE` |
| `orb` | {class}`~popcornn.potentials.orb.Orb` |
| `newtonnet` | {class}`~popcornn.potentials.newtonnet.NewtonNet` |
| `leftnet` | {class}`~popcornn.potentials.leftnet.LeftNet` |
| `ani` | {class}`~popcornn.potentials.ani.ANI` |

## Analytic surfaces

Two-dimensional (or, for `schwefel` and `sphere`, any-dimensional) test
surfaces, for trying popcornn and its settings in seconds. Their coordinates
and energies are unitless.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potentials.muller_brown.MullerBrown
   ~popcornn.potentials.wolfe_schlegel.WolfeSchlegel
   ~popcornn.potentials.schwefel.Schwefel
   ~popcornn.potentials.sphere.Sphere
   ~popcornn.potentials.constant.Constant
```

## Pair potentials

Simple potentials for atoms, summed over atom pairs. `repel` is the one the
usual first stage uses to remove atom clashes.

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potentials.lennard_jones.LennardJones
   ~popcornn.potentials.morse.Morse
   ~popcornn.potentials.harmonic.Harmonic
   ~popcornn.potentials.repel.Repel
```

## Machine-learned interatomic potentials

Wrappers of MLIPs, which need their own package installed (see
{ref}`machine-learned-interatomic-potentials`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potentials.uma.UMA
   ~popcornn.potentials.mace.MACE
   ~popcornn.potentials.orb.Orb
   ~popcornn.potentials.newtonnet.NewtonNet
   ~popcornn.potentials.leftnet.LeftNet
   ~popcornn.potentials.ani.ANI
```

## Your own potential

Subclass {class}`~popcornn.potentials.base_potential.BasePotential` and
register it with the decorator
{func}`~popcornn.potentials.register_potential` to use it by name (see
{ref}`adding-your-own-potential`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potentials.base_potential.BasePotential
   ~popcornn.potentials.base_potential.PotentialOutput
   ~popcornn.potentials.register_potential
   ~popcornn.potentials.base_potential.POTENTIALS
   ~popcornn.potentials.base_potential.BUILTIN_POTENTIALS
```
