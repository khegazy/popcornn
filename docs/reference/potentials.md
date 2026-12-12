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
| `morse` | {class}`~popcornn.potentials.morse.MorsePotential` |
| `harmonic` | {class}`~popcornn.potentials.harmonic.HarmonicPotential` |
| `repel` | {class}`~popcornn.potentials.repel.RepelPotential` |
| `uma` | {class}`~popcornn.potentials.uma.UMAPotential` |
| `mace` | {class}`~popcornn.potentials.mace.MacePotential` |
| `orb` | {class}`~popcornn.potentials.orb.OrbPotential` |
| `newtonnet` | {class}`~popcornn.potentials.newtonnet.NewtonNetPotential` |
| `leftnet` | {class}`~popcornn.potentials.leftnet.LeftNetPotential` |
| `ani` | {class}`~popcornn.potentials.ani.AniPotential` |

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
   ~popcornn.potentials.morse.MorsePotential
   ~popcornn.potentials.harmonic.HarmonicPotential
   ~popcornn.potentials.repel.RepelPotential
```

## Machine-learned interatomic potentials

Wrappers of MLIPs, which need their own package installed (see
{ref}`machine-learned-interatomic-potentials`).

```{eval-rst}
.. autosummary::
   :toctree: generated

   ~popcornn.potentials.uma.UMAPotential
   ~popcornn.potentials.mace.MacePotential
   ~popcornn.potentials.orb.OrbPotential
   ~popcornn.potentials.newtonnet.NewtonNetPotential
   ~popcornn.potentials.leftnet.LeftNetPotential
   ~popcornn.potentials.ani.AniPotential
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
